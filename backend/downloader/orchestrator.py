"""Download Orchestrator: 4-Source Domestic Waterfall, Hard VPN Gate, and Verification Pipeline."""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.config import AppConfig
from backend.db.repository import StateRepository
from backend.downloader.chunk_fetcher import (
    ChunkDownloadError,
    NonRetryableChunkError,
    TaskInterruptedError,
    download_pending_chunks_from_url,
)
from backend.downloader.verifier import (
    VerificationFailedError,
    verify_repo_completeness_and_extract_metadata,
    verify_single_downloaded_file,
)
from backend.ledger.adapter_base import LedgerAdapter, VerifiedModelRecord
from backend.net.dual_transport import (
    DualNetworkManager,
    VpnBudgetExceededError,
    VpnGateLockedError,
    VpnSessionContext,
)
from backend.net.egress_guard import EgressCircuitBreakerError, EgressGuard
from backend.providers.base import (
    ProviderGatedError,
    ProviderTransientError,
    RemoteFileEntry,
    RepoManifest,
    SourceProvider,
)
from backend.providers.domestic_extras import GiteeAiProvider, ModelersProvider
from backend.providers.file_selector import (
    FileSelectionPlan,
    build_file_selection_plan,
    parse_json_safely,
)
from backend.providers.hfmirror import HfMirrorProvider, HfOfficialProvider
from backend.providers.modelscope import ModelScopeProvider
from backend.storage.disk_watcher import DiskSpaceInsufficientError, DiskWatcher


def sanitize_repo_folder_name(repo_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._\-/]+", "_", repo_id.strip().strip("/"))
    return cleaned.replace("/", "--")


def select_anchor_manifest(
    manifests: dict[str, RepoManifest],
    preferred_provider: str = "auto",
    hf_token: str = "",
) -> tuple[RepoManifest, str]:
    """Selects truth anchor manifest respecting user's explicit provider choice and Gated tokenless bypass."""
    pref = (preferred_provider or "auto").strip().lower()

    # 1. Explicit user provider preference takes top priority when that provider has the repo
    if pref != "auto" and pref in manifests:
        return manifests[pref], "user_preferred"

    # 2. Auto mode: if hf-mirror is Gated and local HF_TOKEN is empty, auto-switch anchor to ungated domestic mirror!
    hf_m = manifests.get("hf-mirror")
    if hf_m is not None and hf_m.gated and not (hf_token or "").strip():
        for ungated_name in ("modelscope", "gitee-ai", "modelers"):
            cand = manifests.get(ungated_name)
            if cand is not None and not cand.gated:
                return cand, "auto_bypass_gated"

    # 3. Standard fallback waterfall
    anchor = (
        manifests.get("hf-mirror")
        or manifests.get("hf-official")
        or manifests.get("modelscope")
        or manifests.get("gitee-ai")
        or manifests.get("modelers")
    )
    if anchor is None:
        anchor = next(iter(manifests.values()))
    return anchor, "default"


class DownloadOrchestrator:
    """Coordinates repository inspection, domestic-first chunk downloading, VPN hard gate, and verification."""

    def __init__(
        self,
        config: AppConfig,
        repo: StateRepository,
        net_mgr: DualNetworkManager,
        egress_guard: EgressGuard,
        disk_watcher: DiskWatcher,
        ledger_adapter: LedgerAdapter,
    ) -> None:
        self.config = config
        self.repo = repo
        self.net_mgr = net_mgr
        self.egress_guard = egress_guard
        self.disk_watcher = disk_watcher
        self.ledger = ledger_adapter

        self.domestic_providers: list[SourceProvider] = [
            ModelScopeProvider(),
            HfMirrorProvider(),
            GiteeAiProvider(),
            ModelersProvider(),
        ]
        self.provider_by_name: dict[str, SourceProvider] = {
            p.name: p for p in self.domestic_providers
        }
        self.hf_official = HfOfficialProvider()

        self._control_flags: dict[str, str] = {}  # task_id -> 'PAUSE' | 'CANCEL'
        self._running_tasks: dict[str, asyncio.Task[None]] = {}
        self._manifest_cache: dict[str, tuple[float, dict[str, RepoManifest]]] = {}
        self._worker_task: asyncio.Task[None] | None = None
        self._wakeup_event = asyncio.Event()
        self._running = False

    def start(self) -> None:
        if not self._running:
            self._running = True
            self._worker_task = asyncio.create_task(self._scheduler_loop())

    async def stop(self) -> None:
        self._running = False
        self._wakeup_event.set()
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        for t in list(self._running_tasks.values()):
            t.cancel()
        if self._running_tasks:
            await asyncio.gather(*self._running_tasks.values(), return_exceptions=True)
        self._running_tasks.clear()
        self.net_mgr.meter.flush()

    def notify_queue(self) -> None:
        self._wakeup_event.set()

    def request_pause(self, task_id: str) -> None:
        self._control_flags[task_id] = "PAUSE"
        task = self.repo.get_task(task_id)
        if task and task["status"] in ("QUEUED", "WAITING_VPN_APPROVAL", "RETRYING_DOMESTIC"):
            self.repo.update_task_fields(task_id, status="PAUSED", speed_bps=0, eta_seconds=None)
            self.repo.add_event(task_id, "用户已暂停任务", level="INFO", source="user")

    def request_resume(self, task_id: str) -> None:
        self._control_flags.pop(task_id, None)
        task = self.repo.get_task(task_id)
        if task and task["status"] in ("PAUSED", "FAILED"):
            self.repo.update_task_fields(task_id, status="QUEUED", error_message="")
            self.repo.add_event(task_id, "任务已恢复并重新排入下载队列", level="INFO", source="user")
            self.notify_queue()

    def request_cancel(self, task_id: str) -> None:
        self._control_flags[task_id] = "CANCEL"
        task = self.repo.get_task(task_id)
        if task and task["status"] not in ("COMPLETED_LOCAL", "ARCHIVED_EXTERNAL"):
            self.repo.update_task_fields(task_id, status="CANCELLED", speed_bps=0, eta_seconds=None)
            self.repo.add_event(task_id, "用户已取消下载任务（已落盘分块保留，可随时重开续传）", level="WARN", source="user")

    def request_switch_provider(self, task_id: str, preferred_provider: str) -> None:
        pref = (preferred_provider or "auto").strip().lower()
        task = self.repo.get_task(task_id)
        if not task or task["status"] in ("COMPLETED_LOCAL", "ARCHIVED_EXTERNAL"):
            return
        self.repo.cancel_pending_vpn_approvals_for_task(task_id)
        fields: dict[str, Any] = {
            "preferred_provider": pref,
            "error_message": "",
            "domestic_retry_count": 0,
        }
        if int(task.get("downloaded_bytes") or 0) == 0:
            fields["locked_commit_sha"] = ""
        if task_id in self._running_tasks:
            self._control_flags[task_id] = "SWITCH_SOURCE"
            self.repo.update_task_fields(task_id, **fields)
        else:
            self._control_flags.pop(task_id, None)
            fields["status"] = "QUEUED"
            fields["speed_bps"] = 0
            fields["eta_seconds"] = None
            self.repo.update_task_fields(task_id, **fields)
            self.notify_queue()
        label = "国内四源自动择优" if pref == "auto" else pref
        self.repo.add_event(
            task_id,
            f"已切换优先下载源为 [{label}]，保留兼容分块并立即重新调度",
            level="INFO",
            source="user-source",
        )

    # ── Repository Inspection (Zero VPN Traffic!) ────────────────────────────

    async def inspect_repository_domestic(
        self,
        repo_id: str,
        revision: str = "main",
        policy: str | None = None,
        preferred_provider: str = "auto",
    ) -> dict[str, Any]:
        """Resolves file tree, file selection plan, and multi-source coverage using 0 VPN bytes."""
        settings = self.repo.get_settings()
        hf_token = settings.get("hf_token", "")
        effective_policy = policy or settings.get("default_file_policy") or self.config.default_file_policy

        async def _probe_manifest(prov: SourceProvider) -> tuple[str, RepoManifest | None]:
            try:
                async with self.net_mgr.create_direct_client(provider_name=prov.name, timeout=14.0) as client:
                    m = await prov.fetch_manifest(client, repo_id, revision=revision, hf_token=hf_token)
                    return prov.name, m
            except Exception:
                return prov.name, None

        outcomes = await asyncio.gather(*(_probe_manifest(p) for p in self.domestic_providers))
        manifests: dict[str, RepoManifest] = {name: m for name, m in outcomes if m is not None}

        if not manifests:
            return {
                "found_in_domestic": False,
                "repo_id": repo_id,
                "revision": revision,
                "available_domestic_sources": [],
                "message": "国内四源（ModelScope / HF-Mirror / Gitee AI / 魔乐社区）均未查到该仓库清单，可能是极新/受限仓库或名称有误。您仍可入队，系统会自动重试国内源后再询问是否启用官方源。",
            }

        # Cache resolved domestic manifests for 15 minutes so clicking "Download" right after "Inspect"
        # starts immediately with 0 extra mirror API calls (eliminating 429 rate-limit bursts!)
        self._manifest_cache[repo_id.strip().lower()] = (time.monotonic() + 900.0, dict(manifests))

        # Select truth anchor respecting explicit preferred_provider or Gated tokenless auto-bypass!
        anchor, anchor_reason = select_anchor_manifest(
            manifests,
            preferred_provider=preferred_provider,
            hf_token=hf_token,
        )
        if anchor.commit_sha:
            self._manifest_cache[f"{repo_id.strip().lower()}@{anchor.commit_sha.lower()}"] = (
                time.monotonic() + 900.0,
                dict(manifests),
            )

        # Fetch tiny index.json / adapter_config.json (< 100 KB) if present for exact shard & LoRA detection
        index_payload: dict[str, Any] | None = None
        adapter_payload: dict[str, Any] | None = None
        for small_name in ("model.safetensors.index.json", "adapter_config.json"):
            entry = next((f for f in anchor.files if f.rel_path == small_name and f.size <= 512 * 1024), None)
            if entry and entry.download_url:
                try:
                    async with self.net_mgr.create_direct_client(provider_name=anchor.provider, timeout=8.0) as client:
                        hdrs = {"Authorization": f"Bearer {hf_token}"} if (hf_token and anchor.provider == "hf-mirror") else {}
                        r = await client.get(entry.download_url, headers=hdrs)
                        if r.status_code == 200:
                            parsed = parse_json_safely(r.text)
                            if small_name.endswith("index.json"):
                                index_payload = parsed
                            else:
                                adapter_payload = parsed
                except Exception:
                    pass

        plan: FileSelectionPlan = build_file_selection_plan(
            anchor.files,
            index_json_payload=index_payload,
            adapter_config_payload=adapter_payload,
            policy=effective_policy,
        )

        # Check whether LoRA base model is already in local inventory
        lora_base_status = ""
        if plan.lora_base_model:
            inv = self.repo.find_local_inventory_by_repo().get(plan.lora_base_model.lower())
            lora_base_status = inv["status"] if inv else "NOT_DOWNLOADED"

        return {
            "found_in_domestic": True,
            "repo_id": repo_id,
            "anchor_provider": anchor.provider,
            "anchor_provider_repo_id": anchor.provider_repo_id,
            "anchor_reason": anchor_reason,
            "commit_sha": anchor.commit_sha,
            "gated": anchor.gated,
            "license": anchor.license_name,
            "available_domestic_sources": list(manifests.keys()),
            "provider_repo_map": {k: m.provider_repo_id for k, m in manifests.items()},
            "selection_plan": plan.to_dict(),
            "lora_base_status": lora_base_status,
        }

    # ── Background Multi-Task Concurrent Scheduler Loop ──────────────────────

    async def _run_task_guarded(self, task_id: str) -> None:
        try:
            await self._execute_task(task_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.repo.update_task_fields(
                task_id,
                status="FAILED",
                error_message=str(exc),
                speed_bps=0,
                eta_seconds=None,
            )
            self.repo.add_event(task_id, f"任务执行异常中止：{exc}", level="ERROR", source="orchestrator")
        finally:
            self._running_tasks.pop(task_id, None)
            self._wakeup_event.set()

    async def _scheduler_loop(self) -> None:
        while self._running:
            # Prune finished coroutine handles
            for tid, fut in list(self._running_tasks.items()):
                if fut.done():
                    self._running_tasks.pop(tid, None)

            settings = self.repo.get_settings()
            max_parallel = max(1, min(6, int(settings.get("max_concurrent_tasks") or str(self.config.max_concurrent_tasks))))

            if len(self._running_tasks) < max_parallel:
                tasks = self.repo.list_tasks()
                queued_candidates = [
                    t for t in reversed(tasks)
                    if t["status"] == "QUEUED" and t["task_id"] not in self._running_tasks
                ]
                while queued_candidates and len(self._running_tasks) < max_parallel:
                    nxt = queued_candidates.pop(0)
                    tid = nxt["task_id"]
                    self._control_flags.pop(tid, None)
                    self._running_tasks[tid] = asyncio.create_task(self._run_task_guarded(tid))

            self._wakeup_event.clear()
            try:
                await asyncio.wait_for(self._wakeup_event.wait(), timeout=1.5)
            except asyncio.TimeoutError:
                pass

    async def _interruptible_round_wait(self, task_id: str, seconds: float) -> bool:
        """Returns True if wait completed normally, False if task was paused/cancelled."""
        deadline = asyncio.get_running_loop().time() + seconds
        while True:
            abort = self._check_abort(task_id)
            if abort:
                self._handle_abort(task_id, abort)
                return False
            rem = deadline - asyncio.get_running_loop().time()
            if rem <= 0:
                return True
            await asyncio.sleep(min(0.3, rem))

    def _check_abort(self, task_id: str) -> str | None:
        flag = self._control_flags.get(task_id)
        if flag in ("PAUSE", "CANCEL", "SWITCH_SOURCE"):
            return flag
        return None

    async def _execute_task(self, task_id: str) -> None:
        task = self.repo.get_task(task_id)
        if not task:
            return

        repo_id = task["repo_id"]
        revision = task["locked_commit_sha"] or task["revision"] or "main"
        settings = self.repo.get_settings()
        hf_token = settings.get("hf_token", "")
        staging_root = Path(settings.get("staging_dir") or str(self.config.default_staging_dir))
        enforce_guard = settings.get("enforce_egress_guard", "1") == "1"
        direct_concurrency = max(1, int(settings.get("max_direct_concurrency") or "8"))
        parallel_files = max(1, min(4, int(settings.get("parallel_files_per_task") or str(self.config.parallel_files_per_task))))
        vpn_concurrency = max(1, int(settings.get("max_vpn_concurrency") or "2"))
        max_dom_rounds = max(
            1,
            int(settings.get("domestic_auto_retry_rounds") or str(self.config.domestic_auto_retry_rounds)),
        )
        file_policy = settings.get("default_file_policy") or self.config.default_file_policy

        # 1. Verify Physical NIC Direct Egress before moving bulk bytes
        self.repo.update_task_fields(task_id, status="RESOLVING", error_message="")
        if enforce_guard:
            try:
                egress = await self.egress_guard.verify_domestic_egress(force=False)
                self.repo.add_event(task_id, egress.message, level="INFO", source="egress-guard")
            except EgressCircuitBreakerError as exc:
                self.repo.update_task_fields(
                    task_id,
                    status="PAUSED",
                    error_message=str(exc),
                    speed_bps=0,
                )
                self.repo.add_event(task_id, f"防偷跑出口熔断触发：{exc}", level="ERROR", source="egress-guard")
                return

        # 2. Fetch manifests from all 4 domestic providers (using 15-min inspect cache + multi-round auto retry!)
        manifests: dict[str, RepoManifest] = {}
        dom_manifest_errors: dict[str, str] = {}
        now_mono = time.monotonic()
        for cache_key in (f"{repo_id.strip().lower()}@{revision.lower()}", repo_id.strip().lower()):
            cached = self._manifest_cache.get(cache_key)
            if cached and cached[0] > now_mono and cached[1]:
                manifests = dict(cached[1])
                break

        async def _get_dom_manifest(p: SourceProvider) -> tuple[str, RepoManifest | None, str, bool]:
            try:
                async with self.net_mgr.create_direct_client(provider_name=p.name, task_id=task_id, timeout=14.0) as client:
                    m = await p.fetch_manifest(client, repo_id, revision=revision, hf_token=hf_token)
                    return p.name, m, ("ok" if m else "404_not_found"), False
            except ProviderGatedError as gerr:
                return p.name, None, str(gerr), False
            except ProviderTransientError as terr:
                return p.name, None, str(terr), True
            except Exception as exc:
                return p.name, None, f"{type(exc).__name__}: {exc}".strip(": "), True

        if not manifests:
            for m_round in range(1, max_dom_rounds + 1):
                abort = self._check_abort(task_id)
                if abort:
                    self._handle_abort(task_id, abort)
                    return
                dom_results = await asyncio.gather(*(_get_dom_manifest(p) for p in self.domestic_providers))
                manifests = {name: m for name, m, _, _ in dom_results if m is not None}
                dom_manifest_errors = {name: err for name, m, err, _ in dom_results if m is None}
                any_transient = any(is_trans for _, m, _, is_trans in dom_results if m is None)

                if manifests:
                    self._manifest_cache[repo_id.strip().lower()] = (time.monotonic() + 900.0, dict(manifests))
                    break

                # Retry automatically if transient error occurred (or do 1 extra confirmation check on round 1)
                max_m_rounds = max_dom_rounds if any_transient else min(2, max_dom_rounds)
                if m_round < max_m_rounds:
                    wait_s = min(45.0, self.config.domestic_round_backoff_base * (1.8 ** (m_round - 1)))
                    self.repo.update_task_fields(
                        task_id,
                        status="RETRYING_DOMESTIC",
                        domestic_retry_count=m_round,
                    )
                    self.repo.add_event(
                        task_id,
                        f"国内源清单获取暂未成功（{'; '.join(f'{k}:{v}' for k, v in dom_manifest_errors.items())}），系统正自动冷却 {wait_s:.1f} 秒后进行第 {m_round + 1}/{max_m_rounds} 轮国内源重试...",
                        level="INFO",
                        source="auto-retry",
                    )
                    if not await self._interruptible_round_wait(task_id, wait_s):
                        return
                    self.repo.update_task_fields(task_id, status="RESOLVING")
                    continue
                break

        active_vpn_ticket = self.repo.get_active_approved_vpn_ticket(task_id)

        # If no domestic source has the manifest even after multi-round auto retries:
        if not manifests:
            if active_vpn_ticket is None:
                self.repo.add_event(
                    task_id,
                    f"国内四源经多轮自动重试后仍无法获取该仓库文件清单，已挂起等待您决定是否授权通过 VPN 查询官方 Hugging Face",
                    level="WARN",
                    source="vpn-gate",
                )
                self.repo.create_vpn_approval(
                    task_id=task_id,
                    missing_files=[{"rel_path": "(整库元数据与权重清单待从 HF 官方解析)", "remaining_bytes": 0}],
                    requested_vpn_bytes=0,
                    domestic_failures=dom_manifest_errors,
                )
                return
            else:
                vpn_ctx = VpnSessionContext(task_id=task_id, approval_id=active_vpn_ticket["approval_id"])
                async with self.net_mgr.create_vpn_client(vpn_ctx=vpn_ctx, timeout=20.0) as vpn_client:
                    off_m = await self.hf_official.fetch_manifest(vpn_client, repo_id, revision=revision, hf_token=hf_token)
                    if off_m is None:
                        raise RuntimeError(f"即使经 Hugging Face 官方源也无法找到或无权访问仓库 {repo_id}（请检查仓库名或 HF_TOKEN 授权）")
                    manifests["hf-official"] = off_m

        # Establish truth anchor manifest & lock commit SHA (respecting preferred_provider & Gated bypass!)
        pref = (task.get("preferred_provider") or "auto").strip().lower()
        anchor, anchor_reason = select_anchor_manifest(
            manifests,
            preferred_provider=pref,
            hf_token=hf_token,
        )
        if anchor_reason == "auto_bypass_gated":
            self.repo.add_event(
                task_id,
                f"检测到该仓库在 HF 为 Gated 受限模型且未配置 HF_TOKEN，已自动切换版本锚点至免鉴权国内源 [{anchor.provider}: {anchor.provider_repo_id}]",
                level="INFO",
                source="smart-anchor",
            )
        elif anchor_reason == "user_preferred":
            self.repo.add_event(
                task_id,
                f"按您指定的下载源 [{anchor.provider}: {anchor.provider_repo_id}] 锁定文件清单与版本锚点",
                level="INFO",
                source="smart-anchor",
            )
        locked_sha = anchor.commit_sha or revision
        short_sha = locked_sha[:12] if len(locked_sha) >= 12 else locked_sha
        if task.get("local_path") and int(task.get("downloaded_bytes") or 0) > 0:
            target_dir = Path(task["local_path"])
        else:
            target_dir = staging_root / sanitize_repo_folder_name(repo_id) / short_sha

        # Optional tiny JSON fetch for pruning & LoRA detection
        index_payload: dict[str, Any] | None = None
        adapter_payload: dict[str, Any] | None = None
        if anchor.provider != "hf-official":
            for small_name in ("model.safetensors.index.json", "adapter_config.json"):
                entry = next((f for f in anchor.files if f.rel_path == small_name and f.size <= 512 * 1024), None)
                if entry and entry.download_url:
                    try:
                        async with self.net_mgr.create_direct_client(provider_name=anchor.provider, task_id=task_id, timeout=8.0) as c:
                            hdrs = {"Authorization": f"Bearer {hf_token}"} if (hf_token and anchor.provider == "hf-mirror") else {}
                            r = await c.get(entry.download_url, headers=hdrs)
                            if r.status_code == 200:
                                parsed = parse_json_safely(r.text)
                                if small_name.endswith("index.json"):
                                    index_payload = parsed
                                else:
                                    adapter_payload = parsed
                    except Exception:
                        pass

        plan = build_file_selection_plan(anchor.files, index_payload, adapter_payload, policy=file_policy)
        user_selected = set(task.get("selected_files") or [])
        if user_selected:
            chosen_files = [f for f in plan.files if f.rel_path in user_selected]
            if not chosen_files:
                chosen_files = [f for f in plan.files if f.selected]
                pruned_count = plan.pruned_count
                pruned_saved = plan.pruned_bytes_saved
            else:
                pruned_count = len(plan.files) - len(chosen_files)
                pruned_saved = sum(f.size for f in plan.files if f.rel_path not in user_selected)
        else:
            chosen_files = [f for f in plan.files if f.selected]
            pruned_count = plan.pruned_count
            pruned_saved = plan.pruned_bytes_saved

        if not chosen_files:
            raise RuntimeError("仓库中没有可下载的模型文件")

        files_spec = [
            {
                "rel_path": f.rel_path,
                "size": f.size,
                "sha256": f.sha256,
                "category": f.category,
            }
            for f in chosen_files
        ]
        db_files = self.repo.upsert_task_files_and_chunks(
            task_id=task_id,
            files_spec=files_spec,
            chunk_size=self.config.chunk_size_bytes,
        )
        refreshed_task = self.repo.get_task(task_id)
        assert refreshed_task is not None

        # Check D:\ staging disk reserve watermark accounting for ALL concurrently active tasks!
        remaining_needed = max(0, int(refreshed_task["total_bytes"]) - int(refreshed_task["downloaded_bytes"]))
        other_inflight_needed = sum(
            max(0, int(t["total_bytes"]) - int(t["downloaded_bytes"]))
            for t in self.repo.list_tasks()
            if t["task_id"] in self._running_tasks and t["task_id"] != task_id
        )
        try:
            self.disk_watcher.assert_staging_space_sufficient(staging_root, remaining_needed + other_inflight_needed)
        except DiskSpaceInsufficientError as exc:
            self.repo.update_task_fields(task_id, status="PAUSED", error_message=str(exc), speed_bps=0)
            self.repo.add_event(task_id, str(exc), level="WARN", source="disk-guard")
            return

        self.repo.update_task_fields(
            task_id,
            locked_commit_sha=locked_sha,
            local_path=str(target_dir),
            pruned_files_count=pruned_count,
            pruned_bytes_saved=pruned_saved,
            lora_base_model=plan.lora_base_model,
        )
        self.repo.add_event(
            task_id,
            f"已锁定版本 {short_sha}，共选定 {len(chosen_files)} 个文件（自动剔除冗余副本 {pruned_count} 个，为您省流/省空间 {pruned_saved / (1024**3):.2f} GB）",
            level="INFO",
            source="selector",
        )

        # Build lookup table: provider_name -> {rel_path: RemoteFileEntry}
        provider_files: dict[str, dict[str, RemoteFileEntry]] = {
            pname: {fe.rel_path: fe for fe in m.files}
            for pname, m in manifests.items()
        }

        # Order domestic tiers respecting user's preferred_provider if specified
        pref = task.get("preferred_provider") or "auto"
        ordered_domestic = sorted(
            self.domestic_providers,
            key=lambda p: (0 if p.name == pref else 1, p.tier_order),
        )

        # 3. Phase 1: Multi-Shard Parallel Domestic 4-Source Waterfall Download (0 VPN bytes!)
        vpn_needed_files: list[dict[str, Any]] = []
        aggregated_domestic_failures: dict[str, Any] = {}

        for dom_round in range(1, max_dom_rounds + 1):
            self.repo.update_task_fields(
                task_id,
                status="DOWNLOADING_DIRECT",
                domestic_retry_count=dom_round - 1,
            )
            vpn_needed_files = []
            aggregated_domestic_failures = {}
            retryable_flag: list[bool] = []
            user_interrupted: list[str] = []

            # Reuse one persistent HTTP Keep-Alive connection pool per active domestic provider across all files!
            shared_clients: dict[str, Any] = {}
            for dom_prov in ordered_domestic:
                if dom_prov.name in provider_files:
                    shared_clients[dom_prov.name] = self.net_mgr.create_direct_client(
                        provider_name=dom_prov.name, task_id=task_id, timeout=60.0
                    )

            file_sem = asyncio.Semaphore(parallel_files)
            collect_lock = asyncio.Lock()

            async def _process_one_file_domestically(f_row: dict[str, Any]) -> None:
                if user_interrupted:
                    return
                async with file_sem:
                    if user_interrupted:
                        return
                    abort = self._check_abort(task_id)
                    if abort:
                        user_interrupted.append(abort)
                        return

                    file_id = int(f_row["file_id"])
                    rel_path = f_row["rel_path"]
                    exp_size = int(f_row["expected_size"])
                    exp_sha = f_row["expected_sha256"]
                    final_path = target_dir / Path(*rel_path.split("/"))
                    part_path = final_path.with_name(final_path.name + ".part")

                    if f_row["status"] == "VERIFIED" and final_path.exists():
                        return

                    pending_chunks = await asyncio.to_thread(
                        lambda: [c for c in self.repo.get_file_chunks(file_id) if c["status"] != "DONE"]
                    )
                    file_failures: dict[str, str] = {}

                    if pending_chunks:
                        await asyncio.to_thread(self.repo.update_file_status, file_id, "DOWNLOADING")
                        for dom_prov in ordered_domestic:
                            if user_interrupted:
                                return
                            pending_chunks = await asyncio.to_thread(
                                lambda: [c for c in self.repo.get_file_chunks(file_id) if c["status"] != "DONE"]
                            )
                            if not pending_chunks:
                                break

                            p_entry = (provider_files.get(dom_prov.name) or {}).get(rel_path)
                            if p_entry is not None:
                                if exp_sha and p_entry.sha256 and p_entry.sha256 != exp_sha:
                                    file_failures[dom_prov.name] = "镜像仓库文件版本/SHA256 与官方锁定版本不一致，已跳过"
                                    continue
                                if exp_size > 0 and p_entry.size > 0 and p_entry.size != exp_size:
                                    file_failures[dom_prov.name] = f"镜像文件大小 ({p_entry.size}) 与锁定清单 ({exp_size}) 不一致"
                                    continue
                                dl_url = p_entry.download_url
                            else:
                                file_failures[dom_prov.name] = dom_manifest_errors.get(dom_prov.name, "该国内源未收录此仓库/文件")
                                continue

                            hdrs: dict[str, str] = {}
                            if hf_token and dom_prov.name == "hf-mirror":
                                hdrs["Authorization"] = f"Bearer {hf_token}"

                            client = shared_clients.get(dom_prov.name)
                            if client is None:
                                continue

                            cur_conc = max(1, direct_concurrency // (2 if dom_round >= 3 else 1))
                            while True:
                                before_pending = await asyncio.to_thread(
                                    lambda: [c for c in self.repo.get_file_chunks(file_id) if c["status"] != "DONE"]
                                )
                                if not before_pending:
                                    break
                                try:
                                    await asyncio.to_thread(self.repo.update_task_fields, task_id, active_provider=dom_prov.name)
                                    await download_pending_chunks_from_url(
                                        client=client,
                                        url=dl_url,
                                        headers=hdrs,
                                        part_path=part_path,
                                        task_id=task_id,
                                        file_id=file_id,
                                        expected_size=exp_size,
                                        channel="DIRECT",
                                        provider_name=dom_prov.name,
                                        repo=self.repo,
                                        concurrency=cur_conc,
                                        max_chunk_retries=self.config.max_chunk_retries,
                                        retry_backoff_base=self.config.retry_backoff_base,
                                        should_abort=lambda: self._check_abort(task_id),
                                    )
                                    break
                                except TaskInterruptedError as intr:
                                    user_interrupted.append(str(intr))
                                    return
                                except NonRetryableChunkError as nerr:
                                    file_failures[dom_prov.name] = str(nerr)
                                    await asyncio.to_thread(
                                        self.repo.add_event,
                                        task_id,
                                        f"[{dom_prov.name}] 下载 {rel_path} 不可用（{nerr}），切换下一国内源...",
                                        "WARN",
                                        dom_prov.name,
                                    )
                                    break
                                except ChunkDownloadError as cerr:
                                    retryable_flag.append(True)
                                    after_pending = await asyncio.to_thread(
                                        lambda: [c for c in self.repo.get_file_chunks(file_id) if c["status"] != "DONE"]
                                    )
                                    progressed = len(before_pending) - len(after_pending)
                                    if progressed > 0 and after_pending:
                                        cur_conc = max(2, cur_conc // 2) if cur_conc >= 4 else 1
                                        await asyncio.to_thread(
                                            self.repo.add_event,
                                            task_id,
                                            f"[{dom_prov.name}] {rel_path} 偶发闪断（本轮已落盘 {progressed} 块，剩 {len(after_pending)} 块），自动调整并发至 {cur_conc} 原地续传...",
                                            "INFO",
                                            dom_prov.name,
                                        )
                                        await asyncio.sleep(min(1.5, self.config.retry_backoff_base * 2))
                                        continue
                                    file_failures[dom_prov.name] = str(cerr)
                                    await asyncio.to_thread(
                                        self.repo.add_event,
                                        task_id,
                                        f"[{dom_prov.name}] 下载 {rel_path} 暂时受阻（{cerr}）",
                                        "WARN",
                                        dom_prov.name,
                                    )
                                    break

                    still_pending = await asyncio.to_thread(
                        lambda: [c for c in self.repo.get_file_chunks(file_id) if c["status"] != "DONE"]
                    )
                    if still_pending:
                        rem_bytes = sum(
                            max(0, int(c["end_byte"]) - int(c["start_byte"]) + 1) if int(c["end_byte"]) >= int(c["start_byte"]) else max(0, exp_size)
                            for c in still_pending
                        )
                        await asyncio.to_thread(self.repo.update_file_status, file_id, "WAITING_VPN", None, None, None, file_failures)
                        async with collect_lock:
                            vpn_needed_files.append(
                                {
                                    "file_id": file_id,
                                    "rel_path": rel_path,
                                    "expected_size": exp_size,
                                    "remaining_bytes": rem_bytes,
                                    "pending_chunks": len(still_pending),
                                }
                            )
                            aggregated_domestic_failures[rel_path] = file_failures

            try:
                # Download large weight shards alongside small configs concurrently (up to parallel_files at once!)
                await asyncio.gather(*(_process_one_file_domestically(f_row) for f_row in db_files))
            finally:
                for c in shared_clients.values():
                    try:
                        await c.aclose()
                    except Exception:
                        pass

            if user_interrupted:
                self._handle_abort(task_id, user_interrupted[0])
                return

            any_retryable_domestic_candidate = bool(retryable_flag)

            # If everything finished domestically, or user already granted an active VPN ticket, exit domestic loop!
            if not vpn_needed_files or self.repo.get_active_approved_vpn_ticket(task_id) is not None:
                break

            # Automatically cooldown and retry the entire domestic source pool for `max_dom_rounds` rounds
            # BEFORE ever bothering the user with a VPN approval dialog!
            if any_retryable_domestic_candidate and dom_round < max_dom_rounds:
                wait_s = min(45.0, self.config.domestic_round_backoff_base * (1.8 ** (dom_round - 1)))
                self.repo.update_task_fields(
                    task_id,
                    status="RETRYING_DOMESTIC",
                    domestic_retry_count=dom_round,
                    speed_bps=0,
                    eta_seconds=None,
                )
                self.repo.add_event(
                    task_id,
                    f"国内镜像短时限流或断流，系统正自动冷却 {wait_s:.1f} 秒后进行第 {dom_round + 1}/{max_dom_rounds} 轮国内源自动重连（无需手动干预）...",
                    level="INFO",
                    source="auto-retry",
                )
                if not await self._interruptible_round_wait(task_id, wait_s):
                    return
                continue
            break

        # 4. Phase 2: Hard VPN Approval Gate if ANY bytes remain unfulfilled domestically
        if vpn_needed_files:
            total_vpn_delta = sum(int(item["remaining_bytes"]) for item in vpn_needed_files)
            active_vpn_ticket = self.repo.get_active_approved_vpn_ticket(task_id)

            if active_vpn_ticket is None:
                self.repo.add_event(
                    task_id,
                    f"国内四源已尽力完成其余部分，尚有 {len(vpn_needed_files)} 个文件的差额区间（共 {total_vpn_delta / (1024*1024):.2f} MB）无法从国内获取。已硬门控挂起，等待您决定是否启用 VPN！",
                    level="WARN",
                    source="vpn-gate",
                )
                self.repo.create_vpn_approval(
                    task_id=task_id,
                    missing_files=vpn_needed_files,
                    requested_vpn_bytes=total_vpn_delta,
                    domestic_failures=aggregated_domestic_failures,
                )
                return

            # User explicitly approved VPN fallback! Download ONLY remaining pending chunks
            self.repo.update_task_fields(task_id, status="DOWNLOADING_VPN", active_provider="hf-official")
            self.repo.add_event(
                task_id,
                f"已验证您的 VPN 审批授权（上限 {active_vpn_ticket['approved_max_bytes'] / (1024*1024):.1f} MB），仅对缺失的 {total_vpn_delta / (1024*1024):.2f} MB 差额分块启用 Hugging Face 官方通道",
                level="INFO",
                source="vpn-gate",
            )
            vpn_ctx = VpnSessionContext(
                task_id=task_id,
                approval_id=active_vpn_ticket["approval_id"],
                provider_name="hf-official",
            )
            hdrs = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

            try:
                async with self.net_mgr.create_vpn_client(vpn_ctx=vpn_ctx, timeout=45.0) as vpn_client:
                    for item in vpn_needed_files:
                        abort = self._check_abort(task_id)
                        if abort:
                            self._handle_abort(task_id, abort)
                            return
                        fid = int(item["file_id"])
                        rpath = str(item["rel_path"])
                        esize = int(item["expected_size"])
                        final_path = target_dir / Path(*rpath.split("/"))
                        part_path = final_path.with_name(final_path.name + ".part")
                        off_url = self.hf_official.build_download_url(repo_id, locked_sha, rpath)

                        await download_pending_chunks_from_url(
                            client=vpn_client,
                            url=off_url,
                            headers=hdrs,
                            part_path=part_path,
                            task_id=task_id,
                            file_id=fid,
                            expected_size=esize,
                            channel="VPN",
                            provider_name="hf-official",
                            repo=self.repo,
                            concurrency=vpn_concurrency,
                            max_chunk_retries=self.config.max_chunk_retries,
                            retry_backoff_base=self.config.retry_backoff_base,
                            should_abort=lambda: self._check_abort(task_id),
                        )
            except TaskInterruptedError as intr:
                self._handle_abort(task_id, str(intr))
                return
            except (VpnBudgetExceededError, VpnGateLockedError) as verr:
                # Re-calculate remaining delta and pause back at Hard Gate
                rem_list: list[dict[str, Any]] = []
                for item in vpn_needed_files:
                    sp = [c for c in self.repo.get_file_chunks(int(item["file_id"])) if c["status"] != "DONE"]
                    if sp:
                        rb = sum(max(0, int(c["end_byte"]) - int(c["start_byte"]) + 1) for c in sp)
                        rem_list.append({**item, "remaining_bytes": rb, "pending_chunks": len(sp)})
                self.repo.add_event(task_id, str(verr), level="ERROR", source="vpn-circuit-breaker")
                if rem_list:
                    self.repo.create_vpn_approval(
                        task_id=task_id,
                        missing_files=rem_list,
                        requested_vpn_bytes=sum(int(x["remaining_bytes"]) for x in rem_list),
                        domestic_failures={"vpn_budget_fuse": str(verr)},
                    )
                return

        # 5. Phase 3: Three-Layer Integrity Verification & Atomic Promotion
        self.repo.update_task_fields(task_id, status="VERIFYING", speed_bps=0, eta_seconds=0)
        self.repo.add_event(task_id, "全部分块已落盘，开始执行三层完整性校验（字节长度 + SHA-256 + Safetensors 张量头自检）...", level="INFO", source="verifier")

        latest_task = self.repo.get_task(task_id)
        assert latest_task is not None
        verified_reports = []

        for f_row in latest_task["files"]:
            fid = int(f_row["file_id"])
            rpath = f_row["rel_path"]
            esize = int(f_row["expected_size"])
            esha = f_row["expected_sha256"]
            final_path = target_dir / Path(*rpath.split("/"))
            part_path = final_path.with_name(final_path.name + ".part")

            check_target = part_path if part_path.exists() else final_path
            self.repo.update_file_status(fid, status="VERIFYING")
            report = await verify_single_downloaded_file(check_target, rpath, esize, esha)

            if not report.ok:
                # Delete corrupted .part, reset chunk bitmap for ONLY this corrupted file, and fail clearly
                if part_path.exists():
                    part_path.unlink(missing_ok=True)
                self.repo.reset_file_for_redownload(task_id, fid)
                self.repo.update_file_status(
                    fid,
                    status="FAILED",
                    header_check_ok=False,
                    failure_trace={"verification_error": report.error},
                )
                raise VerificationFailedError(f"文件 {rpath} 校验未通过（已自动清理损坏块，点击恢复可精准重拉该文件）：{report.error}")

            # Atomic rename from *.part -> final_path
            if part_path.exists():
                final_path.parent.mkdir(parents=True, exist_ok=True)
                os_replace_with_retry(part_path, final_path)

            self.repo.update_file_status(
                fid,
                status="VERIFIED",
                verified_sha256=report.sha256,
                header_check_ok=report.header_ok,
                header_summary={
                    "tensor_count": report.tensor_count,
                    "param_count": report.param_count,
                    "dtypes": report.dtypes,
                },
                actual_size=report.actual_size,
            )
            verified_reports.append(report)

        manifest_sha256, extracted_meta = await asyncio.to_thread(
            verify_repo_completeness_and_extract_metadata,
            target_dir,
            verified_reports,
        )
        extracted_meta["license"] = anchor.license_name
        extracted_meta["pipeline_tag"] = anchor.pipeline_tag

        # Write local receipt JSON inside model folder for offline self-contained verification & USB portability
        final_task = self.repo.get_task(task_id)
        assert final_task is not None
        receipt = {
            "schema": "xiandaob-model-receipt-v1",
            "repo_id": repo_id,
            "locked_commit_sha": locked_sha,
            "manifest_sha256": manifest_sha256,
            "verified_at": datetime.now().isoformat(timespec="seconds"),
            "total_bytes": sum(r.actual_size for r in verified_reports),
            "direct_bytes_used": final_task["direct_bytes_used"],
            "vpn_bytes_used": final_task["vpn_bytes_used"],
            "metadata": extracted_meta,
            "files": [r.to_dict() for r in verified_reports],
        }
        receipt_path = target_dir / "model_receipt.json"
        await asyncio.to_thread(
            receipt_path.write_text,
            json.dumps(receipt, ensure_ascii=False, indent=2),
            "utf-8",
        )

        self.net_mgr.meter.flush()
        auto_arch = 1 if self.repo.get_settings().get("auto_archive_completed", "0") == "1" else 0
        self.repo.update_task_fields(
            task_id,
            status="COMPLETED_LOCAL",
            is_archived=auto_arch,
            manifest_sha256=manifest_sha256,
            model_metadata_json=extracted_meta,
            total_bytes=receipt["total_bytes"],
            downloaded_bytes=receipt["total_bytes"],
            speed_bps=0,
            eta_seconds=0,
            completed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.repo.add_event(
            task_id,
            f"三层完整性校验 100% 通过！聚合指纹 {manifest_sha256[:16]}...，已落盘至 {target_dir}",
            level="INFO",
            source="verifier",
        )

        # Trigger pluggable Master Ledger hook
        await asyncio.to_thread(
            self.ledger.on_model_verified,
            VerifiedModelRecord(
                task_id=task_id,
                repo_id=repo_id,
                commit_sha=locked_sha,
                manifest_sha256=manifest_sha256,
                total_bytes=receipt["total_bytes"],
                local_path=str(target_dir),
                direct_bytes_used=final_task["direct_bytes_used"],
                vpn_bytes_used=final_task["vpn_bytes_used"],
                metadata=extracted_meta,
                files=[r.to_dict() for r in verified_reports],
            ),
        )

    def _handle_abort(self, task_id: str, reason: str) -> None:
        if reason == "SWITCH_SOURCE":
            self._control_flags.pop(task_id, None)
            self.repo.update_task_fields(task_id, status="QUEUED", speed_bps=0, eta_seconds=None)
            self.notify_queue()
            return
        new_status = "CANCELLED" if reason == "CANCEL" else "PAUSED"
        self.repo.update_task_fields(task_id, status=new_status, speed_bps=0, eta_seconds=None)


def os_replace_with_retry(src: Path, dst: Path, retries: int = 5) -> None:
    """Handles transient Windows Defender / indexer file handle locks during atomic rename."""
    import os as _os

    for i in range(retries):
        try:
            _os.replace(src, dst)
            return
        except PermissionError:
            if i == retries - 1:
                raise
            time.sleep(0.25 * (i + 1))
