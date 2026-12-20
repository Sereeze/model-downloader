"""aiohttp REST + WebSocket application serving the Local Web Monitoring Console."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from aiohttp import WSMsgType, web

from backend.config import WEB_DIR, AppConfig
from backend.db.repository import StateRepository
from backend.downloader.orchestrator import DownloadOrchestrator
from backend.ledger.adapter_base import LedgerAdapter
from backend.ledger.local_snapshot import LocalSnapshotLedgerAdapter
from backend.net.dual_transport import DualNetworkManager
from backend.net.egress_guard import EgressGuard
from backend.net.nic_discovery import enumerate_network_adapters
from backend.providers.batch_importer import BatchImportService
from backend.providers.search_aggregator import DeterministicSearchEngine
from backend.storage.disk_watcher import DiskWatcher
from backend.storage.duplicate_guard import DuplicateGuardService
from backend.storage.offload_service import ExternalOffloadService


class DownloaderWebApp:
    """Bundles backend services, REST routes, static Web UI, and 400ms WebSocket telemetry push."""

    def __init__(
        self,
        config: AppConfig | None = None,
        ledger_adapter: LedgerAdapter | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.repo = StateRepository(self.config)
        self.ledger = ledger_adapter or LocalSnapshotLedgerAdapter()
        self.net_mgr = DualNetworkManager(self.repo, self.config.domestic_dns_servers)
        self.egress_guard = EgressGuard(self.net_mgr)
        self.disk_watcher = DiskWatcher(self.repo)
        self.duplicate_guard = DuplicateGuardService(self.repo, self.disk_watcher)
        self.search_engine = DeterministicSearchEngine(self.repo, self.net_mgr, self.ledger)
        self.batch_importer = BatchImportService(self.repo, self.search_engine, self.duplicate_guard)
        self.orchestrator = DownloadOrchestrator(
            config=self.config,
            repo=self.repo,
            net_mgr=self.net_mgr,
            egress_guard=self.egress_guard,
            disk_watcher=self.disk_watcher,
            ledger_adapter=self.ledger,
        )
        self.offload_service = ExternalOffloadService(self.repo, self.ledger)
        self._ws_clients: set[web.WebSocketResponse] = set()
        self._broadcast_task: asyncio.Task[None] | None = None

    def build_aiohttp_app(self) -> web.Application:
        app = web.Application(middlewares=[self._error_middleware])
        ctx_key: web.AppKey[DownloaderWebApp] = web.AppKey("ctx", DownloaderWebApp)
        app[ctx_key] = self
        app.on_startup.append(self._on_startup)
        app.on_cleanup.append(self._on_cleanup)

        app.router.add_get("/", self.handle_index)
        app.router.add_get("/index.html", self.handle_index)
        app.router.add_get("/styles.css", self.handle_styles_css)
        app.router.add_get("/static/styles.css", self.handle_styles_css)
        app.router.add_get("/app.js", self.handle_app_js)
        app.router.add_get("/static/app.js", self.handle_app_js)
        app.router.add_get("/ws/telemetry", self.handle_ws_telemetry)

        app.router.add_get("/api/v1/status", self.handle_status)
        app.router.add_post("/api/v1/net/probe-egress", self.handle_probe_egress)
        app.router.add_get("/api/v1/search", self.handle_search)
        app.router.add_get("/api/v1/repos/inspect", self.handle_inspect_repo)
        app.router.add_get("/api/v1/repos/check-duplicate", self.handle_check_duplicate)
        app.router.add_post("/api/v1/batch/resolve", self.handle_batch_resolve)
        app.router.add_post("/api/v1/batch/start", self.handle_batch_start)

        app.router.add_get("/api/v1/tasks", self.handle_list_tasks)
        app.router.add_post("/api/v1/tasks", self.handle_create_task)
        app.router.add_post("/api/v1/tasks/archive-finished", self.handle_archive_finished_tasks)
        app.router.add_get("/api/v1/tasks/{task_id}", self.handle_get_task)
        app.router.add_post("/api/v1/tasks/{task_id}/action", self.handle_task_action)

        app.router.add_get("/api/v1/vpn-approvals", self.handle_list_vpn_approvals)
        app.router.add_post("/api/v1/vpn-approvals/{approval_id}/decide", self.handle_decide_vpn)

        app.router.add_get("/api/v1/storage/drives", self.handle_list_drives)
        app.router.add_post("/api/v1/storage/offload", self.handle_start_offload)
        app.router.add_get("/api/v1/storage/offload-jobs", self.handle_list_offload_jobs)
        app.router.add_post("/api/v1/storage/reconcile", self.handle_reconcile_storage)

        app.router.add_get("/api/v1/ledger/staging", self.handle_ledger_staging)
        app.router.add_post("/api/v1/settings", self.handle_update_settings)

        if WEB_DIR.exists():
            app.router.add_static("/static/", path=str(WEB_DIR), show_index=False)
        return app

    @web.middleware
    async def _error_middleware(self, request: web.Request, handler: Any) -> web.StreamResponse:
        cors_headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
        }
        if request.method == "OPTIONS":
            return web.Response(status=204, headers=cors_headers)
        try:
            resp = await handler(request)
            if not isinstance(resp, web.WebSocketResponse):
                for k, v in cors_headers.items():
                    resp.headers.setdefault(k, v)
            return resp
        except web.HTTPException as http_exc:
            for k, v in cors_headers.items():
                http_exc.headers.setdefault(k, v)
            raise
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400, headers=cors_headers)

    async def _on_startup(self, app: web.Application) -> None:
        self.orchestrator.start()
        self._broadcast_task = asyncio.create_task(self._telemetry_loop())

    async def _on_cleanup(self, app: web.Application) -> None:
        if self._broadcast_task:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except asyncio.CancelledError:
                pass
        for ws in list(self._ws_clients):
            await ws.close()
        await self.orchestrator.stop()

    async def _telemetry_loop(self) -> None:
        while True:
            await asyncio.sleep(0.45)
            if not self._ws_clients:
                continue
            try:
                snapshot = await asyncio.to_thread(self._build_telemetry_snapshot_sync)
                payload = json.dumps({"type": "telemetry", "data": snapshot}, ensure_ascii=False)
                dead: list[web.WebSocketResponse] = []
                for ws in list(self._ws_clients):
                    if ws.closed:
                        dead.append(ws)
                        continue
                    try:
                        await ws.send_str(payload)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    self._ws_clients.discard(ws)
            except Exception:
                pass

    def _enrich_tasks_with_live_rates(self, tasks: list[dict[str, Any]], rates: dict[str, Any]) -> list[dict[str, Any]]:
        task_speeds: dict[str, float] = rates.get("task_speeds_bps") or {}
        for t in tasks:
            if t["status"] in ("DOWNLOADING_DIRECT", "DOWNLOADING_VPN"):
                spd = float(task_speeds.get(t["task_id"], 0.0))
                t["speed_bps"] = round(spd, 1)
                rem = max(0, int(t["total_bytes"]) - int(t["downloaded_bytes"]))
                t["eta_seconds"] = int(rem / spd) if spd > 1024 else None
            else:
                t["speed_bps"] = 0.0
                t["eta_seconds"] = None
        return tasks

    def _build_telemetry_snapshot_sync(self) -> dict[str, Any]:
        rates = self.net_mgr.meter.get_live_rates()
        tasks = self._enrich_tasks_with_live_rates(self.repo.list_tasks(), rates)
        traffic = self.repo.get_traffic_summary()
        traffic.update(
            {
                "direct_speed_bps": rates["direct_speed_bps"],
                "vpn_speed_bps": rates["vpn_speed_bps"],
                "session_direct_bytes": rates["session_direct_bytes"],
                "session_vpn_bytes": rates["session_vpn_bytes"],
            }
        )
        try:
            active_nic = self.net_mgr.get_active_physical_nic().to_dict()
        except Exception as exc:
            active_nic = {"error": str(exc)}

        return {
            "tasks": tasks,
            "traffic": traffic,
            "pending_vpn_approvals": self.repo.list_pending_vpn_approvals(),
            "disk": self.disk_watcher.get_staging_status(),
            "offload_jobs": self.repo.list_offload_jobs(),
            "network": {
                "active_physical_nic": active_nic,
                "egress_status": self.egress_guard.get_cached_status(),
            },
        }

    # ── Handlers ─────────────────────────────────────────────────────────────

    async def handle_index(self, request: web.Request) -> web.StreamResponse:
        html_text = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        css_path = WEB_DIR / "styles.css"
        if css_path.exists():
            css_text = css_path.read_text(encoding="utf-8")
            html_text = html_text.replace(
                "</head>",
                f"<style id=\"embedded-dark-theme\">\n{css_text}\n</style>\n</head>",
                1,
            )
        return web.Response(
            text=html_text,
            content_type="text/html",
            charset="utf-8",
            headers={"Cache-Control": "no-store, must-revalidate"},
        )

    async def handle_styles_css(self, request: web.Request) -> web.Response:
        css_text = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
        return web.Response(
            text=css_text,
            content_type="text/css",
            charset="utf-8",
            headers={"Cache-Control": "no-store, must-revalidate"},
        )

    async def handle_app_js(self, request: web.Request) -> web.Response:
        js_text = (WEB_DIR / "app.js").read_text(encoding="utf-8")
        return web.Response(
            text=js_text,
            content_type="application/javascript",
            charset="utf-8",
            headers={"Cache-Control": "no-store, must-revalidate"},
        )

    async def handle_ws_telemetry(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0)
        await ws.prepare(request)
        self._ws_clients.add(ws)
        try:
            init_snap = await asyncio.to_thread(self._build_telemetry_snapshot_sync)
            await ws.send_str(json.dumps({"type": "telemetry", "data": init_snap}, ensure_ascii=False))
            async for msg in ws:
                if msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            self._ws_clients.discard(ws)
        return ws

    async def handle_status(self, request: web.Request) -> web.Response:
        snap = await asyncio.to_thread(self._build_telemetry_snapshot_sync)
        settings = self.repo.get_settings()
        safe_settings = dict(settings)
        raw_tok = safe_settings.pop("hf_token", "")
        safe_settings["hf_token_configured"] = bool(raw_tok)
        safe_settings["hf_token_masked"] = (raw_tok[:6] + "..." + raw_tok[-4:]) if len(raw_tok) > 10 else ("***" if raw_tok else "")
        adapters = await asyncio.to_thread(enumerate_network_adapters)
        physical_nics = [a.to_dict() for a in adapters if a.is_up and not a.is_virtual]
        drives = await asyncio.to_thread(self.disk_watcher.list_candidate_target_drives)
        snap["settings"] = safe_settings
        snap["network"]["candidate_physical_nics"] = physical_nics
        snap["drives"] = drives
        snap["ledger_staging_count"] = len(self.ledger.get_staging_records())
        return web.json_response({"ok": True, **snap})

    async def handle_probe_egress(self, request: web.Request) -> web.Response:
        try:
            res = await self.egress_guard.verify_domestic_egress(force=True)
            return web.json_response({"ok": True, "egress": res.to_dict()})
        except Exception as exc:
            cached = self.egress_guard.get_cached_status()
            return web.json_response({"ok": False, "error": str(exc), "egress": cached}, status=200)

    async def handle_search(self, request: web.Request) -> web.Response:
        q = request.query.get("q", "").strip()
        limit = int(request.query.get("limit", "20"))
        res = await self.search_engine.search_models(q, limit=limit)
        return web.json_response({"ok": True, **res})

    async def handle_inspect_repo(self, request: web.Request) -> web.Response:
        repo_id = request.query.get("repo_id", "").strip()
        revision = request.query.get("revision", "main").strip() or "main"
        policy = request.query.get("policy", "").strip() or None
        preferred_provider = request.query.get("preferred_provider", "auto").strip() or "auto"
        if not repo_id:
            return web.json_response({"ok": False, "error": "缺少 repo_id 参数"}, status=400)
        res = await self.orchestrator.inspect_repository_domestic(
            repo_id,
            revision=revision,
            policy=policy,
            preferred_provider=preferred_provider,
        )
        dup = await asyncio.to_thread(self.duplicate_guard.check_repo, repo_id)
        res["duplicate_check"] = dup
        return web.json_response({"ok": True, **res})

    async def handle_check_duplicate(self, request: web.Request) -> web.Response:
        repo_id = request.query.get("repo_id", "").strip()
        if not repo_id:
            return web.json_response({"ok": False, "error": "缺少 repo_id 参数"}, status=400)
        dup = await asyncio.to_thread(self.duplicate_guard.check_repo, repo_id)
        return web.json_response({"ok": True, **dup})

    async def handle_batch_resolve(self, request: web.Request) -> web.Response:
        body = await request.json()
        raw_text = str(body.get("raw_text") or "")
        queries = body.get("queries") if isinstance(body.get("queries"), list) else None
        checklist = await self.batch_importer.build_batch_checklist(raw_text=raw_text, queries=queries)
        return web.json_response({"ok": True, "checklist": checklist})

    async def handle_batch_start(self, request: web.Request) -> web.Response:
        body = await request.json()
        preferred_provider = str(body.get("preferred_provider") or "auto").strip()
        force_duplicates = bool(body.get("force_duplicates"))

        # Mode B: User already reviewed checklist and submitted explicit selected items
        if isinstance(body.get("items"), list):
            created = await asyncio.to_thread(
                self.batch_importer.commit_checklist_items,
                body["items"],
                preferred_provider,
            )
            if created:
                self.orchestrator.notify_queue()
            return web.json_response(
                {
                    "ok": True,
                    "mode": "reviewed_checklist",
                    "created_count": len(created),
                    "created_tasks": created,
                }
            )

        # Mode A: One-click automatic fuzzy resolution -> build download checklist -> immediately start!
        raw_text = str(body.get("raw_text") or "")
        if not raw_text.strip():
            return web.json_response({"ok": False, "error": "请先粘贴或导入至少一个模型名称"}, status=400)

        checklist = await self.batch_importer.build_batch_checklist(raw_text=raw_text)
        to_enqueue: list[dict[str, Any]] = []
        for it in checklist["items"]:
            if it["status"] in ("READY_HIGH", "READY_AMBIGUOUS") and it["matched_repo_id"]:
                to_enqueue.append({"repo_id": it["matched_repo_id"], "raw_query": it["raw_query"]})
            elif force_duplicates and it["status"] == "SKIP_DUPLICATE" and it["matched_repo_id"]:
                to_enqueue.append({"repo_id": it["matched_repo_id"], "raw_query": it["raw_query"]})

        created = await asyncio.to_thread(
            self.batch_importer.commit_checklist_items,
            to_enqueue,
            preferred_provider,
        )
        if created:
            self.orchestrator.notify_queue()

        return web.json_response(
            {
                "ok": True,
                "mode": "auto_direct",
                "created_count": len(created),
                "created_tasks": created,
                "checklist": checklist,
            }
        )

    async def handle_list_tasks(self, request: web.Request) -> web.Response:
        rates = self.net_mgr.meter.get_live_rates()
        tasks = self._enrich_tasks_with_live_rates(self.repo.list_tasks(), rates)
        return web.json_response({"ok": True, "tasks": tasks})

    async def handle_get_task(self, request: web.Request) -> web.Response:
        task_id = request.match_info["task_id"]
        task = self.repo.get_task(task_id)
        if not task:
            return web.json_response({"ok": False, "error": "任务不存在"}, status=404)
        rates = self.net_mgr.meter.get_live_rates()
        self._enrich_tasks_with_live_rates([task], rates)
        return web.json_response({"ok": True, "task": task})

    async def handle_create_task(self, request: web.Request) -> web.Response:
        body = await request.json()
        repo_id = str(body.get("repo_id") or "").strip()
        if not repo_id or "/" not in repo_id:
            return web.json_response({"ok": False, "error": "请输入合法的 Org/Model 仓库标识"}, status=400)
        revision = str(body.get("revision") or "main").strip() or "main"
        preferred_provider = str(body.get("preferred_provider") or "auto").strip()
        selected_files = body.get("selected_files") if isinstance(body.get("selected_files"), list) else None
        force_duplicate = bool(body.get("force_duplicate"))

        if not force_duplicate:
            dup = await asyncio.to_thread(self.duplicate_guard.check_repo, repo_id)
            if dup["exists"]:
                return web.json_response(
                    {
                        "ok": True,
                        "duplicate_found": True,
                        "repo_id": repo_id,
                        "matches": dup["matches"],
                    }
                )

        task = self.repo.create_task(
            repo_id=repo_id,
            display_name=str(body.get("display_name") or repo_id),
            revision=revision,
            preferred_provider=preferred_provider,
            selected_files=selected_files,
        )
        self.orchestrator.notify_queue()
        return web.json_response({"ok": True, "duplicate_found": False, "task": task})

    async def handle_archive_finished_tasks(self, request: web.Request) -> web.Response:
        archived_count = await asyncio.to_thread(self.repo.archive_finished_tasks)
        return web.json_response({"ok": True, "archived_count": archived_count})

    async def handle_task_action(self, request: web.Request) -> web.Response:
        task_id = request.match_info["task_id"]
        body = await request.json()
        action = str(body.get("action") or "").lower().strip()
        if action == "pause":
            self.orchestrator.request_pause(task_id)
        elif action == "resume":
            self.orchestrator.request_resume(task_id)
        elif action == "cancel":
            self.orchestrator.request_cancel(task_id)
        elif action == "archive":
            self.repo.set_task_archived(task_id, True)
        elif action == "unarchive":
            self.repo.set_task_archived(task_id, False)
        elif action == "switch_provider":
            new_prov = str(body.get("preferred_provider") or "auto").strip()
            self.orchestrator.request_switch_provider(task_id, new_prov)
        else:
            return web.json_response({"ok": False, "error": f"未知操作: {action}"}, status=400)
        return web.json_response({"ok": True, "task": self.repo.get_task(task_id)})

    async def handle_list_vpn_approvals(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "approvals": self.repo.list_pending_vpn_approvals()})

    async def handle_decide_vpn(self, request: web.Request) -> web.Response:
        approval_id = request.match_info["approval_id"]
        body = await request.json()
        decision = str(body.get("decision") or "").upper().strip()
        if decision not in ("APPROVE", "REJECT_RETRY_DOMESTIC", "CANCEL"):
            return web.json_response({"ok": False, "error": "非法审批动作"}, status=400)
        max_mb = body.get("approved_max_mb")
        max_bytes = int(float(max_mb) * 1024 * 1024) if max_mb not in (None, "", 0, "0") else None
        updated = self.repo.decide_vpn_approval(approval_id, decision=decision, approved_max_bytes=max_bytes)
        if not updated:
            return web.json_response({"ok": False, "error": "未找到对应的 VPN 审批单"}, status=404)
        self.repo.add_event(
            updated["task_id"],
            f"用户对 VPN 审批单做出决定：{decision}" + (f" (单次流量硬上限: {max_mb} MB)" if max_bytes else ""),
            level="INFO",
            source="user-vpn-gate",
        )
        self.orchestrator.notify_queue()
        return web.json_response({"ok": True, "approval": updated})

    async def handle_list_drives(self, request: web.Request) -> web.Response:
        drives = await asyncio.to_thread(self.disk_watcher.list_candidate_target_drives)
        staging = await asyncio.to_thread(self.disk_watcher.get_staging_status)
        return web.json_response({"ok": True, "drives": drives, "staging": staging})

    async def handle_start_offload(self, request: web.Request) -> web.Response:
        body = await request.json()
        task_id = str(body.get("task_id") or "").strip()
        target_base_dir = str(body.get("target_base_dir") or "").strip()
        mode = str(body.get("mode") or "MOVE").upper().strip()
        job = await self.offload_service.start_offload(
            task_id=task_id,
            target_base_dir=target_base_dir,
            mode=mode,
        )
        return web.json_response({"ok": True, "job": job})

    async def handle_list_offload_jobs(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "jobs": self.repo.list_offload_jobs()})

    async def handle_reconcile_storage(self, request: web.Request) -> web.Response:
        report = await asyncio.to_thread(self.duplicate_guard.reconcile_physical_vault)
        return web.json_response({"ok": True, "report": report})

    async def handle_ledger_staging(self, request: web.Request) -> web.Response:
        records = await asyncio.to_thread(self.ledger.get_staging_records)
        json_path = str(getattr(self.ledger, "json_path", ""))
        csv_path = str(getattr(self.ledger, "csv_path", ""))
        return web.json_response(
            {
                "ok": True,
                "adapter_name": self.ledger.adapter_name,
                "json_snapshot_path": json_path,
                "csv_snapshot_path": csv_path,
                "records": records,
            }
        )

    async def handle_update_settings(self, request: web.Request) -> web.Response:
        body = await request.json()
        allowed = {
            "staging_dir",
            "disk_reserve_gb",
            "vpn_daily_limit_mb",
            "hf_token",
            "preferred_nic_index",
            "max_concurrent_tasks",
            "domestic_auto_retry_rounds",
            "default_file_policy",
            "auto_archive_completed",
            "max_direct_concurrency",
            "max_vpn_concurrency",
            "enforce_egress_guard",
            "external_ledger_db",
            "ledger_backup_dir",
        }
        updates: dict[str, Any] = {}
        for k, v in body.items():
            if k not in allowed:
                continue
            if k == "hf_token" and v == "__KEEP__":
                continue
            updates[k] = v
        self.repo.update_settings(updates)
        return await self.handle_status(request)
