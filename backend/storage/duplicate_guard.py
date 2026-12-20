"""Pre-Download Multi-Source Duplicate Guard & Self-Describing Disk Reconciler.

Before starting a new download, checks 4 truth sources in milliseconds:
  1. Active/completed/externally-archived tasks in `downloader_state.sqlite3` (verifying physical existence!)
  2. Self-describing `model_receipt.json` / `<Org>--<Repo>` folders in `D:\\新建文件夹` and mounted external drives
  3. Online External Master Ledger (`G:\\审计与追踪\\registry.sqlite3`) when plugged in
  4. Latest Local Master Ledger Backup Snapshot (`D:\\...\\backups\\registry-r*.sqlite3`) & `model_library.sqlite3` (`model_local_assets`) when external drive is offline!
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from backend.db.repository import StateRepository
from backend.storage.disk_watcher import DiskWatcher

REPO_CANDIDATE_COLUMNS = (
    "repo_id",
    "full_repo_id",
    "repo",
    "huggingface_id",
    "hf_repo",
    "model_repo",
    "name",
    "model_id",
)


def _sanitize_folder(repo_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._\-/]+", "_", repo_id.strip().strip("/"))
    return cleaned.replace("/", "--")


class DuplicateGuardService:
    """Checks whether a model has already been downloaded locally, archived externally, or recorded in the Master Ledger."""

    def __init__(self, repo: StateRepository, disk_watcher: DiskWatcher) -> None:
        self.repo = repo
        self.disk_watcher = disk_watcher

    def check_repo(self, repo_id: str) -> dict[str, Any]:
        target = repo_id.strip().strip("/")
        if not target:
            return {"repo_id": target, "exists": False, "matches": []}

        target_low = target.lower()
        short_name_low = target_low.split("/", 1)[1] if "/" in target_low else target_low
        matches: list[dict[str, Any]] = []
        seen_keys: set[str] = set()

        def _add_match(source: str, status: str, location: str, detail: str, commit_sha: str = "", physical_verified: bool = False) -> None:
            dedup_key = f"{source}:{status}:{location}".lower()
            if dedup_key in seen_keys:
                return
            seen_keys.add(dedup_key)
            matches.append(
                {
                    "source": source,
                    "status": status,
                    "location": location,
                    "detail": detail,
                    "commit_sha": commit_sha,
                    "physical_verified": physical_verified,
                }
            )

        # 1. Check downloader_state.sqlite3 tasks
        for t in self.repo.find_tasks_by_repo(target):
            st = t["status"]
            sha = (t.get("locked_commit_sha") or t.get("revision") or "")[:12]
            if st in ("QUEUED", "RESOLVING", "DOWNLOADING_DIRECT", "RETRYING_DOMESTIC", "DOWNLOADING_VPN", "WAITING_VPN_APPROVAL", "PAUSED"):
                _add_match(
                    source="当前下载队列",
                    status=st,
                    location=t.get("local_path") or "排队中",
                    detail=f"任务已在队列中（状态：{st}，进度 {t.get('progress_percent', 0)}%），无需重复创建",
                    commit_sha=sha,
                    physical_verified=True,
                )
            elif st == "COMPLETED_LOCAL":
                lpath = Path(t.get("local_path") or "")
                phys_ok = lpath.exists() and any(lpath.iterdir()) if lpath.anchor else False
                if phys_ok:
                    _add_match(
                        source="本地暂存仓已校验记录",
                        status="COMPLETED_LOCAL",
                        location=str(lpath),
                        detail=f"已在本地暂存仓完成三层完整性校验（体积 {t.get('total_bytes', 0) / (1024**3):.2f} GB）",
                        commit_sha=sha,
                        physical_verified=True,
                    )
            elif st == "ARCHIVED_EXTERNAL":
                epath = t.get("external_path") or ""
                vlabel = t.get("external_volume_label") or "外接移动硬盘"
                vserial = t.get("external_volume_serial") or ""
                phys_online = Path(epath).exists() if epath else False
                _add_match(
                    source="本工具外接盘转存记录",
                    status="ARCHIVED_EXTERNAL",
                    location=f"[{vlabel} #{vserial}] {epath}".strip(),
                    detail="已通过二次 SHA-256 校验并归档至外接硬盘" + ("（当前外接盘在线且物理文件已确认）" if phys_online else "（当前外接盘未挂载，读自本地历史账）"),
                    commit_sha=sha,
                    physical_verified=phys_online,
                )

        # 2. Physical self-describing folder scan (D:\新建文件夹 + mounted external drives' OpenSourceModels)
        settings = self.repo.get_settings()
        staging_dir = Path(settings.get("staging_dir") or r"D:\新建文件夹")
        folder_slug = _sanitize_folder(target)
        scan_roots: list[tuple[str, Path]] = [("本地暂存仓磁盘实扫", staging_dir)]
        for drv in self.disk_watcher.list_candidate_target_drives():
            if not drv.get("is_staging_drive"):
                droot = Path(drv["drive_root"])
                for sub in ("OpenSourceModels", "Models", "开源模型"):
                    cand = droot / sub
                    if cand.exists():
                        scan_roots.append((f"在线外接盘 [{drv.get('volume_label')} #{drv.get('volume_serial')}] 实扫", cand))

        for label, root_dir in scan_roots:
            repo_folder = root_dir / folder_slug
            if not repo_folder.exists() or not repo_folder.is_dir():
                continue
            try:
                for sub in repo_folder.iterdir():
                    if not sub.is_dir():
                        continue
                    receipt_file = sub / "model_receipt.json"
                    if receipt_file.exists():
                        try:
                            rc = json.loads(receipt_file.read_text(encoding="utf-8"))
                            _add_match(
                                source=label,
                                status="VERIFIED_ON_DISK",
                                location=str(sub),
                                detail=f"检测到物理模型目录及校验凭据 model_receipt.json（{rc.get('total_bytes', 0) / (1024**3):.2f} GB）",
                                commit_sha=str(rc.get("locked_commit_sha") or sub.name)[:12],
                                physical_verified=True,
                            )
                        except Exception:
                            pass
                    elif any(f.suffix in (".safetensors", ".bin", ".pt", ".gguf") for f in sub.iterdir() if f.is_file()):
                        _add_match(
                            source=label,
                            status="FOUND_ON_DISK",
                            location=str(sub),
                            detail="磁盘上已存在同名模型权重文件夹",
                            commit_sha=sub.name[:12],
                            physical_verified=True,
                        )
            except OSError:
                pass

        # 3 & 4. Read-only lookup against External Master Ledger (G:\...\registry.sqlite3)
        #        OR automatic fallback to Latest Local D:\ Master Ledger Backup Snapshot (registry-r*.sqlite3)!
        ext_ledger_path = Path(settings.get("external_ledger_db") or r"G:\审计与追踪\registry.sqlite3")
        backup_dir = Path(
            settings.get("ledger_backup_dir")
            or r"D:\ChatGPT\Projects\自动化模型融合平台资源库构建\资源库管理\backups"
        )
        library_db_path = Path(
            settings.get("model_library_db")
            or r"D:\ChatGPT\Projects\自动化模型融合平台资源库构建\模型库服务\运行数据\model_library.sqlite3"
        )

        ledger_to_query: tuple[str, Path] | None = None
        if ext_ledger_path.exists():
            ledger_to_query = ("G盘在线资源总账 (registry.sqlite3)", ext_ledger_path)
        elif backup_dir.exists() and backup_dir.is_dir():
            try:
                snaps = sorted(
                    (p for p in backup_dir.iterdir() if p.is_file() and p.suffix.lower() in (".sqlite3", ".db", ".sqlite")),
                    key=lambda p: p.stat().st_mtime,
                )
                if snaps:
                    latest_snap = snaps[-1]
                    ledger_to_query = (f"D盘总账最新离线快照 ({latest_snap.name})", latest_snap)
            except OSError:
                pass

        if ledger_to_query is not None:
            src_label, db_file = ledger_to_query
            for hit in self._search_readonly_sqlite_for_repo(db_file, target_low, short_name_low):
                _add_match(
                    source=src_label,
                    status="IN_MASTER_LEDGER",
                    location=hit.get("location") or str(db_file),
                    detail=hit.get("detail") or "已在资源总账中登记存在",
                    commit_sha=hit.get("commit_sha") or "",
                    physical_verified=ext_ledger_path.exists(),
                )

        # Also check model_library.sqlite3 -> model_local_assets if accessible
        if library_db_path.exists():
            for hit in self._check_model_library_local_assets(library_db_path, target_low):
                _add_match(
                    source="D盘运行库本地资源关联 (model_local_assets)",
                    status="LINKED_LOCAL_ASSET",
                    location=hit.get("location") or str(library_db_path),
                    detail=hit.get("detail") or "已在模型运行库中关联外部本地权重资产",
                    commit_sha=hit.get("commit_sha") or "",
                    physical_verified=False,
                )

        return {
            "repo_id": target,
            "exists": len(matches) > 0,
            "matches": matches,
        }

    @staticmethod
    def _search_readonly_sqlite_for_repo(
        db_path: Path,
        target_low: str,
        short_name_low: str,
    ) -> list[dict[str, str]]:
        """Schema-agnostic read-only scanner for registry.sqlite3 / snapshot DBs."""
        hits: list[dict[str, str]] = []
        try:
            conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=3.0)
            conn.row_factory = sqlite3.Row
        except Exception:
            return hits

        try:
            tables = [
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            for tbl in tables:
                try:
                    cols_info = conn.execute(f"PRAGMA table_info([{tbl}])").fetchall()
                except sqlite3.Error:
                    continue
                col_names = [c["name"] for c in cols_info]
                col_low_map = {c.lower(): c for c in col_names}
                matched_cols = [col_low_map[cand] for cand in REPO_CANDIDATE_COLUMNS if cand in col_low_map]
                if not matched_cols:
                    continue

                where_clauses = [f"lower(CAST([{col}] AS TEXT)) = ?" for col in matched_cols]
                params = [target_low for _ in matched_cols]
                # Also match short name if org prefix omitted in table
                for col in matched_cols:
                    where_clauses.append(f"lower(CAST([{col}] AS TEXT)) LIKE ?")
                    params.append(f"%/{short_name_low}")

                sql = f"SELECT * FROM [{tbl}] WHERE {' OR '.join(where_clauses)} LIMIT 5"
                try:
                    rows = conn.execute(sql, params).fetchall()
                except sqlite3.Error:
                    continue

                for r in rows:
                    d = dict(r)
                    # Verify exact repo match or unambiguous suffix
                    vals_str = " | ".join(f"{k}={v}" for k, v in d.items() if v is not None and str(v) != "")
                    if target_low not in vals_str.lower():
                        continue
                    loc = str(
                        d.get("local_path")
                        or d.get("path")
                        or d.get("storage_path")
                        or d.get("root_path")
                        or d.get("asset_path")
                        or f"表 {tbl}"
                    )
                    sha = str(d.get("revision") or d.get("commit_sha") or d.get("commit") or "")[:12]
                    status_val = str(d.get("status") or d.get("state") or "已登记")
                    hits.append(
                        {
                            "location": loc,
                            "commit_sha": sha,
                            "detail": f"总账表 [{tbl}] 命中记录（状态: {status_val}）",
                        }
                    )
        finally:
            conn.close()
        return hits

    @staticmethod
    def _check_model_library_local_assets(db_path: Path, target_low: str) -> list[dict[str, str]]:
        hits: list[dict[str, str]] = []
        try:
            conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=3.0)
            conn.row_factory = sqlite3.Row
        except Exception:
            return hits
        try:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_local_assets'"
            ).fetchone()
            if not has_tbl:
                return hits
            cols = [c["name"] for c in conn.execute("PRAGMA table_info([model_local_assets])").fetchall()]
            where_parts = [f"lower(CAST([{c}] AS TEXT)) = ?" for c in cols]
            rows = conn.execute(
                f"SELECT * FROM [model_local_assets] WHERE {' OR '.join(where_parts)} LIMIT 3",
                [target_low for _ in cols],
            ).fetchall()
            for r in rows:
                d = dict(r)
                summary = ", ".join(f"{k}={v}" for k, v in list(d.items())[:4])
                hits.append({"location": "model_local_assets", "commit_sha": "", "detail": f"已存在本地权重关联 ({summary})"})
        except sqlite3.Error:
            pass
        finally:
            conn.close()
        return hits

    def reconcile_physical_vault(self) -> dict[str, Any]:
        """Scans D:\新建文件夹 and mounted external drives for model_receipt.json to verify 100% ledger-disk consistency."""
        settings = self.repo.get_settings()
        staging_dir = Path(settings.get("staging_dir") or r"D:\新建文件夹")
        tasks = self.repo.list_tasks()
        missing_local: list[str] = []
        verified_local_count = 0
        discovered_untracked: list[dict[str, Any]] = []

        tracked_paths = {Path(t["local_path"]).resolve() for t in tasks if t.get("local_path") and Path(t["local_path"]).exists()}

        for t in tasks:
            if t["status"] == "COMPLETED_LOCAL":
                lp = Path(t.get("local_path") or "")
                if not lp.exists():
                    missing_local.append(t["repo_id"])
                else:
                    verified_local_count += 1

        if staging_dir.exists():
            for receipt_path in staging_dir.glob("*/*/model_receipt.json"):
                folder = receipt_path.parent.resolve()
                if folder not in tracked_paths:
                    try:
                        rc = json.loads(receipt_path.read_text(encoding="utf-8"))
                        discovered_untracked.append(
                            {
                                "repo_id": rc.get("repo_id") or folder.parent.name.replace("--", "/"),
                                "commit_sha": rc.get("locked_commit_sha") or folder.name,
                                "path": str(folder),
                                "total_bytes": rc.get("total_bytes") or 0,
                            }
                        )
                    except Exception:
                        pass

        return {
            "staging_dir": str(staging_dir),
            "verified_local_count": verified_local_count,
            "missing_local_repos": missing_local,
            "discovered_untracked_models": discovered_untracked,
        }
