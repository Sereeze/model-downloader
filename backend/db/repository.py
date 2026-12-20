"""Thread-safe WAL SQLite repository for model_downloader."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from backend.config import AppConfig

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class StateRepository:
    """Manages private downloader state in WAL mode with BEGIN IMMEDIATE write locks."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.db_path = Path(config.state_db_path)
        self._write_lock = threading.RLock()
        self.config.ensure_dirs()
        self.init_db()

    def _connect(self, readonly: bool = False) -> sqlite3.Connection:
        if readonly and self.db_path.exists():
            uri = f"{self.db_path.as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=20.0, check_same_thread=False)
        else:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=20.0,
                isolation_level=None,  # Explicit transaction control
                check_same_thread=False,
            )
            conn.execute("PRAGMA journal_mode = WAL;")
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 20000;")
        return conn

    @contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._connect(readonly=False)
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect(readonly=self.db_path.exists())
        try:
            yield conn
        finally:
            conn.close()

    def init_db(self) -> None:
        ddl = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._write_lock:
            conn = self._connect(readonly=False)
            try:
                conn.executescript(ddl)
                conn.execute("BEGIN IMMEDIATE;")
                # Seamless column migration for existing downloader_state.sqlite3
                existing_cols = {
                    r["name"]
                    for r in conn.execute("PRAGMA table_info(download_tasks)").fetchall()
                }
                if "is_archived" not in existing_cols:
                    conn.execute("ALTER TABLE download_tasks ADD COLUMN is_archived INTEGER NOT NULL DEFAULT 0")
                if "domestic_retry_count" not in existing_cols:
                    conn.execute("ALTER TABLE download_tasks ADD COLUMN domestic_retry_count INTEGER NOT NULL DEFAULT 0")

                defaults = {
                    "staging_dir": str(self.config.default_staging_dir),
                    "disk_reserve_gb": str(self.config.disk_reserve_gb),
                    "vpn_daily_limit_mb": str(self.config.vpn_daily_limit_mb),
                    "hf_token": self.config.hf_token,
                    "preferred_nic_index": "0",  # 0 = auto physical NIC
                    "max_concurrent_tasks": str(self.config.max_concurrent_tasks),
                    "domestic_auto_retry_rounds": str(self.config.domestic_auto_retry_rounds),
                    "default_file_policy": self.config.default_file_policy,
                    "auto_archive_completed": "0",
                    "parallel_files_per_task": str(self.config.parallel_files_per_task),
                    "max_direct_concurrency": str(self.config.max_direct_concurrency),
                    "max_vpn_concurrency": str(self.config.max_vpn_concurrency),
                    "enforce_egress_guard": "1",
                    "external_ledger_db": os.environ.get("MODEL_LEDGER", r"G:\审计与追踪\registry.sqlite3"),
                    "ledger_backup_dir": os.environ.get(
                        "MODEL_LEDGER_BACKUPS",
                        r"D:\ChatGPT\Projects\自动化模型融合平台资源库构建\资源库管理\backups",
                    ),
                    "model_library_db": os.environ.get(
                        "MODEL_LIBRARY_DB",
                        r"D:\ChatGPT\Projects\自动化模型融合平台资源库构建\模型库服务\运行数据\model_library.sqlite3",
                    ),
                }
                for k, v in defaults.items():
                    conn.execute(
                        "INSERT OR IGNORE INTO app_settings(key, value) VALUES (?, ?)",
                        (k, v),
                    )
                # One-time migration: upgrade old low direct concurrency (<=2) that throttled hf-mirror to ~700KB/s
                if "speed_tuning_v2_applied" not in {
                    r["key"] for r in conn.execute("SELECT key FROM app_settings").fetchall()
                }:
                    conn.execute(
                        """
                        UPDATE app_settings
                        SET value = '8'
                        WHERE key = 'max_direct_concurrency' AND CAST(value AS INTEGER) <= 4
                        """
                    )
                    conn.execute(
                        "INSERT OR IGNORE INTO app_settings(key, value) VALUES ('speed_tuning_v2_applied', '1')"
                    )
                # Recover tasks that were mid-flight when process previously exited
                conn.execute(
                    """
                    UPDATE download_tasks
                    SET status = 'PAUSED', speed_bps = 0, eta_seconds = NULL
                    WHERE status IN ('RESOLVING', 'DOWNLOADING_DIRECT', 'RETRYING_DOMESTIC', 'DOWNLOADING_VPN', 'VERIFYING')
                    """
                )
                conn.execute("COMMIT;")
            finally:
                conn.close()

    def backup_to(self, dest_path: Path) -> None:
        """Online backup via SQLite backup API (safe under WAL)."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with self.read_conn() as src:
            dst = sqlite3.connect(str(dest_path))
            try:
                src.backup(dst)
            finally:
                dst.close()

    # ── Settings ─────────────────────────────────────────────────────────────

    def get_settings(self) -> dict[str, str]:
        with self.read_conn() as conn:
            rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
            return {r["key"]: r["value"] for r in rows}

    def update_settings(self, updates: dict[str, Any]) -> dict[str, str]:
        with self.write_tx() as conn:
            for k, v in updates.items():
                conn.execute(
                    """
                    INSERT INTO app_settings(key, value, updated_at)
                    VALUES (?, ?, datetime('now', 'localtime'))
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (k, str(v)),
                )
        return self.get_settings()

    # ── Tasks & Files ────────────────────────────────────────────────────────

    def create_task(
        self,
        repo_id: str,
        display_name: str | None = None,
        revision: str = "main",
        preferred_provider: str = "auto",
        selected_files: list[str] | None = None,
    ) -> dict[str, Any]:
        task_id = f"dl_{uuid.uuid4().hex[:12]}"
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO download_tasks(
                    task_id, repo_id, display_name, revision, preferred_provider,
                    status, selected_files_json
                ) VALUES (?, ?, ?, ?, ?, 'QUEUED', ?)
                """,
                (
                    task_id,
                    repo_id.strip(),
                    display_name or repo_id.strip(),
                    revision,
                    preferred_provider,
                    json.dumps(selected_files or [], ensure_ascii=False),
                ),
            )
            conn.execute(
                "INSERT INTO task_events(task_id, level, source, message) VALUES (?, 'INFO', 'queue', ?)",
                (task_id, f"任务已创建入队：{repo_id} (revision={revision})"),
            )
        return self.get_task(task_id)  # type: ignore[return-value]

    def list_tasks(self) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM download_tasks ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
            return [self._hydrate_task_row(dict(r)) for r in rows]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM download_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if not row:
                return None
            task = self._hydrate_task_row(dict(row))
            files = conn.execute(
                "SELECT * FROM task_files WHERE task_id = ? ORDER BY file_id ASC",
                (task_id,),
            ).fetchall()
            task["files"] = [self._hydrate_file_row(dict(f)) for f in files]
            events = conn.execute(
                "SELECT * FROM task_events WHERE task_id = ? ORDER BY event_id DESC LIMIT 60",
                (task_id,),
            ).fetchall()
            task["events"] = [dict(e) for e in events]
            approvals = conn.execute(
                "SELECT * FROM vpn_approvals WHERE task_id = ? ORDER BY created_at DESC",
                (task_id,),
            ).fetchall()
            task["vpn_approvals"] = [self._hydrate_approval_row(dict(a)) for a in approvals]
            return task

    def find_local_inventory_by_repo(self) -> dict[str, dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM download_tasks
                WHERE status IN ('COMPLETED_LOCAL', 'ARCHIVED_EXTERNAL')
                ORDER BY updated_at DESC
                """
            ).fetchall()
            result: dict[str, dict[str, Any]] = {}
            for r in rows:
                item = self._hydrate_task_row(dict(r))
                result.setdefault(item["repo_id"].lower(), item)
            return result

    def find_tasks_by_repo(self, repo_id: str) -> list[dict[str, Any]]:
        norm = repo_id.strip().lower()
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM download_tasks WHERE lower(repo_id) = ? ORDER BY updated_at DESC",
                (norm,),
            ).fetchall()
            return [self._hydrate_task_row(dict(r)) for r in rows]

    def set_task_archived(self, task_id: str, archived: bool = True) -> dict[str, Any] | None:
        with self.write_tx() as conn:
            conn.execute(
                "UPDATE download_tasks SET is_archived = ?, updated_at = datetime('now', 'localtime') WHERE task_id = ?",
                (1 if archived else 0, task_id),
            )
        return self.get_task(task_id)

    def archive_finished_tasks(self) -> int:
        """Archives all completed, externally offloaded, or cancelled tasks from the active queue view."""
        with self.write_tx() as conn:
            cur = conn.execute(
                """
                UPDATE download_tasks
                SET is_archived = 1, updated_at = datetime('now', 'localtime')
                WHERE is_archived = 0
                  AND status IN ('COMPLETED_LOCAL', 'ARCHIVED_EXTERNAL', 'CANCELLED')
                """
            )
            return int(cur.rowcount or 0)

    def update_task_fields(self, task_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            cols.append(f"{k} = ?")
            if isinstance(v, (dict, list)):
                vals.append(json.dumps(v, ensure_ascii=False))
            else:
                vals.append(v)
        cols.append("updated_at = datetime('now', 'localtime')")
        vals.append(task_id)
        sql = f"UPDATE download_tasks SET {', '.join(cols)} WHERE task_id = ?"
        with self.write_tx() as conn:
            conn.execute(sql, vals)

    def add_event(self, task_id: str, message: str, level: str = "INFO", source: str = "engine") -> None:
        with self.write_tx() as conn:
            conn.execute(
                "INSERT INTO task_events(task_id, level, source, message) VALUES (?, ?, ?, ?)",
                (task_id, level, source, message),
            )

    def upsert_task_files_and_chunks(
        self,
        task_id: str,
        files_spec: list[dict[str, Any]],
        chunk_size: int,
    ) -> list[dict[str, Any]]:
        """Registers files and initializes chunk bitmaps idempotently (preserving DONE chunks on resume)."""
        with self.write_tx() as conn:
            spec_paths = {f["rel_path"] for f in files_spec}
            # Remove unverified orphan rows if user switched to a mirror with a different auxiliary file set
            existing_all = conn.execute(
                "SELECT file_id, rel_path, status FROM task_files WHERE task_id = ?",
                (task_id,),
            ).fetchall()
            for erow in existing_all:
                if erow["rel_path"] not in spec_paths and erow["status"] != "VERIFIED":
                    fid_del = int(erow["file_id"])
                    conn.execute("DELETE FROM file_chunks WHERE file_id = ?", (fid_del,))
                    conn.execute("DELETE FROM task_files WHERE file_id = ?", (fid_del,))

            total_expected = 0
            for f in files_spec:
                rel_path = f["rel_path"]
                expected_size = int(f.get("size", 0))
                expected_sha256 = f.get("sha256", "") or ""
                category = f.get("category", "weight")
                total_expected += expected_size

                existing = conn.execute(
                    "SELECT file_id, expected_size, expected_sha256, status FROM task_files WHERE task_id = ? AND rel_path = ?",
                    (task_id, rel_path),
                ).fetchone()

                if existing:
                    file_id = int(existing["file_id"])
                    hash_changed = bool(
                        expected_sha256
                        and existing["expected_sha256"]
                        and existing["expected_sha256"] != expected_sha256
                    )
                    size_changed = bool(
                        existing["status"] != "VERIFIED"
                        and expected_size > 0
                        and int(existing["expected_size"] or 0) > 0
                        and int(existing["expected_size"]) != expected_size
                    )
                    # If upstream hash or unverified file size changed across mirror switch, reset chunks
                    if hash_changed or size_changed:
                        conn.execute("DELETE FROM file_chunks WHERE file_id = ?", (file_id,))
                        conn.execute(
                            """
                            UPDATE task_files
                            SET expected_size = ?, expected_sha256 = ?, downloaded_bytes = 0,
                                status = 'PENDING', verified_sha256 = '', header_check_ok = 0
                            WHERE file_id = ?
                            """,
                            (expected_size, expected_sha256, file_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE task_files SET expected_size = ?, expected_sha256 = ?, category = ? WHERE file_id = ?",
                            (expected_size, expected_sha256, category, file_id),
                        )
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO task_files(task_id, rel_path, category, expected_size, expected_sha256, status)
                        VALUES (?, ?, ?, ?, ?, 'PENDING')
                        """,
                        (task_id, rel_path, category, expected_size, expected_sha256),
                    )
                    file_id = int(cur.lastrowid)

                # Build chunks if not already initialized
                chunk_count = conn.execute(
                    "SELECT COUNT(*) AS c FROM file_chunks WHERE file_id = ?", (file_id,)
                ).fetchone()["c"]
                if chunk_count == 0:
                    if expected_size <= 0:
                        conn.execute(
                            """
                            INSERT INTO file_chunks(file_id, chunk_index, start_byte, end_byte, status)
                            VALUES (?, 0, 0, -1, 'PENDING')
                            """,
                            (file_id,),
                        )
                    else:
                        idx = 0
                        offset = 0
                        while offset < expected_size:
                            end_byte = min(offset + chunk_size - 1, expected_size - 1)
                            conn.execute(
                                """
                                INSERT INTO file_chunks(file_id, chunk_index, start_byte, end_byte, status)
                                VALUES (?, ?, ?, ?, 'PENDING')
                                """,
                                (file_id, idx, offset, end_byte),
                            )
                            idx += 1
                            offset = end_byte + 1

            # Recalculate already completed bytes from persisted DONE chunks
            done_bytes = conn.execute(
                """
                SELECT COALESCE(SUM(
                    CASE
                        WHEN fc.end_byte >= fc.start_byte THEN (fc.end_byte - fc.start_byte + 1)
                        ELSE tf.downloaded_bytes
                    END
                ), 0) AS b
                FROM file_chunks fc
                JOIN task_files tf ON tf.file_id = fc.file_id
                WHERE tf.task_id = ? AND fc.status = 'DONE'
                """,
                (task_id,),
            ).fetchone()["b"]

            conn.execute(
                "UPDATE download_tasks SET total_bytes = ?, downloaded_bytes = ? WHERE task_id = ?",
                (total_expected, int(done_bytes), task_id),
            )

        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM task_files WHERE task_id = ? ORDER BY file_id ASC", (task_id,)
            ).fetchall()
            return [self._hydrate_file_row(dict(r)) for r in rows]

    def get_file_chunks(self, file_id: int) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM file_chunks WHERE file_id = ? ORDER BY chunk_index ASC",
                (file_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_chunk_done(
        self,
        task_id: str,
        file_id: int,
        chunk_index: int,
        chunk_bytes: int,
        channel: str,
        provider: str,
    ) -> None:
        with self.write_tx() as conn:
            prev = conn.execute(
                "SELECT status FROM file_chunks WHERE file_id = ? AND chunk_index = ?",
                (file_id, chunk_index),
            ).fetchone()
            if not prev or prev["status"] == "DONE":
                return

            conn.execute(
                """
                UPDATE file_chunks
                SET status = 'DONE', source_channel = ?, provider_name = ?,
                    updated_at = datetime('now', 'localtime')
                WHERE file_id = ? AND chunk_index = ?
                """,
                (channel, provider, file_id, chunk_index),
            )
            conn.execute(
                """
                UPDATE task_files
                SET downloaded_bytes = downloaded_bytes + ?,
                    source_used = CASE
                        WHEN source_used = '' THEN ?
                        WHEN instr(source_used, ?) > 0 THEN source_used
                        ELSE source_used || '+' || ?
                    END,
                    updated_at = datetime('now', 'localtime')
                WHERE file_id = ?
                """,
                (chunk_bytes, provider, provider, provider, file_id),
            )
            if channel == "VPN":
                conn.execute(
                    """
                    UPDATE download_tasks
                    SET downloaded_bytes = downloaded_bytes + ?,
                        vpn_bytes_used = vpn_bytes_used + ?,
                        active_provider = ?,
                        updated_at = datetime('now', 'localtime')
                    WHERE task_id = ?
                    """,
                    (chunk_bytes, chunk_bytes, provider, task_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE download_tasks
                    SET downloaded_bytes = downloaded_bytes + ?,
                        direct_bytes_used = direct_bytes_used + ?,
                        active_provider = ?,
                        updated_at = datetime('now', 'localtime')
                    WHERE task_id = ?
                    """,
                    (chunk_bytes, chunk_bytes, provider, task_id),
                )

    def reset_file_for_redownload(self, task_id: str, file_id: int) -> None:
        with self.write_tx() as conn:
            f_row = conn.execute(
                "SELECT downloaded_bytes FROM task_files WHERE file_id = ?", (file_id,)
            ).fetchone()
            already = int(f_row["downloaded_bytes"]) if f_row else 0
            conn.execute(
                "UPDATE file_chunks SET status = 'PENDING', source_channel = '', provider_name = '' WHERE file_id = ?",
                (file_id,),
            )
            conn.execute(
                """
                UPDATE task_files
                SET downloaded_bytes = 0, status = 'PENDING', verified_sha256 = '', header_check_ok = 0
                WHERE file_id = ?
                """,
                (file_id,),
            )
            conn.execute(
                """
                UPDATE download_tasks
                SET downloaded_bytes = MAX(0, downloaded_bytes - ?)
                WHERE task_id = ?
                """,
                (already, task_id),
            )

    def update_file_status(
        self,
        file_id: int,
        status: str,
        verified_sha256: str | None = None,
        header_check_ok: bool | None = None,
        header_summary: dict[str, Any] | None = None,
        failure_trace: dict[str, Any] | None = None,
        actual_size: int | None = None,
    ) -> None:
        cols = ["status = ?", "updated_at = datetime('now', 'localtime')"]
        vals: list[Any] = [status]
        if verified_sha256 is not None:
            cols.append("verified_sha256 = ?")
            vals.append(verified_sha256)
        if header_check_ok is not None:
            cols.append("header_check_ok = ?")
            vals.append(1 if header_check_ok else 0)
        if header_summary is not None:
            cols.append("header_summary_json = ?")
            vals.append(json.dumps(header_summary, ensure_ascii=False))
        if failure_trace is not None:
            cols.append("failure_trace_json = ?")
            vals.append(json.dumps(failure_trace, ensure_ascii=False))
        if actual_size is not None:
            cols.append("downloaded_bytes = ?")
            vals.append(actual_size)
            cols.append("expected_size = CASE WHEN expected_size <= 0 THEN ? ELSE expected_size END")
            vals.append(actual_size)
        vals.append(file_id)
        with self.write_tx() as conn:
            conn.execute(f"UPDATE task_files SET {', '.join(cols)} WHERE file_id = ?", vals)

    # ── Hard VPN Approval Gate ───────────────────────────────────────────────

    def cancel_pending_vpn_approvals_for_task(self, task_id: str) -> None:
        with self.write_tx() as conn:
            conn.execute(
                "UPDATE vpn_approvals SET status = 'CANCELLED' WHERE task_id = ? AND status = 'PENDING'",
                (task_id,),
            )

    def create_vpn_approval(
        self,
        task_id: str,
        missing_files: list[dict[str, Any]],
        requested_vpn_bytes: int,
        domestic_failures: dict[str, Any],
    ) -> dict[str, Any]:
        approval_id = f"vpn_{uuid.uuid4().hex[:10]}"
        with self.write_tx() as conn:
            # Supersede stale pending requests for the same task
            conn.execute(
                "UPDATE vpn_approvals SET status = 'CANCELLED' WHERE task_id = ? AND status = 'PENDING'",
                (task_id,),
            )
            conn.execute(
                """
                INSERT INTO vpn_approvals(
                    approval_id, task_id, status, missing_files_json,
                    requested_vpn_bytes, domestic_failure_reasons_json
                ) VALUES (?, ?, 'PENDING', ?, ?, ?)
                """,
                (
                    approval_id,
                    task_id,
                    json.dumps(missing_files, ensure_ascii=False),
                    int(requested_vpn_bytes),
                    json.dumps(domestic_failures, ensure_ascii=False),
                ),
            )
            conn.execute(
                """
                UPDATE download_tasks
                SET status = 'WAITING_VPN_APPROVAL', speed_bps = 0, eta_seconds = NULL,
                    updated_at = datetime('now', 'localtime')
                WHERE task_id = ?
                """,
                (task_id,),
            )
        return self.get_vpn_approval(approval_id)  # type: ignore[return-value]

    def get_vpn_approval(self, approval_id: str) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM vpn_approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            return self._hydrate_approval_row(dict(row)) if row else None

    def list_pending_vpn_approvals(self) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT a.*, t.repo_id, t.display_name
                FROM vpn_approvals a
                JOIN download_tasks t ON t.task_id = a.task_id
                WHERE a.status = 'PENDING'
                ORDER BY a.created_at ASC
                """
            ).fetchall()
            return [self._hydrate_approval_row(dict(r)) for r in rows]

    def get_active_approved_vpn_ticket(self, task_id: str) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM vpn_approvals
                WHERE task_id = ? AND status = 'APPROVED'
                ORDER BY decided_at DESC, rowid DESC LIMIT 1
                """,
                (task_id,),
            ).fetchone()
            return self._hydrate_approval_row(dict(row)) if row else None

    def decide_vpn_approval(
        self,
        approval_id: str,
        decision: str,
        approved_max_bytes: int | None = None,
    ) -> dict[str, Any] | None:
        """decision: 'APPROVE' | 'REJECT_RETRY_DOMESTIC' | 'CANCEL'"""
        with self.write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM vpn_approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            if not row:
                return None
            task_id = row["task_id"]
            req_bytes = int(row["requested_vpn_bytes"])
            if decision == "APPROVE":
                # Allow 5% HTTP/TLS protocol framing headroom if exact requested_bytes used
                cap = int(approved_max_bytes) if approved_max_bytes and approved_max_bytes > 0 else int(req_bytes * 1.08 + 4 * 1024 * 1024)
                conn.execute(
                    """
                    UPDATE vpn_approvals
                    SET status = 'APPROVED', approved_max_bytes = ?, decided_at = datetime('now', 'localtime')
                    WHERE approval_id = ?
                    """,
                    (cap, approval_id),
                )
                conn.execute(
                    "UPDATE download_tasks SET status = 'QUEUED', updated_at = datetime('now', 'localtime') WHERE task_id = ?",
                    (task_id,),
                )
            elif decision == "REJECT_RETRY_DOMESTIC":
                conn.execute(
                    """
                    UPDATE vpn_approvals
                    SET status = 'REJECTED', decided_at = datetime('now', 'localtime')
                    WHERE approval_id = ?
                    """,
                    (approval_id,),
                )
                conn.execute(
                    "UPDATE download_tasks SET status = 'QUEUED', updated_at = datetime('now', 'localtime') WHERE task_id = ?",
                    (task_id,),
                )
            else:
                conn.execute(
                    """
                    UPDATE vpn_approvals
                    SET status = 'CANCELLED', decided_at = datetime('now', 'localtime')
                    WHERE approval_id = ?
                    """,
                    (approval_id,),
                )
                conn.execute(
                    "UPDATE download_tasks SET status = 'CANCELLED', updated_at = datetime('now', 'localtime') WHERE task_id = ?",
                    (task_id,),
                )
        return self.get_vpn_approval(approval_id)

    def consume_vpn_ticket_bytes(self, approval_id: str, delta_bytes: int) -> tuple[bool, int, int]:
        """Atomically charges wire bytes to an approval ticket. Returns (within_limit, consumed, cap)."""
        with self.write_tx() as conn:
            row = conn.execute(
                "SELECT status, consumed_vpn_bytes, approved_max_bytes FROM vpn_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if not row or row["status"] != "APPROVED":
                return (False, 0, 0)
            new_consumed = int(row["consumed_vpn_bytes"]) + int(delta_bytes)
            cap = int(row["approved_max_bytes"])
            if cap > 0 and new_consumed > cap:
                conn.execute(
                    "UPDATE vpn_approvals SET consumed_vpn_bytes = ?, status = 'EXHAUSTED' WHERE approval_id = ?",
                    (new_consumed, approval_id),
                )
                return (False, new_consumed, cap)
            conn.execute(
                "UPDATE vpn_approvals SET consumed_vpn_bytes = ? WHERE approval_id = ?",
                (new_consumed, approval_id),
            )
            return (True, new_consumed, cap)

    # ── Dual-Track Traffic Ledger ────────────────────────────────────────────

    def record_wire_traffic(self, channel: str, provider: str, delta_bytes: int) -> None:
        if delta_bytes <= 0:
            return
        today = datetime.now().strftime("%Y-%m-%d")
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO traffic_ledger(date_ymd, channel, provider, bytes_transferred)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(date_ymd, channel, provider) DO UPDATE SET
                    bytes_transferred = traffic_ledger.bytes_transferred + excluded.bytes_transferred
                """,
                (today, channel, provider, int(delta_bytes)),
            )

    def get_traffic_summary(self) -> dict[str, Any]:
        today = datetime.now().strftime("%Y-%m-%d")
        month_prefix = today[:7]
        with self.read_conn() as conn:
            rows = conn.execute("SELECT * FROM traffic_ledger ORDER BY date_ymd DESC").fetchall()
            settings = {
                r["key"]: r["value"]
                for r in conn.execute("SELECT key, value FROM app_settings").fetchall()
            }

        today_direct = 0
        today_vpn = 0
        month_direct = 0
        month_vpn = 0
        total_direct = 0
        total_vpn = 0
        by_provider: dict[str, int] = {}

        for r in rows:
            b = int(r["bytes_transferred"])
            ch = r["channel"]
            prov = r["provider"]
            ymd = r["date_ymd"]
            by_provider[prov] = by_provider.get(prov, 0) + b
            if ch == "VPN":
                total_vpn += b
                if ymd.startswith(month_prefix):
                    month_vpn += b
                if ymd == today:
                    today_vpn += b
            else:
                total_direct += b
                if ymd.startswith(month_prefix):
                    month_direct += b
                if ymd == today:
                    today_direct += b

        grand_total = total_direct + total_vpn
        saved_ratio = (total_direct / grand_total * 100.0) if grand_total > 0 else 100.0
        daily_limit_bytes = int(float(settings.get("vpn_daily_limit_mb", "5120")) * 1024 * 1024)

        return {
            "today_direct_bytes": today_direct,
            "today_vpn_bytes": today_vpn,
            "month_direct_bytes": month_direct,
            "month_vpn_bytes": month_vpn,
            "total_direct_bytes": total_direct,
            "total_vpn_bytes": total_vpn,
            "vpn_saved_bytes": total_direct,
            "direct_ratio_percent": round(saved_ratio, 2),
            "vpn_daily_limit_bytes": daily_limit_bytes,
            "vpn_daily_remaining_bytes": max(0, daily_limit_bytes - today_vpn),
            "by_provider": by_provider,
        }

    # ── Offload Jobs (External Hard Drive) ───────────────────────────────────

    def create_offload_job(
        self,
        task_id: str,
        mode: str,
        target_drive_root: str,
        target_dir: str,
        volume_label: str,
        volume_serial: str,
        total_bytes: int,
        total_files: int,
    ) -> dict[str, Any]:
        job_id = f"off_{uuid.uuid4().hex[:10]}"
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO offload_jobs(
                    job_id, task_id, mode, target_drive_root, target_dir,
                    volume_label, volume_serial, total_bytes, total_files, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING')
                """,
                (
                    job_id,
                    task_id,
                    mode,
                    target_drive_root,
                    target_dir,
                    volume_label,
                    volume_serial,
                    total_bytes,
                    total_files,
                ),
            )
        return self.get_offload_job(job_id)  # type: ignore[return-value]

    def update_offload_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = [f"{k} = ?" for k in fields]
        vals = list(fields.values()) + [job_id]
        with self.write_tx() as conn:
            conn.execute(f"UPDATE offload_jobs SET {', '.join(cols)} WHERE job_id = ?", vals)

    def get_offload_job(self, job_id: str) -> dict[str, Any] | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM offload_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_offload_jobs(self) -> list[dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM offload_jobs ORDER BY created_at DESC LIMIT 30"
            ).fetchall()
            return [dict(r) for r in rows]

    # ── Row Hydration Helpers ────────────────────────────────────────────────

    @staticmethod
    def _hydrate_task_row(d: dict[str, Any]) -> dict[str, Any]:
        for json_col, target_col in (
            ("model_metadata_json", "model_metadata"),
            ("selected_files_json", "selected_files"),
        ):
            raw = d.get(json_col, "")
            try:
                d[target_col] = json.loads(raw) if raw else ({} if "metadata" in json_col else [])
            except json.JSONDecodeError:
                d[target_col] = {} if "metadata" in json_col else []
        total = int(d.get("total_bytes") or 0)
        done = int(d.get("downloaded_bytes") or 0)
        d["progress_percent"] = round(min(100.0, done / total * 100.0), 2) if total > 0 else 0.0
        return d

    @staticmethod
    def _hydrate_file_row(d: dict[str, Any]) -> dict[str, Any]:
        for json_col, target_col in (
            ("header_summary_json", "header_summary"),
            ("failure_trace_json", "failure_trace"),
        ):
            raw = d.get(json_col, "")
            try:
                d[target_col] = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                d[target_col] = {}
        exp = int(d.get("expected_size") or 0)
        dl = int(d.get("downloaded_bytes") or 0)
        d["progress_percent"] = round(min(100.0, dl / exp * 100.0), 2) if exp > 0 else (100.0 if d.get("status") == "VERIFIED" else 0.0)
        return d

    @staticmethod
    def _hydrate_approval_row(d: dict[str, Any]) -> dict[str, Any]:
        try:
            d["missing_files"] = json.loads(d.get("missing_files_json") or "[]")
        except json.JSONDecodeError:
            d["missing_files"] = []
        try:
            d["domestic_failure_reasons"] = json.loads(d.get("domestic_failure_reasons_json") or "{}")
        except json.JSONDecodeError:
            d["domestic_failure_reasons"] = {}
        return d
