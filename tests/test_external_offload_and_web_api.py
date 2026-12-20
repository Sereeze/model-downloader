"""Tests for External Hard Drive COPY/MOVE safety lock and Local Web Console REST + WebSocket endpoints."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

from backend.api.server import DownloaderWebApp
from backend.config import AppConfig
from backend.db.repository import StateRepository
from backend.ledger.local_snapshot import LocalSnapshotLedgerAdapter
from backend.storage.offload_service import ExternalOffloadService


class TestExternalOffloadAndWebApi(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.staging_dir = self.root / "laptop_staging"
        self.usb_dir = self.root / "external_usb_drive"
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.usb_dir.mkdir(parents=True, exist_ok=True)

        self.cfg = AppConfig(
            state_db_path=self.root / "state.sqlite3",
            default_staging_dir=self.staging_dir,
            disk_reserve_gb=0.01,
        )
        self.ledger = LocalSnapshotLedgerAdapter(self.root / "ledger_staging")
        self.webapp = DownloaderWebApp(config=self.cfg, ledger_adapter=self.ledger)
        self.repo: StateRepository = self.webapp.repo
        self.offload: ExternalOffloadService = self.webapp.offload_service

    async def asyncTearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_completed_local_model(self) -> tuple[str, Path, bytes]:
        model_dir = self.staging_dir / "Qwen--Qwen2.5-0.5B" / "123456789abc"
        model_dir.mkdir(parents=True, exist_ok=True)
        payload = b"SAFETENSORS_VERIFIED_WEIGHT_PAYLOAD_" * 1024
        sha = hashlib.sha256(payload).hexdigest()
        (model_dir / "model.safetensors").write_bytes(payload)
        (model_dir / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")

        task = self.repo.create_task("Qwen/Qwen2.5-0.5B")
        tid = task["task_id"]
        files = self.repo.upsert_task_files_and_chunks(
            tid,
            [
                {"rel_path": "model.safetensors", "size": len(payload), "sha256": sha, "category": "weight"},
                {"rel_path": "config.json", "size": 22, "sha256": "", "category": "config"},
            ],
            chunk_size=1024 * 1024,
        )
        self.repo.update_file_status(files[0]["file_id"], status="VERIFIED", verified_sha256=sha, actual_size=len(payload))
        self.repo.update_file_status(files[1]["file_id"], status="VERIFIED", actual_size=22)
        self.repo.update_task_fields(
            tid,
            status="COMPLETED_LOCAL",
            locked_commit_sha="123456789abcdef0",
            local_path=str(model_dir),
            total_bytes=len(payload) + 22,
            downloaded_bytes=len(payload) + 22,
            manifest_sha256=sha,
        )
        return tid, model_dir, payload

    async def test_move_offload_preserves_local_source_if_target_hash_mismatches(self) -> None:
        tid, src_dir, _ = self._seed_completed_local_model()

        # Simulate corrupted external USB drive returning wrong hash on secondary re-read
        call_count = 0

        def corrupted_hash_on_usb(path: Path, buf_size: int = 8388608) -> tuple[int, str]:
            nonlocal call_count
            call_count += 1
            if str(path).endswith(".copying"):
                return (path.stat().st_size, "f" * 64)
            data = path.read_bytes()
            return (len(data), hashlib.sha256(data).hexdigest())

        with patch("backend.storage.offload_service.compute_file_sha256_sync", side_effect=corrupted_hash_on_usb):
            job = await self.offload.start_offload(tid, str(self.usb_dir), mode="MOVE")
            bg = self.offload._active_jobs.get(job["job_id"])
            if bg:
                await bg

        failed_job = self.repo.get_offload_job(job["job_id"])
        assert failed_job is not None
        self.assertEqual(failed_job["status"], "FAILED")
        # CRITICAL: Local laptop D:\ source MUST still exist intact!
        self.assertTrue((src_dir / "model.safetensors").exists())
        t_after = self.repo.get_task(tid)
        assert t_after is not None
        self.assertEqual(t_after["status"], "COMPLETED_LOCAL")

    async def test_move_offload_verifies_sha256_and_reclaims_local_space(self) -> None:
        tid, src_dir, payload = self._seed_completed_local_model()
        job = await self.offload.start_offload(tid, str(self.usb_dir), mode="MOVE")
        bg = self.offload._active_jobs.get(job["job_id"])
        if bg:
            await bg

        done_job = self.repo.get_offload_job(job["job_id"])
        assert done_job is not None
        self.assertEqual(done_job["status"], "COMPLETED")
        # Local source cleanly removed AFTER target verification; external copy exact bit-for-bit match
        self.assertFalse(src_dir.exists())
        dst_weight = self.usb_dir / "Qwen--Qwen2.5-0.5B" / "123456789abc" / "model.safetensors"
        self.assertTrue(dst_weight.exists())
        self.assertEqual(dst_weight.read_bytes(), payload)

        t_after = self.repo.get_task(tid)
        assert t_after is not None
        self.assertEqual(t_after["status"], "ARCHIVED_EXTERNAL")

    async def test_web_console_routes_and_websocket_telemetry(self) -> None:
        aio_app = self.webapp.build_aiohttp_app()
        async with TestClient(TestServer(aio_app)) as client:
            # 1. Index HTML loads zero-CDN console
            r_html = await client.get("/")
            self.assertEqual(r_html.status, 200)
            html_text = await r_html.text()
            self.assertIn("开源模型自动下载与双轨流量监控台", html_text)

            # 2. Status API returns physical NIC, dual traffic, disk, and settings
            r_stat = await client.get("/api/v1/status")
            self.assertEqual(r_stat.status, 200)
            stat_json = await r_stat.json()
            self.assertTrue(stat_json["ok"])
            self.assertIn("traffic", stat_json)
            self.assertIn("disk", stat_json)
            self.assertIn("drives", stat_json)

            # 3. WebSocket pushes initial real-time telemetry frame
            async with client.ws_connect("/ws/telemetry") as ws:
                msg = await asyncio.wait_for(ws.receive_json(), timeout=3.0)
                self.assertEqual(msg["type"], "telemetry")
                self.assertIn("traffic", msg["data"])

            # 4. Pre-download duplicate guard against offline D-drive Master Ledger snapshot + task archiving
            snap_dir = self.root / "ledger_backups"
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap_db = snap_dir / "registry-r999999.sqlite3"
            conn = sqlite3.connect(str(snap_db))
            conn.execute("CREATE TABLE assets (repo_id TEXT, storage_path TEXT, status TEXT)")
            conn.execute(
                "INSERT INTO assets VALUES ('nvidia/OpenMath-Nemotron-14B', 'G:\\Models\\OpenMath', 'VERIFIED')"
            )
            conn.commit()
            conn.close()

            self.repo.update_settings(
                {
                    "external_ledger_db": str(self.root / "nonexistent_G_registry.sqlite3"),
                    "ledger_backup_dir": str(snap_dir),
                }
            )

            # First POST without force_duplicate must intercept and warn!
            r_dup = await client.post("/api/v1/tasks", json={"repo_id": "nvidia/OpenMath-Nemotron-14B"})
            dup_json = await r_dup.json()
            self.assertTrue(dup_json["ok"])
            self.assertTrue(dup_json["duplicate_found"])
            self.assertGreaterEqual(len(dup_json["matches"]), 1)

            # Seed a completed task and test one-click archive-finished endpoint
            tid, _, _ = self._seed_completed_local_model()
            r_arch = await client.post("/api/v1/tasks/archive-finished", json={})
            arch_json = await r_arch.json()
            self.assertTrue(arch_json["ok"])
            self.assertGreaterEqual(arch_json["archived_count"], 1)
            archived_task = self.repo.get_task(tid)
            assert archived_task is not None
            self.assertEqual(archived_task["is_archived"], 1)

            # 5. Batch fuzzy import: auto-resolve, skip duplicates (both intra-batch & existing), and auto-start tasks!
            async def fake_search_models(query: str, limit: int = 5) -> dict:
                ql = query.lower()
                if "qwen" in ql or "千问" in ql or "0.5b" in ql:
                    # Already downloaded locally in _seed_completed_local_model() above!
                    return {
                        "query": query,
                        "candidates": [
                            {
                                "repo_id": "Qwen/Qwen2.5-0.5B",
                                "match_score": 94.0,
                                "downloads": 120000,
                                "available_sources": ["modelscope", "hf-mirror"],
                                "gated": False,
                            }
                        ],
                    }
                if "legalone" in ql:
                    return {
                        "query": query,
                        "candidates": [
                            {
                                "repo_id": "CSHaitao/LegalOne-8B",
                                "match_score": 91.5,
                                "downloads": 3500,
                                "available_sources": ["hf-mirror"],
                                "gated": False,
                            }
                        ],
                    }
                if "huatuo" in ql or "华佗" in ql:
                    return {
                        "query": query,
                        "candidates": [
                            {
                                "repo_id": "FreedomIntelligence/HuatuoGPT-o1-7B",
                                "match_score": 89.0,
                                "downloads": 9800,
                                "available_sources": ["modelscope", "hf-mirror"],
                                "gated": False,
                            }
                        ],
                    }
                if "baichuan" in ql or "百川" in ql:
                    return {
                        "query": query,
                        "candidates": [
                            {
                                "repo_id": "baichuan-inc/Baichuan-M1-14B-Instruct",
                                "match_score": 92.0,
                                "downloads": 15000,
                                "available_sources": ["modelscope", "hf-mirror"],
                                "gated": False,
                            },
                            {
                                "repo_id": "baichuan-inc/Baichuan-M1-14B-Base",
                                "match_score": 86.0,
                                "downloads": 8200,
                                "available_sources": ["modelscope", "hf-mirror"],
                                "gated": False,
                            },
                        ],
                    }
                return {"query": query, "candidates": []}

            # Stop background worker briefly so newly created QUEUED tasks stay deterministic for assertion
            await self.webapp.orchestrator.stop()
            with patch.object(self.webapp.search_engine, "search_models", side_effect=fake_search_models):
                # Mode A: One-click raw_text -> resolve + deduplicate + immediate enqueue
                batch_text = "千问 2.5 0.5b\nLegalOne 8B, 华佗 o1 7b\nCSHaitao/LegalOne-8B\n完全不存在的虚构模型XYZ"
                r_batch = await client.post("/api/v1/batch/start", json={"raw_text": batch_text})
                b_json = await r_batch.json()
                self.assertTrue(b_json["ok"])
                # Qwen2.5-0.5B skipped (already COMPLETED_LOCAL), second LegalOne skipped (SKIP_BATCH_DUP), XYZ unresolved
                # -> Exactly 2 new tasks created: CSHaitao/LegalOne-8B and FreedomIntelligence/HuatuoGPT-o1-7B!
                self.assertEqual(b_json["created_count"], 2)
                created_repos = {t["repo_id"] for t in b_json["created_tasks"]}
                self.assertEqual(created_repos, {"CSHaitao/LegalOne-8B", "FreedomIntelligence/HuatuoGPT-o1-7B"})
                self.assertEqual(b_json["checklist"]["duplicate_count"], 2)
                self.assertEqual(b_json["checklist"]["unresolved_count"], 1)

                # Mode B: Resolve checklist first -> user switches candidate to Base -> commit checklist
                r_res = await client.post("/api/v1/batch/resolve", json={"raw_text": "百川 M1 14B\nLegalOne 8B"})
                res_json = await r_res.json()
                self.assertTrue(res_json["ok"])
                cl = res_json["checklist"]
                self.assertEqual(cl["ready_count"], 1)
                self.assertEqual(cl["duplicate_count"], 1)  # LegalOne 8B is now active in queue (selected=False)!
                items_to_commit = cl["items"]
                # Switch Baichuan candidate from Instruct to Base; LegalOne has selected=False so it stays skipped
                items_to_commit[0]["selected_repo_id"] = "baichuan-inc/Baichuan-M1-14B-Base"
                r_commit = await client.post("/api/v1/batch/start", json={"items": items_to_commit})
                c_json = await r_commit.json()
                self.assertTrue(c_json["ok"])
                self.assertEqual(c_json["created_count"], 1)
                self.assertEqual(c_json["created_tasks"][0]["repo_id"], "baichuan-inc/Baichuan-M1-14B-Base")


if __name__ == "__main__":
    unittest.main()
