"""Integration tests for cross-source HTTP Range resume, 3-layer safetensors verification, and Hard VPN Gate."""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
from aiohttp import web

from backend.config import AppConfig
from backend.db.repository import StateRepository
from backend.downloader.orchestrator import DownloadOrchestrator
from backend.downloader.verifier import verify_single_downloaded_file
from backend.ledger.local_snapshot import LocalSnapshotLedgerAdapter
from backend.net.dual_transport import DualNetworkManager, VpnGateLockedError
from backend.net.egress_guard import EgressGuard
from backend.providers.base import ProviderTransientError, RemoteFileEntry, RepoManifest
from backend.storage.disk_watcher import DiskWatcher


def make_valid_safetensors_bytes(num_floats: int = 16384) -> bytes:
    """Builds a real spec-compliant .safetensors binary with BF16 tensors."""
    data_bytes = (b"\x3f\x80" * num_floats)  # BF16 1.0 repeated
    header_dict = {
        "__metadata__": {"format": "pt"},
        "model.layers.0.self_attn.q_proj.weight": {
            "dtype": "BF16",
            "shape": [64, num_floats // 64],
            "data_offsets": [0, len(data_bytes)],
        },
    }
    header_raw = json.dumps(header_dict).encode("utf-8")
    return struct.pack("<Q", len(header_raw)) + header_raw + data_bytes


class TestResumeVerifyAndVpnGate(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.staging_dir = self.root / "D_NewFolder"
        self.staging_dir.mkdir(parents=True, exist_ok=True)

        # Use small 16 KB chunks so a 65 KB safetensors shard splits across 5 Range chunks!
        self.cfg = AppConfig(
            state_db_path=self.root / "state.sqlite3",
            default_staging_dir=self.staging_dir,
            disk_reserve_gb=0.01,
            chunk_size_bytes=16 * 1024,
            max_chunk_retries=4,
            retry_backoff_base=0.01,
            domestic_auto_retry_rounds=3,
            domestic_round_backoff_base=0.01,
        )
        self.repo = StateRepository(self.cfg)
        self.repo.update_settings({"enforce_egress_guard": "0", "disk_reserve_gb": "0.01"})
        self.ledger = LocalSnapshotLedgerAdapter(self.root / "ledger_staging")
        self.net_mgr = DualNetworkManager(self.repo)
        self.egress = EgressGuard(self.net_mgr)
        self.disk = DiskWatcher(self.repo)
        self.orch = DownloadOrchestrator(
            config=self.cfg,
            repo=self.repo,
            net_mgr=self.net_mgr,
            egress_guard=self.egress,
            disk_watcher=self.disk,
            ledger_adapter=self.ledger,
        )

        # Prepare synthetic repository files
        self.config_bytes = json.dumps(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "model_type": "qwen2",
                "num_hidden_layers": 28,
                "hidden_size": 3584,
                "num_attention_heads": 28,
                "num_key_value_heads": 4,
                "torch_dtype": "bfloat16",
            }
        ).encode("utf-8")
        self.shard1_bytes = make_valid_safetensors_bytes(20480)  # ~41 KB -> 3 chunks
        self.shard2_bytes = make_valid_safetensors_bytes(24576)  # ~49 KB -> 4 chunks
        self.index_bytes = json.dumps(
            {
                "weight_map": {
                    "layer.0": "model-00001-of-00002.safetensors",
                    "layer.1": "model-00002-of-00002.safetensors",
                }
            }
        ).encode("utf-8")

        self.files_blobs = {
            "config.json": self.config_bytes,
            "model.safetensors.index.json": self.index_bytes,
            "model-00001-of-00002.safetensors": self.shard1_bytes,
            "model-00002-of-00002.safetensors": self.shard2_bytes,
        }
        self.fail_ms_after_offset = 20000  # ModelScope drops mid-shard1; HF-Mirror resumes seamlessly!
        self.block_domestic_shard2 = False
        self.hfm_transient_failures_left = 0
        self.hfm_gated_401 = False
        self.extra_ms_blobs: dict[str, bytes] = {}
        self.extra_hfm_blobs: dict[str, bytes] = {}

        app = web.Application()
        app.router.add_get("/ms/{file_name}", self._handle_ms_download)
        app.router.add_get("/hfm/{file_name}", self._handle_hfm_download)
        app.router.add_get("/hfo/{file_name}", self._handle_hfo_download)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()
        self.base_url = f"http://127.0.0.1:{self._site._server.sockets[0].getsockname()[1]}"

    async def asyncTearDown(self) -> None:
        await self._runner.cleanup()
        self._tmp.cleanup()

    def _serve_range(self, request: web.Request, data: bytes) -> web.Response:
        rng = request.headers.get("Range", "")
        if rng.startswith("bytes="):
            start_s, end_s = rng.replace("bytes=", "").split("-", 1)
            start = int(start_s)
            end = int(end_s) if end_s else len(data) - 1
            end = min(end, len(data) - 1)
            body = data[start : end + 1]
            return web.Response(
                body=body,
                status=206,
                headers={"Content-Range": f"bytes {start}-{end}/{len(data)}"},
            )
        return web.Response(body=data, status=200)

    async def _handle_ms_download(self, request: web.Request) -> web.Response:
        fname = request.match_info["file_name"]
        if fname == "model-00002-of-00002.safetensors" and self.block_domestic_shard2:
            return web.Response(status=404, text="Not on ModelScope")
        rng = request.headers.get("Range", "")
        if fname == "model-00001-of-00002.safetensors" and rng.startswith("bytes="):
            start = int(rng.replace("bytes=", "").split("-")[0])
            if start >= self.fail_ms_after_offset:
                return web.Response(status=502, text="Simulated ModelScope CDN upstream timeout")
        blob = self.extra_ms_blobs.get(fname) or self.files_blobs[fname]
        return self._serve_range(request, blob)

    async def _handle_hfm_download(self, request: web.Request) -> web.Response:
        fname = request.match_info["file_name"]
        if self.hfm_gated_401:
            return web.Response(status=401, text="Gated repository requires HF_TOKEN")
        if fname == "model-00002-of-00002.safetensors" and self.hfm_transient_failures_left > 0:
            self.hfm_transient_failures_left -= 1
            return web.Response(status=503, text="Transient HF-Mirror CDN jitter")
        if fname == "model-00002-of-00002.safetensors" and self.block_domestic_shard2:
            return web.Response(status=502, text="Simulated HF-Mirror LFS cache miss")
        blob = self.extra_hfm_blobs.get(fname) or self.files_blobs[fname]
        return self._serve_range(request, blob)

    async def _handle_hfo_download(self, request: web.Request) -> web.Response:
        fname = request.match_info["file_name"]
        return self._serve_range(request, self.files_blobs[fname])

    def _build_manifest(self, provider: str, prefix: str) -> RepoManifest:
        entries = []
        for name, blob in self.files_blobs.items():
            sha = hashlib.sha256(blob).hexdigest()
            entries.append(
                RemoteFileEntry(
                    rel_path=name,
                    size=len(blob),
                    sha256=sha,
                    is_lfs=name.endswith(".safetensors"),
                    download_url=f"{self.base_url}/{prefix}/{name}",
                    provider=provider,
                )
            )
        return RepoManifest(
            repo_id="Qwen/Qwen2.5-Test-7B",
            provider_repo_id="Qwen/Qwen2.5-Test-7B",
            provider=provider,
            revision="main",
            commit_sha="a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
            files=entries,
            license_name="apache-2.0",
        )

    async def test_cross_source_chunk_resume_and_3layer_verification_zero_vpn(self) -> None:
        ms_manifest = self._build_manifest("modelscope", "ms")
        hfm_manifest = self._build_manifest("hf-mirror", "hfm")

        async def mock_ms_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> RepoManifest:
            return ms_manifest

        async def mock_hfm_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> RepoManifest:
            return hfm_manifest

        async def mock_empty_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> None:
            return None

        with (
            patch.object(self.orch.provider_by_name["modelscope"], "fetch_manifest", side_effect=mock_ms_fetch),
            patch.object(self.orch.provider_by_name["hf-mirror"], "fetch_manifest", side_effect=mock_hfm_fetch),
            patch.object(self.orch.provider_by_name["gitee-ai"], "fetch_manifest", side_effect=mock_empty_fetch),
            patch.object(self.orch.provider_by_name["modelers"], "fetch_manifest", side_effect=mock_empty_fetch),
        ):
            task = self.repo.create_task("Qwen/Qwen2.5-Test-7B")
            await self.orch._execute_task(task["task_id"])

            done = self.repo.get_task(task["task_id"])
            assert done is not None
            self.assertEqual(done["status"], "COMPLETED_LOCAL")
            # Zero VPN bytes used!
            self.assertEqual(done["vpn_bytes_used"], 0)
            self.assertGreater(done["direct_bytes_used"], 0)

            # Verify shard 1 seamlessly combined ModelScope chunk 0 + HF-Mirror remaining chunks!
            shard1_row = next(f for f in done["files"] if f["rel_path"] == "model-00001-of-00002.safetensors")
            self.assertIn("modelscope", shard1_row["source_used"])
            self.assertIn("hf-mirror", shard1_row["source_used"])
            self.assertEqual(shard1_row["verified_sha256"], hashlib.sha256(self.shard1_bytes).hexdigest())
            self.assertEqual(shard1_row["header_check_ok"], 1)

            # Verify extracted config.json + safetensors metadata & Ledger staging record
            self.assertEqual(done["model_metadata"]["model_type"], "qwen2")
            self.assertEqual(done["model_metadata"]["num_hidden_layers"], 28)
            self.assertIn("BF16", done["model_metadata"]["tensor_dtypes"])
            staged = self.ledger.get_staging_records()
            self.assertEqual(len(staged), 1)
            self.assertEqual(staged[0]["repo_id"], "Qwen/Qwen2.5-Test-7B")

    async def test_corrupted_byte_and_truncated_safetensors_detection(self) -> None:
        good_path = self.root / "good.safetensors"
        good_path.write_bytes(self.shard1_bytes)
        good_sha = hashlib.sha256(self.shard1_bytes).hexdigest()

        rep_ok = await verify_single_downloaded_file(good_path, "good.safetensors", len(self.shard1_bytes), good_sha)
        self.assertTrue(rep_ok.ok)

        # Tamper 1 byte -> Layer 2 SHA-256 must fail
        tampered = bytearray(self.shard1_bytes)
        tampered[-5] ^= 0xFF
        bad_sha_path = self.root / "bad_sha.safetensors"
        bad_sha_path.write_bytes(bytes(tampered))
        rep_bad_sha = await verify_single_downloaded_file(bad_sha_path, "bad_sha.safetensors", len(tampered), good_sha)
        self.assertFalse(rep_bad_sha.ok)
        self.assertIn("SHA-256", rep_bad_sha.error)

        # Truncate 4 bytes without expected_sha256 -> Layer 3 Safetensors Header offset boundary check must fail!
        trunc_bytes = self.shard1_bytes[:-4]
        trunc_path = self.root / "trunc.safetensors"
        trunc_path.write_bytes(trunc_bytes)
        rep_trunc = await verify_single_downloaded_file(trunc_path, "trunc.safetensors", len(trunc_bytes), "")
        self.assertFalse(rep_trunc.ok)
        self.assertIn("越界", rep_trunc.error)

    async def test_hard_vpn_gate_zero_leak_before_approval_and_delta_resume_after(self) -> None:
        # Unapproved VPN client creation MUST throw VpnGateLockedError immediately
        with self.assertRaises(VpnGateLockedError):
            self.net_mgr.create_vpn_client(vpn_ctx=None)

        self.block_domestic_shard2 = True
        ms_manifest = self._build_manifest("modelscope", "ms")
        hfm_manifest = self._build_manifest("hf-mirror", "hfm")

        async def mock_ms_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> RepoManifest:
            return ms_manifest

        async def mock_hfm_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> RepoManifest:
            return hfm_manifest

        async def mock_empty_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> None:
            return None

        with (
            patch.object(self.orch.provider_by_name["modelscope"], "fetch_manifest", side_effect=mock_ms_fetch),
            patch.object(self.orch.provider_by_name["hf-mirror"], "fetch_manifest", side_effect=mock_hfm_fetch),
            patch.object(self.orch.provider_by_name["gitee-ai"], "fetch_manifest", side_effect=mock_empty_fetch),
            patch.object(self.orch.provider_by_name["modelers"], "fetch_manifest", side_effect=mock_empty_fetch),
            patch.object(
                self.orch.hf_official,
                "build_download_url",
                side_effect=lambda repo_id, rev, rpath: f"{self.base_url}/hfo/{rpath}",
            ),
        ):
            task = self.repo.create_task("Qwen/Qwen2.5-Test-7B")
            tid = task["task_id"]
            await self.orch._execute_task(tid)

            # Must halt at WAITING_VPN_APPROVAL with 0 VPN bytes consumed, while shard1 is ALREADY downloaded via Direct!
            paused = self.repo.get_task(tid)
            assert paused is not None
            self.assertEqual(paused["status"], "WAITING_VPN_APPROVAL")
            self.assertEqual(paused["vpn_bytes_used"], 0)
            self.assertGreater(paused["direct_bytes_used"], len(self.shard1_bytes))

            approvals = self.repo.list_pending_vpn_approvals()
            self.assertEqual(len(approvals), 1)
            # Only shard 2's byte size is requested over VPN, NOT shard 1!
            self.assertEqual(approvals[0]["requested_vpn_bytes"], len(self.shard2_bytes))

            # User explicitly approves VPN ticket
            self.repo.decide_vpn_approval(approvals[0]["approval_id"], decision="APPROVE", approved_max_bytes=512 * 1024)
            await self.orch._execute_task(tid)

            completed = self.repo.get_task(tid)
            assert completed is not None
            self.assertEqual(completed["status"], "COMPLETED_LOCAL")
            self.assertEqual(completed["vpn_bytes_used"], len(self.shard2_bytes))

    async def test_transient_hfmirror_drops_self_heal_via_4_retries_without_vpn_popup(self) -> None:
        # Simulate 3 consecutive transient 503 drops on hf-mirror shard 2 (within max_chunk_retries=4)
        self.hfm_transient_failures_left = 3
        hfm_manifest = self._build_manifest("hf-mirror", "hfm")

        async def mock_hfm_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> RepoManifest:
            return hfm_manifest

        async def mock_empty_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> None:
            return None

        with (
            patch.object(self.orch.provider_by_name["modelscope"], "fetch_manifest", side_effect=mock_empty_fetch),
            patch.object(self.orch.provider_by_name["hf-mirror"], "fetch_manifest", side_effect=mock_hfm_fetch),
            patch.object(self.orch.provider_by_name["gitee-ai"], "fetch_manifest", side_effect=mock_empty_fetch),
            patch.object(self.orch.provider_by_name["modelers"], "fetch_manifest", side_effect=mock_empty_fetch),
        ):
            task = self.repo.create_task("Qwen/Qwen2.5-Test-7B")
            await self.orch._execute_task(task["task_id"])

            done = self.repo.get_task(task["task_id"])
            assert done is not None
            self.assertEqual(done["status"], "COMPLETED_LOCAL")
            self.assertEqual(done["vpn_bytes_used"], 0)
            self.assertEqual(len(self.repo.list_pending_vpn_approvals()), 0)
            self.assertEqual(self.hfm_transient_failures_left, 0)

    async def test_multi_round_domestic_manifest_cooldown_retry_prevents_false_vpn_popup(self) -> None:
        hfm_manifest = self._build_manifest("hf-mirror", "hfm")
        manifest_calls = 0

        async def flaky_hfm_manifest(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> RepoManifest:
            nonlocal manifest_calls
            manifest_calls += 1
            if manifest_calls <= 2:
                raise ProviderTransientError("hf-mirror 清单接口限流 HTTP 429")
            return hfm_manifest

        async def mock_empty_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> None:
            return None

        with (
            patch.object(self.orch.provider_by_name["modelscope"], "fetch_manifest", side_effect=mock_empty_fetch),
            patch.object(self.orch.provider_by_name["hf-mirror"], "fetch_manifest", side_effect=flaky_hfm_manifest),
            patch.object(self.orch.provider_by_name["gitee-ai"], "fetch_manifest", side_effect=mock_empty_fetch),
            patch.object(self.orch.provider_by_name["modelers"], "fetch_manifest", side_effect=mock_empty_fetch),
        ):
            task = self.repo.create_task("Qwen/Qwen2.5-Test-7B")
            await self.orch._execute_task(task["task_id"])

            done = self.repo.get_task(task["task_id"])
            assert done is not None
            self.assertEqual(done["status"], "COMPLETED_LOCAL")
            self.assertEqual(manifest_calls, 3)
            self.assertEqual(done["vpn_bytes_used"], 0)
            self.assertEqual(len(self.repo.list_pending_vpn_approvals()), 0)

    async def test_gated_auto_bypass_to_modelscope_and_explicit_source_switch(self) -> None:
        # Make ModelScope healthy while HF-Mirror returns HTTP 401 (Gated without HF_TOKEN)
        self.fail_ms_after_offset = 10_000_000
        self.hfm_gated_401 = True
        self.extra_hfm_blobs = {
            "README.md": b"# HF Gated README",
            ".gitattributes": b"*.safetensors filter=lfs\n",
        }
        self.extra_ms_blobs = {
            "README.md": b"# ModelScope LLM-Research Mirrored README (different size & hash!)",
        }

        hfm_gated = self._build_manifest("hf-mirror", "hfm")
        hfm_gated.repo_id = "meta-llama/Llama-Test-1B"
        hfm_gated.provider_repo_id = "meta-llama/Llama-Test-1B"
        hfm_gated.gated = True
        for name, blob in self.extra_hfm_blobs.items():
            hfm_gated.files.append(
                RemoteFileEntry(
                    rel_path=name,
                    size=len(blob),
                    sha256=hashlib.sha256(blob).hexdigest(),
                    download_url=f"{self.base_url}/hfm/{name}",
                    provider="hf-mirror",
                )
            )

        ms_ungated = self._build_manifest("modelscope", "ms")
        ms_ungated.repo_id = "meta-llama/Llama-Test-1B"
        ms_ungated.provider_repo_id = "LLM-Research/Llama-Test-1B"
        ms_ungated.commit_sha = "ms99887766554433221100ffeeddccbbaa998877"
        ms_ungated.gated = False
        ms_ungated.files.append(
            RemoteFileEntry(
                rel_path="README.md",
                size=len(self.extra_ms_blobs["README.md"]),
                sha256="",  # ModelScope often omits sha256 on plain non-LFS README.md
                download_url=f"{self.base_url}/ms/README.md",
                provider="modelscope",
            )
        )

        async def mock_ms_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> RepoManifest:
            return ms_ungated

        async def mock_hfm_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> RepoManifest:
            return hfm_gated

        async def mock_empty_fetch(client: Any, repo_id: str, revision: str = "main", hf_token: str = "") -> None:
            return None

        with (
            patch.object(self.orch.provider_by_name["modelscope"], "fetch_manifest", side_effect=mock_ms_fetch),
            patch.object(self.orch.provider_by_name["hf-mirror"], "fetch_manifest", side_effect=mock_hfm_fetch),
            patch.object(self.orch.provider_by_name["gitee-ai"], "fetch_manifest", side_effect=mock_empty_fetch),
            patch.object(self.orch.provider_by_name["modelers"], "fetch_manifest", side_effect=mock_empty_fetch),
        ):
            # 1. Auto inspect detects Gated + no HF_TOKEN -> auto-switches anchor to ModelScope!
            insp = await self.orch.inspect_repository_domestic("meta-llama/Llama-Test-1B")
            self.assertEqual(insp["anchor_provider"], "modelscope")
            self.assertEqual(insp["anchor_provider_repo_id"], "LLM-Research/Llama-Test-1B")
            self.assertEqual(insp["anchor_reason"], "auto_bypass_gated")

            # 2. Auto task downloads 100% from ModelScope without hitting HF 401 or VPN gate!
            t_auto = self.repo.create_task("meta-llama/Llama-Test-1B", preferred_provider="auto")
            await self.orch._execute_task(t_auto["task_id"])
            done_auto = self.repo.get_task(t_auto["task_id"])
            assert done_auto is not None
            self.assertEqual(done_auto["status"], "COMPLETED_LOCAL")
            self.assertEqual(done_auto["vpn_bytes_used"], 0)
            self.assertEqual(len(self.repo.list_pending_vpn_approvals()), 0)

            # 3. Dynamic source switch: if user explicitly forced hf-mirror first (which failed 401 -> WAITING_VPN_APPROVAL),
            #    then switched source to modelscope via request_switch_provider, it cancels VPN gate, prunes HF-only
            #    .gitattributes orphan, re-anchors README.md size to ModelScope, and completes 100% locally!
            t_sw = self.repo.create_task("meta-llama/Llama-Test-1B-Switch", preferred_provider="hf-mirror")
            await self.orch._execute_task(t_sw["task_id"])
            stuck = self.repo.get_task(t_sw["task_id"])
            assert stuck is not None
            self.assertEqual(stuck["status"], "WAITING_VPN_APPROVAL")
            self.assertEqual(len(self.repo.list_pending_vpn_approvals()), 1)

            self.orch.request_switch_provider(t_sw["task_id"], "modelscope")
            self.assertEqual(len(self.repo.list_pending_vpn_approvals()), 0)
            await self.orch._execute_task(t_sw["task_id"])
            done_sw = self.repo.get_task(t_sw["task_id"])
            assert done_sw is not None
            self.assertEqual(done_sw["status"], "COMPLETED_LOCAL")
            self.assertEqual(done_sw["vpn_bytes_used"], 0)


if __name__ == "__main__":
    unittest.main()
