"""Safe External Hard Drive Offload Engine (Resumable Copy + Mandatory Destination SHA-256 Verify).

Guarantees zero data loss when moving models from laptop `D:\\新建文件夹` to an external drive:
  - Streams each file in 8MB blocks to `<dest>.copying` with fsync
  - Independently re-reads `<dest>.copying` from the external drive to compute physical SHA-256
  - Compares destination SHA-256 against verified source SHA-256
  - In `MOVE` mode, local `D:\\新建文件夹` files are ONLY deleted AFTER 100% of files pass target SHA-256 verification.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.db.repository import StateRepository
from backend.downloader.orchestrator import os_replace_with_retry
from backend.downloader.verifier import compute_file_sha256_sync
from backend.ledger.adapter_base import LedgerAdapter, StorageLocation
from backend.storage.disk_watcher import get_win32_volume_metadata


class ExternalOffloadError(RuntimeError):
    """Raised when external drive copy or post-copy SHA-256 verification fails."""


class ExternalOffloadService:
    """Manages background copy/move jobs from D:\新建文件夹 to external USB drives."""

    def __init__(self, repo: StateRepository, ledger: LedgerAdapter) -> None:
        self.repo = repo
        self.ledger = ledger
        self._active_jobs: dict[str, asyncio.Task[None]] = {}

    async def start_offload(
        self,
        task_id: str,
        target_base_dir: str,
        mode: str = "MOVE",
    ) -> dict[str, Any]:
        """Starts an async COPY or MOVE offload job for a completed local model."""
        mode = mode.upper().strip()
        if mode not in ("COPY", "MOVE"):
            raise ValueError("mode 必须为 COPY（备份保留本地）或 MOVE（核验后释放本地空间）")

        task = self.repo.get_task(task_id)
        if not task:
            raise ValueError(f"未找到任务 {task_id}")
        if task["status"] != "COMPLETED_LOCAL":
            raise ValueError(f"仅状态为已落盘本地的模型可发起转存（当前状态：{task['status']}）")

        src_dir = Path(task["local_path"])
        if not src_dir.exists():
            raise ExternalOffloadError(f"本地源目录不存在：{src_dir}")

        dst_base = Path(target_base_dir.strip())
        if not dst_base.anchor or not Path(dst_base.anchor).exists():
            raise ExternalOffloadError(f"目标盘符未接入或不可访问：{dst_base}")

        # Preserve <Org>--<Repo>/<short_sha> structure on external drive
        rel_tail = Path(src_dir.parent.name) / src_dir.name
        dst_model_dir = dst_base / rel_tail

        if dst_model_dir.resolve() == src_dir.resolve():
            raise ExternalOffloadError("目标转存路径不能与当前本地源目录相同！")

        # Gather all physical files inside src_dir (including model_receipt.json)
        src_files: list[tuple[Path, str, int, str]] = []
        known_hashes = {
            f["rel_path"].replace("\\", "/"): (f.get("verified_sha256") or "")
            for f in (task.get("files") or [])
        }
        for root, _, fnames in os.walk(src_dir):
            for fname in fnames:
                if fname.endswith((".part", ".copying")):
                    continue
                fpath = Path(root) / fname
                rpath = fpath.relative_to(src_dir).as_posix()
                fsize = fpath.stat().st_size
                src_files.append((fpath, rpath, fsize, known_hashes.get(rpath, "")))

        if not src_files:
            raise ExternalOffloadError(f"本地模型目录为空：{src_dir}")

        total_bytes = sum(x[2] for x in src_files)
        usage = shutil.disk_usage(Path(dst_base.anchor))
        if int(usage.free) < total_bytes + 64 * 1024 * 1024:
            raise ExternalOffloadError(
                f"外接目标盘 ({dst_base.anchor}) 剩余空间不足：需要 {total_bytes / (1024**3):.2f} GB，仅剩 {usage.free / (1024**3):.2f} GB"
            )

        vol_label, vol_serial, _ = get_win32_volume_metadata(dst_base.anchor)
        job = self.repo.create_offload_job(
            task_id=task_id,
            mode=mode,
            target_drive_root=dst_base.anchor,
            target_dir=str(dst_model_dir),
            volume_label=vol_label,
            volume_serial=vol_serial,
            total_bytes=total_bytes,
            total_files=len(src_files),
        )
        job_id = job["job_id"]
        self.repo.add_event(
            task_id,
            f"开始向外接盘 [{dst_base.anchor} {vol_label} #{vol_serial}] 执行 {'迁移并释放本地空间' if mode == 'MOVE' else '备份拷贝'} -> {dst_model_dir}",
            level="INFO",
            source="offload",
        )

        bg = asyncio.create_task(
            self._run_offload_job(
                job_id=job_id,
                task_id=task_id,
                repo_id=task["repo_id"],
                commit_sha=task["locked_commit_sha"] or task["revision"],
                mode=mode,
                src_dir=src_dir,
                dst_dir=dst_model_dir,
                vol_label=vol_label,
                vol_serial=vol_serial,
                src_files=src_files,
            )
        )
        self._active_jobs[job_id] = bg
        return job

    async def _run_offload_job(
        self,
        *,
        job_id: str,
        task_id: str,
        repo_id: str,
        commit_sha: str,
        mode: str,
        src_dir: Path,
        dst_dir: Path,
        vol_label: str,
        vol_serial: str,
        src_files: list[tuple[Path, str, int, str]],
    ) -> None:
        copied_so_far = 0
        verified_count = 0
        try:
            for src_file, rel_path, expected_size, known_sha in src_files:
                dst_file = dst_dir / Path(*rel_path.split("/"))
                dst_file.parent.mkdir(parents=True, exist_ok=True)

                # Determine authoritative source SHA-256 (compute if not cached, e.g. model_receipt.json)
                if known_sha and len(known_sha) == 64:
                    expected_sha = known_sha.lower()
                else:
                    _, expected_sha = await asyncio.to_thread(compute_file_sha256_sync, src_file)

                # Resumable skip: if dst_file already exists from an interrupted USB session and matches size + SHA-256
                if dst_file.exists() and dst_file.stat().st_size == expected_size:
                    _, existing_dst_sha = await asyncio.to_thread(compute_file_sha256_sync, dst_file)
                    if existing_dst_sha == expected_sha:
                        copied_so_far += expected_size
                        verified_count += 1
                        self.repo.update_offload_job(
                            job_id,
                            copied_bytes=copied_so_far,
                            verified_files=verified_count,
                        )
                        continue

                temp_dst = dst_file.with_name(dst_file.name + ".copying")

                def _copy_and_fsync(sp: Path, dp: Path) -> int:
                    written = 0
                    with sp.open("rb") as rf, dp.open("wb") as wf:
                        while True:
                            buf = rf.read(8 * 1024 * 1024)
                            if not buf:
                                break
                            wf.write(buf)
                            written += len(buf)
                        wf.flush()
                        os.fsync(wf.fileno())
                    return written

                written_bytes = await asyncio.to_thread(_copy_and_fsync, src_file, temp_dst)
                if written_bytes != expected_size:
                    temp_dst.unlink(missing_ok=True)
                    raise ExternalOffloadError(
                        f"外接盘写入字节数不完整 ({rel_path})：{written_bytes} != {expected_size}"
                    )

                # Mandatory independent re-read from external drive to verify physical SHA-256!
                dst_size, dst_sha = await asyncio.to_thread(compute_file_sha256_sync, temp_dst)
                if dst_size != expected_size or dst_sha != expected_sha:
                    temp_dst.unlink(missing_ok=True)
                    raise ExternalOffloadError(
                        f"外接盘二次 SHA-256 核验未通过 ({rel_path})：目标盘 {dst_sha[:12]}... != 原值 {expected_sha[:12]}...，已拒绝删除本地源！"
                    )

                await asyncio.to_thread(os_replace_with_retry, temp_dst, dst_file)
                copied_so_far += written_bytes
                verified_count += 1
                self.repo.update_offload_job(
                    job_id,
                    copied_bytes=copied_so_far,
                    verified_files=verified_count,
                )

            # ALL files 100% verified on external drive!
            if mode == "MOVE":
                await asyncio.to_thread(self._safe_remove_local_dir, src_dir)
                self.repo.update_task_fields(
                    task_id,
                    status="ARCHIVED_EXTERNAL",
                    external_path=str(dst_dir),
                    external_volume_label=vol_label,
                    external_volume_serial=vol_serial,
                )
                self.repo.add_event(
                    task_id,
                    f"外接盘全部 {verified_count} 个文件二次 SHA-256 校验 100% 通过！已安全释放本地目录 {src_dir}",
                    level="INFO",
                    source="offload",
                )
            else:
                self.repo.update_task_fields(
                    task_id,
                    external_path=str(dst_dir),
                    external_volume_label=vol_label,
                    external_volume_serial=vol_serial,
                )
                self.repo.add_event(
                    task_id,
                    f"外接盘备份拷贝及全部 {verified_count} 个文件二次 SHA-256 校验通过（本地副本亦保留）：{dst_dir}",
                    level="INFO",
                    source="offload",
                )

            self.repo.update_offload_job(
                job_id,
                status="COMPLETED",
                completed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )

            await asyncio.to_thread(
                self.ledger.on_model_relocated,
                repo_id,
                commit_sha,
                StorageLocation(
                    mode=mode,
                    local_path="" if mode == "MOVE" else str(src_dir),
                    external_path=str(dst_dir),
                    volume_label=vol_label,
                    volume_serial=vol_serial,
                ),
            )
        except Exception as exc:
            self.repo.update_offload_job(
                job_id,
                status="FAILED",
                error_message=str(exc),
                completed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )
            self.repo.add_event(
                task_id,
                f"外接盘转存中止（本地源文件完好未删）：{exc}",
                level="ERROR",
                source="offload",
            )
        finally:
            self._active_jobs.pop(job_id, None)

    @staticmethod
    def _safe_remove_local_dir(src_dir: Path) -> None:
        shutil.rmtree(src_dir)
        # If parent <Org>--<Repo> folder is now empty, remove empty shell neatly
        parent = src_dir.parent
        try:
            if parent.exists() and not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            pass
