"""Staging disk capacity monitor & Win32 external USB drive detector (with Volume Serial tracking)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from backend.db.repository import StateRepository

DRIVE_REMOVABLE = 2
DRIVE_FIXED = 3


class DiskSpaceInsufficientError(RuntimeError):
    """Raised when downloading would breach the local D: drive safety watermark."""


@dataclass
class VolumeInfo:
    drive_root: str           # e.g. 'G:\\'
    volume_label: str         # e.g. 'Elements' or 'ModelVault'
    volume_serial: str        # e.g. '8A3F-19C2' (survives E:/F:/G: drive letter shifts)
    filesystem: str           # e.g. 'NTFS' or 'exFAT'
    drive_type: str           # 'REMOVABLE' | 'EXTERNAL_OR_SECONDARY'
    total_bytes: int
    free_bytes: int
    used_bytes: int
    is_staging_drive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_win32_volume_metadata(drive_root: str) -> tuple[str, str, str]:
    """Calls Kernel32 GetVolumeInformationW to read Volume Label, Serial Number, and Filesystem."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    vol_name_buf = ctypes.create_unicode_buffer(261)
    fs_name_buf = ctypes.create_unicode_buffer(261)
    serial_num = wintypes.DWORD(0)
    max_comp_len = wintypes.DWORD(0)
    fs_flags = wintypes.DWORD(0)

    ok = kernel32.GetVolumeInformationW(
        ctypes.c_wchar_p(drive_root),
        vol_name_buf,
        ctypes.sizeof(vol_name_buf) // ctypes.sizeof(ctypes.c_wchar),
        ctypes.byref(serial_num),
        ctypes.byref(max_comp_len),
        ctypes.byref(fs_flags),
        fs_name_buf,
        ctypes.sizeof(fs_name_buf) // ctypes.sizeof(ctypes.c_wchar),
    )
    if not ok:
        return ("", "", "")
    val = int(serial_num.value)
    serial_hex = f"{(val >> 16) & 0xFFFF:04X}-{val & 0xFFFF:04X}"
    return (vol_name_buf.value or "", serial_hex, fs_name_buf.value or "")


def compute_directory_bytes(dir_path: Path) -> int:
    if not dir_path.exists():
        return 0
    total = 0
    try:
        for root, _, files in os.walk(dir_path):
            for fname in files:
                try:
                    total += (Path(root) / fname).stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


class DiskWatcher:
    """Monitors local D:\新建文件夹 staging vault and enumerates candidate external drives."""

    def __init__(self, repo: StateRepository) -> None:
        self.repo = repo

    def get_staging_status(self) -> dict[str, Any]:
        settings = self.repo.get_settings()
        staging_dir = Path(settings.get("staging_dir") or r"D:\新建文件夹")
        reserve_gb = float(settings.get("disk_reserve_gb") or "20.0")
        reserve_bytes = int(reserve_gb * (1024**3))

        probe_target = staging_dir if staging_dir.exists() else Path(staging_dir.anchor or "D:\\")
        try:
            usage = shutil.disk_usage(probe_target)
            total_b, used_b, free_b = int(usage.total), int(usage.used), int(usage.free)
        except OSError:
            total_b, used_b, free_b = 0, 0, 0

        vault_bytes = compute_directory_bytes(staging_dir) if staging_dir.exists() else 0
        usable_after_reserve = max(0, free_b - reserve_bytes)

        return {
            "staging_dir": str(staging_dir),
            "staging_exists": staging_dir.exists(),
            "drive_anchor": staging_dir.anchor,
            "drive_total_bytes": total_b,
            "drive_used_bytes": used_b,
            "drive_free_bytes": free_b,
            "vault_models_bytes": vault_bytes,
            "reserve_bytes": reserve_bytes,
            "reserve_gb": reserve_gb,
            "usable_for_download_bytes": usable_after_reserve,
        }

    def assert_staging_space_sufficient(self, staging_dir: Path, required_bytes: int) -> None:
        settings = self.repo.get_settings()
        reserve_gb = float(settings.get("disk_reserve_gb") or "20.0")
        reserve_bytes = int(reserve_gb * (1024**3))

        staging_dir.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(staging_dir)
        free_b = int(usage.free)
        if free_b - required_bytes < reserve_bytes:
            need_gb = required_bytes / (1024**3)
            free_gb = free_b / (1024**3)
            raise DiskSpaceInsufficientError(
                f"本地暂存盘 ({staging_dir.anchor}) 可用空间不足保护阈值：当前剩余 {free_gb:.2f} GB，"
                f"本次任务仍需 {need_gb:.2f} GB，低于设定的 {reserve_gb:.1f} GB 安全水位线！"
                f"请先接入外接移动硬盘转存已下载模型释放空间，或在设置中调整保留水位。"
            )

    def list_candidate_target_drives(self) -> list[dict[str, Any]]:
        """Lists mounted external USB drives and non-system secondary drives."""
        settings = self.repo.get_settings()
        staging_anchor = Path(settings.get("staging_dir") or r"D:\新建文件夹").anchor.upper()
        system_drive = (os.environ.get("SystemDrive", "C:") + "\\").upper()

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        bitmask = int(kernel32.GetLogicalDrives())
        volumes: list[VolumeInfo] = []

        for i in range(26):
            if not (bitmask & (1 << i)):
                continue
            root = f"{chr(65 + i)}:\\"
            dtype = int(kernel32.GetDriveTypeW(ctypes.c_wchar_p(root)))
            if dtype not in (DRIVE_REMOVABLE, DRIVE_FIXED):
                continue
            if root.upper() == system_drive:
                continue  # Never suggest offloading large model weights onto C:\ system drive

            try:
                usage = shutil.disk_usage(root)
            except OSError:
                continue

            label, serial, fs = get_win32_volume_metadata(root)
            is_staging = root.upper() == staging_anchor
            volumes.append(
                VolumeInfo(
                    drive_root=root,
                    volume_label=label or ("本地暂存盘" if is_staging else "外接/扩展存储卷"),
                    volume_serial=serial,
                    filesystem=fs,
                    drive_type="REMOVABLE" if dtype == DRIVE_REMOVABLE else "EXTERNAL_OR_SECONDARY",
                    total_bytes=int(usage.total),
                    free_bytes=int(usage.free),
                    used_bytes=int(usage.used),
                    is_staging_drive=is_staging,
                )
            )

        # Put non-staging drives (external USB HDD/SSD) first, then removable first
        volumes.sort(key=lambda v: (v.is_staging_drive, 0 if v.drive_type == "REMOVABLE" else 1, v.drive_root))
        return [v.to_dict() for v in volumes]
