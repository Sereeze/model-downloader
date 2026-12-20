"""Configuration management for model_downloader subproject."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SUBPROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = SUBPROJECT_ROOT / "data"
WEB_DIR = SUBPROJECT_ROOT / "web"


@dataclass
class AppConfig:
    """Runtime settings isolated strictly within model_downloader/."""

    host: str = field(default_factory=lambda: os.environ.get("MD_HOST", "127.0.0.1"))
    # Avoid 18765 used by the existing model library service
    port: int = field(default_factory=lambda: int(os.environ.get("MD_PORT", "18770")))
    state_db_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("MD_STATE_DB", str(DATA_DIR / "downloader_state.sqlite3"))
        )
    )
    default_staging_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("MD_STAGING_DIR", r"D:\新建文件夹")
        )
    )
    disk_reserve_gb: float = 20.0
    chunk_size_bytes: int = 8 * 1024 * 1024   # 8 MB logical HTTP Range chunks for fast checkpointing & high parallelism
    max_chunk_retries: int = 4                # Auto-retry each transient chunk drop 4 times
    retry_backoff_base: float = 0.8           # Exponential backoff base seconds (0.8s -> 1.6s -> 3.2s -> 6.4s)
    domestic_auto_retry_rounds: int = 5       # Full domestic cycle auto-retry rounds before asking user for VPN
    domestic_round_backoff_base: float = 4.0  # Inter-round cooldown seconds (4s -> 8s -> 16s -> 32s -> 45s)
    max_concurrent_tasks: int = 2             # Number of models allowed to download concurrently
    parallel_files_per_task: int = 3          # Download up to 3 shard files of the same model concurrently
    default_file_policy: str = "all"          # 'all' = download 100% of repo files; 'dedup_weights' = skip true twin legacy weights
    max_direct_concurrency: int = 8           # 8 Range streams per shard (breaks hf-mirror ~350KB/s per-connection cap)
    max_vpn_concurrency: int = 2
    vpn_daily_limit_mb: int = 5120  # Default 5 GB daily hard circuit breaker
    domestic_dns_servers: tuple[str, ...] = ("223.5.5.5", "119.29.29.29", "180.76.76.76")
    hf_token: str = field(default_factory=lambda: os.environ.get("HF_TOKEN", ""))

    def ensure_dirs(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.state_db_path.parent.mkdir(parents=True, exist_ok=True)
