"""Abstract Master Ledger Adapter protocol.

Per user instruction ("写入主账后续再详细对齐"), external master ledger schema is NOT hardcoded here.
Instead, every verified download and external-drive migration emits a complete structured record
to this pluggable interface so connecting to the user's canonical master ledger later requires
only implementing a single subclass.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RegisteredModelHint:
    repo_id: str
    display_name: str = ""
    tags: list[str] = field(default_factory=list)


@dataclass
class VerifiedModelRecord:
    task_id: str
    repo_id: str
    commit_sha: str
    manifest_sha256: str
    total_bytes: int
    local_path: str
    direct_bytes_used: int
    vpn_bytes_used: int
    metadata: dict[str, Any] = field(default_factory=dict)
    files: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StorageLocation:
    mode: str                 # 'COPY' | 'MOVE'
    local_path: str
    external_path: str
    volume_label: str
    volume_serial: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LedgerAdapter(ABC):
    """Extension hook for synchronizing verified model assets with an external Master Ledger."""

    adapter_name: str = "abstract"

    @abstractmethod
    def find_registered_models(self, query: str) -> list[RegisteredModelHint]:
        """Optional lookup hook to match pre-registered models in the master ledger."""

    @abstractmethod
    def on_model_verified(self, record: VerifiedModelRecord) -> None:
        """Invoked atomically once a model passes 3-layer verification in D:\新建文件夹."""

    @abstractmethod
    def on_model_relocated(self, repo_id: str, revision: str, new_location: StorageLocation) -> None:
        """Invoked once a model is copied or moved onto an external USB hard drive."""

    @abstractmethod
    def get_staging_records(self) -> list[dict[str, Any]]:
        """Returns staged ledger records awaiting or reflecting master ledger sync."""
