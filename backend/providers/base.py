"""Unified provider interfaces and data structures for open-source model hubs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx


class ProviderTransientError(RuntimeError):
    """Raised when a domestic provider fails due to temporary timeout, 429 rate-limit, or 5xx error."""


class ProviderGatedError(PermissionError):
    """Raised when a repository requires authentication/agreement (HTTP 401/403)."""


@dataclass
class RemoteFileEntry:
    rel_path: str
    size: int
    sha256: str = ""          # 64-char hex Git-LFS SHA-256 when available
    blob_id: str = ""         # Git blob oid / ETag fallback
    is_lfs: bool = False
    download_url: str = ""
    provider: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepoManifest:
    repo_id: str
    provider_repo_id: str     # e.g., mapped LLM-Research/... on ModelScope
    provider: str
    revision: str
    commit_sha: str
    files: list[RemoteFileEntry] = field(default_factory=list)
    gated: bool = False
    private: bool = False
    license_name: str = ""
    pipeline_tag: str = ""
    tags: list[str] = field(default_factory=list)
    raw_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["files"] = [f.to_dict() for f in self.files]
        return d


@dataclass
class SearchCandidate:
    repo_id: str
    display_name: str
    author: str
    downloads: int = 0
    likes: int = 0
    pipeline_tag: str = ""
    tags: list[str] = field(default_factory=list)
    gated: bool = False
    updated_at: str = ""
    source_provider: str = ""
    provider_repo_map: dict[str, str] = field(default_factory=dict)
    available_sources: list[str] = field(default_factory=list)
    match_score: float = 0.0
    local_status: str = ""
    local_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SourceProvider(ABC):
    """Abstract base for domestic and official model hub providers."""

    name: str = "base"
    display_label: str = "Base"
    is_domestic_direct: bool = True
    tier_order: int = 10

    @abstractmethod
    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        limit: int = 15,
        hf_token: str = "",
    ) -> list[SearchCandidate]:
        """Searches models matching query without using any LLM."""

    @abstractmethod
    async def fetch_manifest(
        self,
        client: httpx.AsyncClient,
        repo_id: str,
        revision: str = "main",
        hf_token: str = "",
    ) -> RepoManifest | None:
        """Resolves locked commit SHA and file tree with sizes & LFS SHA-256."""

    @abstractmethod
    def build_download_url(
        self,
        provider_repo_id: str,
        commit_sha_or_rev: str,
        rel_path: str,
    ) -> str:
        """Constructs HTTP Range-capable file download URL."""
