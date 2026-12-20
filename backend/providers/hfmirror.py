"""Tier 2 Domestic Provider (and Tier 3 Official Base): HF-Mirror & Hugging Face Hub."""

from __future__ import annotations

import asyncio
import urllib.parse
from typing import Any

import httpx

from backend.providers.base import (
    ProviderGatedError,
    ProviderTransientError,
    RemoteFileEntry,
    RepoManifest,
    SearchCandidate,
    SourceProvider,
)

TRANSIENT_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}


class _HuggingFaceCompatibleProvider(SourceProvider):
    """Shared implementation for Hugging Face Hub REST API compatible endpoints."""

    BASE_URL: str = "https://hf-mirror.com"

    @staticmethod
    def _auth_headers(hf_token: str) -> dict[str, str]:
        tok = (hf_token or "").strip()
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        limit: int = 15,
        hf_token: str = "",
    ) -> list[SearchCandidate]:
        q = query.strip()
        if not q:
            return []
        try:
            resp = await client.get(
                f"{self.BASE_URL}/api/models",
                params={"search": q, "limit": min(limit, 25), "sort": "downloads", "direction": "-1"},
                headers=self._auth_headers(hf_token),
                timeout=7.0,
            )
            if resp.status_code != 200:
                return []
            items = resp.json()
            if not isinstance(items, list):
                return []
            results: list[SearchCandidate] = []
            for m in items:
                repo_id = str(m.get("id") or m.get("modelId") or "").strip()
                if not repo_id:
                    continue
                author = repo_id.split("/")[0] if "/" in repo_id else str(m.get("author") or "")
                results.append(
                    SearchCandidate(
                        repo_id=repo_id,
                        display_name=repo_id,
                        author=author,
                        downloads=int(m.get("downloads") or 0),
                        likes=int(m.get("likes") or 0),
                        pipeline_tag=str(m.get("pipeline_tag") or ""),
                        tags=[str(t) for t in (m.get("tags") or [])[:10]],
                        gated=bool(m.get("gated")),
                        updated_at=str(m.get("lastModified") or ""),
                        source_provider=self.name,
                        provider_repo_map={self.name: repo_id},
                        available_sources=[self.name],
                    )
                )
            return results
        except Exception:
            return []

    async def fetch_manifest(
        self,
        client: httpx.AsyncClient,
        repo_id: str,
        revision: str = "main",
        hf_token: str = "",
        max_retries: int = 3,
        backoff_base: float = 1.2,
    ) -> RepoManifest | None:
        rev = (revision or "main").strip()
        headers = self._auth_headers(hf_token)
        quoted_repo = "/".join(urllib.parse.quote(p, safe="") for p in repo_id.strip("/").split("/"))

        last_transient: str = ""
        for attempt in range(max_retries + 1):
            try:
                info_resp = await client.get(
                    f"{self.BASE_URL}/api/models/{quoted_repo}/revision/{urllib.parse.quote(rev, safe='')}",
                    headers=headers,
                    timeout=12.0,
                )
                if info_resp.status_code == 404:
                    return None
                if info_resp.status_code in (401, 403):
                    raise ProviderGatedError(
                        f"{self.name} 返回 HTTP {info_resp.status_code}（Gated 受限模型，需配置已授权的 HF_TOKEN）"
                    )
                if info_resp.status_code in TRANSIENT_HTTP_CODES or info_resp.status_code != 200:
                    last_transient = f"revision API HTTP {info_resp.status_code}"
                    if attempt < max_retries:
                        await asyncio.sleep(backoff_base * (2 ** attempt))
                        continue
                    raise ProviderTransientError(f"{self.name} 清单接口限流或拥塞 ({last_transient})")

                info: dict[str, Any] = info_resp.json()
                commit_sha = str(info.get("sha") or rev)
                gated = bool(info.get("gated"))
                private = bool(info.get("private"))
                tags = [str(t) for t in (info.get("tags") or [])]
                card_data = info.get("cardData") or {}
                license_name = str(card_data.get("license") or "")
                if not license_name:
                    for t in tags:
                        if t.startswith("license:"):
                            license_name = t.split(":", 1)[1]
                            break

                tree_resp = await client.get(
                    f"{self.BASE_URL}/api/models/{quoted_repo}/tree/{urllib.parse.quote(commit_sha, safe='')}",
                    params={"recursive": "true"},
                    headers=headers,
                    timeout=15.0,
                )
                if tree_resp.status_code == 404:
                    return None
                if tree_resp.status_code in (401, 403):
                    raise ProviderGatedError(
                        f"{self.name} 文件树返回 HTTP {tree_resp.status_code}（需有效 HF_TOKEN）"
                    )
                if tree_resp.status_code in TRANSIENT_HTTP_CODES or tree_resp.status_code != 200:
                    last_transient = f"tree API HTTP {tree_resp.status_code}"
                    if attempt < max_retries:
                        await asyncio.sleep(backoff_base * (2 ** attempt))
                        continue
                    raise ProviderTransientError(f"{self.name} 文件树接口拥塞 ({last_transient})")

                tree_items = tree_resp.json()
                if not isinstance(tree_items, list):
                    return None

                entries: list[RemoteFileEntry] = []
                for item in tree_items:
                    if str(item.get("type") or "") != "file":
                        continue
                    rel_path = str(item.get("path") or "").strip("/")
                    if not rel_path:
                        continue
                    lfs = item.get("lfs")
                    if isinstance(lfs, dict) and lfs.get("oid"):
                        raw_oid = str(lfs["oid"]).lower()
                        if raw_oid.startswith("sha256:"):
                            raw_oid = raw_oid.split(":", 1)[1]
                        sha256 = raw_oid if len(raw_oid) == 64 else ""
                        size = int(lfs.get("size") or item.get("size") or 0)
                        is_lfs = True
                    else:
                        sha256 = ""
                        size = int(item.get("size") or 0)
                        is_lfs = False
                    entries.append(
                        RemoteFileEntry(
                            rel_path=rel_path,
                            size=size,
                            sha256=sha256,
                            blob_id=str(item.get("oid") or ""),
                            is_lfs=is_lfs,
                            download_url=self.build_download_url(repo_id, commit_sha, rel_path),
                            provider=self.name,
                        )
                    )

                if not entries:
                    return None

                return RepoManifest(
                    repo_id=repo_id,
                    provider_repo_id=repo_id,
                    provider=self.name,
                    revision=rev,
                    commit_sha=commit_sha,
                    files=entries,
                    gated=gated,
                    private=private,
                    license_name=license_name,
                    pipeline_tag=str(info.get("pipeline_tag") or ""),
                    tags=tags,
                    raw_meta={"safetensors": info.get("safetensors")},
                )
            except (ProviderGatedError, ProviderTransientError):
                raise
            except Exception as exc:
                last_transient = f"{type(exc).__name__}: {exc}".strip(": ")
                if attempt < max_retries:
                    await asyncio.sleep(backoff_base * (2 ** attempt))
                    continue
                raise ProviderTransientError(f"{self.name} 清单请求网络闪断 ({last_transient})") from exc

        return None

    def build_download_url(
        self,
        provider_repo_id: str,
        commit_sha_or_rev: str,
        rel_path: str,
    ) -> str:
        rev = urllib.parse.quote(commit_sha_or_rev or "main", safe="")
        quoted_path = urllib.parse.quote(rel_path.lstrip("/"), safe="/")
        return f"{self.BASE_URL}/{provider_repo_id.strip('/')}/resolve/{rev}/{quoted_path}"


class HfMirrorProvider(_HuggingFaceCompatibleProvider):
    name = "hf-mirror"
    display_label = "HF-Mirror 国内镜像直连"
    is_domestic_direct = True
    tier_order = 2
    BASE_URL = "https://hf-mirror.com"


class HfOfficialProvider(_HuggingFaceCompatibleProvider):
    """Tier 3 VPN Fallback Provider - ONLY invoked via TunVpnGatedBackend after explicit approval."""

    name = "hf-official"
    display_label = "HuggingFace 官方 (TUN VPN)"
    is_domestic_direct = False
    tier_order = 99
    BASE_URL = "https://huggingface.co"
