"""Tier 1 Domestic Provider: ModelScope (魔搭社区 - Aliyun OSS Direct)."""

from __future__ import annotations

import asyncio
import urllib.parse
from typing import Any

import httpx

from backend.providers.base import (
    ProviderTransientError,
    RemoteFileEntry,
    RepoManifest,
    SearchCandidate,
    SourceProvider,
)

TRANSIENT_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}

# Known HuggingFace -> ModelScope organization mappings for international base models
HF_TO_MS_ORG_ALIASES: dict[str, tuple[str, ...]] = {
    "tencent": ("Tencent-Hunyuan", "tencent", "AI-ModelScope"),
    "meta-llama": ("LLM-Research", "AI-ModelScope", "shakechen"),
    "mistralai": ("LLM-Research", "AI-ModelScope"),
    "google": ("LLM-Research", "AI-ModelScope", "google"),
    "nvidia": ("LLM-Research", "AI-ModelScope", "nvidia"),
    "microsoft": ("LLM-Research", "AI-ModelScope", "microsoft"),
    "openai": ("AI-ModelScope", "LLM-Research"),
    "bigcode": ("AI-ModelScope", "LLM-Research"),
    "BioMistral": ("AI-ModelScope", "BioMistral"),
}


class ModelScopeProvider(SourceProvider):
    name = "modelscope"
    display_label = "ModelScope 魔搭直连"
    is_domestic_direct = True
    tier_order = 1

    BASE_URL = "https://modelscope.cn"

    def candidate_ms_repo_ids(self, repo_id: str) -> list[str]:
        repo_id = repo_id.strip().strip("/")
        if "/" not in repo_id:
            return [repo_id]
        org, name = repo_id.split("/", 1)
        candidates = [repo_id]
        for mapped_org in HF_TO_MS_ORG_ALIASES.get(org, ()):
            alt = f"{mapped_org}/{name}"
            if alt not in candidates:
                candidates.append(alt)
        # Case-insensitive fallback check for LLM-Research on international models
        if f"LLM-Research/{name}" not in candidates:
            candidates.append(f"LLM-Research/{name}")
        return candidates

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        limit: int = 15,
        hf_token: str = "",
    ) -> list[SearchCandidate]:
        results: list[SearchCandidate] = []
        q = query.strip()
        if not q:
            return results

        # 1. Dolphin catalog search API
        try:
            resp = await client.put(
                f"{self.BASE_URL}/api/v1/dolphin/models",
                json={
                    "PageSize": min(limit, 25),
                    "PageNumber": 1,
                    "SortBy": "Default",
                    "Target": "",
                    "SingleCriterion": [],
                    "Name": q,
                },
                timeout=6.0,
            )
            if resp.status_code == 200:
                payload = resp.json()
                models = (
                    (payload.get("Data") or {}).get("Model") or {}
                ).get("Models") or []
                for m in models:
                    path = str(m.get("Path") or "").strip()
                    name = str(m.get("Name") or "").strip()
                    if not path or not name:
                        continue
                    ms_id = f"{path}/{name}"
                    tags = [str(t.get("ChineseName") or t.get("Name") or "") for t in (m.get("Tags") or []) if isinstance(t, dict)]
                    results.append(
                        SearchCandidate(
                            repo_id=ms_id,
                            display_name=str(m.get("ChineseName") or ms_id),
                            author=path,
                            downloads=int(m.get("Downloads") or 0),
                            likes=int(m.get("Stars") or 0),
                            pipeline_tag=str(m.get("Tasks", [{}])[0].get("Name") if m.get("Tasks") else ""),
                            tags=[t for t in tags if t][:8],
                            gated=False,
                            updated_at=str(m.get("LastUpdatedTime") or ""),
                            source_provider=self.name,
                            provider_repo_map={self.name: ms_id},
                            available_sources=[self.name],
                        )
                    )
        except Exception:
            pass

        # 2. Direct exact repo probe if query looks like org/repo
        if "/" in q and not any(r.repo_id.lower() == q.lower() for r in results):
            for cand_id in self.candidate_ms_repo_ids(q)[:2]:
                try:
                    r2 = await client.get(f"{self.BASE_URL}/api/v1/models/{cand_id}", timeout=4.0)
                    if r2.status_code == 200 and (r2.json().get("Code") == 200 or r2.json().get("Data")):
                        data = r2.json().get("Data") or {}
                        results.insert(
                            0,
                            SearchCandidate(
                                repo_id=q,
                                display_name=cand_id,
                                author=cand_id.split("/")[0],
                                downloads=int(data.get("Downloads") or 0),
                                likes=int(data.get("Stars") or 0),
                                source_provider=self.name,
                                provider_repo_map={self.name: cand_id},
                                available_sources=[self.name],
                            ),
                        )
                        break
                except Exception:
                    continue

        return results

    async def fetch_manifest(
        self,
        client: httpx.AsyncClient,
        repo_id: str,
        revision: str = "main",
        hf_token: str = "",
        max_retries: int = 2,
        backoff_base: float = 1.0,
    ) -> RepoManifest | None:
        ms_revs = ["master"] if revision in ("main", "master", "") else [revision, "master"]
        transient_seen = ""
        for ms_repo in self.candidate_ms_repo_ids(repo_id):
            for rev in ms_revs:
                for attempt in range(max_retries + 1):
                    try:
                        url = f"{self.BASE_URL}/api/v1/models/{ms_repo}/repo/files"
                        resp = await client.get(
                            url,
                            params={"Revision": rev, "Recursive": "True"},
                            timeout=10.0,
                        )
                        if resp.status_code in TRANSIENT_HTTP_CODES:
                            transient_seen = f"HTTP {resp.status_code}"
                            if attempt < max_retries:
                                await asyncio.sleep(backoff_base * (2 ** attempt))
                                continue
                            break
                        if resp.status_code != 200:
                            break
                        body = resp.json()
                        data = body.get("Data") or {}
                        raw_files: list[dict[str, Any]] = data.get("Files") or []
                        if not raw_files:
                            break

                        commit_sha = ""
                        entries: list[RemoteFileEntry] = []
                        for item in raw_files:
                            ftype = str(item.get("Type") or "").lower()
                            rel_path = str(item.get("Path") or "").strip("/")
                            if not rel_path or ftype == "tree":
                                continue
                            if not commit_sha and item.get("CommitId"):
                                commit_sha = str(item["CommitId"])
                            size = int(item.get("Size") or 0)
                            sha256 = str(item.get("Sha256") or "").lower()
                            if len(sha256) != 64:
                                sha256 = ""
                            entries.append(
                                RemoteFileEntry(
                                    rel_path=rel_path,
                                    size=size,
                                    sha256=sha256,
                                    is_lfs=bool(item.get("IsLFS")) or size > 10 * 1024 * 1024,
                                    download_url=self.build_download_url(ms_repo, commit_sha or rev, rel_path),
                                    provider=self.name,
                                )
                            )
                        if entries:
                            return RepoManifest(
                                repo_id=repo_id,
                                provider_repo_id=ms_repo,
                                provider=self.name,
                                revision=rev,
                                commit_sha=commit_sha or rev,
                                files=entries,
                                license_name=str(data.get("License") or ""),
                            )
                        break
                    except Exception as exc:
                        transient_seen = f"{type(exc).__name__}: {exc}".strip(": ")
                        if attempt < max_retries:
                            await asyncio.sleep(backoff_base * (2 ** attempt))
                            continue
                        break
        if transient_seen:
            raise ProviderTransientError(f"{self.name} 清单请求网络闪断 ({transient_seen})")
        return None

    def build_download_url(
        self,
        provider_repo_id: str,
        commit_sha_or_rev: str,
        rel_path: str,
    ) -> str:
        rev = commit_sha_or_rev or "master"
        if rev == "main":
            rev = "master"
        qs = urllib.parse.urlencode({"Revision": rev, "FilePath": rel_path})
        return f"{self.BASE_URL}/api/v1/models/{provider_repo_id}/repo?{qs}"
