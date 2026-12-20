"""Tier 2.5 Domestic Cloud Backup Providers: Gitee AI (模力方舟) & Modelers (魔乐社区)."""

from __future__ import annotations

import urllib.parse
from typing import Any

import httpx

from backend.providers.base import RemoteFileEntry, RepoManifest, SearchCandidate, SourceProvider


class GiteeAiProvider(SourceProvider):
    """Gitee AI (ai.gitee.com / hf-api.gitee.com) domestic high-speed mirror & hub."""

    name = "gitee-ai"
    display_label = "Gitee AI 模力方舟直连"
    is_domestic_direct = True
    tier_order = 3

    BASE_URL = "https://ai.gitee.com"
    HF_API_URL = "https://hf-api.gitee.com"

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        limit: int = 12,
        hf_token: str = "",
    ) -> list[SearchCandidate]:
        q = query.strip()
        if not q:
            return []
        results: list[SearchCandidate] = []
        # Gitee AI provides HF-compatible model listing on hf-api.gitee.com as well as web search
        for endpoint in (
            f"{self.HF_API_URL}/api/models",
            f"{self.BASE_URL}/api/models",
        ):
            try:
                resp = await client.get(
                    endpoint,
                    params={"search": q, "limit": min(limit, 15)},
                    timeout=4.5,
                )
                if resp.status_code == 200 and isinstance(resp.json(), list):
                    for m in resp.json():
                        repo_id = str(m.get("id") or m.get("modelId") or m.get("full_name") or "").strip()
                        if not repo_id or "/" not in repo_id:
                            continue
                        results.append(
                            SearchCandidate(
                                repo_id=repo_id,
                                display_name=repo_id,
                                author=repo_id.split("/")[0],
                                downloads=int(m.get("downloads") or m.get("download_count") or 0),
                                likes=int(m.get("likes") or m.get(" stargazers_count") or 0),
                                pipeline_tag=str(m.get("pipeline_tag") or ""),
                                source_provider=self.name,
                                provider_repo_map={self.name: repo_id},
                                available_sources=[self.name],
                            )
                        )
                    if results:
                        return results
            except Exception:
                continue
        return results

    async def fetch_manifest(
        self,
        client: httpx.AsyncClient,
        repo_id: str,
        revision: str = "main",
        hf_token: str = "",
    ) -> RepoManifest | None:
        rev = revision or "main"
        revs_to_try = [rev] if rev in ("main", "master") else [rev, "main", "master"]
        quoted_repo = "/".join(urllib.parse.quote(p, safe="") for p in repo_id.strip("/").split("/"))
        for cand_rev in revs_to_try:
            for api_root in (self.HF_API_URL, self.BASE_URL):
                try:
                    tree_resp = await client.get(
                        f"{api_root}/api/models/{quoted_repo}/tree/{urllib.parse.quote(cand_rev, safe='')}",
                        params={"recursive": "true"},
                        timeout=6.0,
                    )
                    if tree_resp.status_code != 200 or not isinstance(tree_resp.json(), list):
                        continue
                    entries: list[RemoteFileEntry] = []
                    for item in tree_resp.json():
                        if str(item.get("type") or "") not in ("file", "blob"):
                            continue
                        rel_path = str(item.get("path") or "").strip("/")
                        if not rel_path:
                            continue
                        lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
                        oid = str(lfs.get("oid") or "").lower().replace("sha256:", "")
                        sha256 = oid if len(oid) == 64 else ""
                        size = int(lfs.get("size") or item.get("size") or 0)
                        entries.append(
                            RemoteFileEntry(
                                rel_path=rel_path,
                                size=size,
                                sha256=sha256,
                                is_lfs=bool(lfs),
                                download_url=self.build_download_url(repo_id, cand_rev, rel_path),
                                provider=self.name,
                            )
                        )
                    if entries:
                        return RepoManifest(
                            repo_id=repo_id,
                            provider_repo_id=repo_id,
                            provider=self.name,
                            revision=cand_rev,
                            commit_sha=cand_rev,
                            files=entries,
                        )
                except Exception:
                    continue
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


class ModelersProvider(SourceProvider):
    """魔乐社区 (Modelers.cn / OpenMind Hub) domestic open-source AI community."""

    name = "modelers"
    display_label = "魔乐社区 Modelers 直连"
    is_domestic_direct = True
    tier_order = 4

    BASE_URL = "https://modelers.cn"

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        limit: int = 12,
        hf_token: str = "",
    ) -> list[SearchCandidate]:
        q = query.strip()
        if not q:
            return []
        try:
            resp = await client.get(
                f"{self.BASE_URL}/api/v1/model",
                params={"name": q, "page_num": 1, "page_size": min(limit, 15)},
                timeout=4.5,
            )
            if resp.status_code != 200:
                return []
            data: dict[str, Any] = resp.json().get("data") or {}
            models = data.get("models") or data.get("items") or []
            results: list[SearchCandidate] = []
            for m in models:
                owner = str(m.get("owner") or "").strip()
                name = str(m.get("name") or "").strip()
                full = str(m.get("fullname") or (f"{owner}/{name}" if owner and name else "")).strip()
                if not full or "/" not in full:
                    continue
                results.append(
                    SearchCandidate(
                        repo_id=full,
                        display_name=full,
                        author=full.split("/")[0],
                        downloads=int(m.get("downloads") or m.get("download_count") or 0),
                        likes=int(m.get("like_count") or 0),
                        pipeline_tag=str(m.get("task") or ""),
                        source_provider=self.name,
                        provider_repo_map={self.name: full},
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
    ) -> RepoManifest | None:
        rev = revision or "main"
        revs_to_try = [rev] if rev in ("main", "master") else [rev, "main", "master"]
        quoted_repo = "/".join(urllib.parse.quote(p, safe="") for p in repo_id.strip("/").split("/"))
        for cand_rev in revs_to_try:
            try:
                resp = await client.get(
                    f"{self.BASE_URL}/api/models/{quoted_repo}/tree/{urllib.parse.quote(cand_rev, safe='')}",
                    params={"recursive": "true"},
                    timeout=6.0,
                )
                if resp.status_code != 200 or not isinstance(resp.json(), list):
                    continue
                entries: list[RemoteFileEntry] = []
                for item in resp.json():
                    if str(item.get("type") or "") not in ("file", "blob"):
                        continue
                    rel_path = str(item.get("path") or "").strip("/")
                    if not rel_path:
                        continue
                    lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
                    oid = str(lfs.get("oid") or "").lower().replace("sha256:", "")
                    entries.append(
                        RemoteFileEntry(
                            rel_path=rel_path,
                            size=int(lfs.get("size") or item.get("size") or 0),
                            sha256=oid if len(oid) == 64 else "",
                            is_lfs=bool(lfs),
                            download_url=self.build_download_url(repo_id, cand_rev, rel_path),
                            provider=self.name,
                        )
                    )
                if entries:
                    return RepoManifest(
                        repo_id=repo_id,
                        provider_repo_id=repo_id,
                        provider=self.name,
                        revision=cand_rev,
                        commit_sha=cand_rev,
                        files=entries,
                    )
            except Exception:
                continue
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
