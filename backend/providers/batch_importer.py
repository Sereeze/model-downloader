"""Batch Fuzzy Query Parser, Concurrent Multi-Source Resolver, and Auto-Queue Service.

Allows pasting or uploading a batch of fuzzy model names, aliases, CSV/Markdown table rows,
or hub URLs, automatically resolving each to its best open-source repository, checking
against already-downloaded/ledger duplicates, and enqueuing the batch for immediate download.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from backend.db.repository import StateRepository
from backend.providers.search_aggregator import DeterministicSearchEngine
from backend.storage.duplicate_guard import DuplicateGuardService

HUB_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:huggingface\.co|hf-mirror\.com|modelscope\.cn/models|ai\.gitee\.com|modelers\.cn)/"
    r"([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)",
    re.IGNORECASE,
)

EXACT_REPO_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$")
BULLET_PREFIX_RE = re.compile(r"^\s*(?:[\-\*\•]+|\d+[\.\)、\)])\s*")
MD_TABLE_SEP_RE = re.compile(r"^[\s\|\:\-]+$")

HEADER_NOISE_WORDS = {
    "模型id",
    "模型名称",
    "模型名",
    "仓库id",
    "模型完整仓库id",
    "model",
    "model_id",
    "model_name",
    "repo",
    "repo_id",
    "repository",
}


def _clean_single_cell(raw_piece: str) -> str:
    s = raw_piece.strip()
    if not s:
        return ""
    # Strip trailing inline comments (# ...) only when preceded by whitespace
    s = re.sub(r"\s+#.*$", "", s).strip()
    if not s or s.startswith("#") or s.startswith("//"):
        return ""

    # 1. Extract Org/Repo directly if piece contains a HuggingFace / ModelScope / Mirror URL
    url_m = HUB_URL_RE.search(s)
    if url_m:
        repo_part = url_m.group(1).strip().strip("/")
        # Avoid capturing /datasets/... or /spaces/...
        first_seg = repo_part.split("/", 1)[0].lower()
        if first_seg not in ("datasets", "spaces", "docs", "blog", "api"):
            return repo_part

    # 2. If Markdown table row `| col1 | col2 | ...`, inspect cells to find Org/Repo or first model name cell
    if "|" in s:
        if MD_TABLE_SEP_RE.match(s):
            return ""
        cells = [c.strip() for c in s.strip("|").split("|") if c.strip()]
        if not cells:
            return ""
        # Prefer any cell that already looks like Org/Repo or contains a hub URL
        for c in cells:
            um = HUB_URL_RE.search(c)
            if um:
                return um.group(1).strip("/")
            clean_c = re.sub(r"[\*`\"'\[\]]+", "", c).strip()
            if EXACT_REPO_TOKEN_RE.match(clean_c):
                return clean_c
        s = cells[0]

    # 3. If CSV/TSV multi-column line (tab-separated), pick Org/Repo column or first column
    if "\t" in s:
        cols = [c.strip() for c in s.split("\t") if c.strip()]
        if not cols:
            return ""
        for c in cols:
            um = HUB_URL_RE.search(c)
            if um:
                return um.group(1).strip("/")
            clean_c = re.sub(r"[\*`\"'\[\]]+", "", c).strip()
            if EXACT_REPO_TOKEN_RE.match(clean_c):
                return clean_c
        s = cols[0]

    # Strip Markdown bold/code/quotes and list numbering (`1. `, `- `)
    s = BULLET_PREFIX_RE.sub("", s)
    # Strip markdown link wrapper `[text](url)` -> `text` if url wasn't a model hub URL
    s = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", s)
    s = re.sub(r"[*`\"']+", "", s).strip()
    s = s.strip("，,；;。 ")

    if not s or MD_TABLE_SEP_RE.match(s):
        return ""
    if s.lower() in HEADER_NOISE_WORDS:
        return ""
    return s


def parse_batch_queries(raw_text: str, max_items: int = 200) -> list[str]:
    """Parses multi-line, comma/semicolon-separated, CSV/TSV, or Markdown table text into clean fuzzy queries."""
    if not raw_text or not raw_text.strip():
        return []

    results: list[str] = []
    seen_low: set[str] = set()

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # If line is NOT a markdown table row or TSV row, allow comma / semicolon splitting on the same line
        if "|" not in line and "\t" not in line and "http://" not in line.lower() and "https://" not in line.lower():
            sub_parts = re.split(r"[,，;；]+", line)
        else:
            sub_parts = [line]

        for part in sub_parts:
            cleaned = _clean_single_cell(part)
            if not cleaned:
                continue
            key = cleaned.lower()
            if key not in seen_low:
                seen_low.add(key)
                results.append(cleaned)
                if len(results) >= max_items:
                    return results

    return results


@dataclass
class BatchChecklistItem:
    index: int
    raw_query: str
    status: str  # 'READY_HIGH' | 'READY_AMBIGUOUS' | 'SKIP_DUPLICATE' | 'SKIP_BATCH_DUP' | 'UNRESOLVED'
    selected: bool
    matched_repo_id: str = ""
    match_score: float = 0.0
    available_sources: list[str] = field(default_factory=list)
    provider_repo_map: dict[str, str] = field(default_factory=dict)
    gated: bool = False
    downloads: int = 0
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    duplicate_matches: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BatchImportService:
    """Resolves a batch of fuzzy model queries into a deduplicated download checklist and enqueues tasks."""

    def __init__(
        self,
        repo: StateRepository,
        search_engine: DeterministicSearchEngine,
        duplicate_guard: DuplicateGuardService,
    ) -> None:
        self.repo = repo
        self.search_engine = search_engine
        self.duplicate_guard = duplicate_guard

    async def build_batch_checklist(
        self,
        raw_text: str | None = None,
        queries: list[str] | None = None,
        concurrency: int = 4,
    ) -> dict[str, Any]:
        parsed_queries = list(queries) if queries is not None else parse_batch_queries(raw_text or "")
        if not parsed_queries:
            return {
                "total_inputs": 0,
                "ready_count": 0,
                "duplicate_count": 0,
                "unresolved_count": 0,
                "items": [],
            }

        sem = asyncio.Semaphore(max(1, min(concurrency, 6)))

        async def _resolve_single(idx: int, q: str) -> tuple[int, str, list[dict[str, Any]]]:
            async with sem:
                res = await self.search_engine.search_models(q, limit=5)
                cands: list[dict[str, Any]] = res.get("candidates") or []
                # Fallback: if user pasted an exact Org/Model that search index didn't return, preserve it!
                if EXACT_REPO_TOKEN_RE.match(q) and not any(
                    str(c.get("repo_id", "")).lower() == q.lower() for c in cands
                ):
                    cands.insert(
                        0,
                        {
                            "repo_id": q,
                            "display_name": q,
                            "author": q.split("/")[0],
                            "downloads": 0,
                            "likes": 0,
                            "gated": False,
                            "available_sources": ["direct-id"],
                            "match_score": 98.0,
                        },
                    )
                return idx, q, cands

        resolved_raw = await asyncio.gather(
            *(_resolve_single(i, q) for i, q in enumerate(parsed_queries))
        )
        resolved_raw.sort(key=lambda x: x[0])

        items: list[BatchChecklistItem] = []
        seen_target_repos_in_batch: dict[str, str] = {}
        ready_count = 0
        dup_count = 0
        unresolved_count = 0

        for idx, q, cands in resolved_raw:
            if not cands:
                unresolved_count += 1
                items.append(
                    BatchChecklistItem(
                        index=idx,
                        raw_query=q,
                        status="UNRESOLVED",
                        selected=False,
                        note="国内四源未检索到匹配模型，可手动填写精确 Org/Model",
                    )
                )
                continue

            top = cands[0]
            top_repo = str(top["repo_id"]).strip()
            score = float(top.get("match_score") or 0.0)
            sources = list(top.get("available_sources") or [])
            prov_map = dict(top.get("provider_repo_map") or {})
            gated = bool(top.get("gated"))
            downloads = int(top.get("downloads") or 0)
            alts = [
                {
                    "repo_id": c["repo_id"],
                    "match_score": c.get("match_score", 0),
                    "downloads": c.get("downloads", 0),
                    "available_sources": c.get("available_sources") or [],
                    "provider_repo_map": c.get("provider_repo_map") or {},
                    "gated": bool(c.get("gated")),
                }
                for c in cands[:5]
            ]

            # 1. Intra-batch duplicate check (two different fuzzy strings resolving to the exact same repo)
            repo_key = top_repo.lower()
            if repo_key in seen_target_repos_in_batch:
                dup_count += 1
                prev_q = seen_target_repos_in_batch[repo_key]
                items.append(
                    BatchChecklistItem(
                        index=idx,
                        raw_query=q,
                        status="SKIP_BATCH_DUP",
                        selected=False,
                        matched_repo_id=top_repo,
                        match_score=score,
                        available_sources=sources,
                        provider_repo_map=prov_map,
                        gated=gated,
                        downloads=downloads,
                        alternatives=alts,
                        note=f"与本批次前序输入「{prev_q}」命中同一仓库，已自动去重跳过",
                    )
                )
                continue

            seen_target_repos_in_batch[repo_key] = q

            # 2. Pre-download multi-source duplicate guard (queue / local D:\ / external drive / Master Ledger snapshot)
            dup_info = await asyncio.to_thread(self.duplicate_guard.check_repo, top_repo)
            if dup_info["exists"]:
                dup_count += 1
                first_m = dup_info["matches"][0]
                items.append(
                    BatchChecklistItem(
                        index=idx,
                        raw_query=q,
                        status="SKIP_DUPLICATE",
                        selected=False,
                        matched_repo_id=top_repo,
                        match_score=score,
                        available_sources=sources,
                        provider_repo_map=prov_map,
                        gated=gated,
                        downloads=downloads,
                        alternatives=alts,
                        duplicate_matches=dup_info["matches"],
                        note=f"已存在 [{first_m['source']}]：{first_m['detail']}（默认跳过，勾选可强制重下）",
                    )
                )
                continue

            # 3. Ready to enqueue! Distinguish high-confidence vs low-confidence fuzzy hit
            ready_count += 1
            is_high = score >= 62.0 or EXACT_REPO_TOKEN_RE.match(q) is not None
            items.append(
                BatchChecklistItem(
                    index=idx,
                    raw_query=q,
                    status="READY_HIGH" if is_high else "READY_AMBIGUOUS",
                    selected=True,
                    matched_repo_id=top_repo,
                    match_score=score,
                    available_sources=sources,
                    provider_repo_map=prov_map,
                    gated=gated,
                    downloads=downloads,
                    alternatives=alts,
                    note="高置信精准匹配" if is_high else "模糊匹配度偏低，建议扫一眼右侧备选下拉框确认",
                )
            )

        return {
            "total_inputs": len(parsed_queries),
            "ready_count": ready_count,
            "duplicate_count": dup_count,
            "unresolved_count": unresolved_count,
            "items": [it.to_dict() for it in items],
        }

    def commit_checklist_items(
        self,
        items_to_enqueue: list[dict[str, Any]],
        preferred_provider: str = "auto",
    ) -> list[dict[str, Any]]:
        """Creates QUEUED download tasks for all approved checklist rows."""
        created_tasks: list[dict[str, Any]] = []
        seen_now: set[str] = set()

        for row in items_to_enqueue:
            if row.get("selected") is False:
                continue
            repo_id = (
                str(row.get("repo_id") or row.get("selected_repo_id") or row.get("matched_repo_id") or "")
                .strip()
                .strip("/")
            )
            if not repo_id or "/" not in repo_id:
                continue
            low = repo_id.lower()
            if low in seen_now:
                continue
            seen_now.add(low)

            rev = str(row.get("revision") or "main").strip() or "main"
            pref = str(row.get("preferred_provider") or preferred_provider or "auto").strip()
            raw_q = str(row.get("raw_query") or "").strip()
            task = self.repo.create_task(
                repo_id=repo_id,
                display_name=repo_id,
                revision=rev,
                preferred_provider=pref,
            )
            if raw_q and raw_q.lower() != low:
                self.repo.add_event(
                    task["task_id"],
                    f"由批量模糊导入词「{raw_q}」自动解析建单 -> {repo_id}",
                    level="INFO",
                    source="batch-import",
                )
            created_tasks.append(task)

        return created_tasks
