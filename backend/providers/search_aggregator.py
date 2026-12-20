"""100% Programmatic Deterministic Multi-Source Fuzzy Search & Reranking Engine.

Zero LLM dependency:
  1. Chinese/English alias normalization & parameter-scale token extraction
  2. Concurrent domestic search across ModelScope, HF-Mirror, Gitee AI, Modelers (+ Ledger/Local hints)
  3. Multi-factor deterministic scoring (character edit ratio + token set overlap + param/stage match + popularity)
"""

from __future__ import annotations

import asyncio
import difflib
import math
import re
from typing import Any

from backend.db.repository import StateRepository
from backend.ledger.adapter_base import LedgerAdapter
from backend.net.dual_transport import DualNetworkManager
from backend.providers.base import SearchCandidate, SourceProvider
from backend.providers.domestic_extras import GiteeAiProvider, ModelersProvider
from backend.providers.hfmirror import HfMirrorProvider
from backend.providers.modelscope import HF_TO_MS_ORG_ALIASES, ModelScopeProvider

CN_ALIAS_MAP: dict[str, str] = {
    "千问": "qwen",
    "通义": "qwen",
    "通义千问": "qwen",
    "深度求索": "deepseek",
    "书生": "internlm",
    "浦语": "internlm",
    "书生浦语": "internlm",
    "智谱": "glm",
    "清言": "glm",
    "华佗": "huatuogpt",
    "百川": "baichuan",
    "腾讯": "tencent",
    "混元": "tencent hunyuan",
    "零一": "yi",
    "零一万物": "yi",
    "羊驼": "llama",
    "月之暗面": "moonshot",
    "豆包": "seed",
    "面壁": "openbmb",
    "阶跃": "stepfun",
    "智源": "baai",
}

OFFICIAL_ORGS = {
    "qwen",
    "deepseek-ai",
    "tencent",
    "tencent-hunyuan",
    "tencentarc",
    "meta-llama",
    "facebook",
    "llm-research",
    "mistralai",
    "google",
    "nvidia",
    "internlm",
    "thudm",
    "zai-org",
    "baichuan-inc",
    "01-ai",
    "microsoft",
    "bytedance-seed",
    "bytedance",
    "freedomintelligence",
    "opendfm",
    "biomistral",
    "allenai",
    "bigcode",
    "skywork",
    "openbmb",
    "baai",
    "moonshotai",
    "minimaxai",
    "stepfun-ai",
    "apple",
    "alibaba-nlp",
    "inclusionai",
    "xiaomi",
    "xiaomimimo",
}

PARAM_TOKEN_RE = re.compile(r"\b(\d+(?:\.\d+)?b)\b", re.IGNORECASE)
QUANT_NOISE_TOKENS = {"gguf", "awq", "gptq", "exl2", "bnb", "4bit", "8bit", "int4", "int8", "mlx"}

# Reverse map ModelScope LLM-Research/<name> to canonical HF repo IDs when both appear
MS_MIRROR_ORGS = {"llm-research", "ai-modelscope"}


def normalize_query_tokens(raw_query: str) -> tuple[str, list[str], set[str]]:
    q = raw_query.strip()
    for cn, en in CN_ALIAS_MAP.items():
        if cn in q:
            q = q.replace(cn, f" {en} ")
    # Insert boundary between letters and version numbers only when e.g. qwen2.5 -> keep qwen2.5 AND qwen + 2.5
    lowered = q.lower()
    param_tokens = {m.group(1).lower() for m in PARAM_TOKEN_RE.finditer(lowered)}
    tokens = [t for t in re.split(r"[\s/_\-:]+", lowered) if t]
    # Also expand fused alpha+digit tokens like "qwen25" or "llama3"
    expanded: list[str] = list(tokens)
    for tok in tokens:
        m = re.match(r"^([a-z]+)(\d+(?:\.\d+)?)$", tok)
        if m and tok not in param_tokens:
            expanded.append(m.group(1))
            expanded.append(m.group(2))
    return lowered, expanded, param_tokens


def compute_deterministic_fuzzy_score(
    raw_query: str,
    norm_query: str,
    query_tokens: list[str],
    query_params: set[str],
    candidate: SearchCandidate,
) -> float:
    repo_low = candidate.repo_id.lower()
    org_low, name_low = repo_low.split("/", 1) if "/" in repo_low else ("", repo_low)
    cand_tokens = [t for t in re.split(r"[\s/_\-:]+", repo_low) if t]
    cand_token_set = set(cand_tokens)
    for tok in list(cand_tokens):
        m = re.match(r"^([a-z]+)(\d+(?:\.\d+)?)$", tok)
        if m:
            cand_token_set.add(m.group(1))
            cand_token_set.add(m.group(2))

    # 1. Exact or suffix match (keep headroom below 100 so official_org & param bonuses never get clamped flat!)
    if repo_low == norm_query.strip("/"):
        base_sim = 95.0
    elif name_low == norm_query.strip("/"):
        base_sim = 86.0
    else:
        # Character sequence similarity against both full repo_id and short model name
        compact_q = re.sub(r"[\s/_\-]+", "", norm_query)
        compact_name = re.sub(r"[\s/_\-]+", "", name_low)
        compact_repo = re.sub(r"[\s/_\-]+", "", repo_low)
        char_ratio = max(
            difflib.SequenceMatcher(None, compact_q, compact_name).ratio(),
            difflib.SequenceMatcher(None, compact_q, compact_repo).ratio(),
        )

        # Token recall (what fraction of user query tokens appear in repo)
        if query_tokens:
            matched = 0.0
            for qt in query_tokens:
                if qt in cand_token_set or qt in repo_low:
                    matched += 1.0
                else:
                    best_tok = max((difflib.SequenceMatcher(None, qt, ct).ratio() for ct in cand_token_set), default=0.0)
                    if best_tok >= 0.8:
                        matched += best_tok * 0.85
            token_recall = matched / len(query_tokens)
        else:
            token_recall = 0.0

        substring_bonus = 10.0 if compact_q and (compact_q in compact_name or compact_q in compact_repo) else 0.0
        base_sim = (0.45 * char_ratio + 0.55 * token_recall) * 74.0 + substring_bonus

    # 2. Parameter scale alignment (critical: searching 7B must prioritize 7B over 0.5B/72B)
    cand_params = {m.group(1).lower() for m in PARAM_TOKEN_RE.finditer(repo_low)}
    if query_params:
        if query_params & cand_params:
            base_sim += 8.0
        elif cand_params:
            base_sim -= 12.0

    # 3. Penalize unrequested quantized forks (GGUF/AWQ/GPTQ) so raw Safetensors win by default
    user_wants_quant = bool(set(query_tokens) & QUANT_NOISE_TOKENS)
    cand_has_quant = bool(cand_token_set & QUANT_NOISE_TOKENS) or any(q in name_low for q in ("-gguf", "-awq", "-gptq"))
    if cand_has_quant and not user_wants_quant:
        base_sim -= 16.0

    # 4. Official org & explicit author match & multi-source & popularity tie-breaker
    if org_low in OFFICIAL_ORGS:
        base_sim += 7.5
    if org_low and org_low in set(query_tokens):
        base_sim += 5.0
    if candidate.downloads > 0:
        base_sim += min(5.5, math.log10(candidate.downloads + 1) * 0.95)
    if len(candidate.available_sources) > 1:
        base_sim += 1.2 * (len(candidate.available_sources) - 1)

    return round(max(0.0, min(100.0, base_sim)), 2)


class DeterministicSearchEngine:
    """Aggregates domestic model hubs concurrently without any LLM calls."""

    def __init__(
        self,
        repo: StateRepository,
        net_mgr: DualNetworkManager,
        ledger_adapter: LedgerAdapter,
    ) -> None:
        self.repo = repo
        self.net_mgr = net_mgr
        self.ledger = ledger_adapter
        self.domestic_providers: list[SourceProvider] = [
            ModelScopeProvider(),
            HfMirrorProvider(),
            GiteeAiProvider(),
            ModelersProvider(),
        ]

    async def search_models(self, query: str, limit: int = 20) -> dict[str, Any]:
        q = query.strip()
        if not q:
            return {"query": q, "normalized_query": "", "candidates": [], "source_stats": {}}

        norm_q, q_tokens, q_params = normalize_query_tokens(q)
        settings = self.repo.get_settings()
        hf_token = settings.get("hf_token", "")

        # Fetch from all 4 domestic hubs concurrently over Direct Physical NIC channel
        async def _run_provider(prov: SourceProvider) -> tuple[str, list[SearchCandidate], str]:
            try:
                async with self.net_mgr.create_direct_client(provider_name=prov.name, timeout=7.5) as client:
                    items = await prov.search(client, norm_q if norm_q != q.lower() else q, limit=18, hf_token=hf_token)
                    return prov.name, items, "ok"
            except Exception as exc:
                return prov.name, [], str(exc)

        provider_outcomes = await asyncio.gather(*(_run_provider(p) for p in self.domestic_providers))

        source_stats: dict[str, Any] = {}
        merged: dict[str, SearchCandidate] = {}
        name_to_canonical_key: dict[str, str] = {}

        # Also check registered models from pluggable LedgerAdapter & local inventory
        local_inv = self.repo.find_local_inventory_by_repo()
        for hint in self.ledger.find_registered_models(q):
            key = hint.repo_id.lower()
            merged[key] = SearchCandidate(
                repo_id=hint.repo_id,
                display_name=hint.display_name or hint.repo_id,
                author=hint.repo_id.split("/")[0] if "/" in hint.repo_id else "",
                tags=hint.tags,
                source_provider="ledger",
                available_sources=["ledger"],
            )
            if "/" in key:
                name_to_canonical_key.setdefault(key.split("/", 1)[1], key)

        # Merge results; unify HF canonical IDs with ModelScope LLM-Research/<same_name> mirrors
        # Process hf-mirror first so canonical upstream org names anchor the dedup table
        ordered_outcomes = sorted(
            provider_outcomes,
            key=lambda x: 0 if x[0] == "hf-mirror" else 1,
        )

        for prov_name, items, status_msg in ordered_outcomes:
            source_stats[prov_name] = {"count": len(items), "status": status_msg}
            for item in items:
                raw_key = item.repo_id.lower()
                org_part, name_part = raw_key.split("/", 1) if "/" in raw_key else ("", raw_key)

                # If ModelScope returned LLM-Research/Llama-3.2-1B and HF-Mirror returned meta-llama/Llama-3.2-1B, merge them!
                target_key = raw_key
                if prov_name == "modelscope" and org_part in MS_MIRROR_ORGS and name_part in name_to_canonical_key:
                    cand_canonical = name_to_canonical_key[name_part]
                    canon_org = cand_canonical.split("/", 1)[0]
                    mapped_orgs = [o.lower() for o in HF_TO_MS_ORG_ALIASES.get(canon_org, ())] + ["llm-research"]
                    if org_part in mapped_orgs:
                        target_key = cand_canonical

                if target_key not in merged:
                    merged[target_key] = item
                    if "/" in target_key and org_part not in MS_MIRROR_ORGS:
                        name_to_canonical_key.setdefault(name_part, target_key)
                else:
                    existing = merged[target_key]
                    if prov_name not in existing.available_sources:
                        existing.available_sources.append(prov_name)
                    existing.provider_repo_map.update(item.provider_repo_map)
                    existing.downloads = max(existing.downloads, item.downloads)
                    existing.likes = max(existing.likes, item.likes)
                    existing.gated = existing.gated or item.gated
                    if not existing.pipeline_tag and item.pipeline_tag:
                        existing.pipeline_tag = item.pipeline_tag
                    for t in item.tags:
                        if t not in existing.tags and len(existing.tags) < 12:
                            existing.tags.append(t)

        # Annotate local/external inventory status & compute deterministic scores
        scored_list: list[SearchCandidate] = []
        for key, cand in merged.items():
            inv = local_inv.get(key)
            if inv:
                if inv["status"] == "COMPLETED_LOCAL":
                    cand.local_status = "COMPLETED_LOCAL"
                    cand.local_path = inv["local_path"]
                elif inv["status"] == "ARCHIVED_EXTERNAL":
                    lbl = inv.get("external_volume_label") or "外接硬盘"
                    cand.local_status = f"ARCHIVED_EXTERNAL:{lbl}"
                    cand.local_path = inv["external_path"]

            # Order available_sources by domestic priority tier
            tier_map = {"ledger": 0, "modelscope": 1, "hf-mirror": 2, "gitee-ai": 3, "modelers": 4}
            cand.available_sources.sort(key=lambda s: tier_map.get(s, 9))
            cand.match_score = compute_deterministic_fuzzy_score(q, norm_q, q_tokens, q_params, cand)
            scored_list.append(cand)

        scored_list.sort(
            key=lambda c: (
                c.match_score,
                c.author.lower() in OFFICIAL_ORGS,
                len(c.available_sources),
                c.downloads,
            ),
            reverse=True,
        )
        return {
            "query": q,
            "normalized_query": norm_q,
            "candidates": [c.to_dict() for c in scored_list[:limit]],
            "source_stats": source_stats,
        }
