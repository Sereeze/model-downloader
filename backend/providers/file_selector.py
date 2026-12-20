"""Smart Repository File Selector: Duplicate Weight Pruner & LoRA Base Detector.

Prevents downloading 2x-3x redundant weights when a repository contains both
`.safetensors` and legacy `pytorch_model*.bin` / `consolidated*.pth` / `.gguf` copies.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any

from backend.providers.base import RemoteFileEntry

CONFIG_EXACT = {
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "feature_extractor_config.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "chat_template.json",
    "chat_template.jinja",
}

TOKENIZER_EXACT = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "added_tokens.json",
}

ADAPTER_CONFIG = "adapter_config.json"
SHARD_SAFETENSORS_RE = re.compile(r"^(?:.+/)?(model|pytorch_model|diffusion_pytorch_model)-\d{5}-of-\d{5}\.safetensors$", re.IGNORECASE)
CONSOLIDATED_RE = re.compile(r"(^|/)consolidated(\.\d+)?\.(safetensors|pth|bin|pt)$", re.IGNORECASE)

# Explicit whole-model legacy backbone / framework-duplicate / training-state filenames
LEGACY_BACKBONE_BIN_RE = re.compile(
    r"^(pytorch_model(-\d{5}-of-\d{5})?\.(bin|pt|pth)"
    r"|model(-\d{5}-of-\d{5})?\.(bin|pt|pth)"
    r"|consolidated(\.\d+)?\.(bin|pt|pth)"
    r"|tf_model.*\.h5"
    r"|flax_model.*\.msgpack"
    r"|rust_model\.ot"
    r"|training_args\.bin"
    r"|optimizer\.(pt|bin|pth)"
    r"|scheduler\.(pt|bin|pth)"
    r"|rng_state.*\.(pth|pt)"
    r"|scaler\.pt)$",
    re.IGNORECASE,
)


@dataclass
class ClassifiedFile:
    rel_path: str
    size: int
    sha256: str
    category: str       # 'config' | 'tokenizer' | 'adapter' | 'weight' | 'doc' | 'redundant'
    selected: bool
    prune_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FileSelectionPlan:
    files: list[ClassifiedFile] = field(default_factory=list)
    policy: str = "all"
    selected_count: int = 0
    selected_bytes: int = 0
    pruned_count: int = 0
    pruned_bytes_saved: int = 0
    dedup_candidate_bytes: int = 0
    primary_weight_format: str = "safetensors"
    is_lora_adapter: bool = False
    lora_base_model: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["files"] = [f.to_dict() for f in self.files]
        return d


def build_file_selection_plan(
    entries: list[RemoteFileEntry],
    index_json_payload: dict[str, Any] | None = None,
    adapter_config_payload: dict[str, Any] | None = None,
    policy: str = "all",
) -> FileSelectionPlan:
    """Builds file selection plan.

    - policy == 'all' (DEFAULT per user preference): selects 100% of repository files
      (except internal .git/ objects if ever returned), requiring zero manual auditing.
    - policy == 'dedup_weights': keeps 100% of non-weight files (configs, scripts, assets,
      tokenizers, submodules) and ONLY unchecks provably duplicate whole-model legacy weight copies.
    """
    dedup_mode = (policy or "all").strip().lower() == "dedup_weights"
    # Identify available weight formats at root / main model directory
    indexed_safetensors: set[str] = set()
    if isinstance(index_json_payload, dict):
        wm = index_json_payload.get("weight_map")
        if isinstance(wm, dict):
            indexed_safetensors = {str(v).strip("/") for v in wm.values() if str(v).endswith(".safetensors")}

    all_safetensors = [
        e for e in entries
        if e.rel_path.lower().endswith(".safetensors")
        and PurePosixPath(e.rel_path).name.lower() != "adapter_model.safetensors"
    ]
    sharded_safetensors = [e for e in all_safetensors if SHARD_SAFETENSORS_RE.match(e.rel_path)]
    non_consolidated_st = [e for e in all_safetensors if not CONSOLIDATED_RE.search(e.rel_path)]

    has_main_safetensors = len(non_consolidated_st) > 0 or len(all_safetensors) > 0
    has_adapter_config = any(PurePosixPath(e.rel_path).name.lower() == ADAPTER_CONFIG for e in entries)
    has_adapter_safetensors = any(PurePosixPath(e.rel_path).name.lower() == "adapter_model.safetensors" for e in entries)

    # Determine canonical safetensors set:
    # Keep all non-consolidated .safetensors (including auxiliary submodules like vae/mask_decoder.safetensors),
    # only excluding consolidated*.safetensors duplicates or unsharded model.safetensors if sharded model-00001 exists.
    sharded_dirs = {PurePosixPath(e.rel_path).parent.as_posix().lower() for e in sharded_safetensors}
    canonical_st_paths: set[str] = set()
    for e in all_safetensors:
        p_st = PurePosixPath(e.rel_path)
        if CONSOLIDATED_RE.search(e.rel_path) and non_consolidated_st:
            continue
        if indexed_safetensors and p_st.name.lower() == "model.safetensors" and e.rel_path not in indexed_safetensors:
            continue
        if not indexed_safetensors and p_st.name.lower() == "model.safetensors" and p_st.parent.as_posix().lower() in sharded_dirs:
            continue
        canonical_st_paths.add(e.rel_path)

    if not canonical_st_paths:
        canonical_st_paths = {e.rel_path for e in all_safetensors}

    # Build stem set of all safetensors files (e.g. "mask_decoder", "subdir/vae") to detect true 1:1 duplicates
    safetensors_stems_low: set[str] = {
        PurePosixPath(e.rel_path).with_suffix("").as_posix().lower()
        for e in all_safetensors
    }

    lora_base = ""
    if isinstance(adapter_config_payload, dict):
        lora_base = str(adapter_config_payload.get("base_model_name_or_path") or "").strip()

    classified: list[ClassifiedFile] = []
    dedup_candidate_bytes = 0
    primary_fmt = "lora-adapter" if (has_adapter_config and not all_safetensors) else ("safetensors" if has_main_safetensors else "pytorch-bin")

    for e in entries:
        p = PurePosixPath(e.rel_path)
        fname = p.name
        fname_low = fname.lower()
        rel_low = e.rel_path.lower()

        # Skip internal .git/ directory metadata objects only
        if any(part == ".git" for part in p.parts):
            classified.append(
                ClassifiedFile(e.rel_path, e.size, e.sha256, "redundant", False, "Git 内部元数据目录")
            )
            continue

        # Helper to record a file that is a duplicate weight candidate:
        # In default policy='all', we STILL select it (100% full clone) while noting it can be optionally deduped;
        # In policy='dedup_weights', we uncheck it automatically.
        def _add_dup_weight(reason: str) -> None:
            nonlocal dedup_candidate_bytes
            dedup_candidate_bytes += e.size
            if dedup_mode:
                classified.append(ClassifiedFile(e.rel_path, e.size, e.sha256, "redundant", False, reason))
            else:
                classified.append(
                    ClassifiedFile(e.rel_path, e.size, e.sha256, "weight", True, f"全量模式默认保留（可选去重：{reason}）")
                )

        # 1. Config & custom python scripts
        if (
            fname_low in CONFIG_EXACT
            or fname_low.endswith(("_config.json", ".py", ".jinja", ".yaml", ".yml"))
        ):
            if fname_low == "pytorch_model.bin.index.json" and has_main_safetensors and dedup_mode:
                classified.append(
                    ClassifiedFile(e.rel_path, e.size, e.sha256, "redundant", False, "已有 Safetensors 索引，跳过旧版 bin 索引")
                )
            else:
                classified.append(ClassifiedFile(e.rel_path, e.size, e.sha256, "config", True))
            continue

        # 2. Tokenizer & vocabulary files
        if fname_low in TOKENIZER_EXACT or fname_low.endswith((".tiktoken", ".model", ".bpe", ".vocab")):
            classified.append(ClassifiedFile(e.rel_path, e.size, e.sha256, "tokenizer", True))
            continue

        # 3. LoRA Adapter files
        if fname_low == ADAPTER_CONFIG or fname_low == "adapter_model.safetensors":
            classified.append(ClassifiedFile(e.rel_path, e.size, e.sha256, "adapter", True))
            continue
        if fname_low == "adapter_model.bin":
            if has_adapter_safetensors:
                _add_dup_weight("同目录已有 adapter_model.safetensors")
            else:
                classified.append(ClassifiedFile(e.rel_path, e.size, e.sha256, "adapter", True))
            continue

        # 4. Docs & license
        if fname_low in ("readme.md", ".gitattributes") or fname_low.startswith(("license", "notice")) or fname_low.endswith(".md"):
            classified.append(ClassifiedFile(e.rel_path, e.size, e.sha256, "doc", True))
            continue

        # 5. Primary Safetensors weights
        if fname_low.endswith(".safetensors"):
            if e.rel_path in canonical_st_paths:
                classified.append(ClassifiedFile(e.rel_path, e.size, e.sha256, "weight", True))
            else:
                _add_dup_weight("与分片权重重复的 consolidated/单文件合并副本")
            continue

        # 6. Legacy / duplicate / quantized weight formats & standalone auxiliary submodules (.pt/.bin/.pth)
        if fname_low.endswith((".bin", ".pth", ".pt", ".h5", ".msgpack", ".ot", ".gguf", ".onnx", ".onnx_data")):
            stem_low = p.with_suffix("").as_posix().lower()
            has_same_stem_safetensors = stem_low in safetensors_stems_low

            if fname_low == "training_args.bin" or fname_low.startswith(("optimizer.", "scheduler.", "rng_state", "scaler.")):
                _add_dup_weight("训练优化器/超参状态缓存")
            elif fname_low.endswith((".gguf", ".onnx", ".onnx_data", ".h5", ".msgpack", ".ot")) and has_main_safetensors:
                _add_dup_weight(f"已有 Safetensors 权重，存在跨框架/量化副本 ({p.suffix})")
            elif has_same_stem_safetensors:
                _add_dup_weight(f"同目录已存在同名 .safetensors 权重 ({p.suffix})")
            elif has_main_safetensors and (LEGACY_BACKBONE_BIN_RE.match(fname_low) or CONSOLIDATED_RE.search(rel_low)):
                _add_dup_weight(f"已有 Safetensors 主干权重，存在旧格式整模副本 ({fname})")
            elif not has_main_safetensors and CONSOLIDATED_RE.search(rel_low):
                _add_dup_weight("重复的 consolidated 合并副本")
            else:
                # Standalone auxiliary submodule (e.g. mask_decoder.pt, mm_projector.bin, vae.pt) or pure-PyTorch repo!
                classified.append(ClassifiedFile(e.rel_path, e.size, e.sha256, "weight", True))
            continue

        # 7. ALL other non-parameter repository files (assets, JSONs, examples, subdirs, configs) -> ALWAYS keep!
        classified.append(ClassifiedFile(e.rel_path, e.size, e.sha256, "config", True))

    sel_files = [f for f in classified if f.selected]
    pruned_files = [f for f in classified if not f.selected and f.size > 0]
    return FileSelectionPlan(
        files=classified,
        policy="dedup_weights" if dedup_mode else "all",
        selected_count=len(sel_files),
        selected_bytes=sum(f.size for f in sel_files),
        pruned_count=len(pruned_files),
        pruned_bytes_saved=sum(f.size for f in pruned_files),
        dedup_candidate_bytes=dedup_candidate_bytes,
        primary_weight_format=primary_fmt,
        is_lora_adapter=has_adapter_config,
        lora_base_model=lora_base,
    )


def parse_json_safely(raw_text: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(raw_text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None
