"""Three-Layer Model Integrity Verifier & Zero-VRAM Safetensors Structural Inspector.

Layer 1: Exact physical byte length match
Layer 2: Streaming 8MB-buffer SHA-256 cryptographic verification against Git-LFS oid
Layer 3: Zero-VRAM Safetensors 8-byte header + tensor data_offsets boundary & dtype inspection,
         plus model.safetensors.index.json shard completeness & config.json structural extraction.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SAFETENSORS_DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MB sanity cap


class VerificationFailedError(RuntimeError):
    """Raised when any of the 3 integrity verification layers detects corruption."""


@dataclass
class FileVerificationReport:
    rel_path: str
    ok: bool
    actual_size: int
    sha256: str
    header_checked: bool = False
    header_ok: bool = True
    tensor_count: int = 0
    param_count: int = 0
    dtypes: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_sha256_sync(path: Path, buf_size: int = 8 * 1024 * 1024) -> tuple[int, str]:
    """Streams a file on disk to compute exact byte count and SHA-256 without RAM spikes."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(buf_size)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest().lower()


def inspect_safetensors_header_sync(path: Path) -> dict[str, Any]:
    """Zero-VRAM millisecond structural verification of a .safetensors file."""
    file_size = path.stat().st_size
    if file_size < 16:
        raise VerificationFailedError(f"Safetensors 文件过小 ({file_size} B)，头部已截断：{path.name}")

    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise VerificationFailedError(f"无法读取 8 字节 Safetensors Header 长度：{path.name}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise VerificationFailedError(
                f"Safetensors Header 长度异常 ({header_len} B)，文件可能非有效权重或已损坏：{path.name}"
            )
        if 8 + header_len > file_size:
            raise VerificationFailedError(
                f"Safetensors Header 超出物理文件末尾 (8 + {header_len} > {file_size})：{path.name}"
            )
        raw_header = f.read(header_len)

    try:
        header_obj = json.loads(raw_header.decode("utf-8"))
    except Exception as exc:
        raise VerificationFailedError(f"Safetensors JSON Header 解析失败 ({path.name})：{exc}") from exc

    if not isinstance(header_obj, dict):
        raise VerificationFailedError(f"Safetensors Header 顶层不是 JSON 对象：{path.name}")

    data_section_size = file_size - 8 - header_len
    tensor_count = 0
    param_count = 0
    max_offset_end = 0
    dtypes_seen: set[str] = set()

    for key, spec in header_obj.items():
        if key == "__metadata__":
            continue
        if not isinstance(spec, dict):
            raise VerificationFailedError(f"张量元数据项非法 ({key})：{path.name}")

        dtype = str(spec.get("dtype") or "").upper()
        shape = spec.get("shape")
        offsets = spec.get("data_offsets")
        if not dtype or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise VerificationFailedError(f"张量 {key} 缺少合法的 dtype/shape/data_offsets：{path.name}")

        begin, end = int(offsets[0]), int(offsets[1])
        if begin < 0 or end < begin or end > data_section_size:
            raise VerificationFailedError(
                f"张量 {key} 偏移越界 [{begin}, {end}) > 数据区总长 {data_section_size}（文件疑似截断）：{path.name}"
            )

        numel = 1
        for dim in shape:
            d_int = int(dim)
            if d_int < 0:
                raise VerificationFailedError(f"张量 {key} 存在负维度 {shape}：{path.name}")
            numel *= d_int

        itemsize = SAFETENSORS_DTYPE_SIZES.get(dtype)
        if itemsize is not None and numel * itemsize != (end - begin):
            raise VerificationFailedError(
                f"张量 {key} 字节长度不匹配：shape={shape}*{dtype}({itemsize}B)={numel * itemsize} != {end - begin}"
            )

        tensor_count += 1
        param_count += numel
        dtypes_seen.add(dtype)
        if end > max_offset_end:
            max_offset_end = end

    if tensor_count > 0 and max_offset_end != data_section_size:
        raise VerificationFailedError(
            f"Safetensors 数据区末尾未闭合：张量终点 {max_offset_end} != 实际数据区 {data_section_size} ({path.name})"
        )

    return {
        "header_bytes": header_len,
        "tensor_count": tensor_count,
        "param_count": param_count,
        "dtypes": sorted(dtypes_seen),
    }


async def verify_single_downloaded_file(
    file_path: Path,
    rel_path: str,
    expected_size: int,
    expected_sha256: str,
) -> FileVerificationReport:
    """Runs Layers 1, 2, and 3 on a completed file before atomic promotion."""
    if not file_path.exists():
        return FileVerificationReport(
            rel_path=rel_path,
            ok=False,
            actual_size=0,
            sha256="",
            error="落盘临时文件不存在",
        )

    actual_size, actual_sha256 = await asyncio.to_thread(compute_file_sha256_sync, file_path)

    # Layer 1: Exact physical size check
    if expected_size > 0 and actual_size != expected_size:
        return FileVerificationReport(
            rel_path=rel_path,
            ok=False,
            actual_size=actual_size,
            sha256=actual_sha256,
            error=f"文件字节数不匹配：实测 {actual_size} B != 预期 {expected_size} B",
        )

    # Layer 2: Cryptographic SHA-256 check
    exp_hash = (expected_sha256 or "").strip().lower()
    if exp_hash and len(exp_hash) == 64 and actual_sha256 != exp_hash:
        return FileVerificationReport(
            rel_path=rel_path,
            ok=False,
            actual_size=actual_size,
            sha256=actual_sha256,
            error=f"SHA-256 哈希校验失败：实测 {actual_sha256[:12]}... != 官方 {exp_hash[:12]}...",
        )

    # Layer 3: Structural file header sanity check
    low_name = rel_path.lower()
    if low_name.endswith(".safetensors"):
        try:
            st_info = await asyncio.to_thread(inspect_safetensors_header_sync, file_path)
            return FileVerificationReport(
                rel_path=rel_path,
                ok=True,
                actual_size=actual_size,
                sha256=actual_sha256,
                header_checked=True,
                header_ok=True,
                tensor_count=st_info["tensor_count"],
                param_count=st_info["param_count"],
                dtypes=st_info["dtypes"],
            )
        except VerificationFailedError as exc:
            return FileVerificationReport(
                rel_path=rel_path,
                ok=False,
                actual_size=actual_size,
                sha256=actual_sha256,
                header_checked=True,
                header_ok=False,
                error=str(exc),
            )

    if low_name.endswith(".json"):
        try:
            text = await asyncio.to_thread(file_path.read_text, "utf-8")
            json.loads(text)
        except Exception as exc:
            return FileVerificationReport(
                rel_path=rel_path,
                ok=False,
                actual_size=actual_size,
                sha256=actual_sha256,
                header_checked=True,
                header_ok=False,
                error=f"JSON 配置文件语法损坏 ({rel_path})：{exc}",
            )

    return FileVerificationReport(
        rel_path=rel_path,
        ok=True,
        actual_size=actual_size,
        sha256=actual_sha256,
        header_checked=low_name.endswith(".json"),
        header_ok=True,
    )


def verify_repo_completeness_and_extract_metadata(
    model_dir: Path,
    verified_reports: list[FileVerificationReport],
) -> tuple[str, dict[str, Any]]:
    """Checks index.json shard completeness, builds manifest root SHA-256, and extracts config.json metadata."""
    verified_paths = {r.rel_path.replace("\\", "/") for r in verified_reports if r.ok}

    # 1. Verify multi-shard index completeness
    st_index_path = model_dir / "model.safetensors.index.json"
    if st_index_path.exists():
        idx_obj = json.loads(st_index_path.read_text(encoding="utf-8"))
        weight_map = idx_obj.get("weight_map") or {}
        required_shards = {str(v).strip("/") for v in weight_map.values()}
        missing_shards = sorted(required_shards - verified_paths)
        if missing_shards:
            raise VerificationFailedError(
                f"分片索引完整性校验未通过：缺少 {len(missing_shards)} 个必需权重分片 ({', '.join(missing_shards[:4])})"
            )

    # 2. Deterministic aggregate manifest SHA-256
    manifest_lines = [
        f"{r.rel_path.replace(chr(92), '/')}:{r.actual_size}:{r.sha256}"
        for r in sorted(verified_reports, key=lambda x: x.rel_path)
    ]
    manifest_sha256 = hashlib.sha256("\n".join(manifest_lines).encode("utf-8")).hexdigest().lower()

    # 3. Extract structural metadata from config.json / adapter_config.json + safetensors headers
    total_params = sum(r.param_count for r in verified_reports)
    all_dtypes = sorted({dt for r in verified_reports for dt in r.dtypes})
    total_tensors = sum(r.tensor_count for r in verified_reports)

    meta: dict[str, Any] = {
        "verified_file_count": len(verified_reports),
        "total_bytes": sum(r.actual_size for r in verified_reports),
        "total_tensors": total_tensors,
        "measured_params": total_params,
        "measured_params_b": round(total_params / 1e9, 3) if total_params > 0 else None,
        "tensor_dtypes": all_dtypes,
    }

    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                meta.update(
                    {
                        "architectures": cfg.get("architectures") or [],
                        "model_type": cfg.get("model_type") or "",
                        "num_hidden_layers": cfg.get("num_hidden_layers"),
                        "hidden_size": cfg.get("hidden_size"),
                        "intermediate_size": cfg.get("intermediate_size"),
                        "num_attention_heads": cfg.get("num_attention_heads"),
                        "num_key_value_heads": cfg.get("num_key_value_heads"),
                        "vocab_size": cfg.get("vocab_size"),
                        "max_position_embeddings": cfg.get("max_position_embeddings"),
                        "torch_dtype": str(cfg.get("torch_dtype") or cfg.get("dtype") or ""),
                        "rope_theta": cfg.get("rope_theta"),
                        "num_local_experts": cfg.get("num_local_experts") or cfg.get("n_routed_experts"),
                        "num_experts_per_tok": cfg.get("num_experts_per_tok"),
                    }
                )
        except Exception:
            pass

    adapter_cfg_path = model_dir / "adapter_config.json"
    if adapter_cfg_path.exists():
        try:
            acfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
            if isinstance(acfg, dict):
                meta["weight_kind"] = "adapter"
                meta["peft_type"] = acfg.get("peft_type") or "LORA"
                meta["base_model_name_or_path"] = acfg.get("base_model_name_or_path") or ""
                meta["lora_r"] = acfg.get("r")
                meta["lora_alpha"] = acfg.get("lora_alpha")
        except Exception:
            pass
    else:
        meta["weight_kind"] = "full"

    return manifest_sha256, meta
