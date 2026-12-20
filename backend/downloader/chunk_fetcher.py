"""Crash-safe HTTP Range Chunk Fetcher with per-chunk exponential backoff retries,
fsync checkpointing, HTML-fallback poisoning guard, and cross-source resume.
"""

from __future__ import annotations

import asyncio
import os
import random
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

import httpx

from backend.db.repository import StateRepository

NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404, 405, 410, 416, 451}


class ChunkDownloadError(RuntimeError):
    """Raised when a specific provider fails to deliver valid range bytes after retries."""


class NonRetryableChunkError(ChunkDownloadError):
    """Raised on permanent errors (401/403/404, broken Range 200, or SPA HTML fallback)."""


class TaskInterruptedError(RuntimeError):
    """Raised when a user pauses or cancels an active task."""


def _fmt_exc(exc: BaseException) -> str:
    msg = str(exc).strip()
    name = type(exc).__name__
    if not msg:
        return name
    if msg.startswith(name):
        return msg
    return f"{name}: {msg}"


def _is_html_poison_response(resp: httpx.Response, part_path: Path) -> bool:
    """Detects SPA mirror pages returning 200 OK text/html instead of 404 for binary/json model files."""
    lower_name = part_path.name.lower()
    if lower_name.endswith((".html.part", ".htm.part")):
        return False
    ctype = (resp.headers.get("Content-Type") or "").lower()
    return "text/html" in ctype


async def _resolve_direct_cdn_edge_url(
    client: httpx.AsyncClient,
    origin_url: str,
    origin_headers: dict[str, str],
) -> tuple[str, dict[str, str]]:
    """Pre-resolves 302 redirects (e.g. hf-mirror.com/resolve -> cdn-lfs.hf-mirror.com) once.

    Avoids hitting the mirror gateway with hundreds of sequential 302 redirect lookups and
    enables full HTTP Keep-Alive socket reuse directly against the storage CDN edge node.
    """
    cur_url = origin_url
    cur_headers = dict(origin_headers)
    origin_host = urllib.parse.urlparse(origin_url).netloc.lower()

    try:
        for _ in range(4):
            probe_hdrs = {**cur_headers, "Range": "bytes=0-0"}
            req = client.build_request("GET", cur_url, headers=probe_hdrs)
            resp = await client.send(req, follow_redirects=False, stream=True)
            status = resp.status_code
            loc = resp.headers.get("Location")
            await resp.aclose()
            if status in (301, 302, 303, 307, 308) and loc:
                next_url = urllib.parse.urljoin(cur_url, loc)
                next_host = urllib.parse.urlparse(next_url).netloc.lower()
                if next_host != origin_host:
                    # Presigned OSS/S3/R2 URLs reject dual Authorization header + query signature
                    cur_headers.pop("Authorization", None)
                cur_url = next_url
                continue
            break
    except Exception:
        return origin_url, dict(origin_headers)

    return cur_url, cur_headers


async def _interruptible_backoff_sleep(
    attempt: int,
    base_delay: float,
    should_abort: Callable[[], str | None],
) -> None:
    delay = base_delay * (2 ** attempt) + random.uniform(0.0, max(0.01, base_delay * 0.25))
    deadline = asyncio.get_running_loop().time() + delay
    while True:
        abort_reason = should_abort()
        if abort_reason:
            raise TaskInterruptedError(abort_reason)
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0:
            return
        await asyncio.sleep(min(0.25, rem))


def _ensure_part_file_sync(part_path: Path, expected_size: int) -> None:
    part_path.parent.mkdir(parents=True, exist_ok=True)
    if not part_path.exists():
        with part_path.open("wb") as f:
            if expected_size > 0:
                f.seek(expected_size - 1)
                f.write(b"\x00")
                f.flush()
                os.fsync(f.fileno())


def _write_chunk_at_offset_sync(part_path: Path, offset: int, data: bytes, do_fsync: bool = False) -> None:
    mode = "r+b" if part_path.exists() else "wb"
    with part_path.open(mode) as f:
        f.seek(offset)
        f.write(data)
        if do_fsync:
            f.flush()
            os.fsync(f.fileno())


def _fsync_part_file_sync(part_path: Path, truncate_to: int | None = None) -> None:
    if not part_path.exists():
        return
    with part_path.open("r+b") as f:
        if truncate_to is not None:
            f.truncate(truncate_to)
        f.flush()
        os.fsync(f.fileno())


async def download_pending_chunks_from_url(
    *,
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    part_path: Path,
    task_id: str,
    file_id: int,
    expected_size: int,
    channel: str,
    provider_name: str,
    repo: StateRepository,
    concurrency: int = 3,
    max_chunk_retries: int = 4,
    retry_backoff_base: float = 0.8,
    should_abort: Callable[[], str | None],
) -> None:
    """Downloads all remaining PENDING chunks for `file_id` from `url` into `part_path`.

    - Retries each transient chunk drop up to `max_chunk_retries` (default 4) times with exponential backoff
    - Does NOT cancel healthy sibling chunks when one chunk encounters an error
    - Protects against broken mirrors returning HTTP 200 on offset > 0 or returning SPA text/html pages
    - Fsyncs every completed chunk to disk BEFORE marking DONE in SQLite.
    """
    chunks = repo.get_file_chunks(file_id)
    pending = [c for c in chunks if c["status"] != "DONE"]
    if not pending:
        return

    await asyncio.to_thread(_ensure_part_file_sync, part_path, expected_size)

    is_unknown_or_single = len(chunks) == 1 and (expected_size <= 0 or pending[0]["end_byte"] < 0)
    write_lock = asyncio.Lock()

    if is_unknown_or_single:
        c0 = pending[0]
        req_headers = dict(headers)
        if c0["end_byte"] >= 0:
            req_headers["Range"] = f"bytes={c0['start_byte']}-{c0['end_byte']}"

        last_err: Exception | None = None
        for attempt in range(max_chunk_retries + 1):
            abort_reason = should_abort()
            if abort_reason:
                raise TaskInterruptedError(abort_reason)
            try:
                async with client.stream("GET", url, headers=req_headers) as resp:
                    if resp.status_code in NON_RETRYABLE_STATUS_CODES:
                        raise NonRetryableChunkError(f"HTTP {resp.status_code}")
                    if resp.status_code not in (200, 206):
                        raise ChunkDownloadError(f"HTTP {resp.status_code}")
                    if _is_html_poison_response(resp, part_path):
                        raise NonRetryableChunkError(f"{provider_name} 返回了 HTML 网页而非模型文件 (疑似未收录)")

                    offset = 0
                    buf = bytearray()
                    async for piece in resp.aiter_bytes(chunk_size=262144):
                        abort_reason = should_abort()
                        if abort_reason:
                            raise TaskInterruptedError(abort_reason)
                        if not piece:
                            continue
                        buf.extend(piece)
                        if len(buf) >= 1024 * 1024:
                            payload = bytes(buf)
                            buf.clear()
                            async with write_lock:
                                await asyncio.to_thread(_write_chunk_at_offset_sync, part_path, offset, payload, False)
                            offset += len(payload)
                    if buf:
                        payload = bytes(buf)
                        buf.clear()
                        async with write_lock:
                            await asyncio.to_thread(_write_chunk_at_offset_sync, part_path, offset, payload, False)
                        offset += len(payload)

                    if expected_size > 0 and offset != expected_size:
                        raise ChunkDownloadError(
                            f"单文件流提前断流：收到 {offset} / {expected_size} B"
                        )
                    await asyncio.to_thread(_fsync_part_file_sync, part_path, offset)
                    await asyncio.to_thread(
                        repo.mark_chunk_done,
                        task_id,
                        file_id,
                        int(c0["chunk_index"]),
                        offset,
                        channel,
                        provider_name,
                    )
                    if expected_size <= 0:
                        await asyncio.to_thread(repo.update_file_status, file_id, "DOWNLOADING", None, None, None, None, offset)
                    return
            except (TaskInterruptedError, NonRetryableChunkError):
                raise
            except Exception as exc:
                last_err = exc if isinstance(exc, Exception) else RuntimeError(str(exc))
                if attempt < max_chunk_retries:
                    await _interruptible_backoff_sleep(attempt, retry_backoff_base, should_abort)
                    continue
        assert last_err is not None
        if isinstance(last_err, ChunkDownloadError):
            raise last_err
        raise ChunkDownloadError(f"{provider_name} 传输失败 (重试 {max_chunk_retries} 次后): {_fmt_exc(last_err)}") from last_err

    # Multi-chunk HTTP Range concurrent fetcher with pre-resolved CDN edge URL caching
    sem = asyncio.Semaphore(max(1, min(concurrency, len(pending))))
    fatal_abort: list[BaseException] = []      # Only TaskInterruptedError / NonRetryableChunkError stop siblings
    chunk_failures: list[BaseException] = []   # Transient exhaustion recorded without killing healthy siblings

    cdn_lock = asyncio.Lock()
    cdn_state: dict[str, Any] = {"url": url, "headers": dict(headers), "expires_at": 0.0}

    async def _get_active_cdn_target(force_refresh: bool = False) -> tuple[str, dict[str, str]]:
        if len(pending) < 2:
            return url, dict(headers)
        now = time.monotonic()
        if not force_refresh and cdn_state["expires_at"] > now:
            return cdn_state["url"], dict(cdn_state["headers"])
        async with cdn_lock:
            now = time.monotonic()
            if not force_refresh and cdn_state["expires_at"] > now:
                return cdn_state["url"], dict(cdn_state["headers"])
            edge_url, edge_hdrs = await _resolve_direct_cdn_edge_url(client, url, headers)
            cdn_state["url"] = edge_url
            cdn_state["headers"] = edge_hdrs
            cdn_state["expires_at"] = time.monotonic() + 210.0
            return edge_url, dict(edge_hdrs)

    # Pre-warm CDN redirect resolution once before fanning out concurrent workers
    await _get_active_cdn_target(force_refresh=True)

    async def _fetch_one_chunk(chunk_row: dict[str, Any]) -> None:
        if fatal_abort:
            return
        async with sem:
            if fatal_abort:
                return

            c_idx = int(chunk_row["chunk_index"])
            start_b = int(chunk_row["start_byte"])
            end_b = int(chunk_row["end_byte"])
            expected_chunk_len = end_b - start_b + 1

            last_chunk_err: BaseException | None = None
            for attempt in range(max_chunk_retries + 1):
                if fatal_abort:
                    return
                abort_reason = should_abort()
                if abort_reason:
                    fatal_abort.append(TaskInterruptedError(abort_reason))
                    return

                target_url, base_hdrs = await _get_active_cdn_target(force_refresh=False)
                req_headers = dict(base_hdrs)
                req_headers["Range"] = f"bytes={start_b}-{end_b}"

                try:
                    async with client.stream("GET", target_url, headers=req_headers) as resp:
                        # If presigned CDN edge URL expired (401/403), refresh from origin_url and retry!
                        if resp.status_code in (401, 403) and target_url != url:
                            await _get_active_cdn_target(force_refresh=True)
                            raise ChunkDownloadError(f"CDN 临时签名直链到期 (HTTP {resp.status_code})，已自动刷新签名")
                        if start_b > 0 and resp.status_code == 200:
                            raise NonRetryableChunkError(
                                f"{provider_name} 未遵循 HTTP Range 请求（请求 offset={start_b} 却返回 200 OK），已阻断写入防损坏！"
                            )
                        if resp.status_code in NON_RETRYABLE_STATUS_CODES:
                            raise NonRetryableChunkError(f"HTTP {resp.status_code}")
                        if resp.status_code not in (200, 206):
                            raise ChunkDownloadError(f"HTTP {resp.status_code}")
                        if _is_html_poison_response(resp, part_path):
                            raise NonRetryableChunkError(f"{provider_name} 返回了 HTML 网页而非模型分块")

                        received = 0
                        cur_offset = start_b
                        buf = bytearray()

                        async for piece in resp.aiter_bytes(chunk_size=262144):
                            abort_reason = should_abort()
                            if abort_reason:
                                raise TaskInterruptedError(abort_reason)
                            if fatal_abort:
                                return
                            if not piece:
                                continue
                            if received + len(piece) > expected_chunk_len:
                                piece = piece[: expected_chunk_len - received]
                            buf.extend(piece)
                            received += len(piece)
                            if len(buf) >= 2 * 1024 * 1024:
                                payload = bytes(buf)
                                buf.clear()
                                async with write_lock:
                                    await asyncio.to_thread(
                                        _write_chunk_at_offset_sync, part_path, cur_offset, payload, False
                                    )
                                cur_offset += len(payload)
                            if received >= expected_chunk_len:
                                break

                        if received != expected_chunk_len:
                            # Do NOT flush partial tail if stream broke early; retry entire 16MB chunk cleanly
                            raise ChunkDownloadError(
                                f"分块 #{c_idx} 流提前中断：收到 {received} / {expected_chunk_len} B"
                            )

                        if buf:
                            payload = bytes(buf)
                            buf.clear()
                            async with write_lock:
                                await asyncio.to_thread(
                                    _write_chunk_at_offset_sync, part_path, cur_offset, payload, True
                                )
                            cur_offset += len(payload)
                        else:
                            async with write_lock:
                                await asyncio.to_thread(_fsync_part_file_sync, part_path, None)

                        await asyncio.to_thread(
                            repo.mark_chunk_done,
                            task_id,
                            file_id,
                            c_idx,
                            received,
                            channel,
                            provider_name,
                        )
                        return
                except (TaskInterruptedError, NonRetryableChunkError) as exc:
                    if not fatal_abort:
                        fatal_abort.append(exc)
                    return
                except BaseException as exc:
                    # Note: VPN budget circuit breaker errors must bubble up immediately without retrying
                    if type(exc).__name__ in ("VpnBudgetExceededError", "VpnGateLockedError"):
                        fatal_abort.append(exc)
                        return
                    last_chunk_err = exc
                    if attempt < max_chunk_retries:
                        try:
                            await _interruptible_backoff_sleep(attempt, retry_backoff_base, should_abort)
                        except TaskInterruptedError as intr:
                            if not fatal_abort:
                                fatal_abort.append(intr)
                            return
                        continue

            if last_chunk_err is not None:
                chunk_failures.append(last_chunk_err)

    await asyncio.gather(*(_fetch_one_chunk(c) for c in pending))

    if fatal_abort:
        err = fatal_abort[0]
        if isinstance(err, (TaskInterruptedError, ChunkDownloadError)):
            raise err
        raise err

    if chunk_failures:
        err0 = chunk_failures[0]
        if isinstance(err0, ChunkDownloadError):
            raise ChunkDownloadError(f"{err0} (单分块已自动退避重试 {max_chunk_retries} 次)") from err0
        raise ChunkDownloadError(
            f"{provider_name} 分块下载闪断 (已自动退避重试 {max_chunk_retries} 次): {_fmt_exc(err0)}"
        ) from err0
