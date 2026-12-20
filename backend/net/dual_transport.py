"""Dual-channel HTTP transports + real-time byte metering + Hard VPN Gate enforcement.

Channel 1 (DIRECT):
  - Strictly binds every socket via Winsock IP_UNICAST_IF BEFORE connect()
  - Resolves hostnames via PhysicalNicDnsResolver (bypasses TUN 198.18.0.0/15 Fake-IP)
  - Preserves original hostname for TLS SNI & SSL verification
  - Sets trust_env=False so HTTP_PROXY/HTTPS_PROXY are completely ignored

Channel 2 (VPN):
  - Uses default OS TUN stack (or optional explicit proxy URL)
  - Physically locked behind an active VpnApprovalTicket + daily VPN budget cap
  - Trips VpnBudgetExceededError immediately mid-stream if cap is reached
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import ssl
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import anyio
import httpcore
import httpx
from anyio._backends._asyncio import SocketStream, StreamProtocol
from httpcore._backends.anyio import AnyIOStream

from backend.db.repository import StateRepository
from backend.net.direct_dns import FAKE_IP_NETWORK, PhysicalNicDnsResolver
from backend.net.nic_discovery import PhysicalNicInfo, select_best_physical_nic

IP_UNICAST_IF = 31


class VpnGateLockedError(PermissionError):
    """Raised when code attempts to open VPN transport without an active user approval ticket."""


class VpnBudgetExceededError(RuntimeError):
    """Raised when VPN wire bytes exceed either the per-task approval cap or daily circuit breaker."""


class PhysicalNicUnavailableError(RuntimeError):
    """Raised when no active physical NIC can be bound to bypass Global TUN."""


@dataclass
class VpnSessionContext:
    task_id: str
    approval_id: str
    provider_name: str = "hf-official"


class DualTrackTrafficMeter:
    """Thread-safe sliding-window speed meter + periodic SQLite traffic ledger flusher."""

    def __init__(self, repo: StateRepository) -> None:
        self.repo = repo
        self._lock = threading.Lock()
        self._direct_samples: deque[tuple[float, int]] = deque()
        self._vpn_samples: deque[tuple[float, int]] = deque()
        self._task_samples: dict[str, deque[tuple[float, int]]] = {}
        self._pending_ledger: dict[tuple[str, str], int] = {}
        self._session_direct_bytes = 0
        self._session_vpn_bytes = 0
        self._last_flush = time.monotonic()

    def record_bytes(
        self,
        channel: str,
        provider: str,
        nbytes: int,
        task_id: str | None = None,
        vpn_ctx: VpnSessionContext | None = None,
    ) -> None:
        if nbytes <= 0:
            return
        now = time.monotonic()
        flush_batch: dict[tuple[str, str], int] | None = None

        with self._lock:
            if channel == "VPN":
                self._session_vpn_bytes += nbytes
                self._vpn_samples.append((now, nbytes))
            else:
                self._session_direct_bytes += nbytes
                self._direct_samples.append((now, nbytes))

            if task_id:
                q = self._task_samples.setdefault(task_id, deque())
                q.append((now, nbytes))
                self._prune_deque(q, now, window=3.0)

            self._prune_deque(self._direct_samples, now, window=3.0)
            self._prune_deque(self._vpn_samples, now, window=3.0)

            key = (channel, provider or ("hf-official" if channel == "VPN" else "direct"))
            self._pending_ledger[key] = self._pending_ledger.get(key, 0) + nbytes

            if now - self._last_flush >= 0.8 or sum(self._pending_ledger.values()) >= 2 * 1024 * 1024:
                flush_batch = dict(self._pending_ledger)
                self._pending_ledger.clear()
                self._last_flush = now

        if flush_batch:
            # Offload SQLite write transaction off the asyncio network event loop thread!
            threading.Thread(
                target=self._flush_batch_sync,
                args=(flush_batch,),
                daemon=True,
            ).start()

        # Enforce strict VPN ticket & daily circuit-breaker caps on every VPN packet
        if channel == "VPN":
            if vpn_ctx is None:
                raise VpnGateLockedError("未携带有效 VPN 审批上下文，已阻断代理连接！")
            ok, consumed, cap = self.repo.consume_vpn_ticket_bytes(vpn_ctx.approval_id, nbytes)
            if not ok:
                self.flush()
                raise VpnBudgetExceededError(
                    f"已触达您设定的单次 VPN 流量上限（已用 {consumed / (1024*1024):.1f} MB / 上限 {cap / (1024*1024):.1f} MB），已自动熔断暂停！"
                )
            summary = self.repo.get_traffic_summary()
            if summary["vpn_daily_limit_bytes"] > 0 and summary["today_vpn_bytes"] >= summary["vpn_daily_limit_bytes"]:
                self.flush()
                raise VpnBudgetExceededError(
                    f"已触达今日全局 VPN 流量熔断上限（{summary['vpn_daily_limit_bytes'] / (1024*1024):.0f} MB），代理通道已自动锁死！"
                )

    def _flush_batch_sync(self, batch: dict[tuple[str, str], int]) -> None:
        for (ch, prov), b in batch.items():
            try:
                self.repo.record_wire_traffic(ch, prov, b)
            except Exception:
                pass

    def flush(self) -> None:
        with self._lock:
            batch = dict(self._pending_ledger)
            self._pending_ledger.clear()
            self._last_flush = time.monotonic()
        for (ch, prov), b in batch.items():
            self.repo.record_wire_traffic(ch, prov, b)

    def get_live_rates(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            self._prune_deque(self._direct_samples, now, window=3.0)
            self._prune_deque(self._vpn_samples, now, window=3.0)
            direct_bps = sum(b for _, b in self._direct_samples) / 3.0
            vpn_bps = sum(b for _, b in self._vpn_samples) / 3.0
            task_bps: dict[str, float] = {}
            for tid, q in list(self._task_samples.items()):
                self._prune_deque(q, now, window=3.0)
                if q:
                    task_bps[tid] = sum(b for _, b in q) / 3.0
                else:
                    self._task_samples.pop(tid, None)
            return {
                "direct_speed_bps": round(direct_bps, 1),
                "vpn_speed_bps": round(vpn_bps, 1),
                "session_direct_bytes": self._session_direct_bytes,
                "session_vpn_bytes": self._session_vpn_bytes,
                "task_speeds_bps": task_bps,
            }

    @staticmethod
    def _prune_deque(q: deque[tuple[float, int]], now: float, window: float = 3.0) -> None:
        cutoff = now - window
        while q and q[0][0] < cutoff:
            q.popleft()


class MeteredAsyncStream(httpcore.AsyncNetworkStream):
    """Wraps an httpcore AsyncNetworkStream to count every raw/TLS wire byte."""

    def __init__(
        self,
        inner: httpcore.AsyncNetworkStream,
        channel: str,
        provider_getter: Callable[[], str],
        meter: DualTrackTrafficMeter,
        task_id: str | None = None,
        vpn_ctx: VpnSessionContext | None = None,
    ) -> None:
        self._inner = inner
        self._channel = channel
        self._provider_getter = provider_getter
        self._meter = meter
        self._task_id = task_id
        self._vpn_ctx = vpn_ctx

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        data = await self._inner.read(max_bytes=max_bytes, timeout=timeout)
        if data:
            self._meter.record_bytes(
                self._channel,
                self._provider_getter(),
                len(data),
                task_id=self._task_id,
                vpn_ctx=self._vpn_ctx,
            )
        return data

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        if buffer:
            self._meter.record_bytes(
                self._channel,
                self._provider_getter(),
                len(buffer),
                task_id=self._task_id,
                vpn_ctx=self._vpn_ctx,
            )
        await self._inner.write(buffer=buffer, timeout=timeout)

    async def aclose(self) -> None:
        self._meter.flush()
        await self._inner.aclose()

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        tls_inner = await self._inner.start_tls(
            ssl_context=ssl_context,
            server_hostname=server_hostname,
            timeout=timeout,
        )
        return MeteredAsyncStream(
            tls_inner,
            channel=self._channel,
            provider_getter=self._provider_getter,
            meter=self._meter,
            task_id=self._task_id,
            vpn_ctx=self._vpn_ctx,
        )

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class PhysicalNicDirectBackend(httpcore.AsyncNetworkBackend):
    """Forces TCP SYN & DNS strictly through physical NIC via Winsock IP_UNICAST_IF."""

    def __init__(
        self,
        nic_supplier: Callable[[], PhysicalNicInfo],
        dns_resolver: PhysicalNicDnsResolver,
        meter: DualTrackTrafficMeter,
        provider_getter: Callable[[], str],
        task_id: str | None = None,
    ) -> None:
        self._nic_supplier = nic_supplier
        self._dns = dns_resolver
        self._meter = meter
        self._provider_getter = provider_getter
        self._task_id = task_id

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        is_loopback_target = host.lower() == "localhost" or host.startswith("127.")
        if is_loopback_target:
            real_ip = "127.0.0.1"
            if_index = 0
            bind_ip = ""
        else:
            nic = self._nic_supplier()
            if_index = nic.if_index
            bind_ip = nic.ipv4_address
            real_ip = await self._dns.resolve_ipv4(
                host, if_index=if_index, local_ip=bind_ip, timeout=min(timeout or 4.0, 4.0)
            )
            if ipaddress.IPv4Address(real_ip) in FAKE_IP_NETWORK:
                raise httpcore.ConnectError(f"阻断 TUN Fake-IP {real_ip} ({host})")

        loop = asyncio.get_running_loop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setblocking(False)
            if if_index > 0:
                # CRITICAL: Set IP_UNICAST_IF BEFORE bind() and BEFORE sock_connect()
                sock.setsockopt(socket.IPPROTO_IP, IP_UNICAST_IF, struct.pack("!I", if_index))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if bind_ip:
                sock.bind((bind_ip, 0))
            if socket_options:
                for opt in socket_options:
                    sock.setsockopt(*opt)

            connect_coro = loop.sock_connect(sock, (real_ip, port))
            if timeout is not None:
                await asyncio.wait_for(connect_coro, timeout=timeout)
            else:
                await connect_coro

            transport, protocol = await loop.create_connection(StreamProtocol, sock=sock)
            transport.pause_reading()
            anyio_stream = AnyIOStream(SocketStream(transport, protocol))
            return MeteredAsyncStream(
                anyio_stream,
                channel="DIRECT",
                provider_getter=self._provider_getter,
                meter=self._meter,
                task_id=self._task_id,
            )
        except Exception as exc:
            try:
                sock.close()
            except OSError:
                pass
            if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
                raise httpcore.ConnectTimeout(str(exc)) from exc
            raise httpcore.ConnectError(str(exc)) from exc

    async def connect_unix_socket(self, *args: Any, **kwargs: Any) -> httpcore.AsyncNetworkStream:
        raise NotImplementedError("Unix sockets not used on Windows")

    async def sleep(self, seconds: float) -> None:
        await anyio.sleep(seconds)


class TunVpnGatedBackend(httpcore.AsyncNetworkBackend):
    """OS TUN network backend strictly gated by an approved VpnSessionContext."""

    def __init__(
        self,
        repo: StateRepository,
        meter: DualTrackTrafficMeter,
        vpn_ctx: VpnSessionContext | None,
    ) -> None:
        self._repo = repo
        self._meter = meter
        self._vpn_ctx = vpn_ctx
        self._inner = httpcore.AnyIOBackend()

    def _assert_ticket_valid(self) -> VpnSessionContext:
        if self._vpn_ctx is None:
            raise VpnGateLockedError("VPN 硬门控已锁定：未经您点击批准，禁止建立任何 VPN 连接！")
        ticket = self._repo.get_vpn_approval(self._vpn_ctx.approval_id)
        if not ticket or ticket["status"] != "APPROVED" or ticket["task_id"] != self._vpn_ctx.task_id:
            raise VpnGateLockedError("VPN 审批令牌无效、已撤销或额度已耗尽，已硬性阻断 VPN 连接！")
        summary = self._repo.get_traffic_summary()
        if summary["vpn_daily_limit_bytes"] > 0 and summary["today_vpn_bytes"] >= summary["vpn_daily_limit_bytes"]:
            raise VpnBudgetExceededError("今日 VPN 流量已达全局熔断上限，无法开启代理连接！")
        return self._vpn_ctx

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        ctx = self._assert_ticket_valid()
        raw_stream = await self._inner.connect_tcp(
            host=host,
            port=port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )
        return MeteredAsyncStream(
            raw_stream,
            channel="VPN",
            provider_getter=lambda: ctx.provider_name,
            meter=self._meter,
            task_id=ctx.task_id,
            vpn_ctx=ctx,
        )

    async def connect_unix_socket(self, *args: Any, **kwargs: Any) -> httpcore.AsyncNetworkStream:
        raise NotImplementedError

    async def sleep(self, seconds: float) -> None:
        await anyio.sleep(seconds)


class DualNetworkManager:
    """Central factory for physical-NIC direct clients and hard-gated VPN clients."""

    def __init__(self, repo: StateRepository, dns_servers: tuple[str, ...] = ("223.5.5.5", "119.29.29.29", "180.76.76.76")) -> None:
        self.repo = repo
        self.meter = DualTrackTrafficMeter(repo)
        self.dns_resolver = PhysicalNicDnsResolver(dns_servers)
        self._cached_nic: tuple[PhysicalNicInfo | None, float] = (None, 0.0)
        # Cache Windows SSLContext once so certificate store isn't reloaded on every file/provider
        self._ssl_ctx = ssl.create_default_context()

    def get_active_physical_nic(self, force_refresh: bool = False) -> PhysicalNicInfo:
        now = time.monotonic()
        if not force_refresh and self._cached_nic[0] is not None and (now - self._cached_nic[1] < 15.0):
            return self._cached_nic[0]
        settings = self.repo.get_settings()
        pref_idx = int(settings.get("preferred_nic_index") or "0")
        nic = select_best_physical_nic(preferred_if_index=pref_idx)
        if nic is None:
            raise PhysicalNicUnavailableError("未检测到可用的物理网卡（WLAN/有线以太网），已暂停直连请求以防误走全局 TUN 代理！")
        self._cached_nic = (nic, now)
        return nic

    def create_direct_client(
        self,
        provider_name: str = "direct",
        task_id: str | None = None,
        timeout: float = 30.0,
    ) -> httpx.AsyncClient:
        transport = httpx.AsyncHTTPTransport(verify=self._ssl_ctx, trust_env=False, retries=0)
        backend = PhysicalNicDirectBackend(
            nic_supplier=self.get_active_physical_nic,
            dns_resolver=self.dns_resolver,
            meter=self.meter,
            provider_getter=lambda: provider_name,
            task_id=task_id,
        )
        transport._pool = httpcore.AsyncConnectionPool(
            ssl_context=self._ssl_ctx,
            max_connections=64,
            max_keepalive_connections=32,
            keepalive_expiry=30.0,
            network_backend=backend,
        )
        return httpx.AsyncClient(
            transport=transport,
            trust_env=False,
            follow_redirects=True,
            timeout=httpx.Timeout(timeout, connect=10.0),
            headers={"User-Agent": "xiandaob-model-downloader/1.0"},
        )

    def create_vpn_client(
        self,
        vpn_ctx: VpnSessionContext | None,
        timeout: float = 45.0,
    ) -> httpx.AsyncClient:
        # Immediately validate before returning usable client, and re-validate on connect_tcp
        backend = TunVpnGatedBackend(repo=self.repo, meter=self.meter, vpn_ctx=vpn_ctx)
        backend._assert_ticket_valid()
        transport = httpx.AsyncHTTPTransport(verify=self._ssl_ctx, trust_env=True, retries=0)
        transport._pool = httpcore.AsyncConnectionPool(
            ssl_context=self._ssl_ctx,
            max_connections=6,
            max_keepalive_connections=4,
            keepalive_expiry=15.0,
            network_backend=backend,
        )
        return httpx.AsyncClient(
            transport=transport,
            trust_env=True,
            follow_redirects=True,
            timeout=httpx.Timeout(timeout, connect=15.0),
            headers={"User-Agent": "xiandaob-model-downloader/1.0"},
        )
