"""RFC 1035 Domestic DNS Resolver bound strictly to the physical NIC via IP_UNICAST_IF.

Bypasses Windows Global TUN Fake-IP DNS hijacking (198.18.0.0/15) without relying
on OS default getaddrinfo or third-party binary packages.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import random
import socket
import ssl
import struct
import time
import urllib.parse
from typing import Iterable

IP_UNICAST_IF = 31
FAKE_IP_NETWORK = ipaddress.IPv4Network("198.18.0.0/15")


class FakeIpDetectedError(RuntimeError):
    """Raised when a resolved IP falls into the TUN Fake-IP or invalid range."""


class DirectDnsResolutionError(RuntimeError):
    """Raised when all physical-NIC domestic DNS queries fail."""


def is_valid_public_or_cdn_ipv4(ip_str: str) -> bool:
    try:
        addr = ipaddress.IPv4Address(ip_str)
    except ipaddress.AddressValueError:
        return False
    if addr in FAKE_IP_NETWORK:
        return False
    if addr.is_loopback or addr.is_unspecified or addr.is_link_local or addr.is_multicast:
        return False
    return True


def _build_dns_a_query(hostname: str, tx_id: int) -> bytes:
    # Header: ID, Flags=0x0100 (RD=1), QDCOUNT=1, ANCOUNT=0, NSCOUNT=0, ARCOUNT=0
    header = struct.pack("!HHHHHH", tx_id, 0x0100, 1, 0, 0, 0)
    labels = hostname.strip(".").encode("idna").split(b".")
    qname = b"".join(struct.pack("!B", len(lbl)) + lbl for lbl in labels if lbl) + b"\x00"
    question = qname + struct.pack("!HH", 1, 1)  # QTYPE=A (1), QCLASS=IN (1)
    return header + question


def _skip_dns_name(packet: bytes, offset: int) -> int:
    length = len(packet)
    while offset < length:
        b = packet[offset]
        if b == 0:
            return offset + 1
        if (b & 0xC0) == 0xC0:
            return offset + 2
        offset += 1 + b
    raise ValueError("Truncated DNS name in packet")


def _parse_dns_a_response(packet: bytes, expected_tx_id: int) -> tuple[list[str], int]:
    if len(packet) < 12:
        raise ValueError("DNS packet shorter than 12-byte header")
    tx_id, flags, qdcount, ancount, _, _ = struct.unpack("!HHHHHH", packet[:12])
    if tx_id != expected_tx_id:
        raise ValueError("DNS transaction ID mismatch")
    rcode = flags & 0x000F
    if rcode != 0:
        raise ValueError(f"DNS server returned RCODE={rcode}")

    offset = 12
    for _ in range(qdcount):
        offset = _skip_dns_name(packet, offset)
        offset += 4  # QTYPE + QCLASS

    ips: list[str] = []
    min_ttl = 300
    for _ in range(ancount):
        offset = _skip_dns_name(packet, offset)
        if offset + 10 > len(packet):
            break
        rtype, rclass, ttl, rdlength = struct.unpack("!HHIH", packet[offset : offset + 10])
        offset += 10
        rdata = packet[offset : offset + rdlength]
        offset += rdlength
        if rtype == 1 and rclass == 1 and rdlength == 4:
            ip_str = socket.inet_ntoa(rdata)
            ips.append(ip_str)
            min_ttl = max(30, min(min_ttl, int(ttl)))
    return ips, min_ttl


class PhysicalNicDnsResolver:
    """Resolves domain names via domestic public DNS bound strictly to the physical NIC."""

    def __init__(
        self,
        dns_servers: Iterable[str] = ("223.5.5.5", "119.29.29.29", "180.76.76.76"),
    ) -> None:
        self.dns_servers = tuple(dns_servers)
        self._cache: dict[str, tuple[str, float]] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    async def resolve_ipv4(
        self,
        host: str,
        if_index: int,
        local_ip: str = "",
        timeout: float = 2.5,
    ) -> str:
        # Already an IPv4 literal?
        try:
            addr = ipaddress.IPv4Address(host)
            if addr in FAKE_IP_NETWORK:
                raise FakeIpDetectedError(f"拦截到 TUN Fake-IP 地址：{host}，已阻断直连请求防偷跑流量")
            if addr.is_loopback:
                return host
            if not is_valid_public_or_cdn_ipv4(host):
                raise FakeIpDetectedError(f"非法目标 IPv4 地址：{host}")
            return host
        except ipaddress.AddressValueError:
            pass

        if host.lower() == "localhost":
            return "127.0.0.1"

        now = time.monotonic()
        cached = self._cache.get(host.lower())
        if cached and cached[1] > now:
            return cached[0]

        errors: list[str] = []
        for dns_ip in self.dns_servers:
            try:
                ips, ttl = await asyncio.to_thread(
                    self._query_single_server_sync,
                    host,
                    dns_ip,
                    if_index,
                    local_ip,
                    timeout,
                )
                for ip_str in ips:
                    if ipaddress.IPv4Address(ip_str) in FAKE_IP_NETWORK:
                        raise FakeIpDetectedError(
                            f"DNS ({dns_ip}) 返回了 TUN Fake-IP {ip_str} ({host})，怀疑底层驱动劫持了 DNS！"
                        )
                    if is_valid_public_or_cdn_ipv4(ip_str):
                        self._cache[host.lower()] = (ip_str, now + ttl)
                        return ip_str
                errors.append(f"{dns_ip}: empty A record")
            except FakeIpDetectedError:
                raise
            except Exception as exc:
                errors.append(f"{dns_ip}: {exc}")

        # Fallback: AliDNS DoH over port 443 bound strictly to physical NIC (survives campus port-53 firewall)
        for doh_ip in ("223.5.5.5", "223.6.6.6"):
            try:
                ips, ttl = await asyncio.to_thread(
                    self._query_alidns_doh_sync,
                    host,
                    doh_ip,
                    if_index,
                    local_ip,
                    timeout + 1.0,
                )
                for ip_str in ips:
                    if ipaddress.IPv4Address(ip_str) in FAKE_IP_NETWORK:
                        raise FakeIpDetectedError(
                            f"DoH ({doh_ip}) 返回了 TUN Fake-IP {ip_str} ({host})！"
                        )
                    if is_valid_public_or_cdn_ipv4(ip_str):
                        self._cache[host.lower()] = (ip_str, now + ttl)
                        return ip_str
                errors.append(f"DoH({doh_ip}): empty A record")
            except FakeIpDetectedError:
                raise
            except Exception as exc:
                errors.append(f"DoH({doh_ip}): {exc}")

        raise DirectDnsResolutionError(
            f"无法通过物理网卡直连国内 DNS/DoH 解析域名 {host}：{'; '.join(errors)}"
        )

    @staticmethod
    def _query_single_server_sync(
        host: str,
        dns_server: str,
        if_index: int,
        local_ip: str,
        timeout: float,
    ) -> tuple[list[str], int]:
        tx_id = random.randint(1, 0xFFFF)
        query = _build_dns_a_query(host, tx_id)
        if_bytes = struct.pack("!I", if_index)

        # 1. Fast UDP query bound to physical NIC
        udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            udp_sock.settimeout(timeout)
            if if_index > 0:
                udp_sock.setsockopt(socket.IPPROTO_IP, IP_UNICAST_IF, if_bytes)
            if local_ip:
                udp_sock.bind((local_ip, 0))
            udp_sock.sendto(query, (dns_server, 53))
            resp, _ = udp_sock.recvfrom(2048)
            # Check TC (truncated) bit 0x0200; if truncated, retry over TCP
            flags = struct.unpack("!H", resp[2:4])[0]
            if not (flags & 0x0200):
                ips, ttl = _parse_dns_a_response(resp, tx_id)
                if ips:
                    return ips, ttl
        except OSError:
            pass
        finally:
            udp_sock.close()

        # 2. TCP DNS fallback bound to physical NIC
        tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            tcp_sock.settimeout(timeout)
            if if_index > 0:
                tcp_sock.setsockopt(socket.IPPROTO_IP, IP_UNICAST_IF, if_bytes)
            if local_ip:
                tcp_sock.bind((local_ip, 0))
            tcp_sock.connect((dns_server, 53))
            framed = struct.pack("!H", len(query)) + query
            tcp_sock.sendall(framed)
            len_hdr = tcp_sock.recv(2)
            if len(len_hdr) < 2:
                raise OSError("TCP DNS short length header")
            msg_len = struct.unpack("!H", len_hdr)[0]
            chunks = bytearray()
            while len(chunks) < msg_len:
                part = tcp_sock.recv(msg_len - len(chunks))
                if not part:
                    break
                chunks.extend(part)
            return _parse_dns_a_response(bytes(chunks), tx_id)
        finally:
            tcp_sock.close()

    @staticmethod
    def _query_alidns_doh_sync(
        host: str,
        doh_ip: str,
        if_index: int,
        local_ip: str,
        timeout: float,
    ) -> tuple[list[str], int]:
        """Queries AliDNS JSON DoH (https://223.5.5.5/resolve) directly over physical NIC TCP/443."""
        if_bytes = struct.pack("!I", if_index)
        raw_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            raw_sock.settimeout(timeout)
            if if_index > 0:
                raw_sock.setsockopt(socket.IPPROTO_IP, IP_UNICAST_IF, if_bytes)
            if local_ip:
                raw_sock.bind((local_ip, 0))
            raw_sock.connect((doh_ip, 443))
            ctx = ssl.create_default_context()
            with ctx.wrap_socket(raw_sock, server_hostname=doh_ip) as tls_sock:
                qs = urllib.parse.urlencode({"name": host, "type": "1"})
                req = (
                    f"GET /resolve?{qs} HTTP/1.1\r\n"
                    f"Host: {doh_ip}\r\n"
                    f"Accept: application/dns-json\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii")
                tls_sock.sendall(req)
                buf = bytearray()
                while True:
                    chunk = tls_sock.recv(4096)
                    if not chunk:
                        break
                    buf.extend(chunk)
            sep = buf.find(b"\r\n\r\n")
            if sep < 0:
                raise ValueError("Invalid HTTP response from DoH")
            body = bytes(buf[sep + 4 :])
            # Handle simple HTTP/1.1 body or JSON object slice
            start_idx = body.find(b"{")
            end_idx = body.rfind(b"}")
            if start_idx < 0 or end_idx < start_idx:
                raise ValueError("No JSON payload in DoH response")
            payload = json.loads(body[start_idx : end_idx + 1].decode("utf-8", errors="replace"))
            ips: list[str] = []
            min_ttl = 300
            for ans in payload.get("Answer") or []:
                if int(ans.get("type", 0)) == 1 and ans.get("data"):
                    ips.append(str(ans["data"]).strip())
                    min_ttl = max(30, min(min_ttl, int(ans.get("TTL", 300))))
            return ips, min_ttl
        finally:
            try:
                raw_sock.close()
            except OSError:
                pass

