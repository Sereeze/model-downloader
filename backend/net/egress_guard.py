"""Sub-1KB Egress Fingerprint Guard to prove Direct Channel is exiting via China Mainland ISP.

Before transferring multi-GB model shards, sends a tiny (<1 KB) probe over the
PhysicalNicDirectBackend to verify the public egress IP / Geo is domestic direct,
tripping a hard circuit breaker if any driver-level hook hijacks traffic to a VPN node.
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Any

from backend.net.dual_transport import DualNetworkManager


class EgressCircuitBreakerError(RuntimeError):
    """Raised when the direct channel fails domestic egress verification."""


@dataclass
class EgressCheckResult:
    ok: bool
    nic_name: str
    nic_description: str
    if_index: int
    local_ipv4: str
    public_ip: str
    country_or_isp: str
    is_domestic_direct: bool
    probe_source: str
    checked_at: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


OVERSEAS_INDICATORS = (
    "united states",
    "usa",
    "japan",
    "singapore",
    "hong kong",
    "taiwan",
    "germany",
    "netherlands",
    "united kingdom",
    "korea",
    "cloudflare warp",
    "美国",
    "日本",
    "新加坡",
    "香港",
    "台湾",
    "韩国",
    "德国",
    "英国",
)

DOMESTIC_INDICATORS = (
    "china",
    "cn",
    "中国",
    "电信",
    "联通",
    "移动",
    "教育网",
    "铁通",
    "广电",
    "北京",
    "上海",
    "广东",
    "江苏",
    "浙江",
    "四川",
    "湖北",
    "陕西",
    "安徽",
    "山东",
    "河南",
    "湖南",
    "福建",
    "天津",
    "重庆",
)


class EgressGuard:
    """Caches and verifies physical-NIC domestic direct egress before bulk transfers."""

    def __init__(self, net_mgr: DualNetworkManager, cache_ttl_sec: float = 300.0) -> None:
        self.net_mgr = net_mgr
        self.cache_ttl_sec = cache_ttl_sec
        self._last_result: EgressCheckResult | None = None

    def get_cached_status(self) -> dict[str, Any] | None:
        return self._last_result.to_dict() if self._last_result else None

    async def verify_domestic_egress(self, force: bool = False) -> EgressCheckResult:
        now = time.time()
        if (
            not force
            and self._last_result is not None
            and self._last_result.ok
            and (now - self._last_result.checked_at) < self.cache_ttl_sec
        ):
            return self._last_result

        nic = self.net_mgr.get_active_physical_nic(force_refresh=force)
        async with self.net_mgr.create_direct_client(provider_name="egress-probe", timeout=6.0) as client:
            # Probe 1: myip.ipip.net (returns e.g. "当前 IP：x.x.x.x  来自于：中国 江苏 南京 电信")
            try:
                resp = await client.get("https://myip.ipip.net")
                if resp.status_code == 200 and resp.text:
                    txt = resp.text.strip()
                    ip_match = re.search(r"(\d{1,3}(?:\.\d{1,3}){3})", txt)
                    pub_ip = ip_match.group(1) if ip_match else ""
                    low = txt.lower()
                    is_overseas = any(k in low for k in OVERSEAS_INDICATORS)
                    is_cn = ("中国" in txt or any(k in low for k in DOMESTIC_INDICATORS)) and not is_overseas
                    res = EgressCheckResult(
                        ok=is_cn,
                        nic_name=nic.friendly_name,
                        nic_description=nic.description,
                        if_index=nic.if_index,
                        local_ipv4=nic.ipv4_address,
                        public_ip=pub_ip,
                        country_or_isp=txt[:100],
                        is_domestic_direct=is_cn,
                        probe_source="myip.ipip.net",
                        checked_at=now,
                        message=(
                            f"物理网卡 [{nic.friendly_name} #{nic.if_index}] 直连出口校验通过（国内运营商直出）"
                            if is_cn
                            else f"警告：直连通道检测到疑似境外/代理出口 ({txt[:80]})，已触发防偷跑熔断！"
                        ),
                    )
                    self._last_result = res
                    if not res.ok:
                        raise EgressCircuitBreakerError(res.message)
                    return res
            except EgressCircuitBreakerError:
                raise
            except Exception:
                pass

            # Probe 2: speed.cloudflare.com/meta or 4.ipw.cn fallback
            try:
                resp = await client.get("https://speed.cloudflare.com/meta")
                if resp.status_code == 200:
                    meta = resp.json()
                    country = str(meta.get("country") or "").upper()
                    pub_ip = str(meta.get("clientIp") or "")
                    org = str(meta.get("asOrganization") or "")
                    is_cn = country == "CN"
                    res = EgressCheckResult(
                        ok=is_cn,
                        nic_name=nic.friendly_name,
                        nic_description=nic.description,
                        if_index=nic.if_index,
                        local_ipv4=nic.ipv4_address,
                        public_ip=pub_ip,
                        country_or_isp=f"{country} {org}".strip(),
                        is_domestic_direct=is_cn,
                        probe_source="cloudflare-meta",
                        checked_at=now,
                        message=(
                            f"物理网卡 [{nic.friendly_name} #{nic.if_index}] 直连出口校验通过 ({country} {org})"
                            if is_cn
                            else f"警告：直连通道出口国家为 {country} ({org}) 非中国大陆直连，已触发硬熔断！"
                        ),
                    )
                    self._last_result = res
                    if not res.ok:
                        raise EgressCircuitBreakerError(res.message)
                    return res
            except EgressCircuitBreakerError:
                raise
            except Exception:
                pass

            # Probe 3: 4.ipw.cn plain IPv4 domestic echo
            try:
                resp = await client.get("https://4.ipw.cn")
                if resp.status_code == 200 and re.match(r"^\d{1,3}(\.\d{1,3}){3}$", resp.text.strip()):
                    pub_ip = resp.text.strip()
                    res = EgressCheckResult(
                        ok=True,
                        nic_name=nic.friendly_name,
                        nic_description=nic.description,
                        if_index=nic.if_index,
                        local_ipv4=nic.ipv4_address,
                        public_ip=pub_ip,
                        country_or_isp="4.ipw.cn 国内栈可达",
                        is_domestic_direct=True,
                        probe_source="4.ipw.cn",
                        checked_at=now,
                        message=f"物理网卡 [{nic.friendly_name} #{nic.if_index}] 国内 IPv4 直连可达 ({pub_ip})",
                    )
                    self._last_result = res
                    return res
            except Exception as exc:
                res = EgressCheckResult(
                    ok=False,
                    nic_name=nic.friendly_name,
                    nic_description=nic.description,
                    if_index=nic.if_index,
                    local_ipv4=nic.ipv4_address,
                    public_ip="",
                    country_or_isp="未知",
                    is_domestic_direct=False,
                    probe_source="failed",
                    checked_at=now,
                    message=f"物理网卡 [{nic.friendly_name}] 国内直连出口探测无响应：{exc}",
                )
                self._last_result = res
                raise EgressCircuitBreakerError(res.message) from exc

        raise EgressCircuitBreakerError("国内直连出口探针未能确认安全出口，已阻止大流量下载")
