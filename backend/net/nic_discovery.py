"""Windows physical NIC discovery via iphlpapi GetAdaptersAddresses.

Identifies active physical Wi-Fi / Ethernet adapters with real upstream gateways
and filters out virtual/TUN adapters (Wintun, Mihomo, Clash, Sing-box, VMware, WSL, Hyper-V).
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import ipaddress
import socket
import struct
from dataclasses import asdict, dataclass
from typing import Any

AF_INET = 2
GAA_FLAG_INCLUDE_PREFIX = 0x0010
GAA_FLAG_INCLUDE_GATEWAYS = 0x0080
ERROR_BUFFER_OVERFLOW = 111
ERROR_SUCCESS = 0

IF_OPER_STATUS_UP = 1
IF_TYPE_ETHERNET_CSMACD = 6
IF_TYPE_IEEE80211 = 71
IF_TYPE_SOFTWARE_LOOPBACK = 24
IF_TYPE_PROP_VIRTUAL = 53
IF_TYPE_TUNNEL = 131

VIRTUAL_KEYWORDS = (
    "wintun",
    "mihomo",
    "clash",
    "meta",
    "sing-box",
    "singbox",
    "tap-windows",
    "tap adapter",
    "wireguard",
    "tailscale",
    "zerotier",
    "vmware",
    "vmnet",
    "virtualbox",
    "vbox",
    "hyper-v",
    "vethernet",
    "wsl",
    "loopback",
    "npcap",
    "bluetooth",
    "radmin",
    "hamachi",
    "sangfor",
    "anyconnect",
    "fortinet",
)

FAKE_IP_NETWORK = ipaddress.IPv4Network("198.18.0.0/15")


@dataclass
class PhysicalNicInfo:
    if_index: int
    friendly_name: str
    description: str
    if_type: int
    ipv4_address: str
    gateway_ipv4: str
    is_virtual: bool
    is_up: bool
    score: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SOCKADDR_IN(ctypes.Structure):
    _fields_ = [
        ("sin_family", ctypes.c_ushort),
        ("sin_port", ctypes.c_ushort),
        ("sin_addr", ctypes.c_ubyte * 4),
        ("sin_zero", ctypes.c_char * 8),
    ]


class SOCKET_ADDRESS(ctypes.Structure):
    _fields_ = [
        ("lpSockaddr", ctypes.POINTER(SOCKADDR_IN)),
        ("iSockaddrLength", ctypes.c_int),
    ]


class IP_ADAPTER_UNICAST_ADDRESS_LH(ctypes.Structure):
    pass


IP_ADAPTER_UNICAST_ADDRESS_LH._fields_ = [
    ("Length", wintypes.ULONG),
    ("Flags", wintypes.DWORD),
    ("Next", ctypes.POINTER(IP_ADAPTER_UNICAST_ADDRESS_LH)),
    ("Address", SOCKET_ADDRESS),
]


class IP_ADAPTER_GATEWAY_ADDRESS_LH(ctypes.Structure):
    pass


IP_ADAPTER_GATEWAY_ADDRESS_LH._fields_ = [
    ("Length", wintypes.ULONG),
    ("Reserved", wintypes.DWORD),
    ("Next", ctypes.POINTER(IP_ADAPTER_GATEWAY_ADDRESS_LH)),
    ("Address", SOCKET_ADDRESS),
]


class IP_ADAPTER_ADDRESSES_LH(ctypes.Structure):
    pass


IP_ADAPTER_ADDRESSES_LH._fields_ = [
    ("Length", wintypes.ULONG),
    ("IfIndex", wintypes.DWORD),
    ("Next", ctypes.POINTER(IP_ADAPTER_ADDRESSES_LH)),
    ("AdapterName", ctypes.c_char_p),
    ("FirstUnicastAddress", ctypes.POINTER(IP_ADAPTER_UNICAST_ADDRESS_LH)),
    ("FirstAnycastAddress", ctypes.c_void_p),
    ("FirstMulticastAddress", ctypes.c_void_p),
    ("FirstDnsServerAddress", ctypes.c_void_p),
    ("DnsSuffix", wintypes.LPWSTR),
    ("Description", wintypes.LPWSTR),
    ("FriendlyName", wintypes.LPWSTR),
    ("PhysicalAddress", ctypes.c_ubyte * 8),
    ("PhysicalAddressLength", wintypes.DWORD),
    ("Flags", wintypes.DWORD),
    ("Mtu", wintypes.ULONG),
    ("IfType", wintypes.DWORD),
    ("OperStatus", ctypes.c_int),
    ("Ipv6IfIndex", wintypes.DWORD),
    ("ZoneIndices", wintypes.DWORD * 16),
    ("FirstPrefix", ctypes.c_void_p),
    ("TransmitLinkSpeed", ctypes.c_uint64),
    ("ReceiveLinkSpeed", ctypes.c_uint64),
    ("FirstWinsServerAddress", ctypes.c_void_p),
    ("FirstGatewayAddress", ctypes.POINTER(IP_ADAPTER_GATEWAY_ADDRESS_LH)),
]


def _extract_ipv4(sock_addr: SOCKET_ADDRESS) -> str:
    if not sock_addr.lpSockaddr or sock_addr.iSockaddrLength < ctypes.sizeof(SOCKADDR_IN):
        return ""
    sa = sock_addr.lpSockaddr.contents
    if sa.sin_family != AF_INET:
        return ""
    return socket.inet_ntoa(bytes(sa.sin_addr))


def is_virtual_adapter(friendly_name: str, description: str, if_type: int) -> bool:
    if if_type in (IF_TYPE_SOFTWARE_LOOPBACK, IF_TYPE_PROP_VIRTUAL, IF_TYPE_TUNNEL):
        return True
    if if_type not in (IF_TYPE_ETHERNET_CSMACD, IF_TYPE_IEEE80211):
        return True
    combined = f"{friendly_name} {description}".lower()
    return any(kw in combined for kw in VIRTUAL_KEYWORDS)


def is_usable_physical_ipv4(ip_str: str) -> bool:
    if not ip_str:
        return False
    try:
        addr = ipaddress.IPv4Address(ip_str)
    except ipaddress.AddressValueError:
        return False
    if addr.is_loopback or addr.is_link_local or addr.is_unspecified or addr.is_multicast:
        return False
    if addr in FAKE_IP_NETWORK:
        return False
    return True


def verify_socket_binding_supported(if_index: int) -> bool:
    """Tests whether Winsock IP_UNICAST_IF (opt=31) succeeds on this IPv4 interface index."""
    IP_UNICAST_IF = 31
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.IPPROTO_IP, IP_UNICAST_IF, struct.pack("!I", if_index))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def enumerate_network_adapters() -> list[PhysicalNicInfo]:
    """Enumerates IPv4 adapters via Win32 GetAdaptersAddresses and scores physical uplink NICs."""
    iphlpapi = ctypes.WinDLL("iphlpapi.dll")
    GetAdaptersAddresses = iphlpapi.GetAdaptersAddresses
    GetAdaptersAddresses.argtypes = [
        wintypes.ULONG,
        wintypes.ULONG,
        ctypes.c_void_p,
        ctypes.POINTER(IP_ADAPTER_ADDRESSES_LH),
        ctypes.POINTER(wintypes.ULONG),
    ]
    GetAdaptersAddresses.restype = wintypes.ULONG

    flags = GAA_FLAG_INCLUDE_PREFIX | GAA_FLAG_INCLUDE_GATEWAYS
    buf_len = wintypes.ULONG(32768)
    buf = ctypes.create_string_buffer(buf_len.value)

    ret = GetAdaptersAddresses(
        AF_INET,
        flags,
        None,
        ctypes.cast(buf, ctypes.POINTER(IP_ADAPTER_ADDRESSES_LH)),
        ctypes.byref(buf_len),
    )
    if ret == ERROR_BUFFER_OVERFLOW:
        buf = ctypes.create_string_buffer(buf_len.value)
        ret = GetAdaptersAddresses(
            AF_INET,
            flags,
            None,
            ctypes.cast(buf, ctypes.POINTER(IP_ADAPTER_ADDRESSES_LH)),
            ctypes.byref(buf_len),
        )
    if ret != ERROR_SUCCESS:
        return []

    adapters: list[PhysicalNicInfo] = []
    curr = ctypes.cast(buf, ctypes.POINTER(IP_ADAPTER_ADDRESSES_LH))
    while curr:
        node = curr.contents
        friendly = node.FriendlyName or ""
        desc = node.Description or ""
        if_index = int(node.IfIndex)
        if_type = int(node.IfType)
        is_up = int(node.OperStatus) == IF_OPER_STATUS_UP

        ipv4 = ""
        u_ptr = node.FirstUnicastAddress
        while u_ptr:
            candidate_ip = _extract_ipv4(u_ptr.contents.Address)
            if is_usable_physical_ipv4(candidate_ip):
                ipv4 = candidate_ip
                break
            u_ptr = u_ptr.contents.Next

        gw = ""
        g_ptr = node.FirstGatewayAddress
        while g_ptr:
            candidate_gw = _extract_ipv4(g_ptr.contents.Address)
            if candidate_gw and candidate_gw != "0.0.0.0":
                gw = candidate_gw
                break
            g_ptr = g_ptr.contents.Next

        virt = is_virtual_adapter(friendly, desc, if_type)
        score = 0
        if is_up and ipv4 and not virt:
            score += 100
            if gw:
                score += 80  # Real router uplink gateway (filters out VMnet / host-only NICs)
            if if_type == IF_TYPE_ETHERNET_CSMACD:
                score += 15
            elif if_type == IF_TYPE_IEEE80211:
                score += 10
            if verify_socket_binding_supported(if_index):
                score += 20
            else:
                score = 0

        adapters.append(
            PhysicalNicInfo(
                if_index=if_index,
                friendly_name=friendly,
                description=desc,
                if_type=if_type,
                ipv4_address=ipv4,
                gateway_ipv4=gw,
                is_virtual=virt,
                is_up=is_up,
                score=score,
            )
        )
        curr = node.Next

    adapters.sort(key=lambda a: a.score, reverse=True)
    return adapters


def select_best_physical_nic(preferred_if_index: int = 0) -> PhysicalNicInfo | None:
    """Returns the user-preferred or highest-scoring active physical uplink NIC."""
    adapters = enumerate_network_adapters()
    if preferred_if_index > 0:
        for a in adapters:
            if a.if_index == preferred_if_index and a.is_up and a.ipv4_address and not a.is_virtual:
                if verify_socket_binding_supported(a.if_index):
                    return a
    for a in adapters:
        if a.score >= 100:
            return a
    return None
