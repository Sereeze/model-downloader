"""Unit tests for Windows Global TUN physical NIC discovery, Fake-IP DNS block, and Egress Circuit Breaker."""

from __future__ import annotations

import socket
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from backend.config import AppConfig
from backend.db.repository import StateRepository
from backend.net.direct_dns import (
    FAKE_IP_NETWORK,
    FakeIpDetectedError,
    PhysicalNicDnsResolver,
    _build_dns_a_query,
    _parse_dns_a_response,
)
from backend.net.dual_transport import DualNetworkManager
from backend.net.egress_guard import EgressCircuitBreakerError, EgressGuard
from backend.net.nic_discovery import (
    enumerate_network_adapters,
    is_virtual_adapter,
    select_best_physical_nic,
    verify_socket_binding_supported,
)


class TestTunBypassAndDns(unittest.IsolatedAsyncioTestCase):
    def test_virtual_adapter_filtering_rules(self) -> None:
        self.assertTrue(is_virtual_adapter("Mihomo", "Meta Tunnel Adapter", 53))
        self.assertTrue(is_virtual_adapter("Clash", "Wintun Userspace Tunnel", 131))
        self.assertTrue(is_virtual_adapter("VMware Network Adapter VMnet8", "VMware Virtual Ethernet", 6))
        self.assertTrue(is_virtual_adapter("vEthernet (WSL)", "Hyper-V Virtual Ethernet Adapter", 6))
        self.assertFalse(is_virtual_adapter("WLAN", "MediaTek Wi-Fi 7 MT7925 Wireless LAN Card", 71))
        self.assertFalse(is_virtual_adapter("以太网", "Intel(R) Ethernet Controller I226-V", 6))

    def test_physical_nic_discovery_on_host(self) -> None:
        adapters = enumerate_network_adapters()
        self.assertGreater(len(adapters), 0)
        best = select_best_physical_nic()
        self.assertIsNotNone(best)
        assert best is not None
        self.assertFalse(best.is_virtual)
        self.assertTrue(best.is_up)
        self.assertTrue(verify_socket_binding_supported(best.if_index))

    def test_rfc1035_dns_wire_roundtrip_parser(self) -> None:
        tx_id = 0x4A2B
        query = _build_dns_a_query("hf-mirror.com", tx_id)
        # Craft synthetic DNS response: Header (ANCOUNT=1) + echoed Question + compressed Answer -> 114.114.114.114
        resp_header = struct.pack("!HHHHHH", tx_id, 0x8180, 1, 1, 0, 0)
        question_part = query[12:]
        answer = (
            b"\xc0\x0c"  # Pointer to QNAME at offset 12
            + struct.pack("!HHIH", 1, 1, 180, 4)
            + socket.inet_aton("114.114.114.114")
        )
        ips, ttl = _parse_dns_a_response(resp_header + question_part + answer, tx_id)
        self.assertEqual(ips, ["114.114.114.114"])
        self.assertEqual(ttl, 180)

    async def test_fake_ip_interception_blocks_tun_hijack(self) -> None:
        resolver = PhysicalNicDnsResolver(("223.5.5.5",))
        with self.assertRaises(FakeIpDetectedError):
            await resolver.resolve_ipv4("198.18.0.25", if_index=0)
        with self.assertRaises(FakeIpDetectedError):
            await resolver.resolve_ipv4("198.19.255.1", if_index=0)

        # Also verify Fake-IP returned by a hijacked DNS server is immediately blocked
        with patch.object(
            PhysicalNicDnsResolver,
            "_query_single_server_sync",
            return_value=(["198.18.1.99"], 60),
        ):
            with self.assertRaises(FakeIpDetectedError):
                await resolver.resolve_ipv4("hf-mirror.com", if_index=0)

    async def test_egress_guard_trips_circuit_breaker_on_overseas_proxy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(state_db_path=Path(tmp) / "state.sqlite3", default_staging_dir=Path(tmp) / "vault")
            repo = StateRepository(cfg)
            net_mgr = DualNetworkManager(repo)
            guard = EgressGuard(net_mgr)

            fake_resp = MagicMock()
            fake_resp.status_code = 200
            fake_resp.text = "当前 IP：104.28.14.99  来自于：美国 加利福尼亚 Cloudflare"

            mock_client = AsyncMock()
            mock_client.get.return_value = fake_resp
            cm = AsyncMock()
            cm.__aenter__.return_value = mock_client
            cm.__aexit__.return_value = None

            with patch.object(net_mgr, "create_direct_client", return_value=cm):
                with self.assertRaises(EgressCircuitBreakerError):
                    await guard.verify_domestic_egress(force=True)


if __name__ == "__main__":
    unittest.main()
