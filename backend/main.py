"""CLI entrypoint for xiandaob/model_downloader Local Web Monitoring Console."""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

# Ensure model_downloader root is on sys.path
SUBPROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(SUBPROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(SUBPROJECT_ROOT))

from aiohttp import web

from backend.api.server import DownloaderWebApp
from backend.config import AppConfig


def find_available_port(host: str, preferred_port: int, max_tries: int = 15) -> int:
    for offset in range(max_tries):
        port = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred_port


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="开源模型自动下载与流量监控控制台 (xiandaob/model_downloader)")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18770, help="监听端口 (默认 18770，避开模型库 18765)")
    parser.add_argument("--open-browser", action="store_true", help="启动后自动在浏览器打开监控控制台")
    args = parser.parse_args()

    cfg = AppConfig(host=args.host, port=find_available_port(args.host, args.port))
    url = f"http://{cfg.host}:{cfg.port}"
    print("=" * 68)
    print("  开源模型自动下载与双轨流量监控台 (xiandaob / model_downloader)")
    print(f"  本地 Web 监控台地址 : {url}")
    print(f"  默认本地权重暂存仓  : {cfg.default_staging_dir}")
    print(f"  私有状态数据库      : {cfg.state_db_path}")
    print("=" * 68)

    if args.open_browser:
        def _wait_and_open() -> None:
            deadline = time.monotonic() + 12.0
            while time.monotonic() < deadline:
                try:
                    with socket.create_connection((cfg.host, cfg.port), timeout=0.25):
                        break
                except OSError:
                    time.sleep(0.15)
            webbrowser.open(url)

        threading.Thread(target=_wait_and_open, daemon=True).start()

    service = DownloaderWebApp(config=cfg)
    web.run_app(service.build_aiohttp_app(), host=cfg.host, port=cfg.port, print=None)


if __name__ == "__main__":
    main()
