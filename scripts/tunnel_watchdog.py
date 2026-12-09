"""隧道看门狗：本地端口不可用时自动重启 paramiko 隧道。

**为什么需要**：S4 要跑「多配置 × 3 seed」的长矩阵，单次 run 可能持续数十分钟；
隧道一旦在中途断掉（已发生过一次：SSH 连接被回收，表现为端口仍监听但连接被立即关闭），
整批 run 会全部失败并浪费大量 GPU 时间。

**做什么**：每 15 秒探测一次 `http://127.0.0.1:<port>/v1/models`；
连续 2 次失败就终止所有 `tunnel.py` 进程并重新拉起一个，然后继续监视。

用法（单行，需先 export P2_SSH_PASSWORD）：
    python scripts/tunnel_watchdog.py --local-port 8000 --remote-port 8000
    python scripts/tunnel_watchdog.py --local-port 8000 --remote-port 8000 --interval 15 --max-restarts 20
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUNNEL = ROOT / "scripts" / "tunnel.py"


def probe(local_port: int, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{local_port}/v1/models", timeout=timeout
        ) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        return bool(data.get("data"))
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return False


def kill_existing() -> None:
    """终止所有 tunnel.py 进程（Windows 用 wmic/CIM，其他平台用 pkill）。"""
    if os.name == "nt":
        ps = (
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
            "Where-Object { $_.CommandLine -like '*tunnel.py*' } | "
            "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False)
    else:
        subprocess.run(["pkill", "-f", "tunnel.py"], check=False)


def start_tunnel(local_port: int, remote_port: int) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            str(TUNNEL),
            "--local-port",
            str(local_port),
            "--remote-port",
            str(remote_port),
        ],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="隧道看门狗（断了自动重连）")
    ap.add_argument("--local-port", type=int, default=8000)
    ap.add_argument("--remote-port", type=int, default=8000)
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--max-restarts", type=int, default=20)
    args = ap.parse_args()

    if not os.environ.get("P2_SSH_PASSWORD"):
        raise SystemExit("[watchdog] 缺少环境变量 P2_SSH_PASSWORD（凭证只能走环境变量）")

    restarts = 0
    fails = 0
    print(f"[watchdog] 监视 127.0.0.1:{args.local_port}，间隔 {args.interval}s", flush=True)
    while True:
        ok = probe(args.local_port)
        if ok:
            fails = 0
        else:
            fails += 1
            print(f"[watchdog] 探测失败 {fails}/2", flush=True)
            if fails >= 2:
                if restarts >= args.max_restarts:
                    print("[watchdog] 重启次数用尽，退出", flush=True)
                    return 1
                restarts += 1
                print(f"[watchdog] 重启隧道（第 {restarts} 次）", flush=True)
                kill_existing()
                time.sleep(3)
                start_tunnel(args.local_port, args.remote_port)
                time.sleep(12)
                fails = 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
