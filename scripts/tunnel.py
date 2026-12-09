"""本地端口转发隧道：127.0.0.1:LOCAL_PORT → 远端 REMOTE_HOST:REMOTE_PORT。

为什么不用 `ssh -N -L`：Windows 的 ssh.exe 需要**交互**输入密码，本项目的执行环境是
非交互的（脚本/子 Agent），无法完成密码输入。paramiko 可以用环境变量里的密码建立
SSH 连接并开 `direct-tcpip` 通道，效果等价于 `ssh -L`。

注意：Windows 上 `select.select` 只能用于 socket，paramiko 的 Channel 不是 socket，
所以这里用「每方向一个线程」的阻塞转发，而不是 select 轮询。

用法（单行，需先 export P2_SSH_PASSWORD）：
    python scripts/tunnel.py --local-port 8000 --remote-port 8000
    python scripts/tunnel.py --local-port 8001 --remote-port 8001 --remote-host 127.0.0.1

验证：
    curl -s http://127.0.0.1:8000/v1/models
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading

import paramiko

DEFAULT_HOST = "ip.sz2.suanlix.cn"
DEFAULT_PORT = 13155
DEFAULT_USER = "root"


def connect() -> paramiko.SSHClient:
    password = os.environ.get("P2_SSH_PASSWORD")
    if not password:
        raise SystemExit("[tunnel] 缺少环境变量 P2_SSH_PASSWORD（凭证只能走环境变量）")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        os.environ.get("P2_SSH_HOST", DEFAULT_HOST),
        port=int(os.environ.get("P2_SSH_PORT", str(DEFAULT_PORT))),
        username=os.environ.get("P2_SSH_USER", DEFAULT_USER),
        password=password,
        timeout=30,
        banner_timeout=30,
        auth_timeout=30,
        look_for_keys=False,
        allow_agent=False,
    )
    return client


def pump(transport: paramiko.Transport, conn: socket.socket, rhost: str, rport: int) -> None:
    try:
        chan = transport.open_channel("direct-tcpip", (rhost, rport), conn.getpeername())
    except Exception as exc:  # noqa: BLE001
        print(f"[tunnel] 打开通道失败：{exc}", file=sys.stderr)
        conn.close()
        return

    def c2r() -> None:
        try:
            while True:
                data = conn.recv(65536)
                if not data:
                    break
                chan.sendall(data)
        except Exception:  # noqa: BLE001
            pass
        finally:
            try:
                chan.close()
            except Exception:  # noqa: BLE001
                pass

    def r2c() -> None:
        try:
            while True:
                data = chan.recv(65536)
                if not data:
                    break
                conn.sendall(data)
        except Exception:  # noqa: BLE001
            pass
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    t1 = threading.Thread(target=c2r, daemon=True)
    t2 = threading.Thread(target=r2c, daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()


def main() -> int:
    ap = argparse.ArgumentParser(description="paramiko 实现的本地端口转发（等价于 ssh -L）")
    ap.add_argument("--local-port", type=int, default=8000)
    ap.add_argument("--remote-host", default="127.0.0.1")
    ap.add_argument("--remote-port", type=int, default=8000)
    args = ap.parse_args()

    client = connect()
    transport = client.get_transport()
    if transport is None:
        raise SystemExit("[tunnel] 连接已断开")
    # 空闲连接会被中间网络设备/服务端回收，必须开 keepalive（否则隧道会在几分钟后静默断掉）
    transport.set_keepalive(30)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.local_port))
    server.listen(64)
    print(
        f"[tunnel] 127.0.0.1:{args.local_port} -> {args.remote_host}:{args.remote_port} "
        f"（Ctrl+C 结束）",
        flush=True,
    )
    try:
        while True:
            conn, _ = server.accept()
            threading.Thread(
                target=pump, args=(transport, conn, args.remote_host, args.remote_port), daemon=True
            ).start()
    except KeyboardInterrupt:
        print("[tunnel] 退出", flush=True)
    finally:
        server.close()
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
