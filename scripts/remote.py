"""P2 远程执行工具（paramiko）。

用途：把本地写的 shell 脚本上传到租用的 GPU 实例并执行，或直接执行单条命令，
以及 SFTP 上传/下载。凭证**只**从环境变量读取，绝不写入代码或日志。

环境变量：
    P2_SSH_HOST      默认 ip.sz2.suanlix.cn
    P2_SSH_PORT      默认 13155
    P2_SSH_USER      默认 root
    P2_SSH_PASSWORD  必填（缺失则立即失败，不回退到任何默认值）

用法（全部单行）：
    python scripts/remote.py --cmd "nvidia-smi"
    python scripts/remote.py --run scripts/setup_gpu.sh
    python scripts/remote.py --put local.txt /mnt/data/p2/local.txt
    python scripts/remote.py --get /mnt/data/p2/logs/vllm.log runs/vllm.log
    python scripts/remote.py --tail /mnt/data/p2/logs/vllm.log --lines 40

退出码：远程命令非零则本进程也非零（禁止吞掉失败，P1 踩坑 #10）。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import paramiko

DEFAULT_HOST = "ip.sz2.suanlix.cn"
DEFAULT_PORT = 13155
DEFAULT_USER = "root"


def _env(name: str, default: str | None = None) -> str:
    val = os.environ.get(name, default)
    if val is None or val == "":
        raise SystemExit(f"[remote] 缺少环境变量 {name}（凭证只能通过环境变量注入）")
    return val


def connect(timeout: float = 30.0) -> paramiko.SSHClient:
    host = os.environ.get("P2_SSH_HOST", DEFAULT_HOST)
    port = int(os.environ.get("P2_SSH_PORT", str(DEFAULT_PORT)))
    user = os.environ.get("P2_SSH_USER", DEFAULT_USER)
    password = _env("P2_SSH_PASSWORD")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        host,
        port=port,
        username=user,
        password=password,
        timeout=timeout,
        banner_timeout=timeout,
        auth_timeout=timeout,
        look_for_keys=False,
        allow_agent=False,
    )
    return client


def run_cmd(client: paramiko.SSHClient, cmd: str, timeout: float = 1800.0, quiet: bool = False) -> int:
    """执行远程命令并流式输出。返回远程退出码。

    用 recv_ready/recv_stderr_ready 轮询而不是 selectors：paramiko 的 ChannelFile
    没有 fileno()，在 Windows 上无法注册到 selectors。
    """
    import time

    transport = client.get_transport()
    if transport is None:
        raise SystemExit("[remote] 连接已断开")
    chan = transport.open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)

    def _drain() -> None:
        while chan.recv_ready():
            data = chan.recv(65536)
            if data and not quiet:
                sys.stdout.write(data.decode("utf-8", "replace"))
                sys.stdout.flush()
        while chan.recv_stderr_ready():
            data = chan.recv_stderr(65536)
            if data and not quiet:
                sys.stdout.write("[stderr] " + data.decode("utf-8", "replace"))
                sys.stdout.flush()

    started = time.monotonic()
    while True:
        _drain()
        if chan.exit_status_ready():
            _drain()
            break
        if time.monotonic() - started > timeout:
            chan.close()
            raise SystemExit(f"[remote] 命令超时（{timeout}s）：{cmd[:120]}")
        time.sleep(0.05)

    code = chan.recv_exit_status()
    chan.close()
    return code if code is not None else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="P2 远程执行工具（凭证仅来自环境变量）")
    ap.add_argument("--cmd", help="远程执行的单条命令")
    ap.add_argument("--run", help="上传并执行本地 shell 脚本")
    ap.add_argument("--remote-path", help="配合 --run：脚本在远端的存放路径（默认 /tmp/p2_<name>）")
    ap.add_argument("--put", nargs=2, metavar=("LOCAL", "REMOTE"), help="SFTP 上传")
    ap.add_argument("--get", nargs=2, metavar=("REMOTE", "LOCAL"), help="SFTP 下载")
    ap.add_argument("--tail", help="打印远端文件末尾若干行")
    ap.add_argument("--lines", type=int, default=40)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--quiet", action="store_true", help="只返回退出码，不打印输出")
    args = ap.parse_args()

    if not any([args.cmd, args.run, args.put, args.get, args.tail]):
        ap.print_help()
        return 2

    client = connect()
    try:
        if args.put:
            local, remote = args.put
            sftp = client.open_sftp()
            parent = str(Path(remote).parent)
            try:
                sftp.stat(parent)
            except IOError:
                _mkdirs(sftp, parent)
            sftp.put(local, remote)
            sftp.close()
            print(f"[remote] uploaded {local} -> {remote}")
            return 0

        if args.get:
            remote, local = args.get
            sftp = client.open_sftp()
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            sftp.get(remote, local)
            sftp.close()
            print(f"[remote] downloaded {remote} -> {local}")
            return 0

        if args.tail:
            return run_cmd(client, f"tail -n {int(args.lines)} {args.tail}", timeout=args.timeout)

        if args.run:
            script = Path(args.run)
            if not script.exists():
                raise SystemExit(f"[remote] 本地脚本不存在: {script}")
            remote_path = args.remote_path or f"/tmp/p2_{script.name}"
            sftp = client.open_sftp()
            sftp.put(str(script), remote_path)
            sftp.chmod(remote_path, 0o755)
            sftp.close()
            print(f"[remote] uploaded {script} -> {remote_path}")
            return run_cmd(client, f"bash {remote_path}", timeout=args.timeout)

        return run_cmd(client, args.cmd, timeout=args.timeout)
    finally:
        client.close()


def _mkdirs(sftp: paramiko.SFTPClient, path: str) -> None:
    parts = [p for p in path.split("/") if p]
    cur = ""
    for p in parts:
        cur = f"{cur}/{p}"
        try:
            sftp.stat(cur)
        except IOError:
            sftp.mkdir(cur)


if __name__ == "__main__":
    sys.exit(main())
