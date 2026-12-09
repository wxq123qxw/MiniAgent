#!/usr/bin/env python
"""远程执行工具：通过 SSH 在 GPU 实例上执行命令 / 传文件。

认证方式（按优先级自动尝试）：
1. 私钥 `~/.ssh/id_ed25519_poetry`（安装公钥后免密，最常用）
2. 密码（读环境变量 ``POETRY_SSH_PASSWORD``）

用法::

    export POETRY_SSH_PASSWORD='...'
    python tools/remote.py --cmd "nvidia-smi"
    python tools/remote.py --put local.tar.gz /mnt/data/
    python tools/remote.py --get /mnt/data/poetry-eval/reports/x.json ./x.json
    python tools/remote.py --cmd "..." --timeout 1800

主机与端口可用环境变量覆盖：``POETRY_SSH_HOST`` / ``POETRY_SSH_PORT``。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import paramiko

DEFAULT_HOST = "ip.sz2.suanlix.cn"
DEFAULT_PORT = 13069
DEFAULT_USER = "root"
DEFAULT_KEY = Path.home() / ".ssh" / "id_ed25519_poetry"


def _connect(host: str, port: int, user: str, key_path: Path, password: str | None):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs: dict = {"hostname": host, "port": port, "username": user, "timeout": 30}
    if key_path.exists():
        kwargs["key_filename"] = str(key_path)
    if password:
        kwargs["password"] = password
        kwargs["look_for_keys"] = False
        kwargs["allow_agent"] = False
    client.connect(**kwargs)
    return client


def run_cmd(client, cmd: str, timeout: float | None = None) -> tuple[int, str, str]:
    """执行命令，返回 (exit_code, stdout, stderr)。"""
    _, stdout, stderr = client.exec_command(cmd, timeout=timeout, get_pty=False)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    code = stdout.channel.recv_exit_status()
    return code, out, err


def main() -> int:
    ap = argparse.ArgumentParser(description="GPU 实例远程执行")
    ap.add_argument("--host", default=os.environ.get("POETRY_SSH_HOST", DEFAULT_HOST))
    ap.add_argument("--port", type=int, default=int(os.environ.get("POETRY_SSH_PORT", DEFAULT_PORT)))
    ap.add_argument("--user", default=os.environ.get("POETRY_SSH_USER", DEFAULT_USER))
    ap.add_argument("--key", default=str(DEFAULT_KEY))
    ap.add_argument("--cmd", default=None, help="在远端执行的命令")
    ap.add_argument("--put", nargs=2, metavar=("LOCAL", "REMOTE"), default=None)
    ap.add_argument("--get", nargs=2, metavar=("REMOTE", "LOCAL"), default=None)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    password = os.environ.get("POETRY_SSH_PASSWORD") or None
    client = _connect(args.host, args.port, args.user, Path(args.key), password)
    try:
        if args.put:
            local, remote = args.put
            sftp = client.open_sftp()
            try:
                sftp.put(local, remote)
            finally:
                sftp.close()
            print(f"[put] {local} -> {remote}")
            return 0
        if args.get:
            remote, local = args.get
            sftp = client.open_sftp()
            try:
                sftp.get(remote, local)
            finally:
                sftp.close()
            print(f"[get] {remote} -> {local}")
            return 0
        if args.cmd:
            code, out, err = run_cmd(client, args.cmd, timeout=args.timeout)
            if not args.quiet:
                if out:
                    print(out, end="" if out.endswith("\n") else "\n")
                if err:
                    print(err, end="" if err.endswith("\n") else "\n", file=sys.stderr)
            print(f"[exit {code}]")
            return code
    finally:
        client.close()
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
