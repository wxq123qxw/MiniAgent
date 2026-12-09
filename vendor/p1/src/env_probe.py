#!/usr/bin/env python
"""环境探针：一次性记录 GPU / Python / 依赖版本，产出 reports/env_probe.md。

这是 S0 阶段的第一个动作。探针结果与判读标准见操作手册 5.1。
"""
from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from pathlib import Path

from common import LOG, REPORT_DIR, write_json


def _run(cmd: list[str]) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (res.stdout or res.stderr).strip()
    except Exception as exc:  # noqa: BLE001
        return f"<执行失败: {exc}>"


def probe() -> dict:
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
            info["gpu_total_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
            )
    except Exception as exc:  # noqa: BLE001
        info["torch"] = f"<不可用: {exc}>"

    for name in ("vllm", "transformers", "peft", "trl", "datasets", "accelerate",
                 "bert_score", "sacrebleu", "jieba", "httpx"):
        try:
            mod = __import__(name)
            info[f"pkg_{name}"] = getattr(mod, "__version__", "installed")
        except Exception:
            info[f"pkg_{name}"] = "<未安装>"

    info["nvidia_smi"] = _run(["nvidia-smi"])
    info["df_h"] = _run(["df", "-h"])
    info["free_g"] = _run(["free", "-g"])
    return info


def render(info: dict) -> str:
    lines = [
        "# 环境探针报告（S0 阶段第一步）",
        "",
        "## 运行环境",
        "",
        "| 项 | 值 | 判读 |",
        "|---|---|---|",
        f"| Python | {info.get('python')} | 应为 3.10–3.12 |",
        f"| 平台 | {info.get('platform')} | — |",
        f"| 架构 | {info.get('machine')} | x86_64 对应 manylinux 轮子 |",
        f"| torch | {info.get('torch')} | — |",
        f"| torch CUDA | {info.get('torch_cuda')} | 与镜像 CUDA 主版本一致 |",
        f"| CUDA 可用 | {info.get('cuda_available')} | 必须为 True |",
        f"| GPU | {info.get('gpu_name', 'N/A')} | 应为 RTX 4090 |",
        f"| 计算能力 | {info.get('gpu_capability', 'N/A')} | 应为 (8, 9)（sm_89，Ada Lovelace） |",
        f"| 显存 GB | {info.get('gpu_total_gb', 'N/A')} | 应约 24 |",
        "",
        "## 关键依赖",
        "",
        "| 包 | 版本 |",
        "|---|---|",
    ]
    for name in ("vllm", "transformers", "peft", "trl", "datasets", "accelerate",
                 "bert_score", "sacrebleu", "jieba", "httpx"):
        lines.append(f"| {name} | {info.get('pkg_' + name)} |")
    lines += [
        "",
        "## nvidia-smi",
        "",
        "```",
        info.get("nvidia_smi", ""),
        "```",
        "",
        "## 磁盘",
        "",
        "```",
        info.get("df_h", ""),
        "```",
        "",
        "## 内存",
        "",
        "```",
        info.get("free_g", ""),
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="环境探针")
    ap.add_argument("--out", default=str(REPORT_DIR / "env_probe.md"))
    args = ap.parse_args()

    info = probe()
    write_json(REPORT_DIR / "env_probe.json", info, force=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(render(info), encoding="utf-8")
    LOG.info("环境探针已写入 %s", args.out)
    LOG.info(
        "GPU=%s CUDA=%s 可用=%s",
        info.get("gpu_name", "N/A"),
        info.get("torch_cuda", "N/A"),
        info.get("cuda_available", "N/A"),
    )


if __name__ == "__main__":
    main()
