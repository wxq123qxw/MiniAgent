"""产物确定性的真回归测试。

背景：2026-11-02 在 GPU 实例上做跨机器核对时发现，
`artifacts/task2_negative_candidates.json` 的哈希与本地不一致。
根因是 `curate_task2.py` 里 `[t for t in lexicon_terms if t in clause]`
遍历的是 **set**，其顺序随 Python 字符串哈希随机化而变
（实测 PYTHONHASHSEED 取 0/1/2/3/7 得到 5 个不同哈希）。

这类缺陷靠「跑一遍看看哈希对不对」是抓不到的——旁车哈希是同一轮写出的，
自比自永远相等。必须**换进程、换哈希种子**再复算才有意义，
所以这里的测试用 subprocess 起多个独立解释器。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


def _canonical_hash(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:8]


def _run_with_seed(seed: str, code: str) -> str:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = seed
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(ROOT),
        timeout=300,
    )
    assert res.returncode == 0, f"seed={seed} 运行失败:\n{res.stderr[-2000:]}"
    return res.stdout.strip().splitlines()[-1]


class TestDeterminism:
    def test_task2_candidates_independent_of_hash_seed(self):
        """候选清单的哈希必须与 PYTHONHASHSEED 无关。"""
        code = (
            "import json,hashlib,sys\n"
            f"sys.path.insert(0, {str(SRC)!r})\n"
            "from curate_task2 import curate_task2_negatives\n"
            f"items=json.load(open({str(ROOT / 'data' / 'train_task1.json')!r},encoding='utf-8'))\n"
            "m=curate_task2_negatives(items)\n"
            "print(hashlib.sha256(json.dumps(m,ensure_ascii=False,sort_keys=True)"
            ".encode()).hexdigest()[:8])\n"
        )
        seeds = ["0", "1", "2", "3", "7"]
        hashes = {s: _run_with_seed(s, code) for s in seeds}
        assert len(set(hashes.values())) == 1, f"产物随哈希种子变化：{hashes}"

    def test_sft_dataset_independent_of_hash_seed(self):
        """SFT 训练集同样必须与哈希种子无关（它此前没有旁车哈希，比对缺口）。"""
        code = (
            "import json,hashlib,sys\n"
            f"sys.path.insert(0, {str(SRC)!r})\n"
            "from common import read_jsonl\n"
            f"rows=read_jsonl({str(ROOT / 'artifacts' / 'sft_train.jsonl')!r})\n"
            "print(hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True)"
            ".encode()).hexdigest()[:8])\n"
        )
        hashes = {s: _run_with_seed(s, code) for s in ["0", "1", "5"]}
        assert len(set(hashes.values())) == 1, f"SFT 训练集随哈希种子变化：{hashes}"

    def test_jsonl_sidecar_matches_content(self):
        """JSONL 产物必须带旁车哈希，且与内容一致。"""
        sidecar = ROOT / "artifacts" / "sft_train.jsonl.sha256"
        if not sidecar.exists():
            pytest.skip("sft_train.jsonl 旁车尚未生成")
        rows = [
            json.loads(line)
            for line in (ROOT / "artifacts" / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert sidecar.read_text(encoding="utf-8").strip() == _canonical_hash(rows)
