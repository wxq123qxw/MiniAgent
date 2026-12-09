"""Shell 编排脚本与 Python CLI 的契约回归测试。

背景（2026-11-02 一次真实事故）：`tools/run_judge.sh` 给 `src/llm_judge.py` 传了
`--force`，但 `llm_judge.py` 的 argparse 里**没有这个参数**。argparse 遇到未知参数
直接报错退出，于是「LLM 裁判」这一步会在跑完之前就死掉——而 `run_final_all.sh` 里
它是 `|| echo "（裁判失败，不影响主交付）"`，失败会被静默吞掉，主交付照常完成，
**整份报告的裁判维度凭空消失**，而且从日志上只看得到一句「裁判失败」。

这类缺陷靠人工核对是守不住的：脚本一多，参数就会漂移。
这里把契约固化下来——凡是在 `tools/*.sh` / `run_all.sh` 里出现的 `--flag`，
必须在对应 Python 脚本的 argparse 里能找到。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
SRC = ROOT / "src"

# 收集 shell 脚本里的 python 调用行
_SH_FILES = sorted(list(TOOLS.glob("*.sh")) + [ROOT / "run_all.sh"])

# `python src/xxx.py ...` / `python artifacts/tests/xxx.py ...`
_CALL_RE = re.compile(r"python\s+([\w./\\-]+\.py)([^\n]*)")
# 一行里出现的 --flag
_FLAG_RE = re.compile(r"(?<![\w-])--[a-zA-Z][\w-]*")
# add_argument("--xxx", ...) / add_argument(\n    "--xxx",
_ARG_RE = re.compile(r"add_argument\(\s*[\"'](--[^\"']+)[\"']", re.DOTALL)


def _shell_calls() -> list[tuple[Path, str, set[str]]]:
    """返回 [(shell 文件, 目标脚本相对路径, 该行用到的 flag 集合)]。"""
    out = []
    for sh in _SH_FILES:
        if not sh.exists():
            continue
        for line in sh.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("#"):
                continue
            m = _CALL_RE.search(line)
            if not m:
                continue
            script = m.group(1).replace("\\", "/")
            flags = {f for f in _FLAG_RE.findall(m.group(2))}
            out.append((sh, script, flags))
    return out


def _declared_flags(script_path: Path) -> set[str]:
    """静态扫描脚本源码里 add_argument 声明过的 flag。"""
    src = script_path.read_text(encoding="utf-8")
    return set(_ARG_RE.findall(src))


def _resolve(script: str) -> Path | None:
    for base in (ROOT, ROOT / "src"):
        cand = base / script
        if cand.exists():
            return cand
    return None


CALLS = _shell_calls()


class TestShellCliContract:
    def test_shell_scripts_found(self):
        """自证：扫描器确实抓到了 shell 里的 python 调用。"""
        assert CALLS, "没有扫描到任何 shell → python 调用，扫描器本身可能坏了"

    @pytest.mark.parametrize("sh,script,flags", CALLS, ids=[f"{c[0].name}:{c[1]}" for c in CALLS])
    def test_flags_are_declared(self, sh, script, flags):
        """shell 里用到的每个 --flag，目标脚本都必须能接受。"""
        target = _resolve(script)
        if target is None:
            pytest.skip(f"{script} 不在仓库内（外部依赖）")
        declared = _declared_flags(target)
        if not declared:
            # 少数脚本手工解析 sys.argv（不走 argparse），退化为「源码里是否出现过该字面量」
            body = target.read_text(encoding="utf-8")
            if "sys.argv" not in body:
                pytest.skip(f"{script} 既无 argparse 也未解析 sys.argv，跳过")
            missing = sorted(f for f in flags if f not in body)
            assert not missing, (
                f"{sh.name} 调用 {script} 时传了 {missing}，但脚本源码里从未出现这些字面量"
            )
            return
        missing = sorted(flags - declared)
        assert not missing, (
            f"{sh.name} 调用 {script} 时传了未声明的参数 {missing}；"
            f"argparse 遇到未知参数会直接退出（脚本已声明：{sorted(declared)}）"
        )

    def test_force_flag_is_accepted_by_all_scoring_scripts(self):
        """`--force` 是本项目统一的「允许覆盖产物」约定，三处入口必须一致。"""
        for name in ("score.py", "make_submission.py", "llm_judge.py"):
            target = SRC / name
            assert target.exists(), f"{name} 不存在"
            assert "--force" in _declared_flags(target), (
                f"{name} 未声明 --force，但 tools/ 下的脚本会传它"
            )

    def test_judge_script_flags_match_judge_module(self):
        """裁判脚本与裁判模块的参数表必须对得上（run_judge.sh 的实际调用行）。"""
        judge = _declared_flags(SRC / "llm_judge.py")
        used: set[str] = set()
        for sh, script, flags in CALLS:
            if script.endswith("llm_judge.py"):
                used |= flags
        assert used, "run_judge.sh 里没有找到 llm_judge.py 的调用"
        assert not (used - judge), f"裁判脚本传了未声明参数：{sorted(used - judge)}"
