"""run_matrix 的输出路径处理回归（S4 实跑踩坑）。

背景：首次正式跑矩阵时 `--out runs/s4`（相对路径）会让 manifest 写入抛
`ValueError: 'runs\\s4\\...' is not in the subpath of 'E:\\B\\P2_MiniAgent'`，
整轮在第 1 条跑完后崩掉。现在 `out_root` 先解析成绝对路径，且 run_dir 用
`_manifest_run_dir` 兜底（根内写 POSIX 相对路径，根外写绝对路径）。
"""
from __future__ import annotations

from pathlib import Path

from miniagent.runners.run_matrix import ROOT, _manifest_run_dir


def test_relative_out_dir_becomes_repo_relative_posix(monkeypatch) -> None:
    # 相对路径按 CWD 解析；run_matrix 与子运行器都以项目根为 cwd
    monkeypatch.chdir(ROOT)
    assert _manifest_run_dir(Path("runs/s4/demo")) == "runs/s4/demo"


def test_absolute_out_dir_under_root_is_relativized() -> None:
    target = ROOT / "runs" / "s4" / "demo"
    assert _manifest_run_dir(target) == "runs/s4/demo"


def test_out_dir_outside_root_falls_back_to_absolute() -> None:
    outside = Path(ROOT.anchor + "tmp_outside_root" + "/demo")
    got = _manifest_run_dir(outside)
    assert got.endswith("/demo")
    assert ":" in got  # 绝对路径（Windows 盘符）而不是相对路径
