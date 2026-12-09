"""金标守卫测试（方案 §5.5 / §7.1 / §20.5）。

两条规则：
1. **import-graph 规则**：``miniagent.{llm,tools,memory,graph,agents}`` **不得**
   import ``miniagent.eval``；金标只经 ``miniagent.eval.gold`` 读取。
2. **locked 守卫**：读 ``eval_task1_testlike:locked`` / ``task2_official_125``
   需要该 run 的 ``config_sha256`` 在 ``artifacts/eval/FROZEN_CONFIGS.json`` 的
   ``allowed[]`` 里；**默认拒绝**（含白名单文件缺失）。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from miniagent.eval import gold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "src"
MINIAGENT = SRC / "miniagent"

#: 不得依赖评测层的运行时包（方案 §7.1）。
PROTECTED_PACKAGES = ("llm", "tools", "memory", "graph", "agents")

#: 金标文件名；只允许 gold.py 引用。
GOLD_FILE_NAMES = ("task2_labels.json", "task2_answer_refs.json")


# ------------------------------------------------------------------ import-graph


def _resolve_relative(module: str, level: int, package: str) -> str:
    """把相对 import 解析成绝对模块名。"""
    parts = package.split(".") if package else []
    if level > 1:
        parts = parts[: len(parts) - (level - 1)]
    if module:
        parts = parts + module.split(".")
    return ".".join(parts)


def _import_violations(path: Path) -> list[str]:
    """该文件是否违规引用了 ``miniagent.eval``。"""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        return []

    rel = path.relative_to(MINIAGENT)
    package = ".".join(("miniagent",) + rel.parts[:-1])
    hits: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "miniagent.eval" or alias.name.startswith("miniagent.eval."):
                    hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                full = _resolve_relative(node.module or "", node.level, package)
            else:
                full = node.module or ""
            if full == "miniagent.eval" or full.startswith("miniagent.eval."):
                hits.append(full)

    # 动态 import（importlib）也要挡住
    text = path.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if "import_module" in stripped and "miniagent.eval" in stripped:
            hits.append(f"{path.name}:{lineno} 动态 import miniagent.eval")
    return hits


def test_protected_packages_never_import_eval():
    offenders: list[str] = []
    for pkg in PROTECTED_PACKAGES:
        base = MINIAGENT / pkg
        if not base.exists():
            continue  # 该包还没落地，规则仍然成立（暂无文件可违规）
        for path in sorted(base.rglob("*.py")):
            for hit in _import_violations(path):
                offenders.append(f"{path.relative_to(PROJECT_ROOT)}: {hit}")
    assert offenders == [], "运行时包不得依赖评测层（会拿到金标读取能力）"


def test_runtime_packages_do_not_pull_in_eval_module():
    """运行期兜底：在**干净解释器**里只 import 运行时包，不得连带 import 评测层。

    AST 扫描是第一道防线；这条是第二道（能挡住 ``importlib`` 之类的动态写法）。
    """
    import os
    import subprocess
    import sys

    existing = [pkg for pkg in PROTECTED_PACKAGES if (MINIAGENT / pkg).exists()]
    if not existing:
        pytest.skip("运行时包尚未落地，无可检查对象")

    code = (
        "import importlib, sys\n"
        f"for pkg in {existing!r}:\n"
        "    importlib.import_module('miniagent.' + pkg)\n"
        "bad = sorted(n for n in sys.modules if n.startswith('miniagent.eval'))\n"
        "print('EVAL_MODULES=' + repr(bad))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(PROJECT_ROOT),
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("EVAL_MODULES=")]
    assert line, proc.stdout
    assert line[-1] == "EVAL_MODULES=[]", f"运行时包连带 import 了评测层：{line[-1]}"


def _non_docstring_strings(path: Path) -> list[str]:
    """文件里**不是文档字符串**的字符串常量（用来抓代码里的文件名引用）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                docstring_nodes.add(id(body[0].value))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstring_nodes:
                out.append(node.value)
    return out


def test_only_gold_module_references_gold_files():
    """金标文件**不得**在评测层之外被引用。

    方案 §7.1：``miniagent.eval`` 是唯一允许读取金标的模块（金标只经
    ``miniagent.eval.gold`` 的 accessor 读，每次读取写访问日志）。
    评测层内部（例如评测集构建器引用金标来源）允许出现文件名；
    运行时包（``llm/tools/memory/graph/agents``）里出现即为泄漏。
    """
    offenders: list[str] = []
    eval_dir = MINIAGENT / "eval"
    for path in sorted(MINIAGENT.rglob("*.py")):
        if eval_dir in path.parents:
            continue  # 评测层内部允许
        strings = _non_docstring_strings(path)
        for name in GOLD_FILE_NAMES:
            if any(name in s for s in strings):
                offenders.append(f"{path.relative_to(PROJECT_ROOT)}: {name}")
    assert offenders == [], "金标文件只能在 miniagent.eval 内被引用"


def test_gold_module_is_the_accessor_for_gold_paths():
    """金标的**路径**必须由 ``gold.py`` 统一定义（其它模块走 accessor 拿）。"""
    gold_text = (MINIAGENT / "eval" / "gold.py").read_text(encoding="utf-8")
    for name in GOLD_FILE_NAMES:
        assert name in gold_text, f"gold.py 应定义 {name} 的路径"
    # 评测层的其它模块应当通过 gold.VENDOR_* 常量引用，而不是自己拼路径
    for path in sorted((MINIAGENT / "eval").glob("*.py")):
        if path.name == "gold.py":
            continue
        strings = _non_docstring_strings(path)
        for name in GOLD_FILE_NAMES:
            if any(name in s for s in strings):
                pytest.fail(
                    f"{path.name} 直接写了金标文件名 {name}；请改用 gold.py 的 accessor/常量"
                )


# ------------------------------------------------------------------ locked 守卫


@pytest.fixture()
def log_paths(tmp_path, monkeypatch):
    """把两个访问日志重定向到临时目录，不污染项目的 artifacts/eval。"""
    gold_log = tmp_path / "gold_access.log"
    locked_log = tmp_path / "locked_access.log"
    monkeypatch.setattr(gold, "GOLD_ACCESS_LOG", gold_log)
    monkeypatch.setattr(gold, "LOCKED_ACCESS_LOG", locked_log)
    return gold_log, locked_log


def _read_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_allowlist(path: Path, config_sha256: str) -> None:
    path.write_text(
        json.dumps(
            {
                "frozen_configs_version": 1,
                "created_at": "2026-12-09T00:00:00Z",
                "hash_algorithm": "sha256",
                "canonical_json": "sort_keys=True,ensure_ascii=False",
                "config_hash_definition": "sha256(canonical_json(resolved_run_config))",
                "preregistration_ref": "b" * 64,
                "allowed": [
                    {
                        "config_id": "TEST",
                        "track": "A",
                        "framework": "miniagent",
                        "task": "task2",
                        "eval_set": gold.OFFICIAL_125,
                        "split": "all",
                        "config_sha256": config_sha256,
                        "harness_contract_sha256": "c" * 64,
                        "toolset_sha256": "d" * 64,
                        "tools_sha256_by_role": {},
                        "system_prompt_sha256": "e" * 64,
                        "seeds": [20261102],
                        "frozen_at": "2026-12-09T00:00:00Z",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_locked_guard_denies_when_frozen_configs_absent(tmp_path, monkeypatch, log_paths):
    _gold_log, locked_log = log_paths
    missing = tmp_path / "FROZEN_CONFIGS.json"
    monkeypatch.setenv(gold.FROZEN_CONFIGS_ENV, str(missing))
    assert not missing.exists()

    guard = gold.AccessGuard(
        actor="miniagent.eval.score",
        eval_set=gold.OFFICIAL_125,
        split="all",
        config_sha256="a" * 64,
        run_id="r_test",
    )
    with pytest.raises(gold.LockedAccessDenied):
        gold.load_task2_labels(actor="miniagent.eval.score", guard=guard)

    lines = _read_lines(locked_log)
    assert lines, "拒绝也必须留痕"
    last = lines[-1]
    assert last["decision"] == "deny"
    assert last["reason"] == "allowlist_missing"
    assert last["eval_set"] == gold.OFFICIAL_125
    assert last["event"] == "locked_access"


def test_locked_guard_denies_when_config_sha_not_allowlisted(tmp_path, monkeypatch, log_paths):
    _gold_log, locked_log = log_paths
    allowlist = tmp_path / "FROZEN_CONFIGS.json"
    _write_allowlist(allowlist, "f" * 64)
    monkeypatch.setenv(gold.FROZEN_CONFIGS_ENV, str(allowlist))

    guard = gold.AccessGuard(
        actor="miniagent.eval.score",
        eval_set=gold.OFFICIAL_125,
        split="all",
        config_sha256="a" * 64,
        run_id="r_test",
    )
    with pytest.raises(gold.LockedAccessDenied):
        gold.load_task2_labels(actor="miniagent.eval.score", guard=guard)

    last = _read_lines(locked_log)[-1]
    assert last["decision"] == "deny"
    assert last["reason"] == "config_sha256_not_in_allowlist"


def test_locked_guard_allows_when_config_sha_allowlisted(tmp_path, monkeypatch, log_paths):
    gold_log, locked_log = log_paths
    allowlist = tmp_path / "FROZEN_CONFIGS.json"
    sha = "a" * 64
    _write_allowlist(allowlist, sha)
    monkeypatch.setenv(gold.FROZEN_CONFIGS_ENV, str(allowlist))

    guard = gold.AccessGuard(
        actor="miniagent.eval.score",
        eval_set=gold.OFFICIAL_125,
        split="all",
        config_sha256=sha,
        config_id="A2",
        track="A",
        framework="miniagent",
        run_id="r_test",
    )
    records = gold.load_task2_labels(actor="miniagent.eval.score", guard=guard)
    assert len(records) == 125

    last = _read_lines(locked_log)[-1]
    assert last["decision"] == "allow"
    # §20.5 的字段必须齐全
    for key in (
        "ts",
        "event",
        "actor",
        "eval_set",
        "split",
        "config_id",
        "track",
        "framework",
        "config_sha256",
        "allowlist_file",
        "decision",
        "run_id",
        "n_records",
    ):
        assert key in last, f"缺少字段 {key}"
    assert last["config_sha256"] == sha

    # 每次读取金标都要写访问日志
    accesses = _read_lines(gold_log)
    assert accesses
    assert accesses[-1]["event"] == "gold_access"
    assert accesses[-1]["kind"] == "task2_labels"


def test_non_locked_source_needs_no_allowlist(tmp_path, monkeypatch, log_paths):
    """P1 的 dev-31 不是 locked 来源，不需要白名单。"""
    _gold_log, locked_log = log_paths
    monkeypatch.setenv(gold.FROZEN_CONFIGS_ENV, str(tmp_path / "MISSING.json"))
    guard = gold.AccessGuard(actor="test", eval_set="dev_task1", split="dev", config_sha256="a" * 64)
    blob = gold.load_json_gold(
        gold.VENDOR_P1_ROOT / "artifacts" / "dev_task1.json",
        kind="eval_set",
        actor="test",
        guard=guard,
        source_eval_set="dev_task1",
        split="dev",
    )
    assert len(blob["records"]) == 31
    assert _read_lines(locked_log) == [], "非 locked 读取不应写 locked 日志"


def test_is_locked_source_matrix():
    assert gold.is_locked_source(gold.OFFICIAL_125, "all") is True
    assert gold.is_locked_source(gold.OFFICIAL_125, None) is True
    assert gold.is_locked_source(gold.TESTLIKE, "locked") is True
    assert gold.is_locked_source(gold.TESTLIKE, None) is True, "split 未知时默认拒绝"
    assert gold.is_locked_source(gold.TESTLIKE, "all") is True, "all 会包含 locked 记录"
    assert gold.is_locked_source(gold.TESTLIKE, "dev") is False
    assert gold.is_locked_source("eval_task2_dev100", "all") is False


def test_logs_never_contain_absolute_user_paths(tmp_path, monkeypatch, log_paths):
    """日志里不能出现绝对路径（方案 §11.2：不写绝对路径中的用户名）。"""
    _gold_log, locked_log = log_paths
    allowlist = tmp_path / "FROZEN_CONFIGS.json"
    sha = "a" * 64
    _write_allowlist(allowlist, sha)
    monkeypatch.setenv(gold.FROZEN_CONFIGS_ENV, str(allowlist))
    guard = gold.AccessGuard(
        actor="test",
        eval_set=gold.OFFICIAL_125,
        split="all",
        config_sha256=sha,
        run_id="r_test",
    )
    gold.load_task2_labels(actor="test", guard=guard)
    text = locked_log.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert "external:FROZEN_CONFIGS.json" in text
