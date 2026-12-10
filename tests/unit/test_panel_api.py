"""S5 Trace 面板 API 的只读契约测试。

覆盖：
- 三个视图（执行树 / 甘特 / 成本瀑布）能渲染**真实** S4 数据；
- 已知限制在 API 层如实可见（LG2 token 不可用、tool_calls 不可比、item 分口径、manifest cached 等）；
- 面板**只读**：一串 API 调用之后仓库根（排除 .git/.venv/__pycache__/.pytest_cache）的文件数 / 字节数不变；
- 金标端点固定 403；item 分里的 `*_problems` 文本不外泄（只留计数）；
- 对比里未记录的延迟不做差（审计 P1-2）；
- 单个 run 损坏不会让 `/api/runs` 整表 500；
- 后端不 import `miniagent` / `lgbaseline`；
- span 通道（spans.jsonl + content sidecar）在合成夹具上可用 —— S4 / s4a / s4b 的 run 没有 spans，
  这条路径靠夹具证明；**runs/s5_demo 下的真实 run 已带真实 span**（已在真实 run 上验证）。

数据前提（实测，2026-12-10）：runs/s4 有 47 个 run（41 main + 6 drift），runs/s4_extra 有 2 个，
runs/s4a（A 轨消融）、runs/s4b（副轨 B）、runs/s5_demo（span 接线 demo）各有 run，另有若干 legacy run；
**磁盘上存在 spans.jsonl**（目前在 runs/s5_demo 下）。下面的数量断言一律从数据推导，不写死。
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "web" / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

A2 = "A2_A_eval_task1_testlike_locked_s20261101"
LG2 = "LG2_A_eval_task1_testlike_locked_s20261101"
B0 = "B0_A_eval_task1_testlike_locked_s20261101"

# 快照排除项：与面板无关，且测试会话自身会改动（pytest / 字节码缓存）或体积巨大（venv / git）
_SNAPSHOT_EXCLUDE = {".git", ".venv", "__pycache__", ".pytest_cache"}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, BACKEND / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dataload = _load("dataload")
trace_app = _load("trace_app")


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(trace_app.create_app(dataload.DataStore(ROOT)))


def _runs(client: TestClient) -> dict[str, dict]:
    body = client.get("/api/runs").json()
    return {r["run_id"]: r for r in body["runs"]}


def _snapshot() -> tuple[int, int]:
    """(文件数, 总字节) —— 用于证明面板没有写任何东西。覆盖仓库根（含 web/）。"""
    n = total = 0
    for dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in _SNAPSHOT_EXCLUDE]
        for f in files:
            p = Path(dirpath) / f
            try:
                total += p.stat().st_size
                n += 1
            except OSError:
                pass
    return n, total


# ---------------------------------------------------------------- 基础
def test_health_declares_read_only(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["read_only"] is True
    assert body["gold_endpoint"] == "disabled"
    # n_runs 与 /api/runs 一致（数量从数据推导，不写死）
    assert body["n_runs"] == len(_runs(client))


def test_runs_list_covers_s4_and_extra(client: TestClient) -> None:
    body = client.get("/api/runs").json()
    ids = {r["run_id"] for r in body["runs"]}
    assert A2 in ids and LG2 in ids
    assert "B0_A_eval_task1_testlike_dev_s20261101" in ids  # s4_extra
    groups = {r["group"] for r in body["runs"]}
    assert {"s4", "s4_extra", "s4a", "s4b", "s5_demo", "legacy"} <= groups
    # n_with_spans 从数据推导：等于 runs 里 has_spans 为真的条数（不写死 0）
    n_with_spans = sum(1 for r in body["runs"] if r["has_spans"])
    assert body["n_with_spans"] == n_with_spans
    # S4 / s4a / s4b 的 run 一律没有 span（s4a / s4b 是在 TraceWriter 接线之前跑的）
    for g in ("s4", "s4_extra", "s4a", "s4b"):
        rows = [r for r in body["runs"] if r["group"] == g]
        assert rows, f"group {g} 应有 run"
        assert all(r["has_spans"] is False for r in rows), f"group {g} 不应有 span"
    # s5_demo 的 demo run 带真实 span
    demo_rows = [r for r in body["runs"] if r["group"] == "s5_demo"]
    assert demo_rows
    assert any(r["has_spans"] is True for r in demo_rows)
    # 磁盘事实：s4 / s4_extra / s4a / s4b 无 spans.jsonl，s5_demo 有
    for g in ("s4", "s4_extra", "s4a", "s4b"):
        assert list((ROOT / "runs" / g).rglob("spans.jsonl")) == []
    assert list((ROOT / "runs" / "s5_demo").rglob("spans.jsonl"))
    lg2 = next(r for r in body["runs"] if r["run_id"] == LG2)
    assert lg2["token_usable"] is False  # LG2 token 不可用必须在数据层就标出来
    assert lg2["is_langgraph"] is True
    assert lg2["latency_recorded"] is False  # LG 侧延迟记 0
    assert all(r["corrupted"] is False for r in body["runs"])


def test_unknown_run_is_404(client: TestClient) -> None:
    assert client.get("/api/runs/does_not_exist/summary").status_code == 404
    assert client.get("/api/runs/..%2F..%2Fetc/summary").status_code == 404


# ---------------------------------------------------------------- 视图 1：执行树
def test_tree_is_item_level_for_real_run(client: TestClient) -> None:
    n_items = _runs(client)[A2]["n_items"]
    body = client.get(f"/api/runs/{A2}/tree").json()
    assert body["source"] == "items.jsonl"
    assert body["spans_available"] is False
    assert "NullTraceWriter" in body["note"]
    root = body["root"]
    assert root["kind"] == "run"
    assert len(root["children"]) == n_items
    item = root["children"][0]
    assert item["kind"] == "item"
    kinds = {c["kind"] for c in item["children"]}
    assert {"llm", "tool", "prediction"} <= kinds


def test_tree_single_item_and_failure_nodes(client: TestClient) -> None:
    body = client.get(f"/api/runs/{A2}/tree", params={"idx": 0}).json()
    assert len(body["root"]["children"]) == 1
    rows = client.get(f"/api/runs/{A2}/items").json()["items"]
    bad = [r for r in rows if r["failures"]]
    if bad:
        idx = bad[0]["idx"]
        tree = client.get(f"/api/runs/{A2}/tree", params={"idx": idx}).json()
        node = tree["root"]["children"][0]
        assert node["status"] == "error"
        assert any(c["kind"] == "failure" for c in node["children"])


def test_tree_marks_unrecorded_latency(client: TestClient) -> None:
    """审计 P2-3：LG run 的 item 节点必须带 latency_recorded=false，前端据此不显示「0 ms」。"""
    body = client.get(f"/api/runs/{LG2}/tree").json()
    item = body["root"]["children"][0]
    assert item["metrics"]["latency_recorded"] is False
    assert item["metrics"]["latency_ms"] == 0


# ---------------------------------------------------------------- 视图 2：甘特
def test_gantt_items_mode_is_honest(client: TestClient) -> None:
    n_items = _runs(client)[A2]["n_items"]
    body = client.get(f"/api/runs/{A2}/gantt").json()
    assert body["mode"] == "items"
    assert body["axis"] == "synthetic_sequential"
    assert "合成轴" in body["note"]
    assert len(body["bars"]) == n_items
    assert body["summary"]["sum_latency_ms"] > 0
    # run 是并发跑的：item 耗时之和远大于墙钟 → implied_concurrency > 1
    assert (body["summary"]["implied_concurrency"] or 0) > 1


def test_gantt_marks_unrecorded_latency_for_langgraph(client: TestClient) -> None:
    """审计 P2-2：延迟未记录时 implied_concurrency 必须是 null（不是 0.0）。"""
    body = client.get(f"/api/runs/{LG2}/gantt").json()
    assert body["summary"]["n_unrecorded"] == body["summary"]["n_bars"]
    assert body["summary"]["latency_recorded"] is False
    assert body["summary"]["implied_concurrency"] is None


# ---------------------------------------------------------------- 视图 3：成本瀑布
def test_cost_waterfall(client: TestClient) -> None:
    n_items = _runs(client)[A2]["n_items"]
    top_n = 10
    body = client.get(f"/api/runs/{A2}/cost", params={"top_n": top_n}).json()
    assert body["token_usable"] is True
    assert len(body["per_item_top"]) == top_n
    assert body["per_item_rest"]["n_items"] == n_items - top_n
    assert body["by_role"]["available"] is False
    cfg = {r["config_id"]: r for r in body["by_config"]}
    assert {"A2", "B0", "LG2"} <= set(cfg)
    assert cfg["LG2"]["token_usable"] is False
    assert any("tool_calls" in n for n in body["notes"])


def test_cost_flags_lg2_tokens(client: TestClient) -> None:
    body = client.get(f"/api/runs/{LG2}/cost").json()
    assert body["token_usable"] is False
    assert any("不可用" in n for n in body["notes"])


# ---------------------------------------------------------------- 已知限制
def test_limitations_exposed(client: TestClient) -> None:
    body = client.get("/api/limitations").json()
    ids = {lim["id"] for lim in body["limitations"]}
    required = {
        "lg2_token_cost_unusable",
        "tool_calls_not_comparable",
        "item_score_caliber",
        "main_conclusion_scope",
        "manifest_cached_wall_seconds",
        "locked_access_log_actor_test",
        "no_spans_on_disk",
        "gold_not_exposed",
    }
    assert required <= ids
    assert body["s4_flags"]["lg2_cost_numbers_usable"] is False
    assert body["s4_flags"]["tool_calls_column_comparable"] is False
    assert body["s4_flags"]["contract_all_passed"] is False
    assert any("§8.2" in s["text"] for s in body["statements"])
    # 审计要求的措辞：span 缺失的实测口径（哪些有、哪些没有）+ 甘特/成本不得当证据
    no_spans = next(lim for lim in body["limitations"] if lim["id"] == "no_spans_on_disk")
    assert "S4 的 47 个 run" in no_spans["detail"]
    assert "s5_demo" in no_spans["detail"]
    assert "已在真实 run 上验证" in no_spans["detail"]
    assert "不得" in no_spans["detail"]
    # 已失效的旧表述不得复现
    assert "n_with_spans=0" not in no_spans["detail"]
    assert "只在合成夹具上验证过" not in no_spans["detail"]
    assert no_spans["severity"] == "blocker"
    gold = next(lim for lim in body["limitations"] if lim["id"] == "gold_not_exposed")
    assert "题干词/句来自 run 产物" in gold["detail"]


def test_gold_endpoint_is_disabled(client: TestClient) -> None:
    r = client.get("/api/eval/eval_task1_testlike/gold", params={"idx": 0})
    assert r.status_code == 403
    assert "禁用" in r.json()["detail"]


# ---------------------------------------------------------------- item 详情 / 对比
def test_item_detail_hides_problem_text(client: TestClient) -> None:
    """审计 P2-1：item 分里的 `*_problems` 文本（可能含 locked 题干词/句）不外泄，只留计数。"""
    d = client.get(f"/api/runs/{A2}/items/0").json()
    assert d["idx"] == 0
    assert isinstance(d["record"], dict)
    assert "ans_qa_words" in d["record"]  # 预测记录，不是金标
    score = d["score"]
    assert score is not None
    assert not any(k.endswith("_problems") for k in score)
    assert any(k.endswith("_problems_count") for k in score)
    # 整个 item 详情里不得出现打分器的「缺少词条 / 缺少句条」文本
    blob = json.dumps(d, ensure_ascii=False)
    assert "缺少词条" not in blob and "缺少句条" not in blob


def test_compare_does_not_diff_unrecorded_latency(client: TestClient) -> None:
    """审计 P1-2：任一侧延迟未记录 → latency delta 为 None，且 notes 必须说明。"""
    c = client.get("/api/compare", params={"a": A2, "b": LG2, "idx": 0}).json()
    assert c["deltas"]["latency_ms"]["delta"] is None
    assert c["deltas"]["latency_ms"]["comparable"] is False
    assert any("延迟未记录" in n for n in c["notes"])
    # 两侧都记录了延迟时照常做差
    c2 = client.get("/api/compare", params={"a": A2, "b": B0, "idx": 0}).json()
    assert c2["deltas"]["latency_ms"]["comparable"] is True
    assert isinstance(c2["deltas"]["latency_ms"]["delta"], int)
    assert not any("延迟未记录" in n for n in c2["notes"])


def test_compare_notes_cover_calibers(client: TestClient) -> None:
    c = client.get("/api/compare", params={"a": A2, "b": LG2, "idx": 0}).json()
    assert any("tool_calls" in n for n in c["notes"])
    assert any("LG2" in n for n in c["notes"])
    assert any("延迟未记录" in n for n in c["notes"])
    assert any("P1 锚点" in n for n in c["notes"])


# ---------------------------------------------------------------- 只读证明
def test_panel_never_writes(client: TestClient) -> None:
    before = _snapshot()
    client.get("/api/runs")
    client.get(f"/api/runs/{A2}/tree")
    client.get(f"/api/runs/{A2}/gantt")
    client.get(f"/api/runs/{A2}/cost")
    client.get(f"/api/runs/{A2}/items")
    client.get(f"/api/runs/{A2}/items/0")
    client.get("/api/compare", params={"a": A2, "b": LG2, "idx": 0})
    client.get("/api/limitations")
    client.get("/api/comparisons")
    after = _snapshot()
    assert before == after


# ---------------------------------------------------------------- 后端解耦
def test_backend_does_not_import_miniagent() -> None:
    """面板后端不得 import miniagent / lgbaseline（避免副作用与写盘）。"""
    for name in ("dataload", "views", "limitations", "trace_app"):
        tree = ast.parse((BACKEND / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("miniagent", "lgbaseline")), f"{name}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(("miniagent", "lgbaseline")), f"{name}: {node.module}"
    code = (
        "import sys; sys.path.insert(0, %r); import trace_app; "
        "assert not any(m == 'miniagent' or m.startswith('miniagent.') for m in sys.modules)"
    ) % str(BACKEND)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------- 损坏容错（审计 P2-6）
def test_corrupted_run_does_not_break_list(tmp_path: Path) -> None:
    good = tmp_path / "runs" / "s4" / "GOOD_A_eval_s1"
    bad = tmp_path / "runs" / "s4" / "BAD_A_eval_s1"
    for d in (good, bad):
        d.mkdir(parents=True)
    (good / "summary.json").write_text(
        json.dumps({"run_id": "GOOD_A_eval_s1", "config_id": "GOOD", "framework": "miniagent", "track": "A",
                    "task": "task1", "eval_set": "eval_task1_testlike", "split": "dev", "n_items": 1,
                    "wall_seconds": 1.0, "llm_calls_total": 1, "tool_calls_total": 0, "prompt_tokens": 1,
                    "completion_tokens": 1, "cached_tokens": 0, "cost_usd": 0.0, "latency_ms_p50": 10.0,
                    "termination_counts": {"ok": 1}}, ensure_ascii=False),
        encoding="utf-8",
    )
    (good / "items.jsonl").write_text(
        json.dumps({"idx": 0, "termination": "ok", "llm_calls": 1, "tool_calls": 0, "prompt_tokens": 1,
                    "completion_tokens": 1, "cached_tokens": 0, "cost_usd": 0.0, "latency_ms": 10,
                    "retries": 0, "truncated_calls": 0, "parse_ok": True, "finish_reason": "stop",
                    "degraded": False, "failures": []}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (bad / "summary.json").write_text("{ this is not json", encoding="utf-8")

    c = TestClient(trace_app.create_app(dataload.DataStore(tmp_path)))
    r = c.get("/api/runs")
    assert r.status_code == 200  # 整表不能 500
    rows = {x["run_id"]: x for x in r.json()["runs"]}
    assert rows["GOOD_A_eval_s1"]["corrupted"] is False
    assert rows["BAD_A_eval_s1"]["corrupted"] is True
    assert rows["BAD_A_eval_s1"]["token_usable"] is False
    assert rows["BAD_A_eval_s1"]["error"]
    # 损坏的 run 在详情接口上给出可读错误，而不是裸 500
    detail = c.get("/api/runs/BAD_A_eval_s1/summary")
    assert detail.status_code == 404
    assert "损坏" in detail.json()["detail"]


# ---------------------------------------------------------------- span 通道（合成夹具）
def test_span_path_works_on_synthetic_run(tmp_path: Path) -> None:
    """span 通道在合成夹具上的行为 —— S4 / s4a / s4b 的真实 run 没有 spans.jsonl。"""
    run_dir = tmp_path / "runs" / "s4" / "SYNTH_A_eval_s1"
    (run_dir / "records").mkdir(parents=True)
    (run_dir / "content").mkdir(parents=True)
    text_in = "prompt 全文（含中文）"
    text_out = "response 全文"
    ref_in = "content/" + hashlib.sha1(text_in.encode("utf-8")).hexdigest() + ".txt"
    ref_out = "content/" + hashlib.sha1(text_out.encode("utf-8")).hexdigest() + ".txt"
    (run_dir / ref_in).write_text(text_in, encoding="utf-8")
    (run_dir / ref_out).write_text(text_out, encoding="utf-8")
    (run_dir / "config.json").write_text(
        json.dumps({"config_id": "SYNTH", "framework": "miniagent", "track": "A", "task": "task1",
                    "eval_set": "eval_task1_testlike", "split": "dev", "seeds": [1]}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps({"run_id": "SYNTH_A_eval_s1", "config_id": "SYNTH", "framework": "miniagent",
                    "track": "A", "task": "task1", "eval_set": "eval_task1_testlike", "split": "dev",
                    "n_items": 1, "wall_seconds": 2.0, "llm_calls_total": 1, "tool_calls_total": 1,
                    "prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0, "cost_usd": 0.0,
                    "latency_ms_p50": 1000.0, "termination_counts": {"ok": 1}}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "items.jsonl").write_text(
        json.dumps({"idx": 0, "termination": "ok", "llm_calls": 1, "tool_calls": 1, "prompt_tokens": 10,
                    "completion_tokens": 5, "cached_tokens": 0, "cost_usd": 0.0, "latency_ms": 1000,
                    "retries": 0, "truncated_calls": 0, "parse_ok": True, "finish_reason": "tool_calls",
                    "degraded": False, "failures": []}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "records" / "0.json").write_text(
        json.dumps({"idx": 0, "ans_qa_words": {"甲": "乙"}, "ans_qa_sents": {}, "choose_id": "A"}, ensure_ascii=False),
        encoding="utf-8",
    )
    spans = [
        {"run_id": "SYNTH_A_eval_s1", "span_id": "s_root", "parent_span_id": None, "type": "agent",
         "name": "invoke_agent solver_words", "started_at": 1000.0, "ended_at": 1002.0,
         "latency_ms": 2000, "status": "ok", "error": None, "attributes": {"gen_ai.agent.name": "solver_words"},
         "tokens": {"prompt": 10, "completion": 5, "cached": 0, "total": 15}, "cost_usd": 0.0,
         "input_ref": None, "output_ref": None, "input_preview": "", "output_preview": ""},
        {"run_id": "SYNTH_A_eval_s1", "span_id": "s_llm", "parent_span_id": "s_root", "type": "llm",
         "name": "chat qwen2.5-7b", "started_at": 1000.5, "ended_at": 1001.5, "latency_ms": 1000,
         "status": "ok", "error": None, "attributes": {"gen_ai.request.model": "qwen2.5-7b"},
         "tokens": {"prompt": 10, "completion": 5, "cached": 0, "total": 15}, "cost_usd": 0.0,
         "input_ref": ref_in, "output_ref": ref_out, "input_preview": "prompt", "output_preview": "response"},
    ]
    (run_dir / "spans.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in spans) + "\n{truncated line",
        encoding="utf-8",
    )

    c = TestClient(trace_app.create_app(dataload.DataStore(tmp_path)))
    tree = c.get("/api/runs/SYNTH_A_eval_s1/tree").json()
    assert tree["source"] == "spans.jsonl"
    assert tree["spans_available"] is True
    assert tree["n_skipped_lines"] == 1  # 末行截断被容忍并计数
    assert tree["root"]["children"][0]["children"][0]["id"] == "s_llm"

    gantt = c.get("/api/runs/SYNTH_A_eval_s1/gantt").json()
    assert gantt["mode"] == "spans"
    assert gantt["axis"] == "wall_clock"
    assert len(gantt["bars"]) == 2

    content = c.get("/api/runs/SYNTH_A_eval_s1/spans/s_llm/content").json()
    assert content["input"] == text_in
    assert content["output"] == text_out

    # 非法 content 引用必须被拒（防路径穿越）
    store = dataload.DataStore(tmp_path)
    with pytest.raises(dataload.PanelDataError):
        store.content("SYNTH_A_eval_s1", "../../pyproject.toml")
    with pytest.raises(dataload.PanelDataError):
        store.content("SYNTH_A_eval_s1", "content/not-a-sha1.txt")


# ---------------------------------------------------------------- span 通道（真实 run）
def _demo_run_with_spans() -> tuple[str, Path]:
    """从磁盘找出带真实 span 的 run（runs/s5_demo 下）；数量从数据推导，不写死 run_id。"""
    base = ROOT / "runs" / "s5_demo"
    found = [
        d for d in sorted(base.iterdir())
        if d.is_dir() and (d / "spans.jsonl").is_file() and (d / "summary.json").is_file()
    ]
    assert found, "runs/s5_demo 下应至少有一个带 spans.jsonl 的真实 run"
    return found[0].name, found[0]


def _tree_depth(node: dict) -> int:
    kids = node.get("children") or []
    return 1 + max((_tree_depth(c) for c in kids), default=0)


def test_span_path_works_on_real_run(client: TestClient) -> None:
    """span 通道已在**真实 run** 上验证（阶段 4 接线后的 demo run），不再只是合成夹具。"""
    run_id, run_dir = _demo_run_with_spans()
    body = client.get(f"/api/runs/{run_id}/tree").json()
    assert body["source"] == "spans.jsonl"
    assert body["spans_available"] is True
    n_lines = sum(
        1 for line in (run_dir / "spans.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    )
    assert body["n_spans"] == n_lines
    assert body["n_spans"] > 0
    # 树不是平的：真实 span 有层级
    assert _tree_depth(body["root"]) > 1
    all_kinds: set[str] = set()

    def _collect_kinds(node: dict) -> None:
        all_kinds.add(node.get("kind", ""))
        for ch in node.get("children") or []:
            _collect_kinds(ch)

    _collect_kinds(body["root"])
    assert {"llm", "tool"} <= all_kinds  # 真实 span 含单次 LLM / 工具调用

    spans_body = client.get(f"/api/runs/{run_id}/spans").json()
    assert spans_body["available"] is True
    assert spans_body["n_spans"] == body["n_spans"]

    # content sidecar：真实 prompt / response 全文可取
    with_ref = [s for s in spans_body["spans"] if s.get("input_ref") or s.get("output_ref")]
    assert with_ref, "真实 run 应有指向 content sidecar 的 span"
    sp = with_ref[0]
    content = client.get(f"/api/runs/{run_id}/spans/{sp['span_id']}/content").json()
    assert content["span_id"] == sp["span_id"]
    if sp.get("input_ref"):
        assert content["input"]
    if sp.get("output_ref"):
        assert content["output"]

    # 甘特在有 span 的 run 上走 wall_clock 模式
    gantt = client.get(f"/api/runs/{run_id}/gantt").json()
    assert gantt["mode"] == "spans"
    assert gantt["axis"] == "wall_clock"
