"""面板自检：真实 HTTP 打后端，验证「三视图 + 已知限制 + 只读 + 前端可达」。

用法（单行）：
    E:\\B\\P2_MiniAgent\\.venv\\Scripts\\python.exe E:\\B\\P2_MiniAgent\\web\\selfcheck.py http://127.0.0.1:8765

退出码非 0 = 有 FAIL。仅用标准库，不依赖 GPU / 外网。
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765").rstrip("/")
ROOT = Path(__file__).resolve().parents[1]
RUN = "A2_A_eval_task1_testlike_locked_s20261101"
LG2 = "LG2_A_eval_task1_testlike_locked_s20261101"

_ok = True


def get(path: str) -> tuple[int, dict]:
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def raw(path: str) -> tuple[int, str]:
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def check(name: str, cond: bool, detail: str = "") -> None:
    global _ok
    _ok = _ok and bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))


def snapshot() -> tuple[int, int]:
    n = total = 0
    for top in ("runs", "results", "artifacts/eval"):
        base = ROOT / top
        if not base.exists():
            continue
        for dirpath, _dirs, files in os.walk(base):
            for f in files:
                p = Path(dirpath) / f
                try:
                    total += p.stat().st_size
                    n += 1
                except OSError:
                    pass
    return n, total


def main() -> int:
    before = snapshot()

    s, h = get("/api/health")
    check("health 只读且金标关闭", s == 200 and h["read_only"] and h["gold_endpoint"] == "disabled",
          f"n_runs={h['n_runs']} frontend_built={h['frontend_built']}")

    s, runs = get("/api/runs")
    ids = {r["run_id"] for r in runs["runs"]}
    check("run 列表", s == 200 and RUN in ids and LG2 in ids,
          f"{runs['n_runs']} 个 run，带 spans 的 {runs['n_with_spans']} 个，有分数的 {runs['n_with_metrics']} 个")
    lg2 = next(r for r in runs["runs"] if r["run_id"] == LG2)
    check("LG2 token 标记为不可用", lg2["token_usable"] is False)

    s, tree = get(f"/api/runs/{RUN}/tree")
    root = tree["root"]
    item0 = root["children"][0]
    kinds = {c["kind"] for c in item0["children"]}
    check("执行树（item 级）", s == 200 and tree["source"] == "items.jsonl" and not tree["spans_available"]
          and len(root["children"]) == 104 and {"llm", "tool", "prediction"} <= kinds,
          f"item 数={len(root['children'])} 首条子节点={sorted(kinds)}")

    s, one = get(f"/api/runs/{RUN}/tree?idx=0")
    check("执行树（单条 item）", s == 200 and len(one["root"]["children"]) == 1, "idx=0")

    s, g = get(f"/api/runs/{RUN}/gantt")
    check("甘特", s == 200 and g["mode"] == "items" and len(g["bars"]) == 104
          and (g["summary"]["implied_concurrency"] or 0) > 1,
          f"bars={len(g['bars'])} 隐含并发={g['summary']['implied_concurrency']}")

    s, c = get(f"/api/runs/{RUN}/cost")
    cfg = {r["config_id"] for r in c["by_config"]}
    check("成本瀑布", s == 200 and len(c["per_item_top"]) == 20 and {"A2", "B0", "LG2"} <= cfg
          and c["by_role"]["available"] is False,
          f"top={len(c['per_item_top'])} 配置={sorted(cfg)}")

    s, lim = get("/api/limitations")
    lim_ids = {x["id"] for x in lim["limitations"]}
    need = {"lg2_token_cost_unusable", "tool_calls_not_comparable", "item_score_caliber",
            "main_conclusion_scope", "manifest_cached_wall_seconds", "locked_access_log_actor_test",
            "no_spans_on_disk"}
    check("已知限制可见", s == 200 and need <= lim_ids, f"{len(lim['limitations'])} 条，原文声明 {len(lim['statements'])} 条")

    s, det = get(f"/api/runs/{RUN}/items/0")
    check("item 详情（含预测记录）", s == 200 and "ans_qa_words" in (det["record"] or {}), "idx=0")

    try:
        urllib.request.urlopen(BASE + "/api/eval/eval_task1_testlike/gold?idx=0", timeout=30)
        check("金标端点 403", False, "居然返回 200")
    except urllib.error.HTTPError as e:
        check("金标端点 403", e.code == 403, f"HTTP {e.code}")

    try:
        urllib.request.urlopen(BASE + "/api/nope", timeout=30)
        check("未知 API 404", False)
    except urllib.error.HTTPError as e:
        check("未知 API 404", e.code == 404, f"HTTP {e.code}")

    s, html = raw("/")
    check("前端 index.html 可达", s == 200 and 'id="root"' in html, f"{len(html)} 字节")
    s, asset = raw("/assets/" + (html.split('/assets/')[1].split('"')[0] if '/assets/' in html else "x"))
    check("前端静态资源可达", s == 200 and len(asset) > 1000, f"{len(asset)} 字节")

    after = snapshot()
    check("只读：runs/results/artifacts 文件数与字节数未变", before == after,
          f"{before[0]} 文件 / {before[1]} 字节")

    print("RESULT:", "ALL PASS" if _ok else "HAS FAIL")
    return 0 if _ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
