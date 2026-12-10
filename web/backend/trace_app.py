"""S5 Trace 面板后端（FastAPI，**只读**）。

方案 §12 要求的 API 形状（`GET /api/runs`、`/summary`、`/spans`、`/spans/{id}/content`、
`/items`、`/compare`）在这里全部实现，另加 `/tree`、`/gantt`、`/cost`、`/limitations`
三个视图所需的只读端点。

与方案的两处**有意偏离**（根会话指令优先，报告里已列）：
1. 面板后端放在 `web/backend/`，不是 `src/miniagent/api/trace_app.py`
   —— 本轮写入范围限定 `web/`（+ 面板相关测试），不改 `src/miniagent/`；
2. `GET /api/eval/{set}/gold` 固定 403：面板**完全不读** `artifacts/eval/`
   （既避免绕过 locked 守卫/访问日志，也满足方案「默认关闭」的要求）。

启动（单行，PowerShell 5.1）：
    E:\\B\\P2_MiniAgent\\.venv\\Scripts\\python.exe -m uvicorn trace_app:app --app-dir E:\\B\\P2_MiniAgent\\web\\backend --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:  # 允许 `--app-dir web/backend` 与按路径 import 两种方式
    sys.path.insert(0, str(_HERE))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402

from dataload import DataStore, PanelDataError  # noqa: E402
from limitations import build_limitations  # noqa: E402
from views import (  # noqa: E402
    build_compare,
    build_cost,
    build_gantt,
    build_item_detail,
    build_items,
    build_tree,
)

_DIST = _HERE.parent / "dist"


def create_app(store: DataStore | None = None) -> FastAPI:
    store = store or DataStore()
    app = FastAPI(
        title="P2 MiniAgent Trace 面板（只读）",
        version="0.1.0",
        description="只读读取 runs/ 与 results/；不写盘、不重跑推理、不读金标、不依赖 GPU / 外网。",
    )
    app.state.store = store

    def _fail(exc: PanelDataError) -> HTTPException:
        return HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "root": str(store.root),
            "read_only": True,
            "gold_endpoint": "disabled",
            "frontend_built": (_DIST / "index.html").is_file(),
            "n_runs": len(store.runs()),
        }

    @app.get("/api/runs")
    def runs() -> dict[str, Any]:
        rows = store.runs()
        return {
            "n_runs": len(rows),
            "runs": rows,
            "n_with_spans": sum(1 for r in rows if r["has_spans"]),
            "n_with_metrics": sum(1 for r in rows if r["has_metrics"]),
        }

    @app.get("/api/runs/{run_id}/summary")
    def run_summary(run_id: str) -> dict[str, Any]:
        try:
            return store.run_detail(run_id)
        except PanelDataError as exc:
            raise _fail(exc) from exc

    @app.get("/api/runs/{run_id}/items")
    def run_items(run_id: str) -> dict[str, Any]:
        try:
            return build_items(store, run_id)
        except PanelDataError as exc:
            raise _fail(exc) from exc

    @app.get("/api/runs/{run_id}/items/{idx}")
    def run_item(run_id: str, idx: int) -> dict[str, Any]:
        try:
            return build_item_detail(store, run_id, idx)
        except PanelDataError as exc:
            raise _fail(exc) from exc

    @app.get("/api/runs/{run_id}/tree")
    def run_tree(run_id: str, idx: int | None = Query(default=None)) -> dict[str, Any]:
        try:
            return build_tree(store, run_id, idx)
        except PanelDataError as exc:
            raise _fail(exc) from exc

    @app.get("/api/runs/{run_id}/spans")
    def run_spans(run_id: str) -> dict[str, Any]:
        try:
            spans, skipped = store.spans(run_id)
        except PanelDataError as exc:
            raise _fail(exc) from exc
        return {
            "run_id": run_id,
            "available": bool(spans),
            "n_spans": len(spans),
            "n_skipped_lines": skipped,
            "note": "" if spans else "本 run 没有 spans.jsonl（S4 使用 NullTraceWriter）。",
            "spans": spans,
        }

    @app.get("/api/runs/{run_id}/spans/{span_id}/content")
    def run_span_content(run_id: str, span_id: str) -> dict[str, Any]:
        try:
            spans, _skipped = store.spans(run_id)
        except PanelDataError as exc:
            raise _fail(exc) from exc
        span = next((s for s in spans if s.get("span_id") == span_id), None)
        if span is None:
            raise HTTPException(status_code=404, detail=f"未找到 span：{span_id}（本 run 可能没有 spans.jsonl）")
        out: dict[str, Any] = {"span_id": span_id, "input": "", "output": ""}
        for key, ref_key in (("input", "input_ref"), ("output", "output_ref")):
            ref = span.get(ref_key)
            if isinstance(ref, str) and ref:
                try:
                    out[key] = store.content(run_id, ref)
                except PanelDataError:
                    out[key] = ""
        return out

    @app.get("/api/runs/{run_id}/gantt")
    def run_gantt(run_id: str) -> dict[str, Any]:
        try:
            return build_gantt(store, run_id)
        except PanelDataError as exc:
            raise _fail(exc) from exc

    @app.get("/api/runs/{run_id}/cost")
    def run_cost(run_id: str, top_n: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
        try:
            return build_cost(store, run_id, top_n)
        except PanelDataError as exc:
            raise _fail(exc) from exc

    @app.get("/api/compare")
    def compare(a: str, b: str, idx: int) -> dict[str, Any]:
        try:
            return build_compare(store, a, b, idx)
        except PanelDataError as exc:
            raise _fail(exc) from exc

    @app.get("/api/limitations")
    def limitations() -> dict[str, Any]:
        return build_limitations(store)

    @app.get("/api/comparisons")
    def comparisons() -> dict[str, Any]:
        rows = store.comparisons()
        return {"n": len(rows), "rows": rows}

    @app.get("/api/eval/{eval_set}/gold")
    def gold(eval_set: str, idx: int | None = Query(default=None)) -> JSONResponse:
        # 方案 §12：默认关闭；本实现直接不提供（面板不读 artifacts/eval/）。
        return JSONResponse(
            status_code=403,
            content={
                "detail": "金标端点已禁用：面板不读取 artifacts/eval/（方案 §12 默认关闭 + 本轮只读约束）。",
                "eval_set": eval_set,
                "idx": idx,
            },
        )

    @app.get("/api/{rest:path}", include_in_schema=False)
    def api_not_found(rest: str) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"未知 API 路径：/api/{rest}"})

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str) -> Any:
        index = _DIST / "index.html"
        if not index.is_file():
            return JSONResponse(
                status_code=503,
                content={
                    "detail": "前端尚未构建：先运行 npm --prefix web install 与 npm --prefix web run build。",
                    "api": "/api/health",
                },
            )
        if full_path:
            target = (_DIST / full_path).resolve()
            if _DIST in target.parents and target.is_file():
                return FileResponse(target)
        return FileResponse(index)

    return app


app = create_app()
