"""语料级 + item 级评测 CLI（方案 §6.2 / §6.3 / §11.4）。

用法（单行）::

    python -m miniagent.eval.score --runs runs/A2_A_task1_s1 runs/LG2_A_task1_s1 --out results/framework_compare.csv

每个 run 目录需要：
- ``predictions.json``：**与 P1 完全相同的容器格式**
  ``{"task1":[{"idx","ans_qa_words","ans_qa_sents","choose_id"}],
  "task2":[{"idx","flag","answer"}]}``，按 idx 排序；
- ``summary.json``（可选但强烈建议）：run 元信息，至少含 ``config_id`` /
  ``track`` / ``framework`` / ``task`` / ``eval_set`` / ``split`` / ``seed`` /
  ``config_sha256``；
- ``items.jsonl``（可选）：L3 过程指标。

产物：
- ``results/metrics_<run_id>.json``：语料级（转调 P1）+ item 级 + 指纹；
- ``results/scores/<run_id>.json``：item 级分数（供 bootstrap 复用）；
- ``--out`` 指向的对照表 CSV（外加同名 ``.md``）。

**退出码**：0 成功；3 = locked 访问被拒（**非零，绝不吞掉**）；其余异常按 Python
默认以 1 退出。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import gold, metrics, p1_adapter, report

PROJECT_ROOT = p1_adapter.PROJECT_ROOT
EVAL_DIR = PROJECT_ROOT / "artifacts" / "eval"
RESULTS_DIR = PROJECT_ROOT / "results"

EXIT_LOCKED_DENIED = 3


# ------------------------------------------------------------------ run 元信息


def _run_meta(run_dir: Path) -> dict[str, Any]:
    meta = report.read_run_meta(run_dir)
    meta.setdefault("run_id", Path(run_dir).name)
    return meta


def _eval_set_path(meta: dict[str, Any], task: str, override: str | None) -> Path | None:
    """定位评测集文件：显式覆盖 > meta 里的路径 > ``artifacts/eval/<eval_set>.json``。"""
    if override:
        return Path(override)
    for key in (f"gold_{task}", f"{task}_eval_set"):
        value = meta.get(key)
        if isinstance(value, str) and value:
            return Path(value)
    eval_set = meta.get("eval_set")
    if isinstance(eval_set, str) and eval_set:
        return EVAL_DIR / f"{eval_set}.json"
    return None


def _make_guard(meta: dict[str, Any], actor: str, eval_set: str | None, split: str | None):
    return gold.AccessGuard(
        actor=actor,
        eval_set=eval_set,
        split=split,
        config_sha256=meta.get("config_sha256"),
        config_id=meta.get("config_id"),
        track=meta.get("track"),
        framework=meta.get("framework"),
        run_id=meta.get("run_id"),
    )


# ------------------------------------------------------------------ task2 辅助


def _flag_pairs(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    *,
    skip_uncertain: bool = False,
) -> list[tuple[str, str]]:
    """(gold, pred) 的 flag 对，P1 的口径：非法 flag 记 ``-1``。"""
    by_idx = {p.get("idx"): p for p in predictions}
    pairs: list[tuple[str, str]] = []
    for rec in gold_records:
        if skip_uncertain and rec.get("uncertain"):
            continue
        pred = by_idx.get(rec.get("idx"))
        if pred is None:
            continue
        gflag = int(rec.get("flag", 0))
        pflag = pred.get("flag")
        pflag = int(pflag) if pflag in (0, 1) else -1
        pairs.append((str(gflag), str(pflag)))
    return pairs


def _flag_metrics(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """用 **P1 的** ``confusion_metrics`` 算 flag 的 acc/P/R/F1。"""
    detail = p1_adapter.p1_confusion_metrics(pairs)
    pos = detail.get("per_class", {}).get("1", {})
    return {
        "flag_acc": detail["accuracy"],
        "flag_precision": pos.get("precision", 0.0),
        "flag_recall": pos.get("recall", 0.0),
        "flag_f1": pos.get("f1", 0.0),
        "macro_f1": detail.get("macro_f1", 0.0),
        "n": detail.get("total", 0),
        "confusion_matrix": detail.get("confusion_matrix", {}),
    }


def _trivial_baselines(gold_records: list[dict[str, Any]]) -> dict[str, Any]:
    """平凡基线：全 1 / 全 0 预测的 flag 准确率。"""
    n = len(gold_records)
    if not n:
        return {"n": 0, "all_ones_flag_acc": 0.0, "all_zeros_flag_acc": 0.0}
    n_flag1 = sum(1 for r in gold_records if int(r.get("flag", 0)) == 1)
    return {
        "n": n,
        "all_ones_flag_acc": round(n_flag1 / n, 4),
        "all_zeros_flag_acc": round((n - n_flag1) / n, 4),
        "n_flag1": n_flag1,
        "n_flag0": n - n_flag1,
    }


def _answer_intersection(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    answer_refs: dict[str, str] | None,
) -> list[tuple[str, str]]:
    """答案比对的**交集**：金标 flag=1 ∧ 预测 flag=1 ∧ 存在参考答案。

    没有参考的条目被**跳过**，绝不 0 填充。
    """
    by_idx = {p.get("idx"): p for p in predictions}
    pairs: list[tuple[str, str]] = []
    for rec in gold_records:
        pred = by_idx.get(rec.get("idx"))
        if pred is None:
            continue
        gflag = int(rec.get("flag", 0))
        pflag = pred.get("flag")
        pflag = int(pflag) if pflag in (0, 1) else -1
        if gflag != 1 or pflag != 1:
            continue
        ref = str(rec.get("answer", ""))
        if not ref and answer_refs:
            ref = str(answer_refs.get(str(rec.get("idx")), ""))
        if not ref:
            continue
        pairs.append((str(pred.get("answer", "")), ref))
    return pairs


# ------------------------------------------------------------------ 评分


def score_run(
    run_dir: Path,
    *,
    actor: str = "miniagent.eval.score",
    device: str = "cpu",
    with_bert: bool = True,
    gold_task1: str | None = None,
    gold_task2: str | None = None,
    results_dir: Path | None = None,
    exclude_idx: set[int] | None = None,
) -> list[dict[str, Any]]:
    """给一个 run 打分，返回若干条对照表行（每个 task 一行）。

    ``exclude_idx`` 用于剔除**被污染的样本**（审计 P0-1：p1dev 的 idx 2/8 与 P1 的
    few-shot 范例同题，任何使用这些范例的配置在这两条上等于直接读到答案）。
    剔除动作会写进指标文件的 ``excluded_idx``，保证可审计。
    """
    run_dir = Path(run_dir)
    results_dir = Path(results_dir or RESULTS_DIR)
    meta = _run_meta(run_dir)
    excl = set(exclude_idx or ())

    pred_path = run_dir / "predictions.json"
    if not pred_path.exists():
        raise FileNotFoundError(f"{pred_path} 不存在（run 目录里必须有 predictions.json）")
    predictions = json.loads(pred_path.read_text(encoding="utf-8"))
    if isinstance(predictions, list):
        predictions = {"task1": predictions}
    if excl:
        predictions = {
            k: [p for p in (v or []) if p.get("idx") not in excl] for k, v in predictions.items()
        }

    split = meta.get("split")
    eval_set = meta.get("eval_set")
    task1_rows: list[dict[str, Any]] = []
    task2_rows: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "run_id": meta.get("run_id"),
        "run_dir": run_dir.as_posix(),
        "device": device,
        "sacrebleu_version": p1_adapter.p1_sacrebleu_version(),
        "aggregation_regression": p1_adapter.p1_assert_published_aggregation(),
        "meta": meta,
        "excluded_idx": sorted(excl),
    }

    # ---------------- task1 ----------------
    if predictions.get("task1"):
        guard = _make_guard(meta, actor, eval_set if meta.get("task") == "task1" else None, split)
        path = _eval_set_path(meta, "task1", gold_task1)
        if path is None or not Path(path).exists():
            payload["task1"] = {
                "available": False,
                "reason": (
                    f"找不到 task1 金标（meta.eval_set={eval_set!r}）；"
                    "请在 summary.json 里写 eval_set，或用 --gold-task1 指定。"
                ),
                "n_predictions": len(predictions.get("task1") or []),
            }
        else:
            records = gold.load_eval_records(Path(path), actor=actor, guard=guard, split=split)
            if excl:
                records = [r for r in records if r.get("idx") not in excl]
            if not any(r.get("ans_qa_words") for r in records):
                payload["task1"] = {
                    "available": False,
                    "reason": (
                        "该评测集没有 ans_qa_words / ans_qa_sents / choose_id 金标"
                        "（官方参考答案私有持有），task1 本地不可评。"
                    ),
                    "n_predictions": len(predictions.get("task1") or []),
                }
            else:
                corpus = p1_adapter.p1_score_task1(
                    predictions["task1"],
                    records,
                    device=device,
                    with_bert=with_bert,
                    with_sensitivity=True,
                )
                items = metrics.score_task1_items(
                    predictions["task1"], records, device=device
                )
                agg = metrics.aggregate_task1_items(items)
                corpus["item_metrics"] = agg
                corpus["items"] = [it.to_dict() for it in items]
                payload["task1"] = corpus
                payload["bert_fingerprint"] = (
                    p1_adapter.p1_bert_fingerprint(device) if with_bert else None
                )
                task1_rows.append(_row_from_task1(agg, corpus))

    # ---------------- task2 ----------------
    if predictions.get("task2"):
        task2_eval_set = eval_set if meta.get("task") == "task2" else None
        guard = _make_guard(meta, actor, task2_eval_set, split)
        path = _eval_set_path(meta, "task2", gold_task2)
        records, answer_refs, source = _resolve_task2_gold(
            path, eval_set=task2_eval_set, split=split, actor=actor, guard=guard
        )
        if excl:
            # 审计 P2：task2 的金标记录也必须按 exclude_idx 过滤，否则 trivial_baselines 与
            # p1_score_task2 的分母会包含被剔除的条目。
            records = [r for r in records if r.get("idx") not in excl]
            if answer_refs:
                answer_refs = {k: v for k, v in answer_refs.items() if int(k) not in excl}
        if not records:
            payload["task2"] = {
                "available": False,
                "reason": (
                    f"找不到 task2 金标（meta.eval_set={eval_set!r}）；"
                    "请在 summary.json 里写 eval_set，或用 --gold-task2 指定。"
                ),
                "n_predictions": len(predictions.get("task2") or []),
            }
        else:
            corpus = p1_adapter.p1_score_task2(
                predictions["task2"],
                records,
                device=device,
                with_bert=with_bert,
                answer_refs=answer_refs,
            )
            corpus["gold_source"] = source
            items = metrics.score_task2_items(predictions["task2"], records)
            agg = metrics.aggregate_task2_items(items)
            corpus["item_metrics"] = agg
            corpus["items"] = [it.to_dict() for it in items]

            # 全部条目 + 剔除 uncertain 的两种口径
            all_pairs = _flag_pairs(predictions["task2"], records)
            loose_pairs = _flag_pairs(predictions["task2"], records, skip_uncertain=True)
            corpus["flag_metrics_all"] = _flag_metrics(all_pairs)
            corpus["flag_metrics_without_uncertain"] = _flag_metrics(loose_pairs)
            corpus["trackB_flag_on_125"] = p1_adapter.p1_score_task2_uncertain(
                predictions["task2"], records
            )
            corpus["trivial_baselines"] = _trivial_baselines(records)

            # 答案只在交集上比；被跳过的条目**不** 0 填充
            intersection = _answer_intersection(predictions["task2"], records, answer_refs)
            corpus["answers_compared"] = len(intersection)
            corpus["answer_bertscore_scope"] = (
                "金标 flag=1 ∧ 预测 flag=1 ∧ 存在参考答案 的交集；"
                "被跳过的条目不记 0（分母由 agent 自己的 flag 决策决定，存在选择性偏差）"
            )
            payload["task2"] = corpus
            payload["bert_fingerprint"] = (
                p1_adapter.p1_bert_fingerprint(device) if with_bert else None
            )
            task2_rows.append(_row_from_task2(agg, corpus))

    payload["summary"] = p1_adapter.p1_summarize(
        {
            "task1": payload.get("task1"),
            "task2": payload.get("task2"),
        }
    ) if (payload.get("task1") or payload.get("task2")) else {}

    # ---------------- 落盘 ----------------
    results_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(meta.get("run_id") or run_dir.name)
    metrics_path = results_dir / f"metrics_{run_id}.json"
    p1_adapter.p1_write_json(metrics_path, payload, force=True)

    scores_path = results_dir / "scores" / f"{run_id}.json"
    p1_adapter.p1_write_json(
        scores_path,
        {
            "run_id": run_id,
            "eval_set": eval_set,
            "split": split,
            "task1": payload.get("task1", {}).get("items") if payload.get("task1") else None,
            "task2": payload.get("task2", {}).get("items") if payload.get("task2") else None,
        },
        force=True,
    )

    process = report.collect_process_metrics(run_dir)
    rows: list[dict[str, Any]] = []
    for row in task1_rows:
        rows.append(report.build_comparison_rows([{"meta": meta, "quality": row, "process": process}])[0])
    for row in task2_rows:
        rows.append(report.build_comparison_rows([{"meta": meta, "quality": row, "process": process}])[0])
    return rows


def _resolve_task2_gold(
    path: Path | None,
    *,
    eval_set: str | None,
    split: str | None,
    actor: str,
    guard: gold.AccessGuard,
) -> tuple[list[dict[str, Any]], dict[str, str] | None, str]:
    """定位 task2 金标。

    - ``task2_official_125``：金标在 ``vendor/p1/artifacts`` 的两份标注文件里，
      **必须**过 locked 守卫；答案走 ``answer_refs`` 代理。
    - 其他 task2 评测集：记录自带 ``flag``/``answer``，直接用。
    """
    if eval_set == gold.OFFICIAL_125:
        records = gold.load_task2_official_records(actor=actor, guard=guard)
        refs = {
            str(r.get("idx")): str(r.get("answer_ref"))
            for r in records
            if r.get("answer_ref")
        }
        if path is not None and Path(path).exists():
            official = gold.load_eval_set(Path(path), actor=actor, guard=guard, split=split)
            by_idx = {r.get("idx"): r for r in official.get("records") or []}
            for rec in records:
                src = by_idx.get(rec.get("idx"))
                if src and src.get("que"):
                    rec["que"] = src["que"]
        return records, refs, "vendor/p1 的人工 flag 标注（125 条）+ 答案参考答案代理"

    if path is None or not Path(path).exists():
        return [], None, ""

    records = gold.load_eval_records(Path(path), actor=actor, guard=guard, split=split)
    return records, None, str(path)


def _row_from_task1(agg: dict[str, Any], corpus: dict[str, Any]) -> dict[str, Any]:
    row = dict(agg)
    row["task"] = "task1"
    row["task1_score"] = corpus.get("Task1_score")
    row["n_items"] = agg.get("n_items")
    return row


def _row_from_task2(agg: dict[str, Any], corpus: dict[str, Any]) -> dict[str, Any]:
    row = dict(agg)
    row["task"] = "task2"
    row["task2_score"] = corpus.get("Task2_score")
    row["flag_acc"] = corpus.get("flag_acc")
    row["flag_precision"] = corpus.get("flag_precision")
    row["flag_recall"] = corpus.get("flag_recall")
    row["flag_f1"] = corpus.get("flag_f1")
    row["answer_bertscore"] = corpus.get("answer_bertscore")
    row["answers_compared"] = corpus.get("answers_compared")
    row["n_items"] = agg.get("n_items")
    return row


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P2 评测打分（语料级口径复用 P1）")
    ap.add_argument("--runs", nargs="+", required=True, help="一个或多个 run 目录")
    ap.add_argument("--out", default=str(RESULTS_DIR / "framework_compare.csv"), help="对照表 CSV")
    ap.add_argument("--gold-task1", default=None, help="task1 金标（评测集 json）路径覆盖")
    ap.add_argument("--gold-task2", default=None, help="task2 金标（评测集 json）路径覆盖")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-bert", action="store_true", help="跳过 BERTScore（仅用于冒烟）")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR), help="指标 JSON 落盘目录")
    ap.add_argument("--no-markdown", action="store_true", help="不写同名 .md")
    ap.add_argument(
        "--exclude-idx",
        default="",
        help="逗号分隔的 idx，评分时剔除（用于 few-shot 污染样本，如 p1dev 的 2,8）；会写进指标文件的 excluded_idx",
    )
    args = ap.parse_args(argv)

    exclude_idx = {int(x) for x in args.exclude_idx.split(",") if x.strip()}

    results_dir = Path(args.results_dir)
    rows: list[dict[str, Any]] = []
    try:
        for run_dir in args.runs:
            rows.extend(
                score_run(
                    Path(run_dir),
                    device=args.device,
                    with_bert=not args.no_bert,
                    gold_task1=args.gold_task1,
                    gold_task2=args.gold_task2,
                    results_dir=results_dir,
                    exclude_idx=exclude_idx,
                )
            )
    except gold.LockedAccessDenied as exc:
        print(f"[拒绝] {exc}", file=sys.stderr)
        return EXIT_LOCKED_DENIED

    out_path = Path(args.out)
    report.write_csv(rows, out_path)
    if not args.no_markdown:
        report.write_markdown(
            rows,
            out_path.with_suffix(".md"),
            note=(
                "口径：语料级指标转调 vendor/p1 的 `score.py`（与 P1 逐字段一致）；"
                "item 级分数只用于阈值成功率与配对 bootstrap，"
                "**句级 BLEU 的均值 ≠ 语料级 BLEU**，两者不可互换。"
            ),
        )
    print(f"已写入 {out_path}（{len(rows)} 行）")
    for row in rows:
        print(
            f"  {row.get('run_id')} task={row.get('task')} "
            f"pass@0.5={row.get('pass_at_0.5')} flag_acc={row.get('flag_acc')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
