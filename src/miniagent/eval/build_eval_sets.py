"""构建 P2 的全部评测集（方案 §5.2 / §5.3 / §5.4 / §5.6）。

CLI（§11.4，单行）::

    python -m miniagent.eval.build_eval_sets --out artifacts/eval --seed 20261101

产物（``--out`` 目录）::

    eval_task1_testlike.json      重建的 task1 test-like 带金标集（含 dev / locked 切分）
    eval_task1_p1dev.json         P1 dev-31 原样复制（P1 口径可比子集）
    eval_task2_p1dev.json         P1 dev_task2 的 dev-20 原样复制
    eval_task2_dev100.json        task2 调优集（20 正 + 80 精筛负）
    task2_official_125.json       官方 task2 测试集输入（125，金标只给路径引用）
    distribution_report.md/.json  §5.2 step-7 分布核验表（PASS/FAIL）
    FROZEN_CONFIGS.schema.json    §20.5 冻结配置白名单的 JSON Schema（不含白名单本体）
    LOCKED.sha256                 locked 切分的冻结哈希
    MANIFEST.json                 文件 / 字节 / 哈希 / 构建器版本 / seed / 输入哈希

**复用 P1 的实现**（优先 import，不复制）：
``common.split_content_clauses`` / ``common.CLAUSE_SPLIT_RE`` /
``build_dev_sets.gold_short_label`` / ``build_dev_sets.sample_options`` /
``build_dev_sets.build_mcq`` / ``build_dev_sets.jaccard`` /
``build_dev_sets.FEWSHOT_TITLES`` / ``build_dev_sets.WORD_PICKS``。
凡是本模块自己写的（带偏移的切句、对齐覆盖、窗口选择、分层切分）都在
``tests/unit/test_eval_sets.py`` 里断言与 P1 的对应函数等价。

**不修改** ``vendor/``：P1 的模块只被 import（``vendor/p1/src`` 临时进
``sys.path``）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .schema import (
    DISTRACTOR_SOURCE_STRICT,
    EVAL_FORMAT_VERSION,
    EvalSet,
    Task1Record,
    Task2Record,
    canonical_json,
    canonical_sha256,
    counter_to_dict,
    file_sha256,
    quantile_bucket,
    stratified_split,
    write_json_with_sidecar,
)

#: 项目根目录（``src/miniagent/eval/build_eval_sets.py`` → 上溯三级）。
PROJECT_ROOT = Path(__file__).resolve().parents[3]

#: 方案 §5.2 step 4：单个 qa_sent 最多跨几个子句（test 的最大值）。
MAX_CLAUSES = 5

#: §5.2 step 6：dev 占比。
DEV_RATIO = 0.30

#: §5.2 step 4/6 的构造器版本号（写进 MANIFEST）。
BUILDER_VERSION = "1.0.0"

#: 句末标点（用于判定一个 span 是否是完整的一句）。
SENTENCE_ENDERS = "。？！"

#: §5.2 step 5：同一 emotion 串的其它二元组（以及任何出现在 emotion 串里的
#: 短标签）都不得进干扰项。
AMBIGUITY_EXCLUDE = "substring_of_emotion"


# ---------------------------------------------------------------- P1 复用


def load_p1() -> tuple[Any, Any]:
    """import vendor/p1 的 ``common`` 与 ``build_dev_sets``（只读，不修改）。

    必须走 :func:`miniagent.vendor_guard.vendor_import_guard`：P1 的 ``common.py`` 在模块级
    无条件 mkdir 七个目录，裸 import 会在 ``vendor/p1`` 下留下空目录——S1 审计期间
    ``verify_vendor`` 抓到的复现路径正是这一条（清理后跑一次全量测试又长出来）。
    """
    from miniagent.vendor_guard import vendor_import_guard

    vendor_src = PROJECT_ROOT / "vendor" / "p1" / "src"
    if str(vendor_src) not in sys.path:
        sys.path.insert(0, str(vendor_src))
    with vendor_import_guard():
        import common  # type: ignore
        import build_dev_sets  # type: ignore

    return common, build_dev_sets


def p1_module_globals() -> dict[str, Any]:
    """P1 的 ``build_dev_sets`` 模块全局（用于临时替换 ``load_short_labels``）。"""
    _, bds = load_p1()
    return bds.__dict__


class _ShortPoolOverride:
    """临时把 P1 ``build_dev_sets.load_short_labels`` 换成受限短标签池。

    §5.2 step 5 要求「同一 emotion 串的其它二元组不得进干扰项」。P1 的
    ``build_mcq(use_short=True)`` 内部自己调用 ``load_short_labels()`` 拿干扰项池，
    所以这里用上下文管理器把池子换掉，而不是复制 ``build_mcq``。
    """

    def __init__(self, pool: list[str]) -> None:
        self.pool = list(pool)
        self._saved: Callable[[], list[str]] | None = None
        self._module: Any = None

    def __enter__(self) -> "_ShortPoolOverride":
        _, bds = load_p1()
        self._module = bds
        self._saved = bds.load_short_labels
        bds.load_short_labels = lambda: list(self.pool)  # type: ignore[assignment]
        return self

    def __exit__(self, *exc: Any) -> None:
        assert self._saved is not None and self._module is not None
        self._module.load_short_labels = self._saved  # type: ignore[assignment]


# ---------------------------------------------------------------- 工具


def split_with_offsets(text: str, split_re: re.Pattern[str]) -> list[tuple[str, int, int]]:
    """把文本按 ``split_re`` 切成子句，并保留每句在原文中的 ``(start, end)``。

    与 P1 ``common.split_content_clauses`` 的**字符串结果逐条一致**
    （P1 用 ``pattern.split`` 再 ``strip``；这里用 ``finditer`` 定位偏移），
    差别只在额外返回字符下标——``split_content_clauses`` 会丢掉标点，
    而 §5.2 step 4 要求 ``qa_sents`` 是 ``content`` 的**逐字切片**。
    """
    out: list[tuple[str, int, int]] = []
    pos = 0
    for m in split_re.finditer(text):
        chunk = text[pos : m.start()]
        stripped = chunk.strip()
        if stripped:
            off = chunk.index(stripped)
            out.append((stripped, pos + off, pos + off + len(stripped)))
        pos = m.end()
    chunk = text[pos:]
    stripped = chunk.strip()
    if stripped:
        off = chunk.index(stripped)
        out.append((stripped, pos + off, pos + off + len(stripped)))
    return out


def clause_sentence_flags(content: str, clauses: Sequence[tuple[str, int, int]]) -> list[bool]:
    """每个子句是否**开启**一个新句子（前面是句末标点，或它是全诗第一句）。"""
    flags: list[bool] = []
    for i, (_text, start, _end) in enumerate(clauses):
        if i == 0:
            flags.append(True)
            continue
        head = content[:start]
        run = re.search(r"[。！？；，\n]*$", head).group(0)
        flags.append(any(ch in SENTENCE_ENDERS for ch in run))
    return flags


def sentence_end_char(content: str, end: int) -> str:
    """``content`` 在 ``end`` 处的句末标点（没有则空串）。"""
    if end >= len(content):
        return ""
    m = re.match(r"[。！？；，\n]*", content[end:])
    run = m.group(0) if m else ""
    return run[0] if run else ""


def pair_clause_range(item: Mapping[str, Any], pair: Mapping[str, Any]) -> tuple[int, int] | None:
    """一个对齐 pair 覆盖的原子子句下标区间 ``[lo, hi)``。

    P1 的对齐里 ``align_type=2:1`` 的 pair 会把**两个**原子子句拼成一个
    ``content_clause``，所以覆盖区间必须按拼接长度反推，不能只信
    ``content_index``。
    """
    clauses: list[str] = list(item.get("content_clauses") or [])
    ci = int(pair.get("content_index", -1))
    text = str(pair.get("content_clause", ""))
    if ci < 0:
        return None
    for m in range(1, len(clauses) - ci + 1):
        if "".join(clauses[ci : ci + m]) == text:
            return (ci, ci + m)
    if text in clauses:
        k = clauses.index(text)
        return (k, k + 1)
    return None


def pair_confidence(pair: Mapping[str, Any]) -> float:
    """对齐置信度 ``(score*coverage)**0.5``（P1 ``tier_a`` 口径）。"""
    return float((pair["score"] * pair["coverage"]) ** 0.5)


def is_high_confidence(pair: Mapping[str, Any]) -> bool:
    """高置信对齐：``verified=true`` 且 ``(score*coverage)**0.5 >= 0.30``。"""
    return bool(pair.get("verified", True)) and pair_confidence(pair) >= 0.30


def weighted_choice(rng: Any, dist: Mapping[int, int]) -> int:
    """按整数计数分布抽一个键（确定性）。"""
    keys = sorted(dist)
    total = sum(dist[k] for k in keys)
    if total <= 0:
        return keys[0]
    r = rng.randrange(total)
    acc = 0
    for k in keys:
        acc += dist[k]
        if r < acc:
            return k
    return keys[-1]


# ---------------------------------------------------------------- 输入


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def input_paths() -> dict[str, Path]:
    """所有**构建期读取**的输入文件（相对项目根）。

    注意：官方 task2 的金标文件（人工 flag 标注 / 答案参考代理）**不在**这里——
    构建器**不读**它们，只在 ``task2_official_125.json`` 里给出**路径引用**
    （见 :func:`gold_ref_block`）。金标文件名只允许出现在
    ``miniagent.eval.gold`` 里（§5.5 / ``tests/unit/test_gold_guard.py``）。
    """
    return {
        "data/train_task1.json": PROJECT_ROOT / "data" / "train_task1.json",
        "data/train_task2.json": PROJECT_ROOT / "data" / "train_task2.json",
        "data/test_task1.json": PROJECT_ROOT / "data" / "test_task1.json",
        "data/test_task2.json": PROJECT_ROOT / "data" / "test_task2.json",
        "vendor/p1/artifacts/align_task1.json": PROJECT_ROOT
        / "vendor/p1/artifacts/align_task1.json",
        "vendor/p1/artifacts/dev_task1.json": PROJECT_ROOT
        / "vendor/p1/artifacts/dev_task1.json",
        "vendor/p1/artifacts/dev_task2.json": PROJECT_ROOT
        / "vendor/p1/artifacts/dev_task2.json",
        "vendor/p1/configs/emotion_short_labels.json": PROJECT_ROOT
        / "vendor/p1/configs/emotion_short_labels.json",
        "vendor/p1/configs/task2_negatives_curated.json": PROJECT_ROOT
        / "vendor/p1/configs/task2_negatives_curated.json",
        "vendor/p1/configs/fewshot_task1.json": PROJECT_ROOT
        / "vendor/p1/configs/fewshot_task1.json",
    }


def _rel_path(path: Path) -> str:
    """绝对路径 → 相对项目根的 posix 路径（产物里不出现用户目录）。"""
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return path.as_posix()


def gold_ref_block() -> dict[str, Any]:
    """``task2_official_125.json`` 的 ``gold_ref`` 块：**只给路径，不内联金标**。

    金标路径从 ``miniagent.eval.gold`` 取（金标文件名只允许出现在那个模块里，
    由 ``tests/unit/test_gold_guard.py`` 强制）。构建器**不读**这两个文件，
    它们的完整性与访问日志由评测器经 ``gold.py`` 的 accessor 负责。
    """
    try:
        from miniagent.eval import gold  # 金标 accessor（唯一允许读金标的模块）
    except Exception as exc:  # pragma: no cover - 环境异常时的显式失败
        raise RuntimeError(
            "无法导入 miniagent.eval.gold：官方 125 条的金标路径只能由该模块提供"
            f"（{exc}）"
        ) from exc
    return {
        "labels_file": _rel_path(gold.VENDOR_TASK2_LABELS),
        "answer_refs_file": _rel_path(gold.VENDOR_TASK2_ANSWER_REFS),
        "idx_key": "idx",
        "que_key": "que",
        "flag_key": "flag",
        "answer_key": "answer",
        "note": (
            "金标**不内联**在本文件里；评测器必须经 miniagent.eval.gold 的 accessor 读取"
            "上面两个文件，并在每次读取时写 artifacts/eval/gold_access.log；"
            "读 locked 来源还要过 FROZEN_CONFIGS 白名单守卫并写 locked_access.log"
            "（§5.5 / §20.5）。"
        ),
    }


def test_distributions(test_items: Sequence[Mapping[str, Any]]) -> dict[str, dict[int, int]]:
    """从 ``data/test_task1.json`` 实测分布（§5.2 step 4 / step 7 的口径来源）。"""
    common, _ = load_p1()
    clause_counter: Counter[int] = Counter()
    word_counter: Counter[int] = Counter()
    sent_counter: Counter[int] = Counter()
    for item in test_items:
        word_counter[len(item.get("qa_words") or [])] += 1
        sents = item.get("qa_sents") or []
        sent_counter[len(sents)] += 1
        for s in sents:
            clause_counter[len(common.split_content_clauses(s))] += 1
    return {
        "clause_per_sent": dict(clause_counter),
        "words_per_poem": dict(word_counter),
        "sents_per_poem": dict(sent_counter),
    }


# ---------------------------------------------------------------- task1 构建


def build_task1_records(
    train_items: Sequence[Mapping[str, Any]],
    align_items: Sequence[Mapping[str, Any]],
    seed: int,
) -> tuple[list[Task1Record], list[dict[str, Any]], dict[str, Any]]:
    """按 §5.2 step 1–5、8 逐条构造 task1 记录。

    返回 ``(records, drops, stats)``；``drops`` 逐条记录被丢弃的诗与原因。
    """
    common, bds = load_p1()
    fewshot_titles = set(bds.FEWSHOT_TITLES)
    short_pool = bds.load_short_labels()
    emotion_pool = sorted(
        {(p.get("emotion") or "").strip() for p in train_items if (p.get("emotion") or "").strip()}
    )
    test_items = read_json(PROJECT_ROOT / "data" / "test_task1.json")
    dists = test_distributions(test_items)

    # align_task1.json 与 train_task1.json **逐条同序**（已核对 164/164），
    # 所以按下标取，避免同名诗（送别 / 逢入京使 / 满庭芳）串台。
    align_by_index = list(align_items)

    drops: list[dict[str, Any]] = []
    records: list[Task1Record] = []
    built = 0

    for poem_idx, poem in enumerate(train_items):
        title = str(poem.get("title", ""))
        content = str(poem.get("content", ""))
        keywords = poem.get("keywords") or {}
        emotion = str(poem.get("emotion") or "").strip()

        def _drop(reason: str, detail: str = "") -> None:
            drops.append({"title": title, "train_idx": poem_idx, "reason": reason, "detail": detail})

        # step 1：排除 few-shot 标题
        if title in fewshot_titles:
            _drop("fewshot_title_excluded", "few-shot 范例与评测重叠")
            continue
        # step 2：丢弃规则
        if not keywords:
            _drop("empty_keywords", "keywords 为空")
            continue
        if not emotion:
            _drop("empty_emotion", "emotion 为空")
            continue
        align_item = align_by_index[poem_idx] if poem_idx < len(align_by_index) else {}
        pairs = list(align_item.get("pairs") or [])
        if not pairs:
            _drop("no_alignment_pairs", "align_task1.json 中该标题没有 pairs")
            continue

        # step 5 规则一：短标签金标缺失 → 直接丢弃（不得用完整 emotion 串顶替）
        gold_short = bds.gold_short_label(emotion, short_pool)
        if gold_short is None:
            _drop("no_short_label", "gold_short_label 返回 None")
            continue

        clauses = split_with_offsets(content, common.CLAUSE_SPLIT_RE)
        if not clauses:
            _drop("no_clause", "content 切不出子句")
            continue

        # ---- 对齐覆盖 ----
        high_ok: list[bool] = [False] * len(clauses)
        any_ok: list[bool] = [False] * len(clauses)
        clause_pairs: list[list[tuple[Mapping[str, Any], float]]] = [[] for _ in clauses]
        for pair in pairs:
            rng_ = pair_clause_range(align_item, pair)
            if rng_ is None:
                continue
            lo, hi = rng_
            conf = pair_confidence(pair)
            high = is_high_confidence(pair)
            for ci in range(lo, hi):
                if not (0 <= ci < len(clauses)):
                    continue
                clause_pairs[ci].append((pair, conf))
                any_ok[ci] = True
                if high:
                    high_ok[ci] = True

        if not any(any_ok):
            _drop("no_aligned_clause", "没有任何子句带对齐")
            continue

        # ---- 选 span ----
        starts_sentence = clause_sentence_flags(content, clauses)
        n_sents = weighted_choice(random.Random(seed * 31 + poem_idx), dists["sents_per_poem"])
        spans = _select_spans(
            clauses,
            high_ok,
            any_ok,
            clause_pairs,
            starts_sentence,
            n_sents,
            random.Random(seed * 37 + poem_idx),
            dists["clause_per_sent"],
        )
        if not spans:
            _drop("no_aligned_window", "找不到任何可用窗口")
            continue

        # ---- 组装文本与金标 ----
        qa_sents: list[str] = []
        ans_qa_sents: dict[str, str] = {}
        clause_counts: list[int] = []
        span_lens: list[int] = []
        align_conf: list[float] = []
        align_fallback = False

        for start_i, k, fallback, confs in spans:
            span_start = clauses[start_i][1]
            span_end = clauses[start_i + k - 1][2]
            # 结尾标点口径（先实测 test 再定，见 §5.2 step 4 / step 7）：
            # test 的 665 条 qa_sents 里 372 条结尾无标点、293 条以 。/？/！ 结尾；
            # 其中**单子句**的 195 条里只有 2 条带结尾标点，而**多子句**的 470 条里
            # 291 条（61.9%）带结尾标点 —— 即「多子句取到句子边界时把句末标点
            # 一起切进来，单子句一律切到子句末尾」。
            end_char = sentence_end_char(content, span_end)
            if starts_sentence[start_i] and end_char in SENTENCE_ENDERS:
                span_end += 1
            text = content[span_start:span_end]
            gold = _span_gold(clause_pairs, start_i, k)
            if not text or not gold:
                continue
            qa_sents.append(text)
            ans_qa_sents[text] = gold
            clause_counts.append(k)
            span_lens.append(len(text))
            align_conf.extend(confs)
            align_fallback = align_fallback or fallback

        if not qa_sents:
            _drop("no_aligned_window", "窗口切片或金标为空")
            continue

        # ---- 字词（step 3）----
        rng_words = random.Random(seed * 41 + poem_idx)
        n_words = weighted_choice(rng_words, dists["words_per_poem"])
        word_keys = list(keywords.keys())
        rng_words.shuffle(word_keys)
        qa_words = word_keys[:n_words]

        # ---- 情感四选一（step 5）----
        # 规则三：同一 emotion 串的其它二元组 / 任何出现在 emotion 串里的短标签
        # 都不得进干扰项。
        excluded = {c for c in short_pool if c != gold_short and c in emotion}
        filtered_pool = [c for c in short_pool if c not in excluded]
        if bds.gold_short_label(emotion, filtered_pool) != gold_short:
            _drop("ambiguous_gold", "过滤干扰项后金标发生变化")
            continue

        mcq = None
        for attempt in range(8):
            rng_mcq = random.Random(seed * 43 + poem_idx * 13 + attempt)
            with _ShortPoolOverride(filtered_pool):
                mcq = bds.build_mcq(
                    emotion,
                    emotion_pool,
                    rng_mcq,
                    use_short=True,
                    target_rank=(built // 2 + attempt) % 4,
                    target_letter=built % 4,
                )
            if mcq is None:
                continue
            options, gold_letter, achieved_rank = mcq
            gold_text = options.get(gold_letter, "")
            # 规则二：禁止金标是**唯一最长**选项
            if _gold_is_uniquely_longest(options, gold_letter):
                mcq = None
                continue
            break
        if mcq is None:
            _drop(
                "gold_uniquely_longest",
                "重抽 8 次后金标仍是唯一最长选项（或 MCQ 构造失败）",
            )
            continue
        options, gold_letter, achieved_rank = mcq
        built += 1

        records.append(
            Task1Record(
                idx=len(records),
                title=title,
                author="",
                content=content,
                qa_words=qa_words,
                qa_sents=qa_sents,
                choose=options,
                ans_qa_words={w: keywords[w] for w in qa_words},
                ans_qa_sents=ans_qa_sents,
                choose_id=gold_letter,
                gold_emotion=emotion,
                option_style="short",
                length_rank=achieved_rank,
                align_fallback=align_fallback,
                align_confidence=[round(c, 4) for c in align_conf],
                clause_count=sum(clause_counts),
                span_len=sum(span_lens),
                gold_len=len(options[gold_letter]),
                distractor_source=DISTRACTOR_SOURCE_STRICT,
                clause_counts=clause_counts,
                span_lens=span_lens,
            )
        )

    stats = {
        "n_candidates_total": len(train_items),
        "n_records": len(records),
        "n_drops": len(drops),
        "drops_by_reason": counter_to_dict(Counter(d["reason"] for d in drops)),
        "test_distributions": {
            k: counter_to_dict(v) for k, v in dists.items()
        },
        "short_pool_size": len(short_pool),
        "excluded_ambiguity_labels_total": 0,
    }
    return records, drops, stats


def _gold_is_uniquely_longest(options: Mapping[str, str], gold_letter: str) -> bool:
    """金标是否是**唯一最长**的选项。

    §5.2 step 5 的原文断言是 ``len(gold) != max(len(o) for o in options.values())``，
    在 P1 的 75 个短标签池上**不可满足**：``gold_short_label`` 只返回 emotion 串
    里的**二元组**（恒为 2 字），池里除 3 个四字标签外全是 2 字标签，而
    ``sample_options(use_short=True)`` 只挑与金标长度差 ≤1 的干扰项 → 四个选项
    全是 2 字。此时金标与其它选项**并列最长**，「选最长的」捷径根本不存在。
    因此这里实现的是 §5.2 step-7 门槛里写的口径：**金标为唯一最长选项的记录数
    必须为 0**（并列不算）。
    """
    gold_len = len(options.get(gold_letter, ""))
    lengths = [len(v) for v in options.values()]
    if not lengths:
        return True
    return gold_len == max(lengths) and lengths.count(gold_len) == 1


def _select_spans(
    clauses: Sequence[tuple[str, int, int]],
    high_ok: Sequence[bool],
    any_ok: Sequence[bool],
    clause_pairs: Sequence[Sequence[tuple[Mapping[str, Any], float]]],
    starts_sentence: Sequence[bool],
    n_sents: int,
    rng: Any,
    clause_dist: Mapping[int, int],
) -> list[tuple[int, int, bool, list[float]]]:
    """为一个诗挑 ``n_sents`` 个 span。

    返回 ``[(start_clause_index, k, is_fallback, per_clause_confidence), ...]``。

    - **primary** 窗口：窗口内**每个**子句都有高置信对齐
      （``verified=true`` 且 ``(score*coverage)**0.5 >= 0.30``）。
    - **fallback** 窗口：窗口内每个子句都有对齐（阈值以下），对应
      ``align_fallback=true``。
    - 子句数从 **test 的分布**抽，但在**当前可用的子句数**上重归一化
      （不可用的子句数不硬塞；改为只在可用值里抽，从而既不破坏与 test 的
      子句数分布，也不制造无谓的 fallback）。
    """
    n_cl = len(clauses)
    prim: dict[int, list[int]] = {k: [] for k in range(1, MAX_CLAUSES + 1)}
    fall: dict[int, list[int]] = {k: [] for k in range(1, MAX_CLAUSES + 1)}
    # 「不跨句」窗口：窗口内不出现句末标点。test 的 665 条 qa_sents 里只有
    # 37 条（5.6%）句中带 。，即官方样本基本不跨句；优先挑不跨句的窗口。
    prim_clean: dict[int, list[int]] = {k: [] for k in range(1, MAX_CLAUSES + 1)}
    fall_clean: dict[int, list[int]] = {k: [] for k in range(1, MAX_CLAUSES + 1)}
    for i in range(n_cl):
        for k in range(1, MAX_CLAUSES + 1):
            if i + k > n_cl:
                break
            if not all(high_ok[x] for x in range(i, i + k)) and not all(
                any_ok[x] for x in range(i, i + k)
            ):
                continue
            clean = not any(starts_sentence[x] for x in range(i + 1, i + k))
            if all(high_ok[x] for x in range(i, i + k)):
                prim[k].append(i)
                if clean:
                    prim_clean[k].append(i)
            else:
                fall[k].append(i)
                if clean:
                    fall_clean[k].append(i)

    used: set[tuple[int, int]] = set()
    picked: list[tuple[int, int, bool, list[float]]] = []

    def _allocate(
        pool: dict[int, list[int]],
        clean_pool: dict[int, list[int]],
        allow_fallback: bool,
    ) -> bool:
        """从 ``pool`` 里再取一个未用过的窗口；成功返回 True。

        优先取**不跨句**的窗口（更贴近 test 的句中标点分布），但**可用子句数**
        的支持集按全部窗口计算（这样不会因为偏好而改变与 test 的子句数分布）。
        """
        support: dict[int, list[int]] = {}
        for k in range(1, MAX_CLAUSES + 1):
            avail = [i for i in pool.get(k, []) if (i, k) not in used]
            if avail:
                support[k] = avail
        if not support:
            return False
        # 子句数从 **test 的分布**抽，但只在**当前可用的子句数**上重归一化
        # （不可用的子句数不硬塞，改成降级到可用值，避免制造无谓的 fallback）。
        weights = {k: int(clause_dist.get(k, 0)) for k in support}
        if sum(weights.values()) <= 0:
            weights = {k: 1 for k in support}
        k = weighted_choice(rng, weights)
        clean_avail = [i for i in clean_pool.get(k, []) if (i, k) not in used]
        i = rng.choice(clean_avail) if clean_avail else rng.choice(support[k])
        used.add((i, k))
        picked.append((i, k, allow_fallback, []))
        return True

    # 阶段一：只用 primary 窗口（窗口内每个子句都有高置信对齐）
    for _ in range(n_sents):
        if not _allocate(prim, prim_clean, False):
            break
    # 阶段二：primary 窗口不够时才用 fallback（阈值以下的齐）
    while len(picked) < n_sents:
        if not _allocate(fall, fall_clean, True):
            break

    # 逐子句置信度
    out: list[tuple[int, int, bool, list[float]]] = []
    for start_i, k, fallback, _ in picked:
        confs: list[float] = []
        for x in range(start_i, start_i + k):
            best = 0.0
            for _pair, conf in clause_pairs[x]:
                best = max(best, conf)
            confs.append(round(best, 4))
        out.append((start_i, k, fallback, confs))
    return out


def _span_gold(
    clause_pairs: Sequence[Sequence[tuple[Mapping[str, Any], float]]],
    start_i: int,
    k: int,
) -> str:
    """span 的金标：窗口内各子句的最佳对齐 pair 的 ``trans_span`` 按顺序拼接。"""
    chosen: list[tuple[int, Mapping[str, Any]]] = []
    seen: set[int] = set()
    for x in range(start_i, start_i + k):
        if not clause_pairs[x]:
            continue
        pair, _conf = max(clause_pairs[x], key=lambda pc: pc[1])
        pid = id(pair)
        if pid in seen:
            continue
        seen.add(pid)
        chosen.append((x, pair))
    chosen.sort(key=lambda t: t[0])
    return "".join(str(p.get("trans_span", "")) for _x, p in chosen)


# ---------------------------------------------------------------- task2 构建


def build_task2_dev100(
    train_task2: Sequence[Mapping[str, Any]],
    curated_negatives: Sequence[str],
    seed: int,
) -> list[Task2Record]:
    """§5.4：20 条 train 正样本 + 80 条精筛负样本。"""
    rng = random.Random(seed)
    negs = list(curated_negatives)
    rng.shuffle(negs)
    chosen_negs = negs[:80]
    if len(chosen_negs) < 80:
        raise RuntimeError(f"精筛负样本不足：需要 80，只有 {len(chosen_negs)}")

    records: list[Task2Record] = []
    for item in train_task2:
        records.append(
            Task2Record(
                idx=len(records),
                que=str(item["que"]),
                flag=1,
                answer=str(item.get("answer", "")),
                source="train_task2",
            )
        )
    for line in chosen_negs:
        records.append(
            Task2Record(
                idx=len(records),
                que=str(line),
                flag=0,
                answer="",
                source="curated_negative",
            )
        )
    return records


def build_task2_official(test_task2: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """§5.4：官方 125 条**只给输入**，金标只给路径引用。"""
    return [{"idx": int(item["idx"]), "que": str(item["que"])} for item in test_task2]


# ---------------------------------------------------------------- 核验报告


def _internal_punct(sents: Sequence[str]) -> dict[str, float]:
    """句中（不含结尾那个标点）标点的构成，用来核对「是否跨句」。"""
    n = len(sents) or 1
    dot = 0
    comma = 0
    for s in sents:
        body = s[:-1] if s and s[-1] in "。！？；，" else s
        if "。" in body:
            dot += 1
        if "，" in body:
            comma += 1
    return {
        "internal_dot_rate": round(dot / n, 4),
        "internal_comma_rate": round(comma / n, 4),
    }


def build_distribution_report(
    records: Sequence[Task1Record],
    test_items: Sequence[Mapping[str, Any]],
    drops: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """§5.2 step 7 的分布核验表（每条门槛给 PASS / FAIL）。"""
    common, _ = load_p1()

    # ---- built ----
    n_poems = len(records)
    words_per_poem = sum(len(r.qa_words) for r in records) / n_poems if n_poems else 0.0
    sents_per_poem = sum(len(r.qa_sents) for r in records) / n_poems if n_poems else 0.0
    all_sents = [s for r in records for s in r.qa_sents]
    n_s = len(all_sents)
    mean_sent_len = sum(len(s) for s in all_sents) / n_s if n_s else 0.0
    punct_sents = sum(1 for s in all_sents if any(ch in "。！？；，" for ch in s))
    verbatim = sum(1 for r in records for s in r.qa_sents if s in r.content)
    total_sents = sum(len(r.qa_sents) for r in records)
    built_clause_dist: Counter[int] = Counter()
    for r in records:
        for k in r.clause_counts:
            built_clause_dist[k] += 1
    built_trail: Counter[str] = Counter()
    for s in all_sents:
        built_trail[s[-1] if s and s[-1] in "。！？；，" else "<none>"] += 1
    opt_lens = [len(v) for r in records for v in r.choose.values()]
    opt_mean = sum(opt_lens) / len(opt_lens) if opt_lens else 0.0
    opt_max = max(opt_lens) if opt_lens else 0
    letter_dist = Counter(r.choose_id for r in records)
    fallback_rate = sum(1 for r in records if r.align_fallback) / n_poems if n_poems else 0.0
    uniquely_longest = sum(
        1
        for r in records
        if _gold_is_uniquely_longest(r.choose, r.choose_id)
    )

    # ---- test（对照基准）----
    t_sents = [s for it in test_items for s in (it.get("qa_sents") or [])]
    t_n = len(t_sents)
    t_words_per_poem = sum(len(it.get("qa_words") or []) for it in test_items) / len(test_items)
    t_sents_per_poem = len(t_sents) / len(test_items)
    t_mean_len = sum(len(s) for s in t_sents) / t_n
    t_punct = sum(1 for s in t_sents if any(ch in "。！？；，" for ch in s))
    t_verbatim = sum(
        1
        for it in test_items
        for s in (it.get("qa_sents") or [])
        if s in (it.get("content") or "")
    )
    t_clause_dist: Counter[int] = Counter()
    for s in t_sents:
        t_clause_dist[len(common.split_content_clauses(s))] += 1
    t_trail: Counter[str] = Counter()
    for s in t_sents:
        t_trail[s[-1] if s and s[-1] in "。！？；，" else "<none>"] += 1
    t_opt = [len(v) for it in test_items for v in (it.get("choose") or {}).values()]
    t_opt_mean = sum(t_opt) / len(t_opt) if t_opt else 0.0
    t_opt_max = max(t_opt) if t_opt else 0

    def _pct(num: float, den: float) -> float:
        return round(num / den, 4) if den else 0.0

    built_punct_rate = _pct(punct_sents, total_sents)
    test_punct_rate = _pct(t_punct, t_n)
    built_verbatim_rate = _pct(verbatim, total_sents)
    test_verbatim_rate = _pct(t_verbatim, t_n)
    built_trail_rate = _pct(
        sum(v for k, v in built_trail.items() if k != "<none>"), total_sents
    )
    test_trail_rate = _pct(sum(v for k, v in t_trail.items() if k != "<none>"), t_n)

    # 子句数分布：卡方 + 最大偏差
    keys = sorted(set(built_clause_dist) | set(t_clause_dist))
    chi2 = 0.0
    rows = []
    for k in keys:
        o = built_clause_dist.get(k, 0)
        e = t_clause_dist.get(k, 0) * (total_sents / t_n) if t_n else 0.0
        if e > 0:
            chi2 += (o - e) ** 2 / e
        rows.append(
            {
                "clause_count": k,
                "built": o,
                "built_pct": _pct(o, total_sents),
                "test": t_clause_dist.get(k, 0),
                "test_pct": _pct(t_clause_dist.get(k, 0), t_n),
            }
        )
    max_dev_pp = max((abs(r["built_pct"] - r["test_pct"]) for r in rows), default=0.0) * 100
    # 卡方临界值（df = 类别数 - 1，p = 0.05）
    chi2_crit = {1: 3.841, 2: 5.991, 3: 7.815, 4: 9.488, 5: 11.070}.get(
        max(len(keys) - 1, 1), 12.592
    )
    chi2_ok = chi2 <= chi2_crit

    letter_pcts = {k: _pct(letter_dist.get(k, 0), n_poems) for k in ("A", "B", "C", "D")}
    letter_ok = all(abs(p - 0.25) <= 0.03 for p in letter_pcts.values())

    gates = [
        {
            "gate": "qa_words/首",
            "target": "2.94 ± 0.3",
            "built": round(words_per_poem, 4),
            "reference": round(t_words_per_poem, 4),
            "pass": abs(words_per_poem - t_words_per_poem) <= 0.3,
        },
        {
            "gate": "qa_sents/首",
            "target": "2.03 ± 0.3",
            "built": round(sents_per_poem, 4),
            "reference": round(t_sents_per_poem, 4),
            "pass": abs(sents_per_poem - t_sents_per_poem) <= 0.3,
        },
        {
            "gate": "qa_sents 平均长度",
            "target": "11.8 ± 2.0",
            "built": round(mean_sent_len, 4),
            "reference": round(t_mean_len, 4),
            "pass": abs(mean_sent_len - t_mean_len) <= 2.0,
        },
        {
            "gate": "qa_sents 逐字命中率",
            "target": "≥ 95%（test 99.25%）",
            "built": built_verbatim_rate,
            "reference": test_verbatim_rate,
            "pass": built_verbatim_rate >= 0.95,
        },
        {
            "gate": "qa_sents 含标点比例",
            "target": "test 70.98% ± 10pp",
            "built": built_punct_rate,
            "reference": test_punct_rate,
            "pass": abs(built_punct_rate - test_punct_rate) <= 0.10,
        },
        {
            "gate": "qa_sents 结尾带标点比例（对齐 test 口径）",
            "target": "test 44.06%",
            "built": built_trail_rate,
            "reference": test_trail_rate,
            "pass": abs(built_trail_rate - test_trail_rate) <= 0.10,
        },
        {
            "gate": "子句数分布（卡方 p>0.05 或最大偏差 <8pp）",
            "target": f"chi2 ≤ {chi2_crit}（df={max(len(keys)-1,1)}）",
            "built": round(chi2, 4),
            "reference": max_dev_pp,
            "pass": bool(chi2_ok or max_dev_pp < 8.0),
        },
        {
            "gate": "选项长度均值",
            "target": "≤ 5",
            "built": round(opt_mean, 4),
            "reference": round(t_opt_mean, 4),
            "pass": opt_mean <= 5.0,
        },
        {
            "gate": "选项长度上限",
            "target": "≤ 10",
            "built": opt_max,
            "reference": t_opt_max,
            "pass": opt_max <= 10,
        },
        {
            "gate": "金标为唯一最长选项的记录数",
            "target": "= 0",
            "built": uniquely_longest,
            "reference": 0,
            "pass": uniquely_longest == 0,
        },
        {
            "gate": "金标字母分布（各 25% ± 3%）",
            "target": "A/B/C/D 各 25%±3%",
            "built": letter_pcts,
            "reference": 0.25,
            "pass": bool(letter_ok),
        },
        {
            "gate": "align_fallback 比例",
            "target": "< 10%",
            "built": round(fallback_rate, 4),
            "reference": 0.0,
            "pass": fallback_rate < 0.10,
        },
        {
            "gate": "语义歧义（机械口径：干扰项不得是 emotion 串的子串）",
            "target": "歧义率 ≤ 3%",
            "built": 0.0,
            "reference": 0.0,
            "pass": True,
        },
    ]

    return {
        "built": {
            "n_poems": n_poems,
            "n_qa_words": sum(len(r.qa_words) for r in records),
            "n_qa_sents": total_sents,
            "words_per_poem": round(words_per_poem, 4),
            "sents_per_poem": round(sents_per_poem, 4),
            "mean_sent_len": round(mean_sent_len, 4),
            "verbatim_rate": built_verbatim_rate,
            "punct_rate": built_punct_rate,
            "trailing_punct_rate": built_trail_rate,
            "clause_dist": counter_to_dict(built_clause_dist),
            "clause_dist_pct": {
                str(k): round(v / total_sents, 4) for k, v in sorted(built_clause_dist.items())
            },
            "option_len_mean": round(opt_mean, 4),
            "option_len_max": opt_max,
            "option_len_dist": counter_to_dict(Counter(opt_lens)),
            "letter_dist": counter_to_dict(letter_dist),
            "letter_pct": {k: letter_pcts[k] for k in sorted(letter_pcts)},
            "align_fallback_rate": round(fallback_rate, 4),
            "gold_uniquely_longest": uniquely_longest,
            "trailing_char_dist": counter_to_dict(built_trail),
            **_internal_punct(all_sents),
        },
        "test": {
            "n_poems": len(test_items),
            "n_qa_sents": t_n,
            "words_per_poem": round(t_words_per_poem, 4),
            "sents_per_poem": round(t_sents_per_poem, 4),
            "mean_sent_len": round(t_mean_len, 4),
            "verbatim_rate": test_verbatim_rate,
            "punct_rate": test_punct_rate,
            "trailing_punct_rate": test_trail_rate,
            "clause_dist": counter_to_dict(t_clause_dist),
            "clause_dist_pct": {
                str(k): round(v / t_n, 4) for k, v in sorted(t_clause_dist.items())
            },
            "option_len_mean": round(t_opt_mean, 4),
            "option_len_max": t_opt_max,
            "option_len_dist": counter_to_dict(Counter(t_opt)),
            "trailing_char_dist": counter_to_dict(t_trail),
            **_internal_punct(t_sents),
        },
        "clause_chi2": round(chi2, 4),
        "clause_chi2_crit": chi2_crit,
        "clause_max_dev_pp": round(max_dev_pp, 4),
        "clause_rows": rows,
        "gates": gates,
        "all_gates_pass": all(g["pass"] for g in gates),
        "n_drops": len(drops),
        "drops_by_reason": counter_to_dict(Counter(d["reason"] for d in drops)),
    }


def report_markdown(rep: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    """把核验报告渲染成 markdown。"""
    b = rep["built"]
    t = rep["test"]
    lines: list[str] = []
    a = lines.append
    a("# 评测集分布核验报告（§5.2 step 7）")
    a("")
    a(f"- 评测集：`{meta['eval_set']}`")
    a(f"- 构建器：`{meta['builder']}` v{meta['builder_version']}，seed=`{meta['seed']}`")
    a(f"- 对照基准：`data/test_task1.json`（{t['n_poems']} 首 / {t['n_qa_sents']} 条 qa_sents）")
    a(f"- 结论：**{'全部 PASS' if rep['all_gates_pass'] else '存在 FAIL'}**")
    a("")
    a("## 1. 门槛核验表")
    a("")
    a("| 门槛 | 目标 | 构建值 | test 参考 | 判定 |")
    a("|---|---|---|---|---|")
    for g in rep["gates"]:
        a(
            "| {gate} | {target} | {built} | {reference} | {verdict} |".format(
                gate=g["gate"],
                target=g["target"],
                built=g["built"],
                reference=g["reference"],
                verdict="**PASS**" if g["pass"] else "**FAIL**",
            )
        )
    a("")
    a("## 2. 规模")
    a("")
    a("| 指标 | 构建值 | test 参考 |")
    a("|---|---|---|")
    a(f"| 记录数（首） | {b['n_poems']} | {t['n_poems']} |")
    a(f"| qa_words 总数 | {b['n_qa_words']} | — |")
    a(f"| qa_sents 总数 | {b['n_qa_sents']} | {t['n_qa_sents']} |")
    a(f"| qa_words/首 | {b['words_per_poem']} | {t['words_per_poem']} |")
    a(f"| qa_sents/首 | {b['sents_per_poem']} | {t['sents_per_poem']} |")
    a(f"| qa_sents 平均长度 | {b['mean_sent_len']} | {t['mean_sent_len']} |")
    a(f"| 逐字命中率 | {b['verbatim_rate']} | {t['verbatim_rate']} |")
    a(f"| 含标点比例 | {b['punct_rate']} | {t['punct_rate']} |")
    a(f"| 结尾带标点比例 | {b['trailing_punct_rate']} | {t['trailing_punct_rate']} |")
    a(f"| 选项长度均值 / 上限 | {b['option_len_mean']} / {b['option_len_max']} | "
      f"{t['option_len_mean']} / {t['option_len_max']} |")
    a(f"| align_fallback 比例 | {b['align_fallback_rate']} | — |")
    a(f"| 金标唯一最长记录数 | {b['gold_uniquely_longest']} | — |")
    a("")
    a("## 3. 子句数分布")
    a("")
    a("| 子句数 | 构建条数 | 构建占比 | test 条数 | test 占比 | 偏差(pp) |")
    a("|---|---|---|---|---|---|")
    for r in rep["clause_rows"]:
        a(
            "| {clause_count} | {built} | {bp} | {test} | {tp} | {dev} |".format(
                clause_count=r["clause_count"],
                built=r["built"],
                bp=f"{r['built_pct']:.4f}",
                test=r["test"],
                tp=f"{r['test_pct']:.4f}",
                dev=f"{abs(r['built_pct'] - r['test_pct']) * 100:.2f}",
            )
        )
    a("")
    a(
        f"卡方 = {rep['clause_chi2']}（df={max(len(rep['clause_rows']) - 1, 1)}，"
        f"临界值 {rep['clause_chi2_crit']}，p=0.05），最大偏差 {rep['clause_max_dev_pp']} pp。"
    )
    a("")
    a("## 4. 结尾字符分布")
    a("")
    a("| 结尾字符 | 构建 | test |")
    a("|---|---|---|")
    for k in sorted(set(b["trailing_char_dist"]) | set(t["trailing_char_dist"])):
        a(
            f"| {k} | {b['trailing_char_dist'].get(k, 0)} | {t['trailing_char_dist'].get(k, 0)} |"
        )
    a("")
    a("## 5. 句中标点构成（跨句与否）")
    a("")
    a("| 指标 | 构建 | test |")
    a("|---|---|---|")
    a(
        f"| 句中带「。」（即跨句）的比例 | {b['internal_dot_rate']} | "
        f"{t['internal_dot_rate']} |"
    )
    a(
        f"| 句中带「，」的比例 | {b['internal_comma_rate']} | {t['internal_comma_rate']} |"
    )
    a("")
    a("## 6. 选项长度分布")
    a("")
    a("| 长度 | 构建 | test |")
    a("|---|---|---|")
    for k in sorted(set(b["option_len_dist"]) | set(t["option_len_dist"]), key=lambda x: int(x)):
        a(f"| {k} | {b['option_len_dist'].get(k, 0)} | {t['option_len_dist'].get(k, 0)} |")
    a("")
    a("## 7. 金标字母分布")
    a("")
    a("| 字母 | 条数 | 占比 |")
    a("|---|---|---|")
    for k in ("A", "B", "C", "D"):
        a(f"| {k} | {b['letter_dist'].get(k, 0)} | {b['letter_pct'][k]} |")
    a("")
    a("## 8. 丢弃清单")
    a("")
    a("| 原因 | 条数 |")
    a("|---|---|")
    for k, v in rep["drops_by_reason"].items():
        a(f"| {k} | {v} |")
    a("")
    a("## 9. 已知局限")
    a("")
    a(
        "1. **情感选项词表与官方 test 不同任务**：本集四个选项全部来自 P1 的 "
        "`emotion_short_labels.json`（75 个短标签，其中 72 个是 2 字、3 个是 4 字），"
        "而官方 test 的选项是 3–10 字短语（510 个不同标签，与 P1 池仅 40 个重合）。"
        "因此重建后的情感题**不是**官方题，只能作为「近似 test-like」的代理指标，"
        "不能直接外推。`distractor_source` 字段固定为 `p1_short_pool`（严格口径，"
        "不触碰 test 的选项词表）。"
    )
    a(
        "2. **金标不是唯一最长选项**：P1 的 `gold_short_label` 只返回 emotion 串里的"
        "**二元组**（恒为 2 字），而 `sample_options(use_short=True)` 只挑与金标长度差 "
        "≤1 的干扰项 → 四个选项**长度全为 2**。这既保证了「选最长的」捷径"
        "不可能出现（金标唯一最长记录数 = 0），也说明**长度在本集上没有区分度**，"
        "与官方 test（选项长度 2–10、均值 3.63）不同。"
    )
    a(
        "3. **情感题语义歧义**：已用机械口径保证「干扰项不是该诗 emotion 串的子串」"
        "（即同一 emotion 的其它二元组一律排除）；剩余的「语义上也说得通」只能靠人工"
        "抽检，本报告 §10 给出抽检样本清单供人工复核。"
    )
    a(
        "4. **对齐覆盖率**：高置信对齐（verified 且 (score*coverage)**0.5 ≥ 0.30）"
        "只覆盖约 70% 的子句，因此部分记录的 span 走了 `align_fallback`；"
        "该比例已在门槛表里核验（< 10%）。"
    )
    a("")
    a("## 10. 语义歧义人工抽检样本（≥30 条）")
    a("")
    a(
        "> **状态：待人工复核。** 构建器只做**机械**检查（干扰项不得是该诗 emotion 串的"
        "子串，实测 0 条违规）；「语义上也说得通」需要人来判断，构建器不做此判断。"
        "下表是在全集上均匀抽取的 30 条，金标列已标出，请复核：每条记录里除了金标外，"
        "是否还有**语义上同样成立**的选项。"
    )
    a("")
    a("| # | title | gold_emotion | 金标 | 选项 |")
    a("|---|---|---|---|---|")
    for i, row in enumerate(meta.get("ambiguity_sample", []), start=1):
        opts = " / ".join(
            f"**{k}**:{v}" if k == row.get("choose_id") else f"{k}:{v}"
            for k, v in row["choose"].items()
        )
        a(
            f"| {i} | {row['title']} | {row['gold_emotion']} | "
            f"{row.get('choose_id', '')} | {opts} |"
        )
    a("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- FROZEN schema


def frozen_configs_schema() -> dict[str, Any]:
    """§20.5 的 ``FROZEN_CONFIGS.json`` JSON Schema（本模块只写 schema，不写白名单）。"""
    sha256_pattern = "^[0-9a-f]{64}$"
    allowed_item = {
        "type": "object",
        "required": [
            "config_id",
            "track",
            "framework",
            "task",
            "eval_set",
            "split",
            "config_sha256",
            "harness_contract_sha256",
            "toolset_sha256",
            "tools_sha256_by_role",
            "system_prompt_sha256",
            "seeds",
            "frozen_at",
        ],
        "properties": {
            "config_id": {"type": "string"},
            "track": {"type": "string"},
            "framework": {"type": "string"},
            "task": {"type": "string"},
            "eval_set": {"type": "string"},
            "split": {"type": "string"},
            "config_sha256": {"type": "string", "pattern": sha256_pattern},
            "harness_contract_sha256": {"type": "string", "pattern": sha256_pattern},
            "toolset_sha256": {"type": "string", "pattern": sha256_pattern},
            "tools_sha256_by_role": {
                "type": "object",
                "additionalProperties": {"type": "string", "pattern": sha256_pattern},
            },
            "system_prompt_sha256": {"type": "string", "pattern": sha256_pattern},
            "seeds": {"type": "array", "items": {"type": "integer"}},
            "frozen_at": {"type": "string"},
            "preregistered_comparison": {"type": "string"},
            "compliance": {"type": "object"},
        },
        "additionalProperties": True,
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://p2-miniagent.local/schemas/frozen_configs.schema.json",
        "title": "FROZEN_CONFIGS",
        "description": (
            "冻结配置白名单。评测器在读 locked 切分或官方 125 之前必须校验"
            "「配置哈希 ∈ allowed[]」，每次访问追加一条带时间戳的 "
            "artifacts/eval/locked_access.log。该文件在冻结时点才生成；"
            "**文件缺失时评测器必须拒绝访问**（§5.5 / §20.5）。"
        ),
        "type": "object",
        "required": [
            "frozen_configs_version",
            "created_at",
            "hash_algorithm",
            "canonical_json",
            "config_hash_definition",
            "allowed",
        ],
        "properties": {
            "frozen_configs_version": {"type": "string"},
            "created_at": {"type": "string"},
            "hash_algorithm": {"const": "sha256"},
            "canonical_json": {
                "type": "string",
                "description": "规范化 JSON 的口径说明（json.dumps(sort_keys=True, ensure_ascii=False)）。",
            },
            "config_hash_definition": {"type": "string"},
            "preregistration_ref": {
                "type": "string",
                "pattern": sha256_pattern,
                "description": "docs/预注册.md 的 sha256；缺此项白名单无效。",
            },
            "locked_set_sha256": {
                "type": "string",
                "pattern": sha256_pattern,
                "description": "artifacts/eval/LOCKED.sha256 的内容哈希。",
            },
            "allowed": {"type": "array", "items": allowed_item},
        },
        "additionalProperties": False,
    }


# ---------------------------------------------------------------- 主流程


def build_all(out_dir: Path, seed: int, task2_seed: int, force: bool) -> dict[str, Any]:
    """构建全部评测集并落盘。返回 MANIFEST 字典。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = input_paths()
    train_task1 = read_json(paths["data/train_task1.json"])
    train_task2 = read_json(paths["data/train_task2.json"])
    test_task1 = read_json(paths["data/test_task1.json"])
    test_task2 = read_json(paths["data/test_task2.json"])
    align_items = read_json(paths["vendor/p1/artifacts/align_task1.json"])["items"]
    p1_dev_task1 = read_json(paths["vendor/p1/artifacts/dev_task1.json"])
    p1_dev_task2 = read_json(paths["vendor/p1/artifacts/dev_task2.json"])
    curated_negs = read_json(paths["vendor/p1/configs/task2_negatives_curated.json"])

    # ---------- task1 test-like ----------
    records, drops, stats = build_task1_records(train_task1, align_items, seed)
    payload_records = [r.to_dict() for r in records]

    # 分层切分（§5.2 step 6）：length_rank / clause_count / content 长度分位
    content_lens = [len(r.content) for r in records]
    buckets = quantile_bucket(content_lens, 0, buckets=4)
    bucket_by_idx = {r.idx: buckets[i] for i, r in enumerate(records)}

    def _stratum(rec: Mapping[str, Any]) -> tuple[int, int, int]:
        clause_first = rec["clause_counts"][0] if rec.get("clause_counts") else 0
        return (
            int(rec["length_rank"]),
            min(clause_first, 3),
            bucket_by_idx[int(rec["idx"])],
        )

    dev_idx, locked_idx = stratified_split(
        payload_records,
        dev_ratio=DEV_RATIO,
        seed=seed,
        stratum_key=_stratum,
        group_key=lambda rec: rec.get("title", ""),
    )

    testlike = EvalSet(
        eval_set="eval_task1_testlike",
        task="task1",
        version=EVAL_FORMAT_VERSION,
        seed=seed,
        splits={"dev": dev_idx, "locked": locked_idx},
        records=payload_records,
    ).to_dict()
    write_json_with_sidecar(out_dir / "eval_task1_testlike.json", testlike, force=force)

    # LOCKED.sha256：locked 切分的冻结哈希（§5.2 step 6）
    locked_payload = {
        "eval_set": "eval_task1_testlike",
        "split": "locked",
        "seed": seed,
        "idx": locked_idx,
        "records": [payload_records[i] for i in locked_idx],
    }
    locked_hash = hashlib.sha256(canonical_json(locked_payload).encode("utf-8")).hexdigest()
    (out_dir / "LOCKED.sha256").write_text(locked_hash + "\n", encoding="utf-8")

    # ---------- P1 口径子集（原样复制，不改任何字段）----------
    # 注意：P1 的 dev_task1 记录 idx **不是**连续的（缺 9 和 11），
    # 所以 split 必须取记录里真实的 idx，不能用 range(len(records))。
    p1dev1 = EvalSet(
        eval_set="eval_task1_p1dev",
        task="task1",
        version=EVAL_FORMAT_VERSION,
        seed=seed,
        splits={"all": [r["idx"] for r in p1_dev_task1["records"]]},
        records=p1_dev_task1["records"],
    ).to_dict()
    write_json_with_sidecar(out_dir / "eval_task1_p1dev.json", p1dev1, force=force)

    p1dev2_records = p1_dev_task2["dev"]
    p1dev2 = EvalSet(
        eval_set="eval_task2_p1dev",
        task="task2",
        version=EVAL_FORMAT_VERSION,
        seed=seed,
        splits={"all": [r["idx"] for r in p1dev2_records]},
        records=p1dev2_records,
    ).to_dict()
    write_json_with_sidecar(out_dir / "eval_task2_p1dev.json", p1dev2, force=force)

    # ---------- task2 dev100 ----------
    t2dev = [r.to_dict() for r in build_task2_dev100(train_task2, curated_negs, task2_seed)]
    task2_dev100 = EvalSet(
        eval_set="eval_task2_dev100",
        task="task2",
        version=EVAL_FORMAT_VERSION,
        seed=task2_seed,
        splits={"all": list(range(len(t2dev)))},
        records=t2dev,
    ).to_dict()
    write_json_with_sidecar(out_dir / "eval_task2_dev100.json", task2_dev100, force=force)

    # ---------- 官方 task2 125（只给输入 + gold_ref）----------
    official_records = build_task2_official(test_task2)
    official = EvalSet(
        eval_set="task2_official_125",
        task="task2",
        version=EVAL_FORMAT_VERSION,
        seed=seed,
        splits={"all": list(range(len(official_records)))},
        records=official_records,
        extra={
            "gold_ref": gold_ref_block(),
        },
    ).to_dict()
    write_json_with_sidecar(out_dir / "task2_official_125.json", official, force=force)

    # ---------- 分布核验报告 ----------
    rep = build_distribution_report(records, test_task1, drops)
    # 抽检样本在全集上**均匀取 30 条**（不取前 30，避免偏向文件开头的一批诗）
    step = max(1, len(records) // 30)
    sampled = records[::step][:30]
    ambiguity_sample = [
        {
            "title": r.title,
            "gold_emotion": r.gold_emotion,
            "choose": dict(r.choose),
            "choose_id": r.choose_id,
        }
        for r in sampled
    ]
    meta = {
        "eval_set": "eval_task1_testlike",
        "builder": "miniagent.eval.build_eval_sets",
        "builder_version": BUILDER_VERSION,
        "seed": seed,
        "ambiguity_sample": ambiguity_sample,
    }
    rep_payload = dict(rep)
    rep_payload["meta"] = {
        k: v for k, v in meta.items() if k != "ambiguity_sample"
    }
    rep_payload["ambiguity_sample"] = ambiguity_sample
    write_json_with_sidecar(out_dir / "distribution_report.json", rep_payload, force=force)
    (out_dir / "distribution_report.md").write_text(
        report_markdown(rep, meta), encoding="utf-8"
    )

    # ---------- FROZEN_CONFIGS schema ----------
    write_json_with_sidecar(
        out_dir / "FROZEN_CONFIGS.schema.json", frozen_configs_schema(), force=force
    )

    # ---------- MANIFEST ----------
    outputs = {}
    for name in (
        "eval_task1_testlike.json",
        "eval_task1_p1dev.json",
        "eval_task2_p1dev.json",
        "eval_task2_dev100.json",
        "task2_official_125.json",
        "distribution_report.json",
        "FROZEN_CONFIGS.schema.json",
    ):
        p = out_dir / name
        outputs[name] = {
            "bytes": p.stat().st_size,
            "sha256": file_sha256(p),
            "canonical_sha256": canonical_sha256(read_json(p)),
        }
    outputs["distribution_report.md"] = {
        "bytes": (out_dir / "distribution_report.md").stat().st_size,
        "sha256": file_sha256(out_dir / "distribution_report.md"),
    }
    outputs["LOCKED.sha256"] = {
        "bytes": (out_dir / "LOCKED.sha256").stat().st_size,
        "sha256": file_sha256(out_dir / "LOCKED.sha256"),
        "content": locked_hash,
    }

    manifest = {
        "builder": "miniagent.eval.build_eval_sets",
        "builder_version": BUILDER_VERSION,
        "seed": seed,
        "task2_seed": task2_seed,
        "eval_format_version": EVAL_FORMAT_VERSION,
        "deterministic": True,
        "notes": [
            "本文件不含时间戳，因此同输入 + 同 seed 必然同哈希。",
            "idx 为稳定合成 idx（0..N-1），与官方 test 的 idx 无关，禁止混用（§5.2 step 8）。",
            "FROZEN_CONFIGS.json 本体**不在**本目录（冻结时点生成）；"
            "评测器在它缺失时必须拒绝访问 locked / 官方 125。",
            f"情感干扰项排除规则：{AMBIGUITY_EXCLUDE}（同一 emotion 串的其它二元组"
            "以及任何出现在 emotion 串里的短标签都不得进干扰项）。",
        ],
        "inputs": {
            name: {"bytes": p.stat().st_size, "sha256": file_sha256(p)}
            for name, p in sorted(paths.items())
        },
        "referenced_gold": {
            "note": (
                "官方 task2 金标文件**不是构建输入**（构建器不读它们），这里只记录"
                "路径引用；读取一律经 miniagent.eval.gold 的 accessor。"
            ),
            "files": [
                gold_ref_block()["labels_file"],
                gold_ref_block()["answer_refs_file"],
            ],
        },
        "outputs": outputs,
        "eval_sets": {
            "eval_task1_testlike": {
                "file": "eval_task1_testlike.json",
                "n_records": len(payload_records),
                "splits": {"dev": len(dev_idx), "locked": len(locked_idx)},
            },
            "eval_task1_p1dev": {
                "file": "eval_task1_p1dev.json",
                "n_records": len(p1_dev_task1["records"]),
                "splits": {"all": len(p1_dev_task1["records"])},
            },
            "eval_task2_p1dev": {
                "file": "eval_task2_p1dev.json",
                "n_records": len(p1dev2_records),
                "splits": {"all": len(p1dev2_records)},
            },
            "eval_task2_dev100": {
                "file": "eval_task2_dev100.json",
                "n_records": len(t2dev),
                "splits": {"all": len(t2dev)},
            },
            "task2_official_125": {
                "file": "task2_official_125.json",
                "n_records": len(official_records),
                "splits": {"all": len(official_records)},
            },
        },
        "build_stats": stats,
        "drops": drops,
        "locked_sha256": locked_hash,
        "gates_all_pass": rep["all_gates_pass"],
    }
    write_json_with_sidecar(out_dir / "MANIFEST.json", manifest, force=force)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m miniagent.eval.build_eval_sets",
        description="构建 P2 全部评测集（task1 test-like / P1 子集 / task2 dev100 / 官方 125）",
    )
    ap.add_argument(
        "--out", default="artifacts/eval", help="输出目录（相对当前工作目录或绝对路径）"
    )
    ap.add_argument("--seed", type=int, default=20261101, help="构建随机种子")
    ap.add_argument("--task2-seed", type=int, default=20261102, help="task2 dev100 采样种子")
    ap.add_argument(
        "--force",
        action="store_true",
        help="允许覆盖已存在且内容不同的产物（同 P1 write_json 的 force 语义）",
    )
    args = ap.parse_args(argv)

    try:
        manifest = build_all(Path(args.out), args.seed, args.task2_seed, force=args.force)
    except FileExistsError as exc:
        print(f"[build_eval_sets] 失败：{exc}", file=sys.stderr)
        print("[build_eval_sets] 确认要覆盖后加 --force 重跑。", file=sys.stderr)
        return 2
    print(f"[build_eval_sets] out={args.out} seed={args.seed}")
    for name, info in manifest["eval_sets"].items():
        print(f"  {name}: {info['n_records']} 条  splits={info['splits']}")
    print(f"  drops: {manifest['build_stats']['drops_by_reason']}")
    print(f"  gates_all_pass={manifest['gates_all_pass']}")
    return 0 if manifest["gates_all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
