"""P1 口径适配层：安全导入 ``vendor/p1`` 的度量函数，并提供「显式传路径」的薄包装。

P2 **不复制** P1 的任何度量实现：所有语料级数字都由本模块转调 P1 的函数算出。
P2 也不依赖 P1 的模块级路径常量（``ROOT/DATA_DIR/REPORT_DIR/PRED_DIR/...``）：
所有金标/预测路径都由调用方显式传入。

被本模块调用的 P1 函数（完整清单）
----------------------------------
``vendor/p1/src/common.py``
- ``write_json`` / ``read_json`` / ``read_jsonl``：产物读写（沿用 P1 的 ``.sha256`` 旁车口径）。
- ``validate_task1_record`` / ``validate_task2_record``：**L1a** 格式合法性。
- ``confusion_metrics``：accuracy / macro-F1 / 混淆矩阵。
- ``token_f1`` / ``semantic_coverage`` / ``rouge_l`` / ``rouge_n``：明细指标。
- 模块级路径常量 ``ROOT / DATA_DIR / ARTIFACTS_DIR / CONFIG_DIR / REPORT_DIR /
  PRED_DIR / RUN_DIR / LOG_DIR / DOCS_DIR``：**只**在 :func:`p1_temp_paths` 里被临时
  改写，P2 从不直接读取它们。

``vendor/p1/src/score.py``
- ``assert_published_aggregation``：CCL 2025 公开行的聚合公式回归断言。
- ``compute_bleu`` / ``compute_chrf`` / ``compute_ter``：语料级 sacreBLEU 家族。
- ``compute_bertscore``：``BERTScorer(lang='zh', rescale_with_baseline=False)``。
- ``patch_bertscore_compat``：transformers v5 空串分支兼容补丁（由 ``compute_bertscore`` 内部调用）。
- ``score_task1`` / ``score_task2`` / ``score_task2_uncertain``：语料级官方口径。
- ``summarize``：两任务聚合。
- ``_BERT_CACHE``：复用 **P1 自己创建** 的 BERTScorer 实例，保证 item 级分数与
  语料级分数来自**同一个**模型实例、同一套数值口径。

导入副作用（已核实）
--------------------
1. ``score.py`` 的模块级代码**没有**调用 ``assert_published_aggregation()``——该断言
   只在 ``score.main()`` 内部执行。因此 import 本身不会触发聚合公式断言；本模块在
   每次评分时**显式**调用一次，把它变成「每次评分都过」的回归门禁。
2. 真正的 import 副作用来自 ``common.py`` 的模块级 ``mkdir``（会在 ``vendor/p1/`` 下
   建 ``reports/runs/logs/docs``）。为保持 vendor 目录逐字节干净，本模块在 import
   期间把 ``pathlib.Path.mkdir`` 重定向到临时目录，import 结束后再把 P1 的路径常量
   统一指向 P2 的目录。
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator, Sequence

__all__ = [
    "PROJECT_ROOT",
    "VENDOR_P1_ROOT",
    "VENDOR_P1_SRC",
    "p1_common",
    "p1_score",
    "p1_paths_redirect",
    "p1_temp_paths",
    "p1_assert_published_aggregation",
    "p1_summarize",
    "p1_score_task1",
    "p1_score_task2",
    "p1_score_task2_uncertain",
    "p1_compute_bleu",
    "p1_compute_bertscore",
    "p1_bertscorer",
    "p1_bert_fingerprint",
    "p1_validate_task1_record",
    "p1_validate_task2_record",
    "p1_confusion_metrics",
    "p1_write_json",
    "p1_read_json",
    "p1_read_jsonl",
    "p1_sacrebleu_version",
    "ensure_hf_offline_if_cached",
    "hf_model_is_cached",
]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
VENDOR_P1_ROOT = PROJECT_ROOT / "vendor" / "p1"
VENDOR_P1_SRC = VENDOR_P1_ROOT / "src"

#: P1 ``common.py`` 的模块级路径常量；P2 只在临时改写时用到。
_PATH_CONSTANTS = (
    "ROOT",
    "DATA_DIR",
    "ARTIFACTS_DIR",
    "CONFIG_DIR",
    "REPORT_DIR",
    "PRED_DIR",
    "RUN_DIR",
    "LOG_DIR",
    "DOCS_DIR",
)

_MODULES: dict[str, ModuleType] = {}


# ------------------------------------------------------------------ 导入


def _is_vendor_module(module: ModuleType) -> bool:
    file = getattr(module, "__file__", None)
    if not file:
        return False
    try:
        return Path(file).resolve().parent == VENDOR_P1_SRC.resolve()
    except OSError:  # pragma: no cover - 极端文件系统状态
        return False


@contextlib.contextmanager
def _redirect_vendor_mkdir() -> Iterator[None]:
    """import P1 期间把 ``vendor/p1`` 下的 mkdir 重定向到临时目录。

    ``common.py`` 在模块级无条件 ``mkdir`` 七个目录。不重定向的话，import 一次
    就会在 ``vendor/p1/`` 下留下 ``reports/runs/logs/docs`` 四个空目录，破坏
    「vendor 逐字节未改」的前提。
    """

    original = Path.mkdir
    vendor_root = VENDOR_P1_ROOT.resolve()
    sink = Path(tempfile.gettempdir()) / "p2_p1_vendor_mkdir"

    def patched(self: Path, *args: Any, **kwargs: Any) -> Any:
        try:
            rel = self.resolve().relative_to(vendor_root)
        except (ValueError, OSError):
            return original(self, *args, **kwargs)
        return original(sink / rel, *args, **kwargs)

    Path.mkdir = patched  # type: ignore[method-assign]
    try:
        yield
    finally:
        Path.mkdir = original  # type: ignore[method-assign]


def _import_p1(name: str) -> ModuleType:
    """按文件位置加载 P1 的模块，避免被同名第三方模块顶替。"""
    if name in _MODULES:
        return _MODULES[name]

    src = str(VENDOR_P1_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)

    cached = sys.modules.get(name)
    if cached is not None and not _is_vendor_module(cached):
        # 同名模块来自别处（例如别的包也叫 common）——不能拿它当 P1 用。
        del sys.modules[name]

    with _redirect_vendor_mkdir():
        module = importlib.import_module(name)

    if not _is_vendor_module(module):
        raise RuntimeError(
            f"P1 模块 {name!r} 加载自 {getattr(module, '__file__', '?')}，"
            f"期望来自 {VENDOR_P1_SRC}；请检查 sys.path 上是否有同名模块。"
        )
    _MODULES[name] = module
    return module


def p1_common() -> ModuleType:
    """P1 的 ``common`` 模块（校验器 / 文本指标 / 产物读写）。"""
    return _import_p1("common")


def p1_score() -> ModuleType:
    """P1 的 ``score`` 模块（语料级官方口径）。"""
    return _import_p1("score")


# ------------------------------------------------------------------ 路径常量改写


@contextlib.contextmanager
def p1_paths_redirect(base: Path) -> Iterator[Path]:
    """把 P1 的模块级路径常量临时指向 ``base`` 下的同名目录。

    P1 里只有 ``score.main()``（默认输出到 ``REPORT_DIR``）与 ``common.load_data``
    会经由这些常量落盘/读盘。P2 不调用 ``score.main()``，但仍在每次调用 P1 的写盘
    函数时套上本上下文管理器，保证「即使将来有人调用了会经由常量落盘的 P1 函数，
    也不会污染 ``vendor/p1/`` 或 P2 的产物目录」。
    """
    common = p1_common()
    saved = {name: getattr(common, name) for name in _PATH_CONSTANTS}
    base = Path(base)
    try:
        for name in _PATH_CONSTANTS:
            setattr(common, name, base / name.lower())
        yield base
    finally:
        for name, value in saved.items():
            setattr(common, name, value)


@contextlib.contextmanager
def p1_temp_paths() -> Iterator[Path]:
    """:func:`p1_paths_redirect` 的临时目录版本。"""
    with tempfile.TemporaryDirectory(prefix="p2_p1_paths_") as tmp:
        with p1_paths_redirect(Path(tmp)) as base:
            yield base


# ------------------------------------------------------------------ HuggingFace 离线


def _hf_hub_cache_dir() -> Path:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE)
    except Exception:  # pragma: no cover - huggingface_hub 缺失时的兜底
        return Path.home() / ".cache" / "huggingface" / "hub"


def hf_model_is_cached(repo_id: str = "bert-base-chinese") -> bool:
    """模型是否已经在本地 HF 缓存里。"""
    folder = "models--" + repo_id.replace("/", "--")
    return (_hf_hub_cache_dir() / folder).exists()


def ensure_hf_offline_if_cached(repo_id: str = "bert-base-chinese") -> bool:
    """模型已缓存时切到 HF 离线模式。

    **为什么需要**：transformers v5 的 ``AutoTokenizer.from_pretrained`` 会调用
    ``list_repo_templates`` 联网探测仓库模板，即使模型已完整缓存在本地也会发起
    网络请求；在无外网的机器上这一步会挂到超时（实测 ``httpx.ConnectTimeout``，
    耗时数分钟）而不是快速失败。已缓存时切离线即可完全跳过该探测。

    **实现细节**���``huggingface_hub.constants.HF_HUB_OFFLINE`` 是在 **import 时**
    从环境变量求值的（``constants.py:194``），所以只改 ``os.environ`` 对已经
    import 完的库无效，必须同时改运行期常量。

    用 ``setdefault`` / 条件赋值，不覆盖调用方显式设置的环境变量；模型**未**缓存
    时不切换，以免在需要现下模型的机器上把下载也一并禁掉。
    """
    if not hf_model_is_cached(repo_id):
        return False
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        from huggingface_hub import constants as hf_constants

        if not getattr(hf_constants, "HF_HUB_OFFLINE", False):
            hf_constants.HF_HUB_OFFLINE = True  # type: ignore[misc]
    except Exception:  # pragma: no cover - huggingface_hub 结构变化时的兜底
        return False
    return True


#: 模块级兜底：一旦本模块被 import，HF 离线开关就按「模型已缓存」的条件就位。
#: 否则 P1 的 ``score_task1`` / ``score_task2`` 内部直接建 BERTScorer 时仍会联网
#: 探测仓库模板并挂到超时（实测数分钟）。该调用幂等，且只在模型已缓存时生效。
ensure_hf_offline_if_cached()


# ------------------------------------------------------------------ P1 函数薄包装


def p1_assert_published_aggregation(tol: float = 2e-3) -> list[dict[str, Any]]:
    """每次评分都跑一次 CCL 2025 公开行的聚合公式回归断言。"""
    return p1_score().assert_published_aggregation(tol=tol)


def p1_summarize(payload: dict[str, Any]) -> dict[str, Any]:
    """P1 的两任务聚合（``Task1/Task2/Score_2task``）。"""
    return p1_score().summarize(payload)


def p1_score_task1(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    device: str = "cpu",
    with_bert: bool = True,
    with_sensitivity: bool = True,
) -> dict[str, Any]:
    """P1 语料级 task1 打分（``score_task1``）。"""
    return p1_score().score_task1(
        predictions,
        gold_records,
        device=device,
        with_bert=with_bert,
        with_sensitivity=with_sensitivity,
    )


def p1_score_task2(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    device: str = "cpu",
    with_bert: bool = True,
    answer_refs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """P1 语料级 task2 打分（``score_task2``）。

    注意 P1 的语义：**没有参考答案的条目被跳过，不记 0**；只有整批都没有参考时
    ``answer_bertscore`` 才为 0 并附 ``answer_unavailable_reason``。
    """
    return p1_score().score_task2(
        predictions,
        gold_records,
        device=device,
        with_bert=with_bert,
        answer_refs=answer_refs,
    )


def p1_score_task2_uncertain(
    predictions: list[dict[str, Any]],
    label_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """P1 的「含/不含 uncertain 档」flag 准确率（``score_task2_uncertain``）。"""
    return p1_score().score_task2_uncertain(predictions, label_records)


def p1_compute_bleu(
    preds: Sequence[str],
    refs: Sequence[str],
    tokenize: str = "zh",
    use_effective_order: bool = False,
) -> dict[str, Any]:
    """P1 语料级 sacreBLEU（``compute_bleu``）。"""
    return p1_score().compute_bleu(
        preds, refs, tokenize=tokenize, use_effective_order=use_effective_order
    )


def p1_compute_bertscore(
    preds: Sequence[str],
    refs: Sequence[str],
    device: str = "cpu",
    rescale: bool = False,
    batch_size: int = 64,
) -> dict[str, Any]:
    """P1 语料级 BERTScore（``compute_bertscore``）。"""
    return p1_score().compute_bertscore(
        preds, refs, device=device, rescale=rescale, batch_size=batch_size
    )


def p1_bertscorer(device: str = "cpu", rescale: bool = False, batch_size: int = 64):
    """取回 **P1 自己创建** 的 BERTScorer 实例。

    item 级分数需要逐条 F1，而 P1 只暴露语料级均值。这里刻意复用 P1 的
    ``_BERT_CACHE``，保证 item 级与语料级分数来自同一个模型实例、同一套
    ``lang='zh' / rescale_with_baseline=False`` 配置，数值口径完全一致。
    """
    score_mod = p1_score()
    ensure_hf_offline_if_cached()
    key = f"{device}|{rescale}|{batch_size}"
    cache = getattr(score_mod, "_BERT_CACHE", None)
    if isinstance(cache, dict) and key in cache:
        return cache[key]
    # 用 P1 自己的函数把 scorer 建出来（顺带应用 transformers v5 空串兼容补丁）。
    score_mod.compute_bertscore(
        ["warmup"], ["warmup"], device=device, rescale=rescale, batch_size=batch_size
    )
    if isinstance(cache, dict) and key in cache:
        return cache[key]
    raise RuntimeError("无法从 P1 的 _BERT_CACHE 取得 BERTScorer 实例")


def p1_bert_fingerprint(device: str = "cpu", rescale: bool = False, batch_size: int = 64) -> str:
    """BERTScore 指纹（形如 ``bert-base-chinese_L8_no-idf_version=0.3.12(...)``）。"""
    return str(p1_bertscorer(device, rescale, batch_size).hash)


def p1_validate_task1_record(record: dict[str, Any], item: dict[str, Any]) -> tuple[bool, list[str]]:
    """P1 的 task1 提交契约校验（L1a）。"""
    return p1_common().validate_task1_record(record, item)


def p1_validate_task2_record(record: dict[str, Any], item: dict[str, Any]) -> tuple[bool, list[str]]:
    """P1 的 task2 提交契约校验（L1a）。"""
    return p1_common().validate_task2_record(record, item)


def p1_confusion_metrics(pairs: Any) -> dict[str, Any]:
    """P1 的混淆矩阵 / accuracy / macro-F1。"""
    return p1_common().confusion_metrics(pairs)


def p1_write_json(path: Path, obj: Any, force: bool = True, indent: int = 2) -> Path:
    """用 P1 的 ``write_json`` 落盘（自带 ``.sha256`` 旁车）。

    落盘期间套上 :func:`p1_temp_paths`，确保 P1 的路径常量不会把产物写到
    ``vendor/p1/`` 下面。
    """
    with p1_temp_paths():
        return p1_common().write_json(Path(path), obj, force=force, indent=indent)


def p1_read_json(path: Path) -> Any:
    """P1 的 ``read_json``。"""
    with p1_temp_paths():
        return p1_common().read_json(Path(path))


def p1_read_jsonl(path: Path) -> list[Any]:
    """P1 的 ``read_jsonl``。"""
    with p1_temp_paths():
        return p1_common().read_jsonl(Path(path))


def p1_sacrebleu_version() -> str:
    """sacreBLEU 版本号（写进产物指纹）。"""
    return p1_score()._sacrebleu_version()
