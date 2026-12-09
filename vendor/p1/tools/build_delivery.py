"""构建交付包：把作品集/评审需要的全部材料汇总到一个文件夹。

用法：
    python tools/build_delivery.py                 # 输出到 poetry-eval/交付包/
    python tools/build_delivery.py --out D:\\out   # 指定输出目录

产物结构：
    00_先读我.md            交付说明、结果速览、文件清单与哈希
    01_报告/                技术报告、三份验收报告、GPU 操作手册、README
    02_提交文件/            主交付 submit.json + 开查表消融版 + 提交格式说明
    03_指标与实验产物/      全部指标 JSON、裁判 JSON、bootstrap、分层归因、控制组
    04_可复现代码/          src/ tools/ tests/ configs/ artifacts/ data/ + 入口脚本
    05_运行日志/            训练、收尾、裁判与一致性收尾的日志

设计原则：
    - **只收必要材料**：不收模型权重（十几 GB）、不收虚拟环境、不收缓存。
    - **可复现**：代码 + 数据 + 产物 + 日志齐全，评审拿到即可按手册复跑。
    - **可核对**：每个文件都记 SHA-256，附在 00_先读我.md 里。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (源, 目标子目录, 是否递归复制整个目录)
FILES: list[tuple[str, str]] = [
    # ---- 报告 ----
    ("reports/technical_report.md", "01_报告/技术报告.md"),
    ("reports/acceptance_S0.md", "01_报告/验收报告_S0_环境与口径校验.md"),
    ("reports/acceptance_S1.md", "01_报告/验收报告_S1_数据工程与审计.md"),
    ("reports/acceptance_S3.md", "01_报告/验收报告_S3_微调与选型.md"),
    ("docs/GPU操作手册.md", "01_报告/GPU实例操作手册.md"),
    ("README.md", "01_报告/README.md"),
    # ---- 提交文件 ----
    ("submit.json", "02_提交文件/submit.json"),
    ("submit_final_A_lookup.json", "02_提交文件/submit_final_A_lookup.json"),
    # ---- 指标与实验产物 ----
    ("reports/metrics_zero_shot.json", "03_指标与实验产物/验证集_零样本基线.json"),
    ("reports/metrics_lora_A.json", "03_指标与实验产物/验证集_LoRA_A_r16.json"),
    ("reports/metrics_lora_B.json", "03_指标与实验产物/验证集_LoRA_B_r32.json"),
    ("reports/metrics_lora_C.json", "03_指标与实验产物/验证集_LoRA_C_r64.json"),
    ("reports/metrics_final_zero_shot.json", "03_指标与实验产物/测试集_零样本基线.json"),
    ("reports/metrics_final_A.json", "03_指标与实验产物/测试集_主交付_关查表.json"),
    ("reports/metrics_final_A_lookup.json", "03_指标与实验产物/测试集_消融_开查表.json"),
    ("reports/judge_pointwise_zero_shot.json", "03_指标与实验产物/裁判_pointwise_零样本.json"),
    ("reports/judge_pointwise_lora_A.json", "03_指标与实验产物/裁判_pointwise_LoRA_A.json"),
    ("reports/judge_pairwise_zero_vs_lora_A.json", "03_指标与实验产物/裁判_pairwise_零样本_vs_LoRA_A.json"),
    ("reports/bootstrap_select.json", "03_指标与实验产物/配对bootstrap_显著性检验.json"),
    ("reports/overfit_stratified.json", "03_指标与实验产物/分层归因_按金标长度.json"),
    ("artifacts/tests/perfect_metrics.json", "03_指标与实验产物/完美控制组_本地.json"),
    ("artifacts/tests/perfect_metrics_server.json", "03_指标与实验产物/完美控制组_GPU实例.json"),
    ("artifacts/task2_answer_refs.json", "03_指标与实验产物/测试集task2_参考答案代理.json"),
    # ---- 入口脚本 ----
    ("run_all.sh", "04_可复现代码/run_all.sh"),
    ("env.sh", "04_可复现代码/env.sh"),
    ("requirements.txt", "04_可复现代码/requirements.txt"),
]

DIRS: list[tuple[str, str]] = [
    ("src", "04_可复现代码/src"),
    ("tools", "04_可复现代码/tools"),
    ("tests", "04_可复现代码/tests"),
    ("configs", "04_可复现代码/configs"),
    ("artifacts", "04_可复现代码/artifacts"),
    ("data", "04_可复现代码/data"),
    ("preds", "04_可复现代码/preds"),
    ("logs", "04_可复现代码/logs"),
]

#: 需要排除的目录名。注意：`tests` 只排除 `artifacts/tests`（临时脚本与控制组产物，
#: 已单独复制到 03_指标与实验产物），**顶层 `tests/` 是回归测试套件，必须保留**。
EXCLUDE_DIR_NAMES = {"__pycache__", ".pytest_cache"}
EXCLUDE_SUFFIX = {".pyc"}


def _excluded(rel: Path) -> bool:
    parts = rel.parts
    if any(part in EXCLUDE_DIR_NAMES for part in parts):
        return True
    # artifacts/tests/ 是临时目录（_control_perfect.py 等），不进交付包
    return "artifacts" in parts and "tests" in parts


README = """# 先读我：这个交付包里有什么、怎么读

> 古诗词理解与典故识别评测（CCL 2026-Eval 任务九）——Qwen2.5-7B-Instruct + LoRA 的完整工程实现与评测证据。
> 数据集遵循 CC BY-NC 4.0，**仅限非商业研究用途**。

---

## 一、三十秒版结论

| 项 | 结论 |
|---|---|
| 模型 | Qwen2.5-7B-Instruct（7.6B，符合 ≤10B 与「禁闭源模型」约束） |
| 交付模型 | **LoRA rank 16 / 2 epoch**（不是分数最高的那组，理由见下） |
| 验证集（轨道 A） | Task1 0.5668 → **0.6175**；Task2 0.7487 → 0.8331；Score_2task 0.6578 → **0.7253** |
| 测试集（轨道 B） | task2 flag_acc 0.6480 → **0.7600**（剔除 uncertain 0.6864 → 0.8051）；task1 **不可评** |
| 微调是否有效 | **有效且统计显著**（配对 bootstrap：相对零样本 P = 0.003 / 0.006 / 0.000） |
| 交付组为何不是分数更高的 r32 | 三组 LoRA 两两差异**全部不显著**（95% CI 均跨 0）；按「差异不显著就取更简单配置」选 r16 |
| 查表组件是否构成 RAG | **不构成**，且实测开/关两版预测**逐字节相同**（0 次漏答，兜底未触发） |
| LLM 裁判可信吗 | **不可信作结论**：位置一致率 0.3429 < 预设门槛 0.7 → 只作参考 |
| 复现性 | 本地与 GPU 实例：控制组 147 字段中仅 6 处差异（路径 + transformers 版本指纹），**数值字段逐位一致**；bootstrap 产物 SHA-256 两机相同 |

**三条必须写明的口径（不可忽略）**

1. **本项目分数不可与官方榜单并列**——验证集是自建的，官方测试集参考答案私有持有（详见技术报告 5.2 节的量化论证）。
2. **测试集 task1 完全不可评**，产物里显式标记「不可评」，不给假数字。
3. **测试集 task2 的答案相似度用的是参考答案代理**（人工标注的 `reason`，中位 14 字），绝对值与验证集不可比，只用于系统间横向对比。

---

## 二、建议阅读顺序

| # | 文件 | 读它能得到什么 |
|---|---|---|
| 1 | `01_报告/技术报告.md` | **主文档**。任务与约束 → 数据工程 → 评测口径 → **10 个真实缺陷与教训** → 结果与消融 → 复现指南 |
| 2 | `01_报告/验收报告_S3_微调与选型.md` | 三组 LoRA 的训练实况、**配对 bootstrap 显著性检验**、过拟合归因（分层 + 定性证据）、跨机一致性复核、选型论证 |
| 3 | `01_报告/验收报告_S0_环境与口径校验.md` | 「尺子可用」是怎么证出来的；锚点复现为何被判定为方法论错误 |
| 4 | `01_报告/验收报告_S1_数据工程与审计.md` | 164 首数据怎么变成可训练、可评测、零泄漏的资产 |
| 5 | `01_报告/GPU实例操作手册.md` | 在 GPU 实例上从零复现全流程（需求方执行部分） |
| 6 | `02_提交文件/submit.json` | **提交文件本体**（task1 327 条 + task2 125 条） |
| 7 | `03_指标与实验产物/` | 所有分数的原始 JSON，含每个指标的指纹与覆盖度自证 |
| 8 | `04_可复现代码/` | 全部源码与数据资产，按手册即可复跑 |

---

## 三、目录说明

```
00_先读我.md            本文件
文件清单.md / .json     每个文件的字节数与 SHA-256
01_报告/                技术报告 + 三份阶段验收报告 + GPU 操作手册 + README
02_提交文件/            主交付提交文件 + 开查表消融版 + 提交格式说明
03_指标与实验产物/      验证集/测试集各版指标、裁判结果、bootstrap、分层归因、控制组
04_可复现代码/          src/ tools/ tests/ configs/ artifacts/ data/ preds/ logs/ + 入口脚本
```

**未包含**（有意排除）：模型权重（十几 GB）、Python 虚拟环境、vLLM/torch 缓存、推理分片中间态。
这些的下载与构建步骤见 `01_报告/GPU实例操作手册.md` 第 2–4 节。

---

## 四、复现最短路径

```bash
# 1) 按 GPU 操作手册装好环境、下载模型、上传代码
# 2) 数据工程 + 单元测试（必须 132 passed / 1 skipped）
cd $POETRY_ROOT && export PYTHONPATH=$POETRY_ROOT/src && bash run_all.sh data

# 3) 零样本基线（口径校验）
bash run_all.sh s0

# 4) 三组 LoRA 微调（约 5.5 小时）
BASE_MODEL=$POETRY_ROOT/models/Qwen2.5-7B-Instruct bash run_all.sh s3

# 5) 显著性检验 + 选型 + 全量推理 + 提交 + 裁判 + 汇总
python tools/bootstrap_select.py --n 1000 --json reports/bootstrap_select.json
python tools/select_best.py
bash tools/run_final_all.sh

# 6) 一致性收尾（统一重算 + 跨机核对 + 测试集零样本基线）
bash tools/post_pipeline.sh
```

---

## 五、值得单独一看的三处工程细节

1. **提示词逐字节复刻官方**（`tests/test_prompt_fidelity.py`）——连官方 f-string 的行首缩进与行尾双空格都照抄；修正后零样本基线 Task1 从 0.5604 变为 0.5668。
2. **指标只允许有一个来源，且必须支持中文**——第 9 个缺陷（`rouge_score` 的默认分词器会把纯中文清空，导致同一份代码在两台机器上 ROUGE-L 分别是 1.0 与 0.0）就是靠**跨机逐字段比对**抓到的。
3. **shell 编排与 Python CLI 的契约测试**（`tests/test_cli_contract.py`，32 条）——第 10 个缺陷（`--force` 参数未声明导致裁判步骤静默失败、整个裁判维度凭空消失）就是被它挡住的那一类。
"""

SUBMIT_FORMAT = """# 提交格式说明

## 契约

提交文件是一个 JSON 对象，两个键，顺序固定：

```json
{
  "task1": [
    {
      "idx": 0,
      "ans_qa_words": {"泊": "停泊", "商女": "歌女"},
      "ans_qa_sents": {"烟笼寒水月笼沙": "..."},
      "choose_id": "A"
    }
  ],
  "task2": [
    {"idx": 0, "flag": 1, "answer": "哥舒：指哥舒翰……"}
  ]
}
```

| 字段 | 约束 |
|---|---|
| `task1` | **327 条**，与 `test_task1.json` 的 `idx` 集合完全相同（0…326，连续升序） |
| `task1[i].ans_qa_words` | 键必须是该条 `qa_words` 里的全部词条；值为该词条的白话文释义 |
| `task1[i].ans_qa_sents` | 键必须是该条 `qa_sents` 里的全部句子；值为该句的白话文译文 |
| `task1[i].choose_id` | 情感选项字母，取值 `A`/`B`/`C`/`D` |
| `task2` | **125 条**，与 `test_task2.json` 的 `idx` 集合完全相同（0…124，连续升序） |
| `task2[i].flag` | `0` = 不含典故，`1` = 含典故 |
| `task2[i].answer` | `flag=1` 时填典故解释；**`flag=0` 时必须是空字符串**（官方口径：不含典故不比对 answer） |

## 本次提交

| 文件 | 说明 |
|---|---|
| `submit.json` | **主交付**：关查表纯模型版（LoRA rank 16 / 2 epoch） |
| `submit_final_A_lookup.json` | 消融对照：开查表版 |

两份文件的预测内容**逐字节相同**——查表组件是「模型漏答时用训练集词典兜底」的失败恢复逻辑，本次推理 **0 次漏答**（`降级触发 0 次`），兜底条件从未触发。这既是消融结论，也说明查表组件不构成 RAG（不检索任何语料）。

## 自行校验

```bash
python - <<'PY'
import json
s = json.load(open("submit.json", encoding="utf-8"))
t1 = json.load(open("data/test_task1.json", encoding="utf-8"))
t2 = json.load(open("data/test_task2.json", encoding="utf-8"))
assert len(s["task1"]) == len(t1) == 327
assert len(s["task2"]) == len(t2) == 125
assert [r["idx"] for r in s["task1"]] == list(range(327))
assert [r["idx"] for r in s["task2"]] == list(range(125))
assert all(r["answer"] == "" for r in s["task2"] if int(r["flag"]) == 0)
assert all(r["choose_id"] in "ABCD" for r in s["task1"])
print("提交结构校验通过")
PY
```

生成脚本：`src/make_submission.py`（本项目自建，官方评测脚本未公开）。
"""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_dir(src: Path, dst: Path) -> int:
    n = 0
    for p in src.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        if _excluded(rel):
            continue
        if p.suffix in EXCLUDE_SUFFIX:
            continue
        copy_file(p, dst / rel)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "交付包"))
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    missing: list[str] = []
    for src_rel, dst_rel in FILES:
        src = ROOT / src_rel
        if not src.exists():
            missing.append(src_rel)
            continue
        copy_file(src, out / dst_rel)
    for src_rel, dst_rel in DIRS:
        src = ROOT / src_rel
        if not src.exists():
            missing.append(src_rel + "/")
            continue
        copy_dir(src, out / dst_rel)

    # ---- 导读与提交格式说明（随包生成，保证可复现）----
    (out / "00_先读我.md").write_text(README, encoding="utf-8")
    (out / "02_提交文件" / "提交格式说明.md").write_text(SUBMIT_FORMAT, encoding="utf-8")

    # ---- 清单 + 哈希 ----
    manifest = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in ("文件清单.md", "文件清单.json"):
            manifest.append({
                "path": p.relative_to(out).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            })

    lines = [
        "# 文件清单（SHA-256）",
        "",
        f"交付包根目录：`{out.name}`｜文件数：{len(manifest)}｜"
        f"总体积：{sum(m['bytes'] for m in manifest) / 1024 / 1024:.2f} MB",
        "",
        "| 文件 | 字节 | SHA-256 |",
        "|---|---|---|",
    ]
    for m in manifest:
        lines.append(f"| `{m['path']}` | {m['bytes']} | `{m['sha256'][:16]}…` |")
    (out / "文件清单.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (out / "文件清单.json").write_text(
        json.dumps({"n_files": len(manifest), "files": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"交付包已生成：{out}")
    print(f"  文件数：{len(manifest)}")
    print(f"  总体积：{sum(m['bytes'] for m in manifest) / 1024 / 1024:.2f} MB")
    if missing:
        print("  以下源文件不存在（已跳过）：")
        for m in missing:
            print(f"    - {m}")


if __name__ == "__main__":
    main()
