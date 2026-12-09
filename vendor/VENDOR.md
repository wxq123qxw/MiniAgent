# vendor/p1 —— P1 交付包的可复用资产（逐字节未改）

- 来源 ZIP：`E:\B\交付包_古诗词理解评测.zip`
- 来源 ZIP SHA-256：`7116DEDDF09E9255F15E1380EA6980202A542AABC67C8188BE04286035AF4D78`
- 提取日期：2026-12-09
- 提取范围：`交付包/04_可复现代码/` 下的 `src/ configs/ artifacts/ tests/ tools/ data/` 与 `env.sh requirements.txt run_all.sh`
- **故意未提取**：`artifacts/tests/_ms_dl.log`、`artifacts/tests/_hf_dl.log`（下载日志）。`artifacts/sft_train.jsonl`（7.3 MB）**已提取**：P2 不训练，但 P1 的 `test_determinism` 与 `test_prompt_fidelity` 有 3 个用例依赖它做「SFT 提示词 ↔ 推理提示词」一致性校验。

## 约定（重要）

1. **不得修改 `vendor/p1/` 下的任何文件**。`common.py` 的 `ROOT = Path(__file__).resolve().parent.parent` 正好等于 `vendor/p1`，
   因此 `DATA_DIR/ARTIFACTS_DIR/CONFIG_DIR` 都指向 vendor 内部，P1 自带测试可以在一个自洽的 P1 项目根里原样运行。
2. P2 **不依赖** vendor 的模块级路径常量：所有 P2 产物路径由 `src/miniagent/eval/p1_adapter.py` 显式传入，
   或在导入后临时覆盖 `common.REPORT_DIR` 等常量。
3. 每个文件的 SHA-256 见同目录 `MANIFEST.json`（102 个文件）。
4. 复现校验：`python scripts/verify_vendor.py`（比对 MANIFEST.json，任一文件被改动即失败）。
