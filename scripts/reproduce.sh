#!/usr/bin/env bash
# =============================================================================
# scripts/reproduce.sh —— P2 S6 复现脚本（在干净环境重跑 S4 的最小子集）
#
# 用途
#   在**干净环境**（新建 venv / 重新拉起 GPU 端 vLLM）里重跑 S4 的**最小子集**，
#   并产出可与 S4 对照的统计报告（配对 bootstrap + 成本/效率 + 噪声底 + 披露）。
#   方案 §13.1 的 S6 验收要求即由本脚本承担。
#
# 【口径声明（重要）】本脚本**不触碰 locked / 官方 125**
#   - 只跑 `eval_task1_p1dev`（dev / p1dev 口径）的评测集；
#   - 因此**不需要** `artifacts/eval/FROZEN_CONFIGS.json` 里的 locked 白名单，
#     也不会产生任何 locked / 官方 125 的访问记录（gold_access.log 只会有 dev 读取）；
#   - 因此本脚本产出的结论**不是 S4 的主结论**（主结论只取 locked 与官方 125），
#     它只用于验证「流水线可复现 / 统计口径一致」。
#
# 前置条件（脚本自己会逐条检查，不满足即**非零退出**并打印一行修复提示）
#   1. 已存在项目根下的虚拟环境 `.venv/Scripts/python.exe`（Windows）或 `.venv/bin/python`；
#   2. 已导出 `P2_VLLM_BASE_URL`（GPU 端 vLLM 的 OpenAI 兼容地址，经本地隧道转发）
#      与 `P2_VLLM_MODEL`（服务端模型名）；**凭证只能来自环境变量**，脚本内不含任何凭证值；
#   3. 该地址上的 vLLM 实际可达（`/v1/models` 返回 200）——这同时验证了隧道是否通；
#   4. （可选）`P2_SSH_PASSWORD`：**仅**在需要重建隧道时由环境变量注入，
#      供 `python scripts/tunnel.py --local-port 8000 --remote-port 8000` 使用；
#   5. （仅 B 轨需要）`DEEPSEEK_API_KEY`：本脚本只跑 A 轨（vLLM），故**不需要**它。
#
# GPU 端准备（**本脚本不执行、也不代替人执行**）
#   - 在 GPU 主机上由人执行 `scripts/setup_gpu.sh`（装依赖 / 拉模型）；
#   - 在 GPU 主机上由人执行 `scripts/serve_vllm.sh`（起 vLLM 服务）；
#   - 本地由人执行 `python scripts/tunnel.py --local-port 8000 --remote-port 8000`
#     （密码由环境变量 `P2_SSH_PASSWORD` 注入）。
#
# 步骤与目的
#   步骤 0  环境自检：venv / 环境变量 / vLLM 可达（不通就退出，不带着坏环境往下跑）
#   步骤 1  完整性自检：verify_vendor（vendor 逐字节校验）
#                     freeze_contract --check（harness 契约哈希）
#                     freeze_configs --check（冻结白名单文件未被改动）
#   步骤 2  基线：B0（零样本，2 个 seed，用于估噪声底）与 B1（+P1 few-shot 对照）
#   步骤 3  Agent：A2（主配置，Supervisor 多智能体）与 A1（单 Agent 对照）
#   步骤 4  生成**最小 manifest**（口径见下）→ runs/repro/manifest.json
#   步骤 5  统计：scripts/s4_report.py → results/repro/s4_repro_*
#
# 【manifest 口径说明（为什么不用 run_matrix）】
#   `run_matrix` 的 `--scope main` 对 **主配置（B0/A2…）只排 locked + 官方 125**，
#   `--scope all` 又会把矩阵列出的全部评测集（含 locked）一起排进来；
#   两者都会触碰 locked，因此**本脚本不用 run_matrix**，改为：
#     (a) 直接逐个调用 `run_baseline` / `run_agent`（只给 `--eval-set eval_task1_p1dev`），
#     (b) 自己写一份**最小 manifest JSON**（字段与 `runs/s4/manifest.json` 的 entries 同构：
#         config_id / track / eval_set / split / seed / variant / role / framework /
#         order_index / run_dir），交给 `s4_report.py --manifest`。
#   `s4_report.py` 内部按 manifest 条目里出现过的 (eval_set, split, track) 组合逐对比较，
#   因此这份最小 manifest 只会算出 **dev/p1dev 上的 A2 vs B0、B1 vs B0、A1 vs B0**，
#   其余预注册比较（A2 vs B0N / A2 vs LG2 / A3 vs A2 / task2 TRIV 等）在本子集里
#   **没有两侧数据 → 不可计算**，会由 s4_report 自行写进披露段（不静默丢弃）。
#   注：`s4_report.py --extra-run` 在当前代码上**不可用**——它按 `config.json` 的
#   `seeds` 字段取 `seeds[0]`，而 `run_baseline`/`run_agent` 写的是**整数**而非列表，
#   会抛 TypeError 并以退出码 3 结束；所以本脚本走「自写 manifest」这条路。
#
# 产物路径（只允许这两个目录）
#   runs/repro/**     复现运行的 run 目录与最小 manifest
#   results/repro/**  复现统计报告（s4_repro_comparisons.csv / .md / _process.csv /
#                     _contract.json / _drift.json / _summary.json）与 item 级分数
#   **不改动** runs/s4/、results/s4_*、configs/experiment_matrix.yaml、src/、web/、docs/。
#
# 用法（单行）
#   cd /e/B/P2_MiniAgent && bash scripts/reproduce.sh
# =============================================================================

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# -----------------------------------------------------------------------------
# 步骤 0：环境自检
# -----------------------------------------------------------------------------
die() {
    # $1 = 失败原因；$2 = 单行修复提示
    printf '[reproduce][FAIL] %s\n' "$1" >&2
    printf '[reproduce][HINT] %s\n' "$2" >&2
    exit 1
}

# 解释器：优先用项目内的 venv（Windows 布局优先，其次 POSIX 布局），否则回落到 PATH 上的 python3。
PY=""
for cand in "$ROOT/.venv/Scripts/python.exe" "$ROOT/.venv/bin/python" "$ROOT/.venv/bin/python3"; do
    if [ -x "$cand" ]; then PY="$cand"; break; fi
done
if [ -z "$PY" ]; then
    if command -v python3 >/dev/null 2>&1; then PY="$(command -v python3)"; fi
fi
if [ -z "$PY" ]; then
    die "找不到 Python 解释器（.venv 或 PATH 上的 python3 都没有）" "先建虚拟环境：python -m venv .venv && .venv/Scripts/python.exe -m pip install -r requirements.txt"
fi
if [ ! -d "$ROOT/src/miniagent" ]; then
    die "项目结构不完整：$ROOT/src/miniagent 不存在" "请在项目根目录（应含 src/、scripts/、configs/）下运行本脚本"
fi

# 离线 / 隔离环境变量（本地评测必须显式设置，否则 transformers/huggingface 会尝试联网）
export PYTHONPATH="$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_ENDPOINT="https://hf-mirror.com"

# 凭证只允许来自环境变量：这里只**检查是否存在**，脚本内不写任何凭证值。
if [ -z "${P2_VLLM_BASE_URL:-}" ]; then
    die "缺少环境变量 P2_VLLM_BASE_URL" "export P2_VLLM_BASE_URL=http://127.0.0.1:8000/v1（地址与凭证只能来自环境变量，脚本内不写死）"
fi
if [ -z "${P2_VLLM_MODEL:-}" ]; then
    die "缺少环境变量 P2_VLLM_MODEL" "export P2_VLLM_MODEL=<服务端模型名>（与 GPU 端 serve_vllm.sh 起服务时一致）"
fi

# vLLM 可达性（同时验证本地隧道是否通）：不通就退出，不带着坏环境继续跑。
if ! "$PY" -c "import os,sys,urllib.request; u=os.environ['P2_VLLM_BASE_URL'].rstrip('/')+'/models'; sys.exit(0 if urllib.request.urlopen(u,timeout=15).status==200 else 1)"; then
    die "vLLM 不可达：${P2_VLLM_BASE_URL}/models 未返回 200（隧道未开或服务未起）" "先在本地起隧道：python scripts/tunnel.py --local-port 8000 --remote-port 8000（密码由环境变量 P2_SSH_PASSWORD 注入）；GPU 端由人执行 scripts/serve_vllm.sh"
fi

printf '[reproduce] 解释器：%s\n' "$PY"
printf '[reproduce] vLLM：%s（模型 %s）\n' "$P2_VLLM_BASE_URL" "$P2_VLLM_MODEL"

mkdir -p "$ROOT/runs/repro" "$ROOT/results/repro"

# -----------------------------------------------------------------------------
# 步骤 1：完整性自检（任一不过即非零退出）
# -----------------------------------------------------------------------------
printf '[reproduce] 步骤 1：完整性自检\n'
"$PY" scripts/verify_vendor.py
"$PY" scripts/freeze_contract.py --check
"$PY" scripts/freeze_configs.py --check

# -----------------------------------------------------------------------------
# 步骤 2：基线（B0 两个 seed 以便估噪声底；B1 为 few-shot 对照）
# -----------------------------------------------------------------------------
printf '[reproduce] 步骤 2：基线 B0 / B1（dev/p1dev 口径）\n'
"$PY" -m miniagent.runners.run_baseline --track A --config B0 --eval-set eval_task1_p1dev --seed 20261101 --concurrency 16 --out runs/repro/B0_A_eval_task1_p1dev_all_s20261101
"$PY" -m miniagent.runners.run_baseline --track A --config B0 --eval-set eval_task1_p1dev --seed 20261102 --concurrency 16 --out runs/repro/B0_A_eval_task1_p1dev_all_s20261102
"$PY" -m miniagent.runners.run_baseline --track A --config B1 --eval-set eval_task1_p1dev --seed 20261101 --concurrency 16 --out runs/repro/B1_A_eval_task1_p1dev_all_s20261101

# -----------------------------------------------------------------------------
# 步骤 3：Agent（A2 主配置 / A1 单 Agent 对照）
# -----------------------------------------------------------------------------
printf '[reproduce] 步骤 3：Agent A2 / A1（dev/p1dev 口径）\n'
"$PY" -m miniagent.runners.run_agent --config A2 --track A --eval-set eval_task1_p1dev --seed 20261101 --concurrency 16 --out runs/repro/A2_A_eval_task1_p1dev_all_s20261101
"$PY" -m miniagent.runners.run_agent --config A1 --track A --eval-set eval_task1_p1dev --seed 20261101 --concurrency 16 --out runs/repro/A1_A_eval_task1_p1dev_all_s20261101

# -----------------------------------------------------------------------------
# 步骤 4：写最小 manifest（口径见文件头；只含 dev/p1dev，绝不含 locked / 官方 125）
# -----------------------------------------------------------------------------
printf '[reproduce] 步骤 4：生成最小 manifest runs/repro/manifest.json\n'
"$PY" -c "import json,pathlib; root=pathlib.Path.cwd(); E=[('B0','runs/repro/B0_A_eval_task1_p1dev_all_s20261101',20261101),('B0','runs/repro/B0_A_eval_task1_p1dev_all_s20261102',20261102),('B1','runs/repro/B1_A_eval_task1_p1dev_all_s20261101',20261101),('A2','runs/repro/A2_A_eval_task1_p1dev_all_s20261101',20261101),('A1','runs/repro/A1_A_eval_task1_p1dev_all_s20261101',20261101)]; ents=[{'config_id':c,'track':'A','eval_set':'eval_task1_p1dev','split':'all','seed':s,'variant':'','role':'main','framework':'none','order_index':i,'run_dir':d} for i,(c,d,s) in enumerate(E)]; p=root/'runs/repro/manifest.json'; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps({'matrix_version':'repro-subset-v1','created_at':'repro','tracks':['A'],'entries':ents,'skipped':[]},ensure_ascii=False,indent=2)+chr(10),encoding='utf-8')"

# -----------------------------------------------------------------------------
# 步骤 5：统计报告（产物只落在 results/repro/）
# -----------------------------------------------------------------------------
printf '[reproduce] 步骤 5：统计与报告\n'
"$PY" scripts/s4_report.py --manifest runs/repro/manifest.json --results-dir results/repro --out-prefix results/repro/s4_repro

printf '[reproduce][DONE] 产物：runs/repro/ 与 results/repro/s4_repro_*.{csv,md,json}\n'

# -----------------------------------------------------------------------------
# 可选：Trace 面板（S5，只读）——本脚本不启动它，请另开一个终端执行：
#   .venv/Scripts/python.exe -m uvicorn trace_app:app --app-dir web/backend --host 127.0.0.1 --port 8765
# -----------------------------------------------------------------------------

# =============================================================================
# Windows / PowerShell 5.1 的等价做法（用户实际环境是 Windows；bash 脚本需要 Git Bash）
#
#   1) 用 Git Bash 跑本脚本（推荐）：
#        cd E:\B\P2_MiniAgent
#        bash scripts/reproduce.sh
#
#   2) 不装 Git Bash 时，用 PowerShell 5.1 逐条执行等价命令（每条一行，直接粘贴）：
#        cd E:\B\P2_MiniAgent
#        $env:PYTHONPATH="E:\B\P2_MiniAgent\src"
#        $env:PYTHONDONTWRITEBYTECODE="1"
#        $env:HF_HUB_OFFLINE="1"
#        $env:TRANSFORMERS_OFFLINE="1"
#        $env:HF_ENDPOINT="https://hf-mirror.com"
#        $env:P2_VLLM_BASE_URL="http://127.0.0.1:8000/v1"
#        $env:P2_VLLM_MODEL="<服务端模型名>"
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe E:\B\P2_MiniAgent\scripts\verify_vendor.py
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe E:\B\P2_MiniAgent\scripts\freeze_contract.py --check
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe E:\B\P2_MiniAgent\scripts\freeze_configs.py --check
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe -m miniagent.runners.run_baseline --track A --config B0 --eval-set eval_task1_p1dev --seed 20261101 --concurrency 16 --out runs/repro/B0_A_eval_task1_p1dev_all_s20261101
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe -m miniagent.runners.run_baseline --track A --config B0 --eval-set eval_task1_p1dev --seed 20261102 --concurrency 16 --out runs/repro/B0_A_eval_task1_p1dev_all_s20261102
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe -m miniagent.runners.run_baseline --track A --config B1 --eval-set eval_task1_p1dev --seed 20261101 --concurrency 16 --out runs/repro/B1_A_eval_task1_p1dev_all_s20261101
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe -m miniagent.runners.run_agent --config A2 --track A --eval-set eval_task1_p1dev --seed 20261101 --concurrency 16 --out runs/repro/A2_A_eval_task1_p1dev_all_s20261101
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe -m miniagent.runners.run_agent --config A1 --track A --eval-set eval_task1_p1dev --seed 20261101 --concurrency 16 --out runs/repro/A1_A_eval_task1_p1dev_all_s20261101
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe -c "import json,pathlib; root=pathlib.Path.cwd(); E=[('B0','runs/repro/B0_A_eval_task1_p1dev_all_s20261101',20261101),('B0','runs/repro/B0_A_eval_task1_p1dev_all_s20261102',20261102),('B1','runs/repro/B1_A_eval_task1_p1dev_all_s20261101',20261101),('A2','runs/repro/A2_A_eval_task1_p1dev_all_s20261101',20261101),('A1','runs/repro/A1_A_eval_task1_p1dev_all_s20261101',20261101)]; ents=[{'config_id':c,'track':'A','eval_set':'eval_task1_p1dev','split':'all','seed':s,'variant':'','role':'main','framework':'none','order_index':i,'run_dir':d} for i,(c,d,s) in enumerate(E)]; p=root/'runs/repro/manifest.json'; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps({'matrix_version':'repro-subset-v1','created_at':'repro','tracks':['A'],'entries':ents,'skipped':[]},ensure_ascii=False,indent=2)+chr(10),encoding='utf-8')"
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe E:\B\P2_MiniAgent\scripts\s4_report.py --manifest runs/repro/manifest.json --results-dir results/repro --out-prefix results/repro/s4_repro
#      （PowerShell 5.1 不支持 && / ||；本脚本用 set -euo pipefail，PowerShell 下请逐步检查 $LASTEXITCODE）
#
#   3) 隧道（密码由环境变量注入，脚本里不出现凭证值）：
#        $env:P2_SSH_PASSWORD="..."   # 值由你的密码管理器注入，**不要**写进脚本或版本库
#        E:\B\P2_MiniAgent\.venv\Scripts\python.exe E:\B\P2_MiniAgent\scripts\tunnel.py --local-port 8000 --remote-port 8000
#      GPU 端由人执行 scripts/setup_gpu.sh 与 scripts/serve_vllm.sh（本脚本不代劳）。
# =============================================================================
