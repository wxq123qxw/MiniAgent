"""从 train_task1 真实分句中筛选无典故候选，供人工逐条复核。

筛选分两关：
  一关 典故词表命中（prompt_lib.ALLUSION_LEXICON）；
  二关 史事语境字符黑名单（朝代、帝后、官职、军旅、祭祀、纪年等），
       这些字符出现在句中时，即使词表未收录，也高度可能是用典。
两关都通过的分句进入人工复核清单。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common import DATA_DIR, split_content_clauses  # noqa: E402
from prompt_lib import ALLUSION_LEXICON  # noqa: E402

# 朝代与史事语境字符：命中即判为高风险，不自动进负样本池。
RISK_CHARS = set(
    "汉唐宋秦楚魏晋隋元明清周夏商殷"
    "帝王后妃姬公主侯公卿丞将相帅军兵戈戟战阵甲冖破灭兴亡"
    "祖宗庙陵祠碑庙宫阙殿郊社稷史书简策谋忠孝节义贤圣哲文武"
    "神仙佛道僧巫卜相命辞章词赋诗曲歌舞"
    "将军丞相太傅少傅光禄大夫侍中郎中"
    "天子君王皇母后妃妾嫡孽坟墓碑碣"
    "西东南北海外域戎狄蛮夷胡羌"
    "锦袍带剑旌旗鼓角营垒师旅"
    "秦砖汉瓦隋唐宋明清"  # 重复字符不影响
)

train = json.loads((DATA_DIR / "train_task1.json").read_text(encoding="utf-8"))
lex_terms = {t for group in ALLUSION_LEXICON.values() for t in group}

rows = []
seen = set()
for poem in train:
    title = poem.get("title", "")
    for clause in split_content_clauses(poem.get("content", "")):
        if not (5 <= len(clause) <= 14):
            continue
        if clause in seen:
            continue
        seen.add(clause)
        lex_hits = sorted(t for t in lex_terms if t in clause)
        risk_hits = sorted(set(c for c in clause if c in RISK_CHARS))
        rows.append(
            {
                "text": clause,
                "title": title,
                "lexicon_hits": lex_hits,
                "risk_hits": risk_hits,
                "clean": not lex_hits and not risk_hits,
            }
        )

clean = [r for r in rows if r["clean"]]
print(f"候选总数(去重) {len(rows)}")
print(f"词表命中 {sum(1 for r in rows if r['lexicon_hits'])}")
print(f"语境字符命中 {sum(1 for r in rows if r['risk_hits'] and not r['lexicon_hits'])}")
print(f"两关均通过(待人工复核) {len(clean)}")
print()
for i, r in enumerate(clean):
    print(f"{i:4d} | {r['title']} | {r['text']}")

out = ROOT / "artifacts" / "task2_negative_review.json"
out.write_text(
    json.dumps(
        {"total": len(rows), "clean_count": len(clean), "rows": rows}, ensure_ascii=False, indent=1
    ),
    encoding="utf-8",
)
print(f"\n完整候选 -> {out}")
