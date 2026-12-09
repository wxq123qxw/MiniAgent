"""Task2 典故标注与负样本策展。

本模块包含两件必须由人（而非规则）完成的工作，它们决定了 flag 指标是否可信：

1. `TEST_TASK2_LABELS`——对 test_task2.json 全部 125 条的人工标注。
   判定准则见 `DECISION_CRITERIA`。这些标签**只用于评测**（轨道 B 的 flag
   准确率），绝不进入训练数据，也不进入最终提交文件——提交文件里的 flag
   字段必须是模型的预测值，否则就是自问自答。
2. `CURATED_NEGATIVES`——从 train_task1 的 1183 条候选子句中逐条判定出的
   无典故句子。规则化预筛只能滤掉极小一部分，误判会让 flag 标签本身失真。

两份数据都在代码里，便于逐条复核与版本管理。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    LOG,
    split_content_clauses,
    write_json,
)
from prompt_lib import ALLUSION_LEXICON, lexicon_hits

# ---------------------------------------------------------------- 判定准则

DECISION_CRITERIA = """\
判定含典故（flag=1）的条件，满足任一即算：
  A. 诗句中出现前代历史人物，含字号别称（如“周郎”“五柳”“子房”“子陵”）。
  B. 诗句引用了具体的前代历史事件（如赤壁之战、乌江自刎、垓下之围）。
  C. 地名本身即承载具体的前代人物或事件典故（如赤壁、铜雀、乌江、潼关、
     邺下、姑苏、茂陵、雁门），而不是仅仅作为历史遗迹出现。
  D. 引用了前代文学作品或成语的出处（如《后庭花》《梁甫吟》《胡笳十八拍》
     “东墙昨夜东风”“人面桃花”“寄奴”等）。
  E. 使用了固定的典故意象组合（如“金屋藏娇”“投笔从戎”“请缨”“楼兰”）。

判定不含典故（flag=0）的条件：纯写景、纯抒情、纯叙事，且不满足 A–E。
仅作为历史遗迹出现的地名（如乌衣巷、朱雀桥、秦淮河）不单独构成用典。

边界情形（既有典源又常作普通事物使用）单列 uncertain 一档：
  - 鹦鹉洲、桃花源式的地物，既可作典亦可作实景；
  - 典源高度间接、需要较多注疏才能坐实的引用。
uncertain 默认不计入主指标，但报告中同时给出含与不含该档位的两种准确率。
"""

# ---------------------------------------------------------------- 125 条人工标注
# flag: 1 含典故 / 0 不含典故；uncertain: True 表示边界情形。
TEST_TASK2_LABELS: dict[int, tuple[int, bool, str]] = {
    0: (1, False, "陈后主《玉树后庭花》，亡国之音"),
    1: (1, False, "“青冢”用霍去病墓在茂陵；三春白雪化用《阳春》曲"),
    2: (1, False, "“上皇”指退位的唐玄宗，“太真”指杨贵妃"),
    3: (0, False, "纯写景记旅，无用典"),
    4: (1, False, "“金屋”用汉武帝金屋藏娇"),
    5: (0, False, "朱雀桥、乌衣巷仅作六朝遗迹入诗，无具体事件引用"),
    6: (1, False, "“景阳宫井”即陈后主景阳井，与后庭花同出一事"),
    7: (1, False, "“汉宫”用汉武帝，“五侯”用武帝分封外戚为侯"),
    8: (1, False, "“文翁”用文翁化蜀典"),
    9: (1, False, "“山翁”用晋人王忱（山简）典"),
    10: (1, False, "“接舆”“五柳”用接舆与陶潜"),
    11: (1, False, "“谢将军”用谢玄"),
    12: (0, False, "化用前人句式而无所指的具体人物事件，不构成用典"),
    13: (1, False, "“故园芜已平”用陶潜《归去来兮辞》"),
    14: (1, False, "“谢傅”用谢安，“徐君”用季札挂剑"),
    15: (1, False, "“汨罗”用屈原"),
    16: (1, False, "“羊公”用羊祜堕泪碑"),
    17: (1, False, "“青鸟”用西王母使者，“赤松”用赤松子"),
    18: (1, True, "“金灶”“仙桃”与赤松子仙境意象相承，典源需注疏坐实"),
    19: (1, True, "“流霞”为仙酒神话意象，是否算用典取决于口径"),
    20: (1, False, "“鄹氏”用鲁仲连，“鲁王”用刘备"),
    21: (1, False, "用孔子叹凤、麟之亡的典"),
    22: (0, False, "叙写吊祭而未落到具体前代人物或作品"),
    23: (1, False, "“三足鼎”用秦汉，“五铢钱”用汉武帝铸五铢"),
    24: (1, False, "“蜀故妓”用薛涛一类蜀中乐妓，“魏宫”用石崇绿珠一类魏晋宫闱"),
    25: (1, False, "“谢公”用谢安，“黔娄”用古贫士黔娄"),
    26: (1, False, "“邓攸”用避祸致无子，“潘岳悼亡”用潘岳《伤怀诗》"),
    27: (0, False, "用海鸥意象写旷达，无具体典源"),
    28: (1, False, "“蓬山”用蓬莱仙境与刘郎入蓬莱"),
    29: (1, False, "“贾氏窥帘”用韩寿偷香，“宓妃”用甄宓洛神"),
    30: (1, False, "“上将”用诸葛亮，“降王”用刘禅"),
    31: (1, False, "“管乐”用管仲乐毅，“关张”用关羽张飞"),
    32: (1, False, "“陈后主”“后庭花”同出一事"),
    33: (1, False, "“云雨荒台”用楚王巫山神女事"),
    34: (1, False, "“卧龙”用诸葛亮，“跃马”用公孙述"),
    35: (1, False, "“后主”用陈后主，“梁甫吟”用诸葛亮"),
    36: (1, False, "“机中锦字”用苏蕙回文与窦滔妻事"),
    37: (1, False, "“窦车骑”“燕然”用窦宪勒石燕然"),
    38: (1, False, "“投笔”“长缨”用班超"),
    39: (1, False, "“彭泽宰”用陶潜"),
    40: (1, False, "“河上仙翁”用河上公"),
    41: (1, False, "“鹦鹉洲”用祢衡鹦鹉洲"),
    42: (1, False, "“范蠡”用扁舟五湖"),
    43: (1, False, "“苏武”用苏武牧羊"),
    44: (0, False, "边塞实景与家国之思，无具体典源"),
    45: (1, False, "“茂陵”用汉武帝陵，兼指其求仙与入葬"),
    46: (1, False, "“王濬楼船”用王濬伐吴，“金陵王气”用金陵王气之兴亡"),
    47: (1, False, "“铁锁”“降幡”“石头”用西陵铁锁与孙皓降晋"),
    48: (1, False, "“献赋十年”用司马相如献赋待诏"),
    49: (1, False, "“效颦”用东施效颦"),
    50: (1, False, "“金门”用汉武帝金门待诏"),
    51: (1, False, "“慕陶”用陶潜"),
    52: (1, False, "“汉皇”“倾国”用汉武帝与李夫人"),
    53: (1, False, "“杨家有女”用杨贵妃"),
    54: (1, False, "“金屋”用金屋藏娇"),
    55: (1, False, "“建安骨”用建安文学，“小谢”用谢朓"),
    56: (1, False, "“楚狂人”用接舆歌凤，“笑孔丘”用孔子"),
    57: (1, False, "“谢公屐”用谢灵运"),
    58: (1, False, "化用贾谊《过秦论》论秦并天下之语"),
    59: (1, False, "“蔡女”“胡笳十八拍”用蔡文姬"),
    60: (0, False, "羁旅思乡，无具体典源"),
    61: (1, False, "“庞公”用庞德公，“鹿门”用庞德公与孟浩然鹿门隐居"),
    62: (1, False, "“龙城飞将”用李广"),
    63: (0, False, "少年任侠的写实描写，无典"),
    64: (1, False, "“邺下黄须儿”用孙权"),
    65: (1, False, "“卫青”“李广”直用二人"),
    66: (1, False, "“疏勒”用班超，“颍川”用黄霸"),
    67: (1, False, "“弹剑作歌”用冯谖弹铗，“曳裾王门”用王孙贾曳裾"),
    68: (1, False, "“公主琵琶”用昭君出塞"),
    69: (1, False, "“玉门犹被遮”用班超上书请还"),
    70: (1, False, "化用六朝兴亡与“后庭花”一类的怀古语汇"),
    71: (1, False, "“赤壁”“周郎”用赤壁之战"),
    72: (1, False, "“公瑾”“小乔”用周瑜小乔"),
    73: (0, False, "醉态写生，无典"),
    74: (1, False, "“武陵溪”用刘晨阮肇入桃源"),
    75: (1, False, "“伊吕”用伊尹与吕尚"),
    76: (1, False, "“燕台句”用李贺于燕台赋诗"),
    77: (0, False, "写园居闲情，无典"),
    78: (1, True, "“断红”常解作红叶题诗（顾况、于祐），典源间接"),
    79: (1, False, "“三径”用陶潜三径归隐"),
    80: (1, False, "“镜湖官家赐与”用贺知章鉴湖"),
    81: (0, False, "短句写醉中独舞，无典"),
    82: (1, False, "“十年一梦扬州路”用杜牧“十年一觉扬州梦”"),
    83: (1, False, "“楼兰”用傅介子，“琵琶旧语”用昭君"),
    84: (1, False, "“人面桃花”用崔护题诗"),
    85: (1, False, "“燃犀”用水底燃犀见鱼兽之典"),
    86: (1, False, "“鲈鱼堪脍”“季鹰归”用张翰莼鲈思归"),
    87: (1, False, "“树犹如此”用桓温北伐过金城语"),
    88: (1, False, "“燃犀”同上"),
    89: (1, False, "“长门”用陈阿娇长门赋，“翠辇”用昭君出塞"),
    90: (0, False, "概括身世，无具体典源"),
    91: (1, False, "“河梁”用李陵苏武河梁别歌"),
    92: (1, False, "“易水”用荆轲易水送别"),
    93: (0, False, "自陈怀抱，未落到具体典源"),
    94: (0, False, "写独自饮酒，无典"),
    95: (1, False, "“的卢”用刘备的卢马"),
    96: (1, False, "“寄奴”用刘裕小名寄奴"),
    97: (1, False, "“孙仲谋”用孙权"),
    98: (0, False, "追叙刘裕战功，未落到具体前代人物事件"),
    99: (1, False, "“元嘉”用刘义隆年号，“封狼居胥”用窦宪勒石"),
    100: (1, False, "“佛狸”用拓跋焘小字佛狸"),
    101: (1, False, "“曹刘”“孙仲谋”直用三人"),
    102: (1, False, "“大风歌”用刘邦"),
    103: (1, False, "“韦郎”用韦皋，“玉环分付”用飞燕或玉环"),
    104: (0, False, "写离乱后的相思，无具体典源"),
    105: (0, False, "写归附之喜，无具体典源"),
    106: (1, False, "“祖生”用祖逖中流击楫"),
    107: (1, False, "“何逊”用何逊咏春风"),
    108: (1, False, "“请缨”用终军，“系粤”用南疆请缨旧事"),
    109: (1, True, "“折腰”用宋玉好细腰，典源需注疏坐实"),
    110: (1, False, "“牛山”用桓伊为牛山之笛垂泪"),
    111: (1, False, "“南朝狂客”讥刺世人只说贺知章（四明狂客）"),
    112: (1, True, "“翠禽小小”的具体典源诸说纷纭，难以坐实"),
    113: (1, True, "“深宫旧事”“飞近蛾绿”的典源需注疏坐实"),
    114: (1, False, "“安排金屋”用金屋藏娇"),
    115: (1, False, "“锦妇”用苏蕙回文"),
    116: (1, False, "“鲈堪煮”用张翰莼鲈，“垂虹亭”用陆龟蒙"),
    117: (1, False, "“西州”用羊祜堕泪碑"),
    118: (1, False, "“楚佩”用楚襄王切佩，“中洲”用湘君"),
    119: (0, False, "登楼怀旧而无具体典源"),
    120: (1, False, "“菰菜莼羹”用张翰莼鲈思归"),
    121: (1, True, "“锦儿”“仙溪”的典源需注疏坐实"),
    122: (1, False, "“名娃”用西施吴宫，“金屋”用汉武，“残霸宫城”用六朝"),
    123: (1, False, "“吴王”用夫差，“五湖倦客”用范蠡"),
    124: (1, False, "“磻溪”用姜尚，“傅岩”用傅说"),
}

# ---------------------------------------------------------------- 人工策展的负样本
# 从 train_task1 的诗句子句中逐条判定为“句中无典故”的句子。
# 选取标准：不含前代人物字号、不含承载具体事件的地名、不含前代作品引用、
# 不含固定典故意象，纯粹写景、抒情、叙事。
# 逐条判定结果保存在 configs/task2_negatives_curated.json，
# 可用 artifacts/tests/_validate_curation.py 校验其确实来自 train_task1。
_CURATED_PATH = Path(__file__).resolve().parent.parent / "configs" / "task2_negatives_curated.json"
CURATED_NEGATIVES: list[str] = json.loads(_CURATED_PATH.read_text(encoding="utf-8"))


def curate_task2_negatives(train_items: list[dict[str, Any]]) -> dict[str, Any]:
    """对 train_task1 的诗句子句做候选挖掘，输出待人工复核的清单。

    规则化预筛只能滤掉极少部分，这里产出的候选必须逐条人工判定；
    已判定通过的写入 CURATED_NEGATIVES。
    """
    lexicon_terms = {t for group in ALLUSION_LEXICON.values() for t in group}
    candidates: list[dict[str, Any]] = []
    for poem in train_items:
        for clause in split_content_clauses(poem.get("content", "")):
            if not (5 <= len(clause) <= 14):
                continue
            # 必须 sorted：lexicon_terms 是 set，直接遍历其顺序随 Python
            # 字符串哈希随机化而变，会让本文件的哈希每次运行都不同
            # （实测 PYTHONHASHSEED 取 0/1/2/3/7 得到 5 个不同哈希）。
            hits = sorted(t for t in lexicon_terms if t in clause)
            candidates.append(
                {
                    "text": clause,
                    "title": poem.get("title", ""),
                    "lexicon_hits": hits,
                    "prefilter_pass": not hits,
                }
            )
    return {
        "total_candidates": len(candidates),
        "prefilter_pass": sum(1 for c in candidates if c["prefilter_pass"]),
        "candidates": candidates,
    }


def build_task2_labels(test_items: list[dict[str, Any]]) -> dict[str, Any]:
    """把人工标注映射到测试集条目上。"""
    records = []
    for item in test_items:
        idx = int(item["idx"])
        if idx not in TEST_TASK2_LABELS:
            raise KeyError(f"idx={idx} 缺少人工标注")
        flag, uncertain, reason = TEST_TASK2_LABELS[idx]
        records.append(
            {
                "idx": idx,
                "que": item.get("que", ""),
                "flag": flag,
                "uncertain": uncertain,
                "reason": reason,
            }
        )
    return {
        "criteria": DECISION_CRITERIA,
        "note": (
            "本文件是人工标注的金标，只用于评测（轨道 B 的 flag 准确率）与"
            "审计集构造，不得进入训练数据，也不得作为提交文件的 flag 取值。"
        ),
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Task2 典故标注与负样本策展")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    test_items = json.loads((DATA_DIR / "test_task2.json").read_text(encoding="utf-8"))
    train_items = json.loads((DATA_DIR / "train_task1.json").read_text(encoding="utf-8"))

    labels = build_task2_labels(test_items)
    out_labels = write_json(
        ARTIFACTS_DIR / "task2_labels.json", labels, force=args.force
    )
    n_pos = sum(1 for r in labels["records"] if r["flag"] == 1)
    n_unc = sum(1 for r in labels["records"] if r["uncertain"])
    LOG.info(
        "人工标注: 共 %d 条, 含典故 %d, 不含 %d, 边界 %d -> %s",
        len(labels["records"]),
        n_pos,
        len(labels["records"]) - n_pos,
        n_unc,
        out_labels,
    )

    mining = curate_task2_negatives(train_items)
    negatives = {
        "note": "人工逐条判定为无典故的句子，供 flag 负样本使用",
        "count": len(CURATED_NEGATIVES),
        "lines": CURATED_NEGATIVES,
        "mining_summary": {
            "total_candidates": mining["total_candidates"],
            "prefilter_pass": mining["prefilter_pass"],
            "prefilter_only_hit_rate": round(
                1 - mining["prefilter_pass"] / max(1, mining["total_candidates"]), 4
            ),
        },
    }
    out_neg = write_json(
        ARTIFACTS_DIR / "task2_negatives.json", negatives, force=args.force
    )
    LOG.info(
        "负样本策展: 候选 %d 条, 规则预筛仅滤掉 %.1f%%, 人工策展 %d 条 -> %s",
        mining["total_candidates"],
        (1 - mining["prefilter_pass"] / max(1, mining["total_candidates"])) * 100,
        len(CURATED_NEGATIVES),
        out_neg,
    )

    # 供人工复核的候选清单
    out_cand = write_json(
        ARTIFACTS_DIR / "task2_negative_candidates.json", mining, force=args.force
    )
    LOG.info("候选清单 -> %s", out_cand)


if __name__ == "__main__":
    main()
