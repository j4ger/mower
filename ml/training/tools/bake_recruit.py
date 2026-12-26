#!/usr/bin/env python3
"""烘焙招募数据：ArknightsGameData character_table.json + gacha_table.json(recruitDetail) → core/src/tasks/recruit/data.rs。

入池条件（plan §8）：char_ 前缀、tagList 非空、isNotObtainable=false。
标签位分配（u32）：bit0-7 职业，bit8-9 位置，bit10+ 属性词（按字母序固定）。
资深/高级资深/新手为选择器：资深由 tier>=4 表达，高级资深由 tier==6 表达，
新手已在 tagList 中。产出勿手改，重跑本脚本再生成。
"""
import json
import sys
from datetime import datetime, timezone

# 数据源: https://github.com/Kengxxiao/ArknightsGameData (zh_CN/gamedata/excel/character_table.json)
SRC = sys.argv[1] if len(sys.argv) > 1 else "ml/data/gamedata/character_table.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "core/src/tasks/recruit/data.rs"

PROF = {
    "PIONEER": "先锋", "WARRIOR": "近卫", "SNIPER": "狙击", "CASTER": "术师",
    "SPECIAL": "特种", "MEDIC": "医疗", "SUPPORT": "辅助", "TANK": "重装",
}
POS = {"MELEE": "近战位", "RANGED": "远程位"}

data = json.load(open(SRC))

attr_tags = set()
rows = []
for cid, c in data.items():
    if not cid.startswith("char_"):
        continue
    if not c.get("tagList") or c.get("isNotObtainable"):
        continue
    prof = PROF.get(c["profession"])
    pos = POS.get(c["position"])
    tier = int(c["rarity"].removeprefix("TIER_"))
    if not prof or not pos:
        print(f"skip {cid}: unknown profession/position", file=sys.stderr)
        continue
    tags = sorted(t for t in c["tagList"] if t) + [prof, pos]
    attr_tags.update(t for t in tags if t not in PROF.values() and t not in POS.values())
    rows.append((c["name"], tier, tags))

attr_list = sorted(attr_tags)
ALL = list(PROF.values()) + list(POS.values()) + attr_list
BIT = {t: 1 << i for i, t in enumerate(ALL)}

lines = []
for name, tier, tags in sorted(rows):
    mask = 0
    for t in tags:
        mask |= BIT[t]
    esc = name.replace('\\', "\\\\").replace('"', '\\"')
    lines.append(f'    RawOp {{ name: "{esc}", tier: {tier}, mask: 0x{mask:08X} }},')

header = f"""// 由 training/bake_recruit.py 从 ArknightsGamedata character_table.json 生成
// （bake 时间 {datetime.now(timezone.utc).isoformat(timespec='seconds')}，干员 {len(lines)} 名）。勿手改。
// 资源包交付物应转为 mower-packs 中的数据文件；当前先编译期烘焙（plan §6.3）。

/// 招募标签位表（bit → 标签名）。
pub static RECRUIT_TAGS: &[&str] = &[
{chr(10).join(f'    "{t}",' for t in ALL)}
];

/// 单个干员的招募数据：名字、稀有度（1-6）、标签位掩码。
pub struct RawOp {{
    pub name: &'static str,
    pub tier: u8,
    pub mask: u32,
}}

/// 公开招募入池干员表（已过滤 isNotObtainable 与非干员条目）。
pub static RECRUIT_OPS: &[RawOp] = &[
{chr(10).join(lines)}
];
"""

open(OUT, "w").write(header)
print(f"baked {len(lines)} ops, {len(ALL)} tags → {OUT}")
