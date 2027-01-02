#!/usr/bin/env python3
"""离线构建端侧作战精简字典（ops_catalog.json.gz / stages_catalog.json.gz）。

为什么独立在 ml/training/ 离线运行而非手机端直接读原始 GameData：
- 原始 ArknightsGameData 四表合计 >48 MB，而端侧仅需决策相关数值、射程相对格点与紧凑地形；
- 离线预处理后打包为 schema_version=2 的紧凑 gzip JSON（合计 <250 KB），同时保留未来 V12 扩展钩子
  （sub_prof / dmg_channels / cc_flags / has_token）；
- 支持 `--verify-v11` 与训练期 45D 特征做全量逐技能一致性审计，防止 Sim-to-Real 数值分布漂移。
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path
from typing import Any

# ---- 分支静态先验（100% 基于游戏公开职业/分支机制，零外部模拟器代码依赖） ----
ARTS_BRANCHES = {
    "artsfghter",  # 术战者（星极/史尔特尔/慕斯）
    "artsprotector",  # 驭法铁卫（石棉/车尔尼）
    "ritualist",  # 巫役
    "primalcaster",  # 本源术师
    "primalguard",  # 本源近卫
    "alchemist",
}
HEAL_PURE_BRANCHES = {
    "physician",
    "ringhealer",
    "healer",
    "wandermedic",
    "chainhealer",
}
ANTI_AIR_MELEE_BRANCHES = {
    "lord",  # 领主（银灰/拉普兰德/棘刺/月见夜）
    "fighter",  # 斗士不能对空；领主、教官、冲锋手等按精确集合列出
    "librarian",
    "hookmaster",
    "trapper",
}
ANTI_AIR_MELEE_STRICT = {
    "lord",
    "hookmaster",
    "skywalker",
}
AOE_BRANCHES = {
    "centurion",  # 强攻手（煌/泡普卡/幽灵鲨）
    "reaper",  # 收割者
    "aoesniper",  # 炮手
    "artilleryman",
    "bombarder",  # 投掷手
    "splashcaster",  # 扩散术师（炎熔/天火）
    "chain",  # 链术师
    "blastcaster",  # 轰击术师（伊芙利特）
    "funnel",
    "phalanx",
    "ringhealer",
    "fortress",  # 要塞（号角）
    "crusher",
    "hammer",
    "pusher",
    "stalker",
}
UNHEALABLE_BRANCHES = {"musha", "unyield", "reaper"}
DP_GEN_BRANCHES = {"pioneer", "bearer", "tactician", "agent"}
FAST_REDEPLOY_BRANCHES = {"executor", "agent"}
SHIELD_BRANCHES = {"unyield", "artsprotector", "protector"}
NO_ATTACK_BRANCHES = {"bard", "incantationmedic"}

TAG_RE = re.compile(r"<[^>]*>")
BB_REF_RE = re.compile(r"\{([a-zA-Z0-9_@.\-]+)(?::([^}]*))?\}")


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def strip_tags(text: str | None) -> str:
    if not text:
        return ""
    return TAG_RE.sub("", str(text)).strip()


def is_playable_operator(char_id: str, char_obj: dict[str, Any]) -> bool:
    """过滤非可上场干员（召唤物、肉鸽/保全 NPC、不可获得模板）。"""
    if not char_id.startswith("char_"):
        return False
    # 排除集成战略临时 NPC (char_504..514) 与生息演算/保全 NPC (char_6xx)
    if re.match(r"^char_(50[4-9]|51[0-4]|6\d\d)_", char_id):
        return False
    if char_obj.get("isNotObtainable"):
        return False
    prof = char_obj.get("profession", "")
    if prof not in {
        "PIONEER",
        "WARRIOR",
        "TANK",
        "SNIPER",
        "CASTER",
        "MEDIC",
        "SUPPORT",
        "SPECIAL",
    }:
        return False
    if not char_obj.get("phases"):
        return False
    return True


def parse_rarity(raw: Any) -> int:
    if isinstance(raw, int):
        return raw + 1 if raw <= 5 else raw
    s = str(raw)
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else 3


def lerp_phase_stats(phase: dict[str, Any], target_level: int) -> dict[str, float]:
    """在官方属性关键帧间按目标等级精确线性插值（与客户端一致）。"""
    kfs = phase.get("attributesKeyFrames") or []
    if not kfs:
        return {}
    if len(kfs) == 1:
        return dict(kfs[0]["data"])
    lo = kfs[0]
    hi = kfs[-1]
    lv_lo = int(lo.get("level", 1))
    lv_hi = int(hi.get("level", 1))
    lv = max(lv_lo, min(lv_hi, target_level))
    t = 0.0 if lv_hi <= lv_lo else (lv - lv_lo) / float(lv_hi - lv_lo)
    d0 = lo["data"]
    d1 = hi["data"]
    out: dict[str, float] = {}
    for k in (
        "maxHp",
        "atk",
        "def",
        "magicResistance",
        "cost",
        "blockCnt",
        "baseAttackTime",
        "respawnTime",
        "tauntLevel",
    ):
        v0 = float(d0.get(k, 0.0))
        v1 = float(d1.get(k, v0))
        val = v0 + (v1 - v0) * t
        if k in ("maxHp", "atk", "def", "cost", "blockCnt", "respawnTime"):
            val = round(val)
        out[k] = val
    return out


def extract_favor_bonus(char_obj: dict[str, Any], trust: int = 50) -> dict[str, float]:
    kfs = char_obj.get("favorKeyFrames") or []
    if len(kfs) < 2:
        return {"maxHp": 0.0, "atk": 0.0, "def": 0.0, "magicResistance": 0.0}
    # 满信赖为 100（favorKeyFrames level=50 对应 100% 加成）
    ratio = clamp(trust / 100.0, 0.0, 1.0)
    d0 = kfs[0]["data"]
    d1 = kfs[-1]["data"]
    return {
        k: round(float(d0.get(k, 0.0)) + (float(d1.get(k, 0.0)) - float(d0.get(k, 0.0))) * ratio)
        for k in ("maxHp", "atk", "def", "magicResistance")
    }


def extract_ranges(range_table: dict[str, Any]) -> dict[str, list[list[int]]]:
    """将官方 range_table 转换为面向 RIGHT 的 `[dx, dy]` 格点表（`+dx` 向前，`+dy` 向上）。"""
    out: dict[str, list[list[int]]] = {}
    for rid, obj in range_table.items():
        grids = obj.get("grids") or []
        # 官方 range_table 中 col 为前向(+dx)，row 为侧向(+dy)
        pts = [[int(g.get("col", 0)), int(g.get("row", 0))] for g in grids]
        pts.sort(key=lambda p: (p[0], p[1]))
        out[rid] = pts
    return out


def extend_range_forward(base_pts: list[list[int]], extend: int) -> list[list[int]]:
    """展开 `ability_range_forward_extend` 为显式相对格点，彻底消除 Rust 侧硬编码回退偏差。"""
    if not base_pts or extend <= 0:
        return [list(p) for p in base_pts]
    pts = {(p[0], p[1]) for p in base_pts}
    by_row: dict[int, int] = {}
    for dx, dy in pts:
        by_row[dy] = max(by_row.get(dy, dx), dx)
    for dy, max_x in by_row.items():
        for step in range(1, extend + 1):
            pts.add((max_x + step, dy))
    return sorted([dx, dy] for dx, dy in pts)


def parse_blackboard(bb_list: list[dict[str, Any]] | None) -> dict[str, float]:
    bb: dict[str, float] = {}
    for item in bb_list or []:
        k = str(item.get("key", "")).lower()
        if not k:
            continue
        v = item.get("value", 0.0)
        try:
            bb[k] = float(v)
        except (TypeError, ValueError):
            pass
    return bb


def parse_format_hints(raw_desc: str) -> dict[str, set[str]]:
    """读取描述中的 `{key:0%}` 格式符，区分百分比加成与固定值。"""
    hints: dict[str, set[str]] = {}
    for m in BB_REF_RE.finditer(raw_desc or ""):
        k = m.group(1).lower().lstrip("-")
        fmt = m.group(2) or ""
        hints.setdefault(k, set()).add(fmt)
    return hints


def get_talent_desc_and_taunt(char_obj: dict[str, Any]) -> tuple[str, float, bool]:
    parts: list[str] = []
    taunt = 0.0
    has_shield = False
    for t_group in char_obj.get("talents") or []:
        cands = t_group.get("candidates") or []
        if not cands:
            continue
        last = cands[-1]
        desc = strip_tags(last.get("description"))
        if desc:
            parts.append(desc)
        bb = parse_blackboard(last.get("blackboard"))
        if "taunt_level" in bb:
            taunt += bb["taunt_level"]
        if any(w in desc for w in ("护盾", "锁血", "不死", "抵挡一次", "屏障")):
            has_shield = True
        if "更容易受到敌人攻击" in desc:
            taunt += 1.0
        elif "不容易成为敌人攻击的目标" in desc or "更不容易受到敌人攻击" in desc:
            taunt -= 1.0
    return " ".join(parts), taunt, has_shield


def infer_skill_entry(
    char_obj: dict[str, Any],
    skill_obj: dict[str, Any],
    base_range_pts: list[list[int]],
    ranges_map: dict[str, list[list[int]]],
    bat_base: float,
    talent_desc: str,
    talent_taunt: float,
    talent_shield: bool,
    skill_lv: int = 7,
) -> dict[str, Any]:
    """从官方 skill_table + character_table 自动提取精确的 V11 技能语义与 V12 扩展钩子。"""
    levels = skill_obj.get("levels") or []
    lv_idx = min(max(1, skill_lv), len(levels)) - 1 if levels else 0
    lv = levels[lv_idx] if levels else {}

    prof = char_obj.get("profession", "")
    branch = char_obj.get("subProfessionId", "")
    raw_desc = str(lv.get("description") or "")
    desc = strip_tags(raw_desc)
    trait_desc = ""
    if char_obj.get("description"):
        trait_desc = strip_tags(char_obj.get("description"))
    bb = parse_blackboard(lv.get("blackboard"))
    fmt_hints = parse_format_hints(raw_desc)

    sp_data = lv.get("spData") or {}
    sp_cost = max(0.0, float(sp_data.get("spCost", 0)))
    init_sp = max(0.0, float(sp_data.get("initSp", 0)))
    raw_sp_type = sp_data.get("spType", 1)
    # 官方枚举: 1/"INCREASE_WITH_TIME"=时间, 2/"INCREASE_WHEN_ATTACK"=受攻/攻击, 4/"INCREASE_WHEN_TAKEN_DAMAGE"=受击
    if raw_sp_type in (1, "INCREASE_WITH_TIME"):
        sp_type = 0
    elif raw_sp_type in (2, "INCREASE_WHEN_ATTACK"):
        sp_type = 1
    elif raw_sp_type in (4, "INCREASE_WHEN_TAKEN_DAMAGE"):
        sp_type = 2
    else:
        sp_type = 3  # passive/none

    raw_sk_type = lv.get("skillType", 0)
    # 官方枚举: 0/"PASSIVE", 1/"MANUAL", 2/"AUTO"
    is_manual = raw_sk_type in (1, "MANUAL")
    is_auto = raw_sk_type in (2, "AUTO")
    is_passive = not is_manual and not is_auto

    dur = float(lv.get("duration", 0.0))
    dur_type = lv.get("durationType", 0)
    is_ammo = (
        dur_type in (1, "AMMO")
        or "弹药" in desc
        or ("attack@trigger_time" in bb and "发" in desc)
    )
    can_stop = "可随时停止技能" in desc or "可以随时停止技能" in desc

    has_ramp_forever = any(k.endswith(".duration") and v == -1.0 for k, v in bb.items())
    desc_forever = bool(
        re.search(r"持续时间无限|无限持续|状态和初始状态间切换", desc)
    )
    is_forever = (not is_passive) and (not is_ammo) and (desc_forever or has_ramp_forever)

    # 职业/机制标记
    is_heal_pure = prof == "MEDIC" or branch in HEAL_PURE_BRANCHES
    is_no_attack = branch in NO_ATTACK_BRANCHES
    can_hit_air = (
        (not is_heal_pure)
        and (not is_no_attack)
        and (
            char_obj.get("position") == "RANGED"
            or branch in ANTI_AIR_MELEE_STRICT
            or "对空" in trait_desc
            or "空中" in desc
        )
    )

    is_base_arts = prof in ("CASTER", "SUPPORT") or branch in ARTS_BRANCHES
    makes_arts = bool(re.search(r"造成[^，。；]*法术伤害|造成[^，。；]*真实伤害|转为法术伤害|变为法术伤害|法术伤害的", desc))
    is_arts = is_base_arts or makes_arts

    is_aoe = (
        branch in AOE_BRANCHES
        or bb.get("max_target", 1.0) > 1.0
        or bb.get("attack@max_target", 1.0) > 1.0
        or bool(re.search(r"所有敌人|数名敌人|多名敌人|同时攻击|溅射|群体|周围所有|目标数\+", desc))
    )

    drops_block = (
        branch == "bearer"
        or bb.get("block_cnt", 0.0) < 0.0
        or "阻挡数变为0" in desc
        or "不再阻挡" in desc
    )
    adds_def_or_block = (
        bb.get("block_cnt", 0.0) > 0.0
        or (bb.get("def", 0.0) > 0.0 and branch not in ("hexer", "bard"))
        or bb.get("max_hp", 0.0) > 0.0
        or bool(re.search(r"防御力\+|阻挡数\+|生命上限\+|护盾|不死|锁血", desc))
    )
    has_heal = (
        is_heal_pure
        or branch == "guardian"
        or bb.get("heal_scale", 0.0) > 0.0
        or bb.get("attack@heal_scale", 0.0) > 0.0
        or bb.get("hp_recovery_per_sec", 0.0) > 0.0
        or bb.get("hp_recovery_per_sec_by_max_hp_ratio", 0.0) > 0.0
        or bool(re.search(r"恢复.*生命|治疗", desc))
    )
    strictly_unhealable = branch in UNHEALABLE_BRANCHES or "不成为治疗目标" in trait_desc
    self_sustain = (
        strictly_unhealable
        or bb.get("hp_recovery_per_sec", 0.0) > 0.0
        or bb.get("hp_recovery_per_sec_by_max_hp_ratio", 0.0) > 0.0
        or "每秒恢复" in desc
    )

    # 规避 B6.2：行商 (merchant) 的 bb.cost 是扣费，不是产费！
    has_cost_spend = branch == "merchant" or bool(re.search(r"消耗.*部署费用|扣除.*费用", desc))
    is_dp_gen = (not has_cost_spend) and (
        branch in ("bearer", "pioneer")
        or (bb.get("cost", 0.0) > 0.0 and ("部署费用" in desc or prof == "PIONEER"))
        or bool(re.search(r"回复.*部署费用|获得.*部署费用", desc))
    )

    # 规避 B6.1 & B6.2：精确区分 atk 增益（排除吟游/削弱辅助）与 base_attack_time 三义性
    raw_atk_scale = bb.get("atk_scale", bb.get("attack@atk_scale", 1.0))
    if raw_atk_scale <= 0.0:
        raw_atk_scale = 1.0
    is_buffer_or_debuffer = branch in ("bard", "hexer")
    raw_atk_pct = 0.0 if is_buffer_or_debuffer else max(0.0, bb.get("atk", 0.0))
    # 若 {atk} 不带 % 且值 > 10，说明是固定数值加成，按 ~500 基础攻击折算保守倍率
    if raw_atk_pct > 10.0 and all("%" not in f for f in fmt_hints.get("atk", set())):
        raw_atk_pct = clamp(raw_atk_pct / 600.0, 0.0, 2.0)
    atk_scale = max(1.0, raw_atk_scale * (1.0 + raw_atk_pct))

    hits = max(
        1.0,
        bb.get("times", bb.get("attack@times", bb.get("attack_times", 1.0))),
    )
    if hits > 8.0:
        # 避免把弹药总发数误当单次连击数
        hits = 1.0
    aspd_bonus = max(0.0, bb.get("attack_speed", 0.0))
    aspd_mul = 1.0 + aspd_bonus / 100.0

    # base_attack_time 三义性精准判定（flat 秒 / pct 百分比 / mul 倍率）
    bat_val = bb.get("base_attack_time", 0.0)
    bat_fmts = fmt_hints.get("base_attack_time", set())
    eff_bat = max(0.4, bat_base)
    if bat_val != 0.0:
        if any("%" in f for f in bat_fmts):
            eff_bat = eff_bat * max(0.2, 1.0 + bat_val)
        elif "攻击间隔缩短" in desc and 0.0 < bat_val < 1.0:
            # 若描述写“缩短”而值为正小数，可能是平减秒数
            eff_bat = max(0.15, eff_bat - bat_val)
        elif "攻击间隔增大" in desc and bat_val > 0.0:
            eff_bat = eff_bat + bat_val
        elif bat_val < 0.0:
            eff_bat = max(0.15, eff_bat + bat_val)
        elif 0.2 <= bat_val <= 1.5 and "倍" in desc:
            eff_bat = eff_bat * bat_val
    eff_bat = max(0.15, eff_bat)
    bat_speed_mul = clamp(max(0.4, bat_base) / eff_bat, 0.5, 2.5)
    dps_mult = clamp(atk_scale * hits * aspd_mul * bat_speed_mul, 1.0, 5.0)

    eff_sp_cost = max(1.0, sp_cost)
    if is_forever:
        uptime = 1.0
    elif dur > 0.0:
        uptime = dur / (dur + eff_sp_cost)
    else:
        uptime = 1.0 / (1.0 + eff_sp_cost * 0.25)

    # 规避 B6.3 & B6.4：精准判定技能射程变化并展开 forward extend 格点
    skill_range_all = bool(re.search(r"攻击范围扩大至整个战场|治疗范围扩大至整个战场|范围扩大至整个战场|攻击全图", desc))
    range_extend = int(max(0, round(bb.get("ability_range_forward_extend", 0.0))))
    if range_extend == 0 and re.search(r"攻击距离增加|攻击距离\+", desc):
        range_extend = 1
    sk_rid = lv.get("rangeId")
    # 只有当技能描述确实提到范围改变，或者 rangeId 与普攻不同且非纯溅射/光环召唤时，才当作攻击范围切换
    has_range_change_text = bool(re.search(r"攻击范围|治疗范围|射程|范围扩大|范围改变|范围缩小", desc))
    skill_range_id: str | None = None
    skill_range_offsets: list[list[int]] | None = None
    if not skill_range_all:
        if sk_rid and sk_rid in ranges_map and (has_range_change_text or not base_range_pts):
            skill_range_id = sk_rid
            sk_pts = ranges_map[sk_rid]
        elif range_extend > 0:
            sk_pts = extend_range_forward(base_range_pts, range_extend)
            skill_range_offsets = sk_pts
        else:
            sk_pts = base_range_pts
        range_expand = len(sk_pts) > len(base_range_pts) or range_extend > 0
    else:
        range_expand = True

    base_taunt = float(char_obj["phases"][-1]["attributesKeyFrames"][-1]["data"].get("tauntLevel", 0)) + talent_taunt
    has_shield = talent_shield or branch in ("unyield",) or bool(re.search(r"护盾|锁血|不死|屏障", desc))

    # V12 组合式机制原语（13 bit 紧凑掩码 v12_bits + 目标数 tc，与 Rust SquadSlotPreset 100% 同构）
    all_text = f"{trait_desc} {talent_desc} {desc}"
    text_no_self_stun = re.sub(r"自身[^。，；]*?晕眩|技能结束后[^。，；]*?晕眩|结束后[^。，；]*?晕眩", "", all_text)
    has_true_dmg = "真实伤害" in all_text
    has_elem_dmg = (
        branch in ("ritualist", "primcaster", "primguard", "primprotector")
        or bool(re.search(r"造成[^。；]*?(元素|凋亡|灼燃|神经|侵蚀)损伤|附带[^。；]*?(元素|凋亡|灼燃|神经|侵蚀)损伤|元素伤害", all_text))
    )
    has_stun = bool(re.search(r"晕眩|冻结|沉睡|浮空|战栗|寒冷", text_no_self_stun))
    has_slow_or_bind = (
        branch == "slower"
        or any(re.search(r"sluggish|bind", k) or ("move_speed" in k and v < 0.0) for k, v in bb.items())
        or bool(re.search(r"停顿|束缚|移动速度(降低|下降|减少)|减速|失重", all_text))
    )
    has_shift = (
        branch in ("pusher", "hookmaster")
        or bool(re.search(r"推开|拉向|拉近|拉拽|力度[^。；]*?(推|拉)|(小|中等|较大|大|极大)力度", all_text))
    )
    has_def_res_shred = (
        branch == "underminer"
        or bb.get("def", 0.0) <= -50.0
        or bb.get("magic_resistance", 0.0) <= -5.0
        or bool(
            re.search(
                r"(目标|敌人|敌军|敌方)[^。，；]*?(防御力|法术抗性)(-|降低|下降|减少)|防御力(降低|下降|减少)|无视[^。，；]*?防御|法术抗性(降低|下降|减少)|无视[^。，；]*?法术抗性|脆弱|受到的(物理|法术|所有)?伤害(提升|增加)",
                all_text,
            )
        )
    )
    has_ally_buff = (
        branch in ("bard", "blessing", "craftsman", "instructor", "counsellor")
        or bool(
            re.search(
                r"鼓舞|激励|(友方|我方|周围|范围内|所有|其他)(干员|单位|角色)[^。；]*?(攻击力|防御力|攻击速度|技力|最大生命|法术抗性|闪避|庇护|抵抗|屏障|提升|增加|回复\d*点?技力)|使[^。；]*?(友方|我方)[^。；]*?(攻击|防御|技力|攻速|攻击速度)",
                all_text,
            )
        )
    )
    has_stealth_or_camo = bool(re.search(r"迷彩|隐匿|反隐|显形", all_text))
    has_summon_or_token = (
        bool(char_obj.get("displayTokenDict"))
        or branch in ("summoner", "tactician", "traper", "craftsman")
        or bool(
            re.search(
                r"召唤物|可以使用[^。；]*?(召唤|装置|陷阱|替身|无人机|幻影|海嗣|流形|Mon3tr|战术装备|机械水獭|支援装置|鸟笼)|部署[^。；]*?(召唤|陷阱|装置|幻影|战术点)",
                all_text,
            )
        )
    )
    has_dodge_or_dmg_reduct = (
        any(re.search(r"dodge|damage_reduction|shelter", k) for k in bb.keys())
        or bool(re.search(r"闪避|庇护|受到的(物理|法术|所有)?伤害(降低|减少)|减伤|抵挡一次伤害", all_text))
    )
    has_res_revive_or_undying = (
        branch == "dollkeeper"
        or bool(
            re.search(
                r"替身|锁血|不死|生命值不低于|生命值(不会|最低)降到1以下|受到致命伤时|受到致命伤害时|复活|保留1点生命|阻挡致命伤害",
                all_text,
            )
        )
    )

    # 目标数 tc 估计（对应 obs_encoder_v12 [53..54]）
    cn_num_map = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8}
    tc = 1
    if branch in ("splashcaster", "aoesniper", "blastcaster", "bombarder", "phalanx", "stalker", "reaper"):
        tc = max(tc, 6)
    elif branch == "ringhealer":
        tc = max(tc, 3)
    elif branch in ("chain", "chainhealer"):
        tc = max(tc, 4)
    elif branch in ("centurion", "fighter") and "阻挡的所有敌人" in trait_desc:
        tc = max(tc, 3)
    bb_mt = int(round(max(
        bb.get("max_target", 0.0),
        bb.get("attack@max_target", 0.0),
        bb.get("target_cnt", 0.0),
        bb.get("attack@target_cnt", 0.0),
    )))
    if bb_mt > tc:
        tc = bb_mt
    if re.search(r"攻击范围内的?(所有|全部)敌人|范围内所有敌人|对周围所有敌人|群体(物理|法术|真实)?伤害|溅射|爆炸", desc):
        tc = max(tc, 6)
    m_sim = re.search(r"同时(攻击|治疗|锁定)([0-9一二两三四五六七八])名?个?", desc)
    if m_sim:
        v_raw = m_sim.group(2)
        tc = max(tc, int(v_raw) if v_raw.isdigit() else cn_num_map.get(v_raw, 1))
    m_ext = re.search(r"额外(攻击|治疗)([0-9一二两三四五六])名?个?", desc)
    if m_ext:
        v_raw = m_ext.group(2)
        tc = max(tc, 1 + (int(v_raw) if v_raw.isdigit() else cn_num_map.get(v_raw, 1)))
    tc = min(12, max(1, tc))
    is_multi_target = (tc >= 2) or is_aoe

    v12_bits = (
        ((1 << 0) if has_true_dmg else 0)
        | ((1 << 1) if has_elem_dmg else 0)
        | ((1 << 2) if has_stun else 0)
        | ((1 << 3) if has_slow_or_bind else 0)
        | ((1 << 4) if has_shift else 0)
        | ((1 << 5) if has_def_res_shred else 0)
        | ((1 << 6) if has_ally_buff else 0)
        | ((1 << 7) if has_stealth_or_camo else 0)
        | ((1 << 8) if is_multi_target else 0)
        | ((1 << 9) if skill_range_all else 0)
        | ((1 << 10) if has_summon_or_token else 0)
        | ((1 << 11) if has_dodge_or_dmg_reduct else 0)
        | ((1 << 12) if has_res_revive_or_undying else 0)
    )

    dmg_channels = [
        0 if (is_arts or is_heal_pure) else 1,  # phys
        1 if (is_arts and not has_true_dmg) else 0,  # arts
        1 if has_true_dmg else 0,  # true
        1 if has_elem_dmg else 0,  # elemental
    ]
    cc_flags = (
        (1 if has_stun else 0)
        | (2 if has_slow_or_bind else 0)
        | (4 if has_shift else 0)
        | (8 if has_def_res_shred else 0)
    )

    out: dict[str, Any] = {
        "sid": str(skill_obj.get("skillId", "")),
        "sp": round(sp_cost, 1),
        "isp": round(init_sp, 1),
        "dur": round(max(0.0, dur), 1),
        "man": is_manual,
        "auto": is_auto,
        "stop": can_stop,
        "fvr": is_forever,
        "ammo": is_ammo,
        "spt": sp_type,
        "dm": round(dps_mult, 3),
        "up": round(uptime, 4),
        "arts": is_arts,
        "aoe": is_aoe,
        "air": can_hit_air,
        "drp": drops_block,
        "def": adds_def_or_block,
        "dp": is_dp_gen,
        "heal": has_heal,
        "sus": self_sustain,
        "unh": strictly_unhealable,
        "tnt": round(base_taunt, 2),
        "shd": has_shield,
        "rexp": range_expand,
        "rall": skill_range_all,
        # V12 扩展字段
        "dmgc": dmg_channels,
        "cc": cc_flags,
        "v12": v12_bits,
        "tc": tc,
    }
    if skill_range_id:
        out["srid"] = skill_range_id
    elif skill_range_offsets is not None:
        out["sroff"] = skill_range_offsets
    return out


def compute_v11_45d_from_catalog(
    op: dict[str, Any],
    phase_idx: int,
    skill_idx: int,
    ranges_map: dict[str, list[list[int]]],
) -> list[float]:
    """与 `core/src/combat/stage.rs::SquadSlotPreset::to_v11_static_feats` 100% 同构的 45D 编码器。"""
    phases = op["phases"]
    ph = phases[min(phase_idx, len(phases) - 1)]
    cost, max_hp, atk, df, res, blk, bat, respawn, rid = ph
    sk = op["skills"][min(skill_idx, len(op["skills"]) - 1)] if op["skills"] else {}

    pts = ranges_map.get(rid) or [[0, 0]]
    max_dx = max(0, max(p[0] for p in pts))
    min_dx = min(p[0] for p in pts)
    min_dy = min(p[1] for p in pts)
    max_dy = max(p[1] for p in pts)
    range_len = max(1, len(pts))

    bat_c = max(0.4, float(bat))
    dps_norm = clamp((float(atk) / bat_c) / 1000.0, 0.0, 2.5)
    pos = op["pos"]
    is_melee = pos in ("MELEE", "ALL")
    is_ranged = pos in ("RANGED", "ALL")
    is_heal_pure = op["prof"] == "MEDIC" or op["sub_prof"] in HEAL_PURE_BRANCHES
    is_vanguard = op["prof"] == "PIONEER"
    is_fast_redeploy = float(respawn) <= 25.0

    s_all = bool(sk.get("rall", False))
    sk_pts = None
    if sk.get("srid") and sk["srid"] in ranges_map:
        sk_pts = ranges_map[sk["srid"]]
    elif sk.get("sroff"):
        sk_pts = sk["sroff"]

    if s_all:
        range_delta_norm = 2.0
    elif sk_pts:
        range_delta_norm = clamp((len(sk_pts) - len(pts)) / 12.0, -1.0, 2.0)
    elif sk.get("rexp", False):
        range_delta_norm = 1.0 / 12.0
    else:
        range_delta_norm = 0.0
    range_shrink = 1.0 if ((not s_all) and sk_pts is not None and len(sk_pts) < len(pts)) else 0.0

    sp_cost = float(sk.get("sp", 0.0))
    init_sp = float(sk.get("isp", 0.0))
    dur = float(sk.get("dur", 0.0))
    is_forever = bool(sk.get("fvr", False))
    is_manual = bool(sk.get("man", False))
    is_auto = bool(sk.get("auto", False))
    spt = int(sk.get("spt", 0))

    return [
        clamp(cost / 35.0, 0.0, 2.0),
        1.0 if is_melee else 0.0,
        1.0 if is_ranged else 0.0,
        1.0 if sk.get("arts", False) else 0.0,
        1.0 if is_heal_pure else 0.0,
        1.0 if is_vanguard else 0.0,
        1.0 if is_fast_redeploy else 0.0,
        clamp(blk / 3.0, 0.0, 2.0),
        clamp(atk / 1000.0, 0.0, 3.0),
        clamp(df / 1000.0, 0.0, 3.0),
        clamp(res / 50.0, 0.0, 2.0),
        min(1.5, range_len / 12.0),
        1.0 if is_manual else 0.0,
        1.0 if sk.get("stop", False) else 0.0,
        clamp(max_hp / 4000.0, 0.0, 2.5),
        dps_norm,
        1.0 if sk.get("air", False) else 0.0,
        1.0 if sk.get("aoe", False) else 0.0,
        1.0 if sk.get("drp", False) else 0.0,
        1.0 if sk.get("heal", False) else 0.0,
        1.0 if sk.get("sus", False) else 0.0,
        1.0 if sk.get("dp", False) else 0.0,
        clamp(float(sk.get("dm", 1.0)), 1.0, 5.0) / 5.0,
        clamp(float(sk.get("up", 0.0)), 0.0, 1.0),
        min(1.5, max_dx / 5.0),
        1.0 if sk.get("rexp", False) else 0.0,
        clamp(sp_cost / 50.0, 0.0, 2.0),
        clamp(init_sp / max(1.0, sp_cost), 0.0, 1.0),
        1.5 if is_forever else clamp(max(0.0, dur) / 40.0, 0.0, 2.0),
        1.0 if is_forever else 0.0,
        1.0 if is_auto else 0.0,
        1.0 if (not is_manual and not is_auto) else 0.0,
        1.0 if spt == 0 else 0.0,
        1.0 if spt == 1 else 0.0,
        1.0 if spt == 2 else 0.0,
        1.0 if sk.get("ammo", False) else 0.0,
        range_delta_norm,
        1.0 if sk.get("def", False) else 0.0,
        clamp(max(0, max_dy - min_dy) / 5.0, 0.0, 1.5),
        clamp(max(0, -min_dx) / 3.0, 0.0, 1.5),
        1.0 if (max_dx >= 3 and (max_dy - min_dy) <= 0) else 0.0,
        range_shrink,
        1.0 if sk.get("unh", False) else 0.0,
        clamp((float(sk.get("tnt", 0.0)) + 1.0) / 3.0, 0.0, 1.0),
        1.0 if sk.get("shd", False) else 0.0,
    ]


def build_ops_catalog(
    char_table: dict[str, Any],
    skill_table: dict[str, Any],
    range_table: dict[str, Any],
    v11_ref_path: Path | None = None,
) -> dict[str, Any]:
    ranges_map = extract_ranges(range_table)
    used_ranges: set[str] = set()
    ops_out: list[dict[str, Any]] = []

    # 仅在离线校验阶段对比 V11 参考文件，不把任何训练私有字段写进生产字典
    v11_default_skill: dict[str, int] = {}
    if v11_ref_path and v11_ref_path.exists():
        ref = json.loads(v11_ref_path.read_text(encoding="utf-8"))
        for o in ref.get("operators") or []:
            v11_default_skill[o["id"]] = int(o.get("default_skill", 0))

    for char_id in sorted(char_table.keys()):
        ch = char_table[char_id]
        if not is_playable_operator(char_id, ch):
            continue
        rarity = parse_rarity(ch.get("rarity", 3))
        favor = extract_favor_bonus(ch, trust=50)
        talent_desc, talent_taunt, talent_shield = get_talent_desc_and_taunt(ch)

        phases_compact: list[list[Any]] = []
        raw_phases = ch.get("phases") or []
        for p_idx, ph in enumerate(raw_phases):
            max_lv = int(ph.get("maxLevel", 30))
            # E0 取 Lv20(低星实战典型), E1 取 min(max,50), E2 取 min(max,30) 与训练统一基线对齐
            if p_idx == 0:
                target_lv = min(max_lv, 25)
            elif p_idx == 1:
                target_lv = min(max_lv, 50)
            else:
                target_lv = min(max_lv, 30)
            st = lerp_phase_stats(ph, target_lv)
            # E1/E2 叠加 50% 信赖加成（与训练 E2-30 trust=50 对齐）；E0 不加信赖贴合新手号
            f_mul = 0.0 if p_idx == 0 else 1.0
            rid = str(ph.get("rangeId") or "")
            if rid in ranges_map:
                used_ranges.add(rid)
            phases_compact.append(
                [
                    int(st.get("cost", 10)),
                    int(st.get("maxHp", 1500) + favor["maxHp"] * f_mul),
                    int(st.get("atk", 400) + favor["atk"] * f_mul),
                    int(st.get("def", 150) + favor["def"] * f_mul),
                    int(st.get("magicResistance", 0) + favor["magicResistance"] * f_mul),
                    int(st.get("blockCnt", 1)),
                    round(float(st.get("baseAttackTime", 1.2)), 3),
                    int(st.get("respawnTime", 70)),
                    rid,
                ]
            )

        top_rid = phases_compact[-1][8]
        base_range_pts = ranges_map.get(top_rid, [[0, 0]])
        top_bat = float(phases_compact[-1][6])

        skills_compact: list[dict[str, Any]] = []
        for sk_slot in (ch.get("skills") or [])[:3]:
            sid = sk_slot.get("skillId")
            if not sid or sid not in skill_table:
                continue
            sk_entry = infer_skill_entry(
                ch,
                skill_table[sid],
                base_range_pts,
                ranges_map,
                top_bat,
                talent_desc,
                talent_taunt,
                talent_shield,
                skill_lv=7,
            )
            if "srid" in sk_entry and sk_entry["srid"] in ranges_map:
                used_ranges.add(sk_entry["srid"])
            skills_compact.append(sk_entry)

        # 1★/2★ 无技能干员补一条被动占位，保证结构统一
        if not skills_compact:
            prof = ch.get("profession", "")
            branch = ch.get("subProfessionId", "")
            is_heal_pure = prof == "MEDIC" or branch in HEAL_PURE_BRANCHES
            skills_compact.append(
                {
                    "sid": "",
                    "sp": 0.0,
                    "isp": 0.0,
                    "dur": 0.0,
                    "man": False,
                    "auto": False,
                    "stop": False,
                    "fvr": False,
                    "ammo": False,
                    "spt": 3,
                    "dm": 1.0,
                    "up": 0.0,
                    "arts": prof in ("CASTER", "SUPPORT") or branch in ARTS_BRANCHES,
                    "aoe": branch in AOE_BRANCHES,
                    "air": (not is_heal_pure) and ch.get("position") == "RANGED",
                    "drp": False,
                    "def": False,
                    "dp": branch in ("pioneer", "bearer"),
                    "heal": is_heal_pure,
                    "sus": branch in UNHEALABLE_BRANCHES,
                    "unh": branch in UNHEALABLE_BRANCHES,
                    "tnt": round(talent_taunt, 2),
                    "shd": talent_shield,
                    "rexp": False,
                    "rall": False,
                    "dmgc": [0 if (prof in ("CASTER", "SUPPORT") or is_heal_pure) else 1, 1 if prof in ("CASTER", "SUPPORT") else 0, 0, 0],
                    "cc": 0,
                    "v12": (1 << 8) if (branch in AOE_BRANCHES) else 0,
                    "tc": 6 if (branch in AOE_BRANCHES) else 1,
                }
            )

        n_sk = len(skills_compact)
        def_sk = v11_default_skill.get(char_id, max(0, n_sk - 1))
        def_sk = min(def_sk, n_sk - 1)

        ops_out.append(
            {
                "id": char_id,
                "name": str(ch.get("name", "")),
                "rarity": rarity,
                "prof": str(ch.get("profession", "")),
                "sub_prof": str(ch.get("subProfessionId", "")),
                "pos": str(ch.get("position", "MELEE")),
                "def_sk": def_sk,
                "has_tok": bool(ch.get("displayTokenDict")),
                "phases": phases_compact,
                "skills": skills_compact,
            }
        )

    compact_ranges = {rid: ranges_map[rid] for rid in sorted(used_ranges) if rid in ranges_map}
    return {
        "schema_version": 2,
        "total_ops": len(ops_out),
        "ranges": compact_ranges,
        "operators": ops_out,
    }


def encode_tile_char(tile: dict[str, Any]) -> str:
    """将单个 Arknights-Tile-Pos 地块编码为 1 个紧凑 ASCII 字符，压缩体积 50×。"""
    key = str(tile.get("tileKey", "tile_forbidden"))
    h = int(tile.get("heightType", 1))
    b = int(tile.get("buildableType", 0))  # 0=none, 1=melee, 2=ranged, 3=all
    is_start = bool(tile.get("isStart", False)) or key == "tile_start"
    is_end = bool(tile.get("isEnd", False)) or key == "tile_end"

    if key == "tile_flystart":
        return "Y"
    if is_end:
        return "E"
    if is_start:
        return "S"
    if h >= 1:
        if b == 2:
            return "W"  # wall ranged
        if b == 3:
            return "B"  # high all
        if b == 1:
            return "M"  # high melee
        if key == "tile_wall":
            return "H"  # wall non-buildable
        return "F"  # forbidden
    else:
        if b == 1:
            return "R"  # road melee
        if b == 3:
            return "A"  # road all
        if b == 2:
            return "G"  # low ranged
        if key in ("tile_hole", "tile_empty", "tile_deepsea", "tile_deepwater"):
            return "X"  # hole/forbidden ground
        return "L"  # floor walkable non-buildable


def stage_priority(level_id: str, stage_id: str) -> int:
    """同一 stage_code 多条目去重优先级（越大越优先）。"""
    lid = level_id.lower()
    if lid.startswith("obt/main/"):
        return 100
    if lid.startswith("obt/weekly/"):
        return 90
    if lid.startswith("obt/campaign/"):
        return 80
    if lid.startswith("obt/training/"):
        return 70
    if "activities/" in lid:
        return 50
    return 10


def build_stages_catalog(
    tile_pos_list: list[dict[str, Any]],
    stage_table: dict[str, Any],
    extracted_stages: dict[str, Any] | None = None,
    route_intel: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """合并 Arknights-Tile-Pos 3D 相机、可选关卡数值先验与 V13 稀疏路线情报，产出紧凑 stages_catalog.json.gz。"""
    st_map = stage_table.get("stages") or {}
    # 预索引 extracted_stages（按 stageId 与 code）
    ex_by_sid: dict[str, dict[str, Any]] = {}
    if extracted_stages:
        for sid, obj in extracted_stages.items():
            ex_by_sid[sid] = obj

    best_by_code: dict[str, tuple[int, dict[str, Any]]] = {}
    skipped_oversize = 0
    skipped_hard = 0
    route_intel_matched = 0

    for item in tile_pos_list:
        sid = str(item.get("stageId") or "")
        code = str(item.get("code") or "").strip().upper()
        lid = str(item.get("levelId") or "")
        if not code or not lid or "#f#" in sid:
            skipped_hard += 1
            continue
        rows = int(item.get("height", 0))
        cols = int(item.get("width", 0))
        if rows <= 0 or cols <= 0 or rows > 10 or cols > 14:
            skipped_oversize += 1
            continue

        view_pair = item.get("view")
        has_camera = (
            isinstance(view_pair, list)
            and len(view_pair) >= 2
            and isinstance(view_pair[0], list)
            and len(view_pair[0]) == 3
            and isinstance(view_pair[1], list)
            and len(view_pair[1]) == 3
        )
        if not has_camera:
            continue

        tiles_td = item.get("tiles") or []
        if len(tiles_td) != rows:
            continue
        # 转换为 V11 原生 bottom_up 行序（r=0 视觉底行）
        packed_rows: list[str] = []
        valid_grid = True
        for bu_r in range(rows):
            td_r = rows - 1 - bu_r
            row_cells = tiles_td[td_r]
            if len(row_cells) != cols:
                valid_grid = False
                break
            packed_rows.append("".join(encode_tile_char(c) for c in row_cells))
        if not valid_grid:
            continue

        # 读取关卡选项（优先 extracted_stages，其次合理默认）
        init_dp = 10.0
        dp_rate = 1.0
        deploy_limit = 8
        life_points = 3
        preview: list[float] | None = None
        avg_def: float | None = None
        avg_res: float | None = None

        # 统计地形特征（供 V12 16D stage_preview [8..15]）
        n_melee_tiles = 0
        n_ranged_tiles = 0
        has_hazard_tile = 0.0
        for row_cells in tiles_td:
            for cell in row_cells:
                bt = int(cell.get("buildableType", 0))
                if bt in (1, 3):
                    n_melee_tiles += 1
                if bt in (2, 3):
                    n_ranged_tiles += 1
                tk = str(cell.get("tileKey", ""))
                if re.search(r"infection|volcano|icestr|poison|lava|fire|burn|toxic|hazard|acid|gas", tk, re.I):
                    has_hazard_tile = 1.0

        ex_obj = ex_by_sid.get(sid)
        if ex_obj:
            lvl_obj = ex_obj.get("level") or {}
            opts = lvl_obj.get("options") or {}
            init_dp = float(opts.get("initialCost", 10.0))
            cit = float(opts.get("costIncreaseTime", 1.0))
            dp_rate = round(1.0 / max(0.25, cit), 3)
            deploy_limit = int(opts.get("characterLimit", 8))
            life_points = int(opts.get("maxLifePoint", 3))
            enemies = ex_obj.get("enemies") or {}
            # 优先按真实波次刷怪数加权，与 obs_encoder_v12.mjs 100% 同构
            spawn_counts: dict[str, int] = {}
            for wave in lvl_obj.get("waves") or []:
                for frag in wave.get("fragments") or []:
                    for act in frag.get("actions") or []:
                        if act.get("type") == "SPAWN" and act.get("key"):
                            k = str(act["key"])
                            spawn_counts[k] = spawn_counts.get(k, 0) + int(act.get("count", 1))
            if isinstance(enemies, dict) and enemies:
                total_e = 0
                air_e = 0
                hi_def_e = 0
                hi_res_e = 0
                elite_boss_e = 0
                ranged_e = 0
                sum_def = 0.0
                sum_res = 0.0
                for ek, e in enemies.items():
                    cnt = spawn_counts.get(ek, 1) if spawn_counts else 1
                    attrs = e.get("attributes") or e
                    df_val = float(attrs.get("def", 200.0))
                    rs_val = float(attrs.get("magicResistance", attrs.get("res", 0.0)))
                    total_e += cnt
                    sum_def += df_val * cnt
                    sum_res += rs_val * cnt
                    if e.get("motion") == "FLY" or e.get("applyWay") == "FLY":
                        air_e += cnt
                    if df_val >= 500.0:
                        hi_def_e += cnt
                    if rs_val >= 30.0:
                        hi_res_e += cnt
                    if e.get("levelType") in ("ELITE", "BOSS", 1, 2):
                        elite_boss_e += cnt
                    if e.get("applyWay") in ("RANGED", "ALL"):
                        ranged_e += cnt
                denom_e = max(1, total_e)
                avg_def = round(clamp((sum_def / denom_e) / 1000.0, 0.0, 2.0), 3)
                avg_res = round(clamp((sum_res / denom_e) / 100.0, 0.0, 1.0), 3)
                preview = [
                    round(clamp(total_e / 80.0, 0.0, 2.0), 3),
                    round(clamp(air_e / denom_e, 0.0, 2.0), 3),
                    round(clamp(hi_def_e / denom_e, 0.0, 2.0), 3),
                    round(clamp(hi_res_e / denom_e, 0.0, 2.0), 3),
                    round(clamp(elite_boss_e / denom_e, 0.0, 2.0), 3),
                    round(clamp(life_points / 20.0, 0.0, 2.0), 3),
                    round(clamp(dp_rate, 0.0, 2.0), 3),
                    round(clamp((rows * cols) / 140.0, 0.0, 2.0), 3),
                    round(clamp(n_melee_tiles / 40.0, 0.0, 1.0), 3),
                    round(clamp(n_ranged_tiles / 30.0, 0.0, 1.0), 3),
                    round(n_ranged_tiles / max(1, n_melee_tiles + n_ranged_tiles), 3),
                    round(clamp(ranged_e / denom_e, 0.0, 1.0), 3),
                    round(clamp(init_dp / 30.0, 0.0, 1.0), 3),
                    round(clamp(dp_rate / 2.0, 0.0, 1.0), 3),
                    has_hazard_tile,
                    round(clamp(deploy_limit / 12.0, 0.0, 1.0), 3),
                ]

        # 从 stage_table 获取关卡名用于 UI 展示
        st_name = str(item.get("name") or (st_map.get(sid) or {}).get("name") or "")
        prio = stage_priority(lid, sid) + (20 if ex_obj else 0)
        entry: dict[str, Any] = {
            "sid": sid,
            "name": st_name,
            "r": rows,
            "c": cols,
            "v": [round(float(x), 6) for x in view_pair[0]],
            "vs": [round(float(x), 6) for x in view_pair[1]],
            "cam": True,
            "dp": round(init_dp, 1),
            "dpr": dp_rate,
            "lim": deploy_limit,
            "lp": life_points,
            "g": "".join(packed_rows),
        }
        if preview is not None:
            entry["prv"] = preview
            entry["def"] = avg_def
            entry["res"] = avg_res

        if route_intel and sid in route_intel:
            raw_ri = route_intel[sid]
            if isinstance(raw_ri, list) and raw_ri:
                cleaned_ri: list[list[int]] = []
                for rec in raw_ri:
                    if isinstance(rec, list) and len(rec) >= 7:
                        p_idx = int(rec[0])
                        r_p, c_p = divmod(p_idx, 14)
                        if 0 <= r_p < rows and 0 <= c_p < cols:
                            vals = [max(0, min(65535, int(rec[j]))) for j in range(1, 7)]
                            if any(vals):
                                cleaned_ri.append([p_idx, *vals])
                if cleaned_ri:
                    entry["ri"] = cleaned_ri

        prev_best = best_by_code.get(code)
        if prev_best is None or prio > prev_best[0]:
            best_by_code[code] = (prio, entry)

    stages_out = {k: best_by_code[k][1] for k in sorted(best_by_code.keys())}
    route_intel_matched = sum(1 for v in stages_out.values() if "ri" in v)
    return {
        "schema_version": 2,
        "total_stages": len(stages_out),
        "route_intel_stages": route_intel_matched,
        "skipped_oversize": skipped_oversize,
        "skipped_hard": skipped_hard,
        "tile_legend": {
            "F": [1, "none", "tile_forbidden"],
            "W": [1, "ranged", "tile_wall"],
            "H": [1, "none", "tile_wall"],
            "M": [1, "melee", "tile_wall"],
            "B": [1, "all", "tile_wall"],
            "R": [0, "melee", "tile_road"],
            "A": [0, "all", "tile_road"],
            "G": [0, "ranged", "tile_road"],
            "L": [0, "none", "tile_floor"],
            "S": [0, "none", "tile_start"],
            "E": [0, "none", "tile_end"],
            "Y": [1, "none", "tile_flystart"],
            "X": [0, "none", "tile_hole"],
        },
        "stages": stages_out,
    }


def verify_against_v11(catalog: dict[str, Any], v11_ref_path: Path) -> None:
    """强制离线对齐校验：核对净室提取的 45D 与训练期 ops_skills_v11.json 逐维误差。"""
    ref = json.loads(v11_ref_path.read_text(encoding="utf-8"))
    by_id = {o["id"]: o for o in catalog["operators"]}
    ranges_map = catalog["ranges"]

    per_dim_abs: list[list[float]] = [[] for _ in range(45)]
    matched_ops = 0
    matched_skills = 0
    worst: list[tuple[float, str, int, int, float, float]] = []

    for ro in ref["operators"]:
        oid = ro["id"]
        if oid not in by_id:
            continue
        matched_ops += 1
        co = by_id[oid]
        # 训练 ops_skills_v11 使用 E2-30 基线（即最高精英阶段）
        top_phase = len(co["phases"]) - 1
        n_sk = min(len(co["skills"]), len(ro["op_static_by_skill"]))
        mask = ro.get("skill_mask") or [1, 1, 1]
        for s_idx in range(n_sk):
            if s_idx < len(mask) and not mask[s_idx]:
                continue
            ref_v = ro["op_static_by_skill"][s_idx]
            got_v = compute_v11_45d_from_catalog(co, top_phase, s_idx, ranges_map)
            matched_skills += 1
            for d in range(45):
                err = abs(got_v[d] - float(ref_v[d]))
                per_dim_abs[d].append(err)
                if err > 0.15:
                    worst.append((err, oid, s_idx, d, got_v[d], float(ref_v[d])))

    print(f"[verify-v11] matched_ops={matched_ops}/{len(ref['operators'])}, matched_skills={matched_skills}")
    dim_means = [sum(xs) / max(1, len(xs)) for xs in per_dim_abs]
    overall_mae = sum(dim_means) / 45.0
    print(f"[verify-v11] overall 45D MAE = {overall_mae:.4f}")
    noisy_dims = [(d, dim_means[d], max(per_dim_abs[d], default=0.0)) for d in range(45) if dim_means[d] > 0.03]
    noisy_dims.sort(key=lambda x: -x[1])
    if noisy_dims:
        print("[verify-v11] top dims with MAE > 0.03:")
        for d, m, mx in noisy_dims[:12]:
            print(f"  dim[{d:2d}]: mae={m:.4f}, max={mx:.4f}")
    else:
        print("[verify-v11] ALL 45 dims have MAE <= 0.03!")
    worst.sort(key=lambda x: -x[0])
    if worst:
        print(f"[verify-v11] sample outliers (>0.15, total={len(worst)}):")
        for err, oid, s_idx, d, gv, rv in worst[:10]:
            print(f"  {oid} S{s_idx+1} dim[{d:2d}]: got={gv:.3f} vs ref={rv:.3f} (err={err:.3f})")


def write_gz_json(path: Path, payload: dict[str, Any]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as raw_fp:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=raw_fp, mtime=0) as f:
            f.write(raw)
    return path.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean-room compact ops & stages catalogs for Mower Combat AI")
    ap.add_argument("--gamedata-dir", type=Path, required=True, help="Directory with character_table.json, skill_table.json, range_table.json, stage_table.json")
    ap.add_argument("--tile-pos", type=Path, required=True, help="Path to Arknights-Tile-Pos levels.json")
    ap.add_argument("--stage-stats", type=Path, default=None, help="Optional extracted stage stats JSON for preview/def/res")
    ap.add_argument("--route-intel-json", type=Path, default=None, help="Optional V13 sparse route_intel JSON (stageId -> [[p_idx, c0..c5], ...])")
    ap.add_argument("--verify-v11", type=Path, default=None, help="Optional ops_skills_v11.json for 45D parity audit")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory (e.g. android/app/src/main/assets/combat/gamedata)")
    args = ap.parse_args()

    char_table = json.loads((args.gamedata_dir / "character_table.json").read_text(encoding="utf-8"))
    skill_table = json.loads((args.gamedata_dir / "skill_table.json").read_text(encoding="utf-8"))
    range_table = json.loads((args.gamedata_dir / "range_table.json").read_text(encoding="utf-8"))
    stage_table = json.loads((args.gamedata_dir / "stage_table.json").read_text(encoding="utf-8"))
    tile_pos_list = json.loads(args.tile_pos.read_text(encoding="utf-8"))
    ex_stages = json.loads(args.stage_stats.read_text(encoding="utf-8")) if args.stage_stats and args.stage_stats.exists() else None
    route_intel = (
        json.loads(args.route_intel_json.read_text(encoding="utf-8"))
        if args.route_intel_json and args.route_intel_json.exists()
        else None
    )

    ops_cat = build_ops_catalog(char_table, skill_table, range_table, v11_ref_path=args.verify_v11)
    stages_cat = build_stages_catalog(
        tile_pos_list,
        stage_table,
        extracted_stages=ex_stages,
        route_intel=route_intel,
    )

    ops_sz = write_gz_json(args.out_dir / "ops_catalog.json.gz", ops_cat)
    stg_sz = write_gz_json(args.out_dir / "stages_catalog.json.gz", stages_cat)
    print(f"Built ops_catalog.json.gz: {ops_cat['total_ops']} ops, {len(ops_cat['ranges'])} ranges, {ops_sz/1024:.1f} KB")
    print(
        f"Built stages_catalog.json.gz: {stages_cat['total_stages']} stages "
        f"(route_intel={stages_cat.get('route_intel_stages', 0)}, "
        f"skipped oversize={stages_cat['skipped_oversize']}, hard/no-level={stages_cat['skipped_hard']}), {stg_sz/1024:.1f} KB"
    )

    if args.verify_v11:
        verify_against_v11(ops_cat, args.verify_v11)


if __name__ == "__main__":
    main()
