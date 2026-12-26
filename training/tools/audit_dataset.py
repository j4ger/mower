#!/usr/bin/env python3
"""数据集质量审计与无损清洗工具（针对 training/data/arknights_data/data.jsonl）。

为什么单独做审计脚本：
- 采集器无独立状态文件、靠扫描 data.jsonl 断点续传，跨会话偶发 id 碰撞或 noop 假翻转；
- 训练前必须保证：0 重复 id、0 重复 img_before、0 缺失图片、混合语义状态已拆分、
  并显式暴露单比例伪相关（如仅在 4x3 出现的高危页）与长尾类分布。

用法：
  python training/tools/audit_dataset.py --check
  python training/tools/audit_dataset.py --fix
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "arknights_data"
JSONL_PATH = DATA_ROOT / "data.jsonl"

# 人工逐帧视觉确认的混合状态拆分与脏标签修正映射（以 img_before 唯一路径为键）
VISUAL_STATE_FIXES: dict[str, str] = {
    # --- v1.0 初次审计：混合状态拆分 ---
    # sanity_refill_popup 拆分为药剂页（安全）与源石页（高危）
    "frames/21x9/000298.png": "sanity_refill_potion",
    "frames/4x3/000379.png": "sanity_refill_potion",
    "frames/4x3/000380.png": "danger_sanity_refill_originium",
    # danger_settings 拆分为账户红线页与游戏设置页（均保留 danger_ 前缀禁点）
    "frames/4x3/000376.png": "danger_settings_account",
    "frames/4x3/000378.png": "danger_settings_game",
    # ep 43 L440 视觉确认为关卡掉落列表弹窗（非单体物品详情）
    "frames/21x9/000281.png": "stage_drops_popup",
    # --- v1.1 全量 LOEO k-NN + 离群扫描逐帧肉眼复核修正（27 条） ---
    # P0 安全级：ep 26 中误标为 event_hub/terminal/stage_map 的真实组合包及 ¥6/¥18 购买弹窗
    # 购买礼包二级弹窗合并入 danger_mall_packs，保持多比例高危约束并确保双头拦截
    "frames/21x9/000140.png": "danger_mall_packs",
    "frames/21x9/000141.png": "danger_mall_packs",
    "frames/21x9/000142.png": "danger_mall_packs",
    "frames/21x9/000143.png": "danger_mall_packs",
    "frames/21x9/000144.png": "danger_mall_packs",
    # 隐藏在 home/stage_map 中的 5 帧罗德岛过渡加载页
    "frames/21x9/000250.png": "loading",
    "frames/21x9/000272.png": "loading",
    "frames/21x9/000309.png": "loading",
    "frames/21x9/000367.png": "loading",
    "frames/4x3/000188.png": "loading",
    # 其余 17 条采集阶段错位/过场误标
    "frames/21x9/000138.png": "terminal_side_story",
    "frames/21x9/000139.png": "home",
    "frames/21x9/000273.png": "stage_map",
    "frames/21x9/000276.png": "event_hub",
    "frames/21x9/000310.png": "stage_map",
    "frames/21x9/000369.png": "reward_popup",
    "frames/16x9/000165.png": "base_room_assign",
    "frames/20x9_hole/000113.png": "stage_detail",
    "frames/4x3/000172.png": "battle_running",
    "frames/4x3/000173.png": "battle_proxy_mistake_dialog",
    "frames/4x3/000189.png": "stage_map",
    "frames/4x3/000191.png": "terminal_resources",
    "frames/4x3/000192.png": "terminal_resources",
    "frames/4x3/000210.png": "stage_detail",
    "frames/4x3/000211.png": "stage_map",
    "frames/4x3/000221.png": "dialog_confirm",
    "frames/4x3/000237.png": "home_theme_select",
}

# 旧混合状态名（用于检查 expected_next / actual_next 幽灵引用）
DEPRECATED_STATES: set[str] = {
    "sanity_refill_popup",
    "danger_settings",
    "item_detail_popup",
}

# ep 43 中点击未关闭弹窗导致连续 phash_diff==0 却伪翻转 state 的 5 条脏记录
STUCK_NOOP_IMGS_TO_DROP: set[str] = {
    "frames/21x9/000282.png",
    "frames/21x9/000283.png",
    "frames/21x9/000284.png",
    "frames/21x9/000285.png",
    "frames/21x9/000286.png",
}


def load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(rows: list[dict]) -> dict:
    id_counts = Counter(r["id"] for r in rows)
    dup_ids = {k: v for k, v in id_counts.items() if v > 1}

    ib_counts = Counter(r["img_before"] for r in rows)
    dup_ib = {k: v for k, v in ib_counts.items() if v > 1}

    missing_files: list[str] = []
    referenced_files: set[str] = set()
    for r in rows:
        for key in ("img_before", "img_after"):
            rel = r.get(key)
            if rel:
                referenced_files.add(rel)
                if not (DATA_ROOT / rel).exists():
                    missing_files.append(rel)

    all_pngs = {
        str(p.relative_to(DATA_ROOT))
        for p in (DATA_ROOT / "frames").rglob("*.png")
    }
    orphan_pngs = sorted(all_pngs - referenced_files)

    # 检测连续 phash_diff==0 && outcome==noop 但 state 发生跳变的伪翻转段
    stuck_flips: list[tuple[int, str, str, str]] = []
    for i in range(1, len(rows)):
        prev, cur = rows[i - 1], rows[i]
        if (
            cur["ep"] == prev["ep"]
            and cur["phash_diff"] == 0
            and cur["outcome"] == "noop"
            and prev["phash_diff"] == 0
            and prev["outcome"] == "noop"
            and cur["state"] != prev["state"]
        ):
            stuck_flips.append((i + 1, cur["id"], prev["state"], cur["state"]))

    # 检测全动作类型的 phash_diff==0 && outcome=="changed"（wait 应改 snapshot，其余动作做显式告警）
    zero_phash_changed_wait = [
        (i + 1, r["id"], r["state"], r["img_before"])
        for i, r in enumerate(rows)
        if r["action"]["type"] == "wait"
        and r["phash_diff"] == 0
        and r["outcome"] == "changed"
    ]
    zero_phash_changed_nonwait = [
        (i + 1, r["id"], r["action"]["type"], r["state"], r["img_before"])
        for i, r in enumerate(rows)
        if r["action"]["type"] != "wait"
        and r["phash_diff"] == 0
        and r["outcome"] == "changed"
    ]

    # 检测混合状态及 expected_next/actual_next 中的幽灵旧状态名
    unsplit_mixed = [
        (i + 1, r["id"], r["state"], r["img_before"])
        for i, r in enumerate(rows)
        if r["state"] in ("sanity_refill_popup", "danger_settings")
    ]
    ghost_transition_refs = [
        (i + 1, r["id"], r.get("expected_next"), r.get("actual_next"))
        for i, r in enumerate(rows)
        if r.get("expected_next") in DEPRECATED_STATES
        or r.get("actual_next") in DEPRECATED_STATES
    ]

    # 统计全部行与 verified 行的分布、零已审类、全行单比例高危伪相关
    verified_rows = [r for r in rows if r.get("verified")]
    all_st_counts = Counter(r["state"] for r in rows)
    ver_st_counts = Counter(r["state"] for r in verified_rows)
    zero_verified_states = sorted(
        st for st in all_st_counts if ver_st_counts[st] == 0
    )

    all_st_profiles: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        all_st_profiles[r["state"]].add(r["profile"])

    single_profile_danger = {
        st: sorted(profs)
        for st, profs in sorted(all_st_profiles.items())
        if st.startswith("danger_") and len(profs) == 1
    }
    long_tail_le3 = sorted(st for st, c in ver_st_counts.items() if c <= 3)

    return {
        "total_rows": len(rows),
        "verified_rows": len(verified_rows),
        "unique_states_all": len(all_st_counts),
        "unique_states_verified": len(ver_st_counts),
        "zero_verified_states": zero_verified_states,
        "dup_ids": dup_ids,
        "dup_img_before": dup_ib,
        "missing_files": missing_files,
        "orphan_pngs_count": len(orphan_pngs),
        "stuck_noop_flips": stuck_flips,
        "wait_zero_changed_count": len(zero_phash_changed_wait),
        "nonwait_zero_changed_count": len(zero_phash_changed_nonwait),
        "unsplit_mixed": unsplit_mixed,
        "ghost_transition_refs": ghost_transition_refs,
        "single_profile_danger": single_profile_danger,
        "long_tail_le3_count": len(long_tail_le3),
        "profile_counts": dict(Counter(r["profile"] for r in rows)),
    }


def fix_dataset(rows: list[dict]) -> tuple[list[dict], list[str]]:
    changelog: list[str] = []

    # 1. 移除 ep 43 连续 noop 伪翻转脏行
    cleaned: list[dict] = []
    dropped = 0
    for r in rows:
        if r["img_before"] in STUCK_NOOP_IMGS_TO_DROP:
            dropped += 1
            continue
        cleaned.append(dict(r))
    if dropped:
        changelog.append(f"剔除 ep 43 卡死 noop 伪状态翻转脏行: {dropped} 条")

    # 2. 拆分视觉已确认的混合状态，并同步刷新 expected_next / actual_next 幽灵引用
    state_fixed = 0
    for r in cleaned:
        new_st = VISUAL_STATE_FIXES.get(r["img_before"])
        if new_st and r["state"] != new_st:
            old_st = r["state"]
            r["state"] = new_st
            state_fixed += 1
            changelog.append(f"状态修正 {r['img_before']}: {old_st} -> {new_st}")
    # 同步指向被修正帧（img_after 命中 VISUAL_STATE_FIXES）或静态抓拍自身的转移字段
    ghost_fixed = 0
    for r in cleaned:
        target_st = VISUAL_STATE_FIXES.get(r.get("img_after", "")) or (
            r["state"] if r["img_before"] in VISUAL_STATE_FIXES and r["action"]["type"] == "wait" else None
        )
        if target_st:
            for field in ("expected_next", "actual_next"):
                if r.get(field) in DEPRECATED_STATES:
                    old_v = r[field]
                    r[field] = target_st
                    ghost_fixed += 1
                    changelog.append(f"同步转移字段 {r['id']}.{field}: {old_v} -> {target_st}")
    if state_fixed == 0 and ghost_fixed == 0:
        changelog.append("混合状态及转移引用已全部同步")

    # 3. 修正静态 wait 抓拍（phash_diff==0 & action.type=='wait' & outcome=='changed'）
    snap_fixed = 0
    for r in cleaned:
        if (
            r["action"]["type"] == "wait"
            and r["phash_diff"] == 0
            and r["outcome"] == "changed"
        ):
            r["outcome"] = "snapshot"
            snap_fixed += 1
    if snap_fixed:
        changelog.append(f"静态只读抓拍 outcome 修正 changed -> snapshot: {snap_fixed} 条")

    # 4. 修复重复 record["id"]：仅重编号第二次及后续出现的碰撞项，保持其余 ID 稳定
    used_ids: set[str] = set()
    max_seq: dict[str, int] = defaultdict(int)
    for r in cleaned:
        prof = r["profile"]
        parts = r["id"].rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            max_seq[prof] = max(max_seq[prof], int(parts[1]))

    id_fixed = 0
    for r in cleaned:
        rid = r["id"]
        if rid in used_ids:
            prof = r["profile"]
            max_seq[prof] += 1
            new_id = f"{prof}_{max_seq[prof]:06d}"
            while new_id in used_ids:
                max_seq[prof] += 1
                new_id = f"{prof}_{max_seq[prof]:06d}"
            changelog.append(f"重复 ID 修正 ({r['img_before']}): {rid} -> {new_id}")
            r["id"] = new_id
            id_fixed += 1
        used_ids.add(r["id"])
    if id_fixed == 0:
        changelog.append("无重复 ID")

    return cleaned, changelog


def main() -> None:
    parser = argparse.ArgumentParser(description="审计或无损清洗 arknights_data/data.jsonl")
    parser.add_argument("--check", action="store_true", help="仅检查并打印报告")
    parser.add_argument("--fix", action="store_true", help="备份后执行确定性清洗")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="若存在结构性脏数据（重复 ID/缺图/孤儿/伪翻转/未拆状态/幽灵引用）则返回非零退出码",
    )
    args = parser.parse_args()

    rows = load_rows(JSONL_PATH)
    report = audit(rows)
    print("=== Audit Report (Before) ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.fix:
        bak = JSONL_PATH.with_suffix(".jsonl.pre_audit.bak")
        if not bak.exists():
            shutil.copy2(JSONL_PATH, bak)
            print(f"\n已备份原始文件到: {bak}")
        cleaned, changelog = fix_dataset(rows)
        tmp = JSONL_PATH.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in cleaned:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(JSONL_PATH)

        print("\n=== Fix Changelog ===")
        for item in changelog:
            print(" -", item)

        report = audit(load_rows(JSONL_PATH))
        print("\n=== Audit Report (After) ===")
        print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.strict:
        hard_failures = [
            k
            for k in (
                "dup_ids",
                "dup_img_before",
                "missing_files",
                "orphan_pngs_count",
                "stuck_noop_flips",
                "wait_zero_changed_count",
                "unsplit_mixed",
                "ghost_transition_refs",
            )
            if report[k]
        ]
        if hard_failures:
            raise SystemExit(f"STRICT AUDIT FAILED on: {hard_failures}")


if __name__ == "__main__":
    main()
