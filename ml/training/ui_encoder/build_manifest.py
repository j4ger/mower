#!/usr/bin/env python3
"""从已通过严格审计的 data.jsonl 导出无泄漏训练清单（manifest.jsonl）。

为什么单独生成 manifest.jsonl：
- 训练/外挂表一律以 `img_before` + `sha256` 为主键，彻底与易碰撞的 `record["id"]` 解耦；
- 明确派生 ADR-0003 Head B 四维正交安全/结构标志，杜绝训练脚本各写一套映射；
- 强制按 `(profile, theme, session)` 切分验证集（严禁相邻 `ep` 随机划分），
  并把高危类按比例切分到 train/val，从机制上验证跨宽高比高危识别无黑边伪相关。

用法：
  python ml/training/ui_encoder/build_manifest.py
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "arknights_data"
JSONL_PATH = DATA_ROOT / "data.jsonl"
MANIFEST_PATH = DATA_ROOT / "manifest.jsonl"

# Head B 四维正交标志定义（ADR-0003）
MODAL_STATES: set[str] = {
    "announcement",
    "base_clues_give",
    "base_clues_receive",
    "base_drone_accelerate",
    "base_notification_drawer",
    "battle_proxy_mistake_dialog",
    "daily_checkin_calendar",
    "daily_checkin_reward",
    "danger_originium_exchange",
    "danger_sanity_refill_originium",
    "dialog_confirm",
    "event_checkin",
    "mall_credit_buy_popup",
    "nav_menu",
    "proxy_multi_select",
    "reward_popup",
    "sanity_refill_potion",
    "stage_drops_popup",
    "story_detail_popup",
    "tutorial_popup",
}

# 仅保留真正“等待/跳过动画”过渡态；静态点击继续页（recruit_result / battle_result_*）不归入加载过渡
LOADING_TRANS_STATES: set[str] = {
    "loading",
    "recruit_skip",
}

# 顶部返回栏真正可点击的非弹窗/非主页/非战斗界面
NO_BACK_BAR_STATES: set[str] = (
    MODAL_STATES
    | LOADING_TRANS_STATES
    | {
        "home",
        "battle_running",
        "title_start",
        "home_adjust_position",
        "recruit_result",
        "battle_result_win",
        "battle_result_fail",
    }
)

# 4x3 主题泛化测试中，刻意将 `shixiang_yandong`（视相复古像素主题）整体留作 Unseen Theme 验证集
UNSEEN_THEME_KEYWORDS = ("shixiang_yandong",)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_flags(state: str) -> list[int]:
    """返回 [is_modal_overlay, is_loading_trans, is_danger_or_pay, has_back_bar]。"""
    is_modal = int(state in MODAL_STATES)
    is_loading = int(state in LOADING_TRANS_STATES)
    is_danger = int(state.startswith("danger_"))
    has_back = int(state not in NO_BACK_BAR_STATES)
    return [is_modal, is_loading, is_danger, has_back]


def infer_theme_group(row: dict) -> str:
    th = str(row.get("thought", ""))
    for tag in ("shixiang_yandong", "micheng", "yejian_jiari", "rijian_jiari"):
        if tag in th:
            return tag
    return "default"


def main() -> None:
    rows: list[dict] = []
    with JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    # 仅纳入人工/状态机确认过的 verified 行（杜绝未审脏帧污染监督信号）
    verified = [r for r in rows if r.get("verified")]
    state_counts = Counter(r["state"] for r in verified)

    # 核心训练类：常规类 n >= 4，以及所有 danger_* 高危类（全部已覆盖 3 比例、train >= 2），
    # 让全部 11 个高危类都进入度量学习，在嵌入空间里与 mall_credit / sanity_refill_potion 拉开清晰边界；
    # 其余长尾类（n <= 3 且非高危）归入 few_shot 原型库，避免死原型。
    core_states = sorted(
        st for st, c in state_counts.items() if c >= 4 or st.startswith("danger_")
    )
    few_shot_states = sorted(st for st in state_counts if st not in core_states)

    # 为每个类计算可用 ep 与 profile 列表，构造严格无泄漏验证集
    by_state_eps: dict[str, list[int]] = defaultdict(list)
    for r in verified:
        by_state_eps[r["state"]].append(int(r["ep"]))

    # 每个核心类保留最后 1 个独立 ep（仅当该类有 >=3 个不同 ep 且未被 profile/theme 留出覆盖时）
    val_ep_per_state: dict[str, int] = {}
    for st, eps in by_state_eps.items():
        uniq = sorted(set(eps))
        if len(uniq) >= 3 and st not in ("home",):
            val_ep_per_state[st] = uniq[-1]

    manifest: list[dict] = []
    seen_sha: set[str] = set()
    dup_sha = 0

    for r in verified:
        rel = r["img_before"]
        img_path = DATA_ROOT / rel
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image: {img_path}")
        digest = sha256_file(img_path)
        if digest in seen_sha:
            dup_sha += 1
            continue
        seen_sha.add(digest)

        st = r["state"]
        prof = r["profile"]
        ep = int(r["ep"])
        theme = infer_theme_group(r)
        flags = derive_flags(st)
        tier = "core" if st in core_states else "few_shot"

        # 严格分组切分规则：
        # 1. val_lopo_20x9: 全部 20x9_hole 帧留出，测未知超宽挖孔比例泛化
        # 2. val_unseen_theme: 4x3 下 `shixiang_yandong` 主题整体留出，测未见 UI 主题泛化
        # 3. val_danger_16x9: 全部 16x9 的 danger_* / sanity_refill_potion / mall_credit* 留出，
        #    训练侧保留 4x3 + 21x9，直接验证跨比例高危检测（绝不依赖 4x3 黑边捷径！）
        # 4. val_session: 其余核心类按最后独立 ep 留出
        if prof == "20x9_hole":
            split = "val_lopo_20x9"
        elif any(k in theme for k in UNSEEN_THEME_KEYWORDS):
            split = "val_unseen_theme"
        elif prof == "16x9" and (
            st.startswith("danger_") or st in ("sanity_refill_potion", "mall_credit", "mall_credit_buy_popup")
        ):
            split = "val_danger_16x9"
        elif st in val_ep_per_state and ep == val_ep_per_state[st] and not st.startswith("danger_"):
            split = "val_session"
        else:
            split = "train"

        manifest.append(
            {
                "img_path": rel,
                "sha256": digest,
                "profile": prof,
                "size": r["size"],
                "ep": ep,
                "theme": theme,
                "state": st,
                "tier": tier,
                "flags": flags,
                "split": split,
            }
        )

    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        for item in manifest:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 切分完整性自检
    split_counts = Counter(m["split"] for m in manifest)
    train_danger_profs = sorted({m["profile"] for m in manifest if m["split"] == "train" and m["flags"][2] == 1})
    val_danger_profs = sorted({m["profile"] for m in manifest if m["split"] != "train" and m["flags"][2] == 1})
    train_danger_n = sum(1 for m in manifest if m["split"] == "train" and m["flags"][2] == 1)
    val_danger_n = sum(1 for m in manifest if m["split"] != "train" and m["flags"][2] == 1)

    print(f"Wrote {len(manifest)} unique verified samples to {MANIFEST_PATH} (skipped {dup_sha} exact-sha duplicates)")
    print(f"Core classes (n>=4): {len(core_states)}, Few-shot classes (n<=3): {len(few_shot_states)}")
    print(f"Splits: {dict(split_counts)}")
    print(f"Danger samples: train={train_danger_n} profiles={train_danger_profs} | val={val_danger_n} profiles={val_danger_profs}")


if __name__ == "__main__":
    main()
