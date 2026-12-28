"""Polite, rate-limited, ZERO-LEAKAGE MAA Copilot fetcher (prts.maa.plus) for our 132 training stages.

HARD GUARD: Strictly forbids fetching any of the 16 unseen blind-test stages (UNSEEN_V4_8 + UNSEEN_NEW_8).
Caches every fetched operation locally under copilot_cache/ so we never hit the API twice for the same ID.
"""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request

UNSEEN_V4_8 = {
    "main_03-08", "main_04-04", "main_05-06", "main_06-05",
    "wk_melee_6", "wk_toxic_5", "wk_armor_5", "wk_fly_5",
}
UNSEEN_NEW_8 = {
    "main_07-04", "main_07-11", "sub_04-2-3", "sub_05-4-2",
    "sub_06-1-2", "pro_a_2", "pro_b_2", "pro_c_2",
}
FORBIDDEN_UNSEEN = UNSEEN_V4_8 | UNSEEN_NEW_8

PILOT_10 = [
    "main_00-11", "main_01-12", "main_02-10", "main_03-04", "main_04-06",
    "main_04-10", "main_05-08", "main_06-07", "wk_kc_6", "wk_fly_4",
]


def http_get_json(url: str, timeout: float = 12.0) -> dict | None:
    import subprocess
    for attempt in range(3):
        try:
            r = subprocess.run(
                ["curl", "-sS", "--http1.1", "--max-time", str(int(timeout)), "-A", "MowerRLLab/0.1", url],
                capture_output=True, text=True, check=True,
            )
            return json.loads(r.stdout)
        except Exception as e:
            if attempt == 2:
                print(f"  [WARN] GET failed {url}: {e}", flush=True)
                return None
            time.sleep(1.0 + attempt)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stages", required=True, help="Path to extracted_stages_v5.json")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--pilot", action="store_true", help="Fetch only 10 diverse pilot training stages")
    p.add_argument("--max-per-stage", type=int, default=8, help="Max full copilots to fetch per stage")
    p.add_argument("--delay", type=float, default=0.30, help="Polite delay between API requests (seconds)")
    args = p.parse_args()

    all_stages = list(json.load(open(args.stages)).keys())
    train_stages = [s for s in all_stages if s not in FORBIDDEN_UNSEEN]
    target_stages = [s for s in PILOT_10 if s in train_stages] if args.pilot else train_stages

    # Hard zero-leakage assertion
    overlap = set(target_stages) & FORBIDDEN_UNSEEN
    assert not overlap, f"DATA LEAKAGE BLOCKED: {overlap}"

    raw_dir = os.path.join(args.cache_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    index_path = os.path.join(args.cache_dir, "stage_index.json")
    stage_index = json.load(open(index_path)) if os.path.exists(index_path) else {}

    print(f"Fetching copilots for {len(target_stages)} training stages (strictly excluding 16 unseen stages)...", flush=True)
    total_fetched = 0
    total_cached = 0

    for si, stage_id in enumerate(target_stages, 1):
        if stage_id in stage_index and len(stage_index[stage_id]) >= args.max_per_stage:
            total_cached += len(stage_index[stage_id])
            continue

        # Query top 20 by views for this exact stage_id
        q = urllib.parse.urlencode({
            "page": 1, "limit": 20, "level_keyword": stage_id,
            "order_by": "views", "desc": "true",
        })
        res = http_get_json(f"https://prts.maa.plus/copilot/query?{q}")
        time.sleep(args.delay)
        if not res or res.get("status_code") != 200:
            stage_index.setdefault(stage_id, [])
            continue

        candidates = []
        for item in res.get("data", {}).get("data", []) or []:
            if not item.get("available", True):
                continue
            try:
                content = json.loads(item["content"])
            except Exception:
                continue
            if content.get("type") == "SSS":
                continue
            if content.get("stage_name") != stage_id:
                continue
            opers = content.get("opers") or []
            groups = content.get("groups") or []
            n_total_ops = len(opers) + len(groups)
            if n_total_ops == 0 or n_total_ops > 8:
                continue
            title = (content.get("doc") or {}).get("title", "")
            # Tag likely tactical / low-rarity / low-op ops so we pick a diverse mix!
            is_low_op = n_total_ops <= 4
            is_low_star = any(kw in title for kw in ["低配", "三星", "四星", "3星", "4星", "单核", "双核", "少人", "平民"])
            candidates.append({
                "id": item["id"],
                "views": item.get("views", 0),
                "rating": item.get("rating_level", 0),
                "ratio": item.get("rating_ratio", 0.0),
                "n_ops": n_total_ops,
                "is_low_op": is_low_op,
                "is_low_star": is_low_star,
                "title": title,
            })

        # Select balanced mix: up to half highest-viewed stable + half low-star/low-op/diverse!
        picked = []
        picked_ids = set()
        # 1) Prioritize low-star / low-op high-quality picks first (up to half)
        tactical_cands = [c for c in candidates if (c["is_low_star"] or c["is_low_op"]) and c["rating"] >= 6]
        for c in tactical_cands[: max(2, args.max_per_stage // 2)]:
            picked.append(c); picked_ids.add(c["id"])
        # 2) Fill remaining with top-viewed high-rating stable clears
        for c in candidates:
            if len(picked) >= args.max_per_stage:
                break
            if c["id"] not in picked_ids and (c["rating"] >= 6 or c["views"] >= 300):
                picked.append(c); picked_ids.add(c["id"])
        # 3) Fallback if few rated
        for c in candidates:
            if len(picked) >= args.max_per_stage:
                break
            if c["id"] not in picked_ids:
                picked.append(c); picked_ids.add(c["id"])

        saved_ids = []
        for c in picked:
            cid = c["id"]
            out_file = os.path.join(raw_dir, f"{cid}.json")
            if os.path.exists(out_file):
                saved_ids.append(cid)
                total_cached += 1
                continue
            detail = http_get_json(f"https://prts.maa.plus/copilot/get/{cid}")
            time.sleep(args.delay)
            if not detail or detail.get("status_code") != 200 or not detail.get("data"):
                continue
            row = detail["data"]
            try:
                row["parsed_content"] = json.loads(row["content"])
            except Exception:
                continue
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(row, f, ensure_ascii=False)
            saved_ids.append(cid)
            total_fetched += 1

        stage_index[stage_id] = saved_ids
        if si % 5 == 0 or si == len(target_stages):
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(stage_index, f, indent=2)
            print(f"  [{si:3d}/{len(target_stages)}] {stage_id:12s} -> {len(saved_ids)} ops (new={total_fetched}, cached={total_cached})", flush=True)

    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(stage_index, f, indent=2)
    print(f"DONE! Covered {sum(1 for v in stage_index.values() if v)}/{len(target_stages)} stages, fetched={total_fetched}, cached={total_cached}.", flush=True)


if __name__ == "__main__":
    main()
