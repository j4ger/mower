"""Track 1 Experiment: Multi-Page Deep MAA Copilot Fetcher (prts.maa.plus) on 20 diverse training stages.
Strictly excludes the 16 blind unseen stages! Compares yield vs baseline (max 8/stage, page 1 only).
"""
import json
import os
import subprocess
import time
import urllib.parse

UNSEEN_16 = {
    "main_03-08", "main_04-04", "main_05-06", "main_06-05",
    "wk_melee_6", "wk_toxic_5", "wk_armor_5", "wk_fly_5",
    "main_07-04", "main_07-11", "sub_04-2-3", "sub_05-4-2",
    "sub_06-1-2", "pro_a_2", "pro_b_2", "pro_c_2",
}

PILOT_20 = [
    "main_00-11", "main_01-12", "main_02-10", "main_03-04", "main_04-06",
    "main_04-10", "main_05-08", "main_05-10", "main_06-07", "main_06-10",
    "main_07-02", "main_07-05", "main_07-12", "sub_03-2-2", "sub_05-1-2",
    "wk_kc_6", "wk_fly_4", "wk_melee_5", "wk_armor_4", "pro_d_2",
]
assert not (set(PILOT_20) & UNSEEN_16)

OUT_DIR = "/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch/data_mining_exp/track1_maa"
RAW_DIR = os.path.join(OUT_DIR, "raw")
OLD_RAW_DIR = "/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch/rl_lab_v6/copilot_cache/raw"
os.makedirs(RAW_DIR, exist_ok=True)


def http_get_json(url: str) -> dict | None:
    for attempt in range(3):
        try:
            r = subprocess.run(
                ["curl", "-sS", "--http1.1", "--max-time", "12", "-A", "MowerRLLab/0.2", url],
                capture_output=True, text=True, check=True,
            )
            return json.loads(r.stdout)
        except Exception:
            time.sleep(0.8 + attempt)
    return None


def main():
    t0 = time.time()
    stage_index = {}
    new_cnt, reuse_cnt = 0, 0
    for si, sid in enumerate(PILOT_20, 1):
        seen_ids = set()
        cands = []
        # Pull page 1..3 by views + page 1 by rating (captures low-rarity / low-op high-rated clears!)
        queries = [
            {"page": 1, "limit": 20, "level_keyword": sid, "order_by": "views", "desc": "true"},
            {"page": 2, "limit": 20, "level_keyword": sid, "order_by": "views", "desc": "true"},
            {"page": 1, "limit": 20, "level_keyword": sid, "order_by": "hot", "desc": "true"},
        ]
        for qd in queries:
            res = http_get_json("https://prts.maa.plus/copilot/query?" + urllib.parse.urlencode(qd))
            time.sleep(0.20)
            if not res or res.get("status_code") != 200:
                continue
            for item in res.get("data", {}).get("data", []) or []:
                cid = item.get("id")
                if not cid or cid in seen_ids or not item.get("available", True):
                    continue
                try:
                    pc = json.loads(item["content"])
                except Exception:
                    continue
                if pc.get("type") == "SSS" or pc.get("stage_name") != sid:
                    continue
                n_ops = len(pc.get("opers") or []) + len(pc.get("groups") or [])
                if n_ops == 0 or n_ops > 8:
                    continue
                seen_ids.add(cid)
                title = (pc.get("doc") or {}).get("title", "")
                is_low = any(k in title for k in ("低配", "三星", "四星", "3星", "4星", "单核", "双核", "少人", "平民"))
                cands.append((is_low, n_ops <= 4, item.get("rating_level", 0), item.get("views", 0), cid, item, pc))

        # Keep up to 24 diverse copilots per stage (prioritize low-rarity / low-op + top views)
        cands.sort(key=lambda x: (x[0] or x[1], x[2], x[3]), reverse=True)
        picked = cands[:24]
        saved = []
        for _, _, _, _, cid, item, pc in picked:
            dst = os.path.join(RAW_DIR, f"{cid}.json")
            old = os.path.join(OLD_RAW_DIR, f"{cid}.json")
            has_full = False
            if os.path.exists(dst):
                try:
                    has_full = bool(json.load(open(dst)).get("parsed_content", {}).get("actions"))
                except Exception:
                    has_full = False
            if has_full:
                saved.append(cid); reuse_cnt += 1
            elif os.path.exists(old):
                with open(old) as f_in, open(dst, "w") as f_out:
                    f_out.write(f_in.read())
                saved.append(cid); reuse_cnt += 1
            else:
                detail = http_get_json(f"https://prts.maa.plus/copilot/get/{cid}")
                time.sleep(0.18)
                if not detail or detail.get("status_code") != 200 or not detail.get("data"):
                    continue
                row = detail["data"]
                try:
                    row["parsed_content"] = json.loads(row["content"])
                except Exception:
                    continue
                with open(dst, "w", encoding="utf-8") as f_out:
                    json.dump(row, f_out, ensure_ascii=False)
                saved.append(cid); new_cnt += 1
        stage_index[sid] = saved
        print(f"  [{si:2d}/{len(PILOT_20)}] {sid:11s}: {len(saved):2d} copilots (from {len(cands)} cands)", flush=True)

    with open(os.path.join(OUT_DIR, "stage_index.json"), "w") as f:
        json.dump(stage_index, f, indent=2)
    print(f"TRACK 1 FETCH DONE in {time.time()-t0:.1f}s: total={sum(len(v) for v in stage_index.values())} (new={new_cnt}, reused={reuse_cnt})", flush=True)


if __name__ == "__main__":
    main()
