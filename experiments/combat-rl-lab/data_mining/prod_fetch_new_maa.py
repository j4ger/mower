"""Production Prong A (Step 2): Fetch MAA copilots for ALL newly extracted v8 stages (strictly 0 unseen!)."""
import json
import os
import subprocess
import time
import urllib.parse

SCRATCH = "/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch"
PROD = os.path.join(SCRATCH, "data_mining_prod")
NEW_STAGES_FILE = os.path.join(PROD, "extracted_stages_v8_new.json")
OUT_DIR = os.path.join(PROD, "maa_new_stages")
RAW_DIR = os.path.join(OUT_DIR, "raw")
os.makedirs(RAW_DIR, exist_ok=True)

UNSEEN_16 = {
    "main_03-08", "main_04-04", "main_05-06", "main_06-05",
    "wk_melee_6", "wk_toxic_5", "wk_armor_5", "wk_fly_5",
    "main_07-04", "main_07-11", "sub_04-2-3", "sub_05-4-2",
    "sub_06-1-2", "pro_a_2", "pro_b_2", "pro_c_2",
}


def http_get_json(url: str) -> dict | None:
    for attempt in range(3):
        try:
            r = subprocess.run(
                ["curl", "-sS", "--http1.1", "--max-time", "12", "-A", "MowerRLLab/0.4", url],
                capture_output=True, text=True, check=True,
            )
            return json.loads(r.stdout)
        except Exception:
            time.sleep(0.8 + attempt)
    return None


def main():
    new_stages = [s for s in json.load(open(NEW_STAGES_FILE)).keys() if s not in UNSEEN_16]
    idx_path = os.path.join(OUT_DIR, "stage_index.json")
    stage_index = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
    print(f"PRONG A MAA FETCH: targeting {len(new_stages)} NEW v8 stages (0 unseen)...", flush=True)

    t0 = time.time()
    new_cnt, reuse_cnt = 0, 0
    for si, sid in enumerate(new_stages, 1):
        if sid in stage_index and len(stage_index[sid]) >= 12:
            reuse_cnt += len(stage_index[sid])
            continue
        seen = set()
        cands = []
        for qd in (
            {"page": 1, "limit": 20, "level_keyword": sid, "order_by": "views", "desc": "true"},
            {"page": 1, "limit": 20, "level_keyword": sid, "order_by": "hot", "desc": "true"},
        ):
            res = http_get_json("https://prts.maa.plus/copilot/query?" + urllib.parse.urlencode(qd))
            time.sleep(0.16)
            if not res or res.get("status_code") != 200:
                continue
            for item in res.get("data", {}).get("data", []) or []:
                cid = item.get("id")
                if not cid or cid in seen or not item.get("available", True):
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
                seen.add(cid)
                title = (pc.get("doc") or {}).get("title", "")
                is_low = any(k in title for k in ("低配", "三星", "四星", "3星", "4星", "单核", "双核", "少人", "平民"))
                cands.append((is_low, n_ops <= 4, item.get("rating_level", 0), item.get("views", 0), cid))

        cands.sort(key=lambda x: (x[0] or x[1], x[2], x[3]), reverse=True)
        saved = []
        for _, _, _, _, cid in cands[:16]:
            dst = os.path.join(RAW_DIR, f"{cid}.json")
            if os.path.exists(dst):
                saved.append(cid); reuse_cnt += 1
                continue
            detail = http_get_json(f"https://prts.maa.plus/copilot/get/{cid}")
            time.sleep(0.16)
            if not detail or detail.get("status_code") != 200 or not detail.get("data"):
                continue
            row = detail["data"]
            try:
                row["parsed_content"] = json.loads(row["content"])
            except Exception:
                continue
            with open(dst, "w", encoding="utf-8") as fo:
                json.dump(row, fo, ensure_ascii=False)
            saved.append(cid); new_cnt += 1
        stage_index[sid] = saved
        if si % 15 == 0 or si == len(new_stages):
            with open(idx_path, "w") as f:
                json.dump(stage_index, f, indent=2)
            print(f"  [{si:3d}/{len(new_stages)}] {sid:14s} -> {len(saved):2d} | cum={sum(len(v) for v in stage_index.values())} (new={new_cnt}, {time.time()-t0:.0f}s)", flush=True)

    with open(idx_path, "w") as f:
        json.dump(stage_index, f, indent=2)
    print(f"PRONG A MAA FETCH COMPLETE in {(time.time()-t0)/60:.1f}m: total={sum(len(v) for v in stage_index.values())} across {sum(1 for v in stage_index.values() if v)}/{len(new_stages)} new stages!", flush=True)


if __name__ == "__main__":
    main()
