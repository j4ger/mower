import json, random
from pathlib import Path

MVE_DIR = Path("<SCRATCH_DIR>/combat_vision_mve")
P1_DIR = MVE_DIR / "phase1"
EXT_DIR = P1_DIR / "labels_ext3"
EXT_DIR.mkdir(parents=True, exist_ok=True)

p1_ok = [r for r in json.loads((P1_DIR / "all_labels_phase1.json").read_text()) if r.get("ok")]
# Also include the 10 verified 0-1 Waydroid SoM images so we can evaluate ally & skill_ready on UNSEEN 0-1!
SOM_EXP = Path("<SCRATCH_DIR>/som_exp")
old_01 = [r for r in json.loads((MVE_DIR / "all_labels.json").read_text()) if r.get("stage") == "0-1" and r.get("ok")]
z01_items = []
for r in old_01:
    som_p = SOM_EXP / ("som_" + r["f"])
    if som_p.exists():
        z01_items.append({
            "f": r["f"], "stage": "0-1", "som": str(som_p), "rows": 6, "cols": 9,
        })

all_items = p1_ok + z01_items
# Stratified shuffle across stages
rng = random.Random(2027)
by_st = {}
for it in all_items:
    by_st.setdefault(it["stage"], []).append(it)
for v in by_st.values():
    rng.shuffle(v)
interleaved = []
keys = sorted(by_st.keys())
for k in range(max(len(v) for v in by_st.values())):
    order = keys[:]
    rng.shuffle(order)
    for sc in order:
        if k < len(by_st[sc]):
            interleaved.append(by_st[sc][k])

batches = []
for i in range(0, len(interleaved), 16):
    batches.append({"batch_id": f"ext_{len(batches):02d}", "frames": interleaved[i:i+16]})

SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "f": {"type": "string"},
            "ally": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
            },
            "sk": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
            },
            "box": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
            },
        },
        "required": ["f", "ally", "sk", "box"],
    },
}

INSTRUCTIONS = """You are an ultra-precise Arknights Set-of-Mark (SoM) annotator labeling 3 FRIENDLY/OBJECT channels on active combat frames.
Read ALL images listed below IN ONE SINGLE PARALLEL TURN (issue all read_file calls at once), then immediately call `finish` with the exact JSON array (same order, same `f` ids).

EACH IMAGE has tile coordinates `r,c` printed inside every tile. Label ONLY these 3 arrays of `[r, c]` tile coordinates:
1. `ally` (`[[r,c], ...]`): ALL deployed ALLIED OPERATORS currently standing on the battlefield (melee on ground tiles AND ranged on elevated tiles). Visual cues: square white/blue/orange deployment pad beneath feet, green HP bar, blue SP bar, facing arrow/triangle. Include allied summons/turrets ONLY if they have a green HP bar & deployment pad. NEVER include enemies, map devices (Gramophones, ice altars, lava), or roadblocks!
2. `sk` (`[[r,c], ...]`): Subset of `ally` tiles that currently show the bright YELLOW/GOLD square manual-skill activation icon (bolt/sword/icon in a glowing yellow square badge right above the operator's head!). Empty `[]` if none are glowing ready.
3. `box` (`[[r,c], ...]`): Deployed or pre-placed ROADBLOCKS / BARRIER BOXES sitting on walkable ground tiles (e.g., yellow-striped concrete roadblocks in 1-7/4-4/5-4/4-6/S4-1/3-4, wooden crates, crystal barriers that block enemy paths). Empty `[]` on maps without roadblocks. NEVER label permanent map walls, Gramophones (TW-8), mushrooms (RI-8), or ice altars (6-5)!
"""


async def run_batch(b):
    bid = b["batch_id"]
    out_p = EXT_DIR / f"{bid}.json"
    if out_p.exists():
        d = json.loads(out_p.read_text())
        if isinstance(d, list) and len(d) == len(b["frames"]):
            return (bid, True, len(d))

    lines = [f"- `{fr['f']}` ({fr['stage']}, {fr['rows']}x{fr['cols']}): {fr['som']}" for fr in b["frames"]]
    prompt = f"Batch {bid}: Annotate `ally`, `sk`, `box` on these {len(b['frames'])} Arknights SoM frames.\n\n" + INSTRUCTIONS + "\nFILES TO READ IN PARALLEL:\n" + "\n".join(lines)

    last_err = None
    for att in range(2):
        try:
            res = await agent(
                prompt,
                schema=SCHEMA,
                role=f"Flash Ext3 {bid}" + (" (retry)" if att else ""),
                type_name="research",
                model="flash",
            )
            if isinstance(res, list) and len(res) == len(b["frames"]):
                out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False))
                return (bid, True, len(res))
            last_err = f"len mismatch {len(res) if isinstance(res, list) else type(res)} != {len(b['frames'])}"
        except Exception as e:
            last_err = str(e)
    log(f"FAIL {bid}: {last_err}")
    return (bid, False, last_err)


phase(f"Phase-1 3-Channel Extension (ally/sk/box) on {len(all_items)} frames ({len(batches)} batches)")
all_st = []
for s_i in range(0, len(batches), 10):
    wave = batches[s_i:s_i+10]
    log(f"Wave {s_i//10 + 1}: {[b['batch_id'] for b in wave]}")
    res = await parallel(wave, run_batch)
    log(f"Wave {s_i//10 + 1} done: {sum(1 for _, ok, _ in res if ok)}/{len(wave)}")
    all_st.extend(res)

merged = {}
for b in batches:
    p = EXT_DIR / f"{b['batch_id']}.json"
    if p.exists():
        for item in json.loads(p.read_text()):
            merged[item["f"]] = item

out_merged = P1_DIR / "all_labels_phase1_ext3.json"
out_merged.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
n_ally = sum(len(v["ally"]) for v in merged.values())
n_sk = sum(len(v["sk"]) for v in merged.values())
n_box = sum(len(v["box"]) for v in merged.values())
log(f"MERGED {len(merged)}/{len(all_items)} frames -> ally={n_ally} sk={n_sk} box={n_box}")
print(json.dumps({"batches_ok": sum(1 for _, ok, _ in all_st if ok), "batches_total": len(batches), "frames": len(merged), "ally": n_ally, "sk": n_sk, "box": n_box}))
