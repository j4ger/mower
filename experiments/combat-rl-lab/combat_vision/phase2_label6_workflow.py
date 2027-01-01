import json
from pathlib import Path

P2_DIR = Path("<SCRATCH_DIR>/combat_vision_mve/phase2")
LABELS_DIR = P2_DIR / "labels"
LABELS_DIR.mkdir(parents=True, exist_ok=True)

manifest = json.loads((P2_DIR / "manifest.json").read_text())
batches = manifest["batches"]

SCHEMA_6CH = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "f": {"type": "string"},
            "ok": {"type": "boolean"},
            "g": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3}},
            "air": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3}},
            "boss": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3}},
            "ally": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}},
            "sk": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}},
            "box": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}},
            "vfx": {"type": "integer"},
        },
        "required": ["f", "ok", "g", "air", "boss", "ally", "sk", "box", "vfx"],
    },
}

INSTRUCTIONS = """You are a high-precision Arknights combat Set-of-Mark (SoM) vision annotator labeling ALL 6 UNIFIED BATTLEFIELD CHANNELS.
Read ALL images listed below IN ONE SINGLE PARALLEL TURN (issue all read_file calls at once), then immediately call `finish` with the exact JSON array (exact same order & `f` ids).

GRID: Each image has a perspective grid with tile coordinates `r,c`. Cyan=ground, Yellow=elevated highground, Red=spawn, Blue=defense box.

RULES:
1. `ok`: `false` ONLY if NOT active combat (menu/loading/pause/victory/dialog) OR camera is shifted sideways (`view_side` with operator portrait/skill box on the left + yellow range overlay). Otherwise `true`.
2. THREE MUTUALLY EXCLUSIVE ENEMY CHANNELS (`[r, c, count]`, do NOT put the same enemy in both `g` and `boss`):
   - `g`: Regular GROUND enemies (feet-anchored at the tile where their feet/shadow touch the floor). Count stacks accurately.
   - `air`: FLYING / AERIAL enemies (drones, flying casters, bomb drones, arts master drones). UNIFIED ANCHOR RULE: ALWAYS anchor to the tile `(r,c)` directly under their FLOOR SHADOW / RED HP BAR projection (or the single tile they occupy if no distinct shadow is visible). May be above elevated tiles or border tiles!
   - `boss`: BOSSES & VISIBLY GIANT ELITES (Mephisto, Faust, FrostNova, CrownSlayer, Jesselton, Emperor's Blade, Colossi/Shieldguards). Mobile boss: anchor at FEET tile. Fixed multi-tile boss: mark all hittable body tiles with `count=1`.
3. THREE FRIENDLY / OBJECT CHANNELS (`[r, c]`):
   - `ally`: ALL deployed ALLIED OPERATORS (both ground melee & highground ranged: square white/blue/orange deployment pad, green HP bar, blue SP bar, facing arrow). NEVER include enemies, devices, or roadblocks!
   - `sk`: Subset of `ally` tiles currently showing the bright YELLOW/GOLD square manual-skill activation icon above the operator's head!
   - `box`: Deployed or pre-placed ROADBLOCKS / BARRIER BOXES sitting on walkable ground tiles (e.g., yellow-striped concrete roadblocks in 4-4/5-4/4-6/S4-1/3-4). NEVER label permanent map walls, Gramophones, or altars!
4. `vfx`: `1` if heavy combat explosions/slashes/fire/mist VFX appear on screen, else `0`. NEVER label VFX particles or red path lines as enemies!
"""


async def run_one_batch(b):
    bid = b["batch_id"]
    out_p = LABELS_DIR / f"{bid}.json"
    if out_p.exists():
        d = json.loads(out_p.read_text())
        if isinstance(d, list) and len(d) == len(b["frames"]):
            return (bid, True, len(d))

    lines = [f"- `{fr['f']}` ({fr['stage']}, {fr['rows']}x{fr['cols']}): {fr['som']}" for fr in b["frames"]]
    prompt = f"Batch {bid}: Annotate all 6 channels on these {len(b['frames'])} Arknights SoM frames.\n\n" + INSTRUCTIONS + "\nFILES TO READ IN PARALLEL:\n" + "\n".join(lines)

    last_err = None
    for att in range(2):
        try:
            res = await agent(
                prompt,
                schema=SCHEMA_6CH,
                role=f"Flash 6Ch {bid}" + (" (retry)" if att else ""),
                type_name="research",
                model="flash",
            )
            if isinstance(res, list) and len(res) == len(b["frames"]):
                by_f = {fr["f"]: fr for fr in b["frames"]}
                enriched = []
                for item in res:
                    meta = by_f.get(item["f"], {})
                    enriched.append({
                        **item,
                        "stage": meta.get("stage", ""),
                        "raw": meta.get("raw", ""),
                        "som": meta.get("som", ""),
                        "rows": meta.get("rows", 0),
                        "cols": meta.get("cols", 0),
                    })
                out_p.write_text(json.dumps(enriched, indent=2, ensure_ascii=False))
                return (bid, True, len(enriched))
            last_err = f"len mismatch {len(res) if isinstance(res, list) else type(res)} != {len(b['frames'])}"
        except Exception as e:
            last_err = str(e)
    log(f"FAIL {bid}: {last_err}")
    return (bid, False, last_err)


phase(f"Phase-2 6-Channel SoM Annotation ({len(batches)} batches / {manifest['n_frames']} frames)")
all_st = []
for s_i in range(0, len(batches), 10):
    wave = batches[s_i:s_i+10]
    log(f"Wave {s_i//10 + 1}: {[b['batch_id'] for b in wave]}")
    res = await parallel(wave, run_one_batch)
    log(f"Wave {s_i//10 + 1} done: {sum(1 for _, ok, _ in res if ok)}/{len(wave)}")
    all_st.extend(res)

merged = []
for b in batches:
    p = LABELS_DIR / f"{b['batch_id']}.json"
    if p.exists():
        merged.extend(json.loads(p.read_text()))

out_p = P2_DIR / "all_labels_phase2.json"
out_p.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
oks = [r for r in merged if r.get("ok")]
stats = {
    "batches_ok": sum(1 for _, ok, _ in all_st if ok),
    "batches_total": len(batches),
    "frames_total": len(merged),
    "ok_frames": len(oks),
    "g": sum(sum(x[2] for x in r["g"]) for r in oks),
    "air": sum(sum(x[2] for x in r["air"]) for r in oks),
    "boss": sum(sum(x[2] for x in r["boss"]) for r in oks),
    "ally": sum(len(r["ally"]) for r in oks),
    "sk": sum(len(r["sk"]) for r in oks),
    "box": sum(len(r["box"]) for r in oks),
}
log(f"PHASE-2 MERGED -> {out_p} | {stats}")
print(json.dumps(stats))
