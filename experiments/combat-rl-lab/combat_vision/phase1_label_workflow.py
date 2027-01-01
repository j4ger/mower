import json
from pathlib import Path

OUT_DIR = Path("<SCRATCH_DIR>/combat_vision_mve/phase1")
LABELS_DIR = OUT_DIR / "labels"
LABELS_DIR.mkdir(parents=True, exist_ok=True)

manifest = json.loads((OUT_DIR / "manifest.json").read_text())
batches = manifest["batches"]

BATCH_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "f": {"type": "string"},
            "ok": {"type": "boolean"},
            "g": {
                "type": "array",
                "items": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 3,
                    "maxItems": 3,
                },
            },
            "air": {
                "type": "array",
                "items": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 3,
                    "maxItems": 3,
                },
            },
            "boss": {
                "type": "array",
                "items": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 3,
                    "maxItems": 3,
                },
            },
            "vfx": {"type": "integer"},
        },
        "required": ["f", "ok", "g", "air", "boss", "vfx"],
    },
}

INSTRUCTIONS = """You are a high-precision Arknights combat Set-of-Mark (SoM) vision annotator.
Read ALL 16 SoM images listed below IN ONE SINGLE PARALLEL TURN (issue all read_file calls at once), then immediately call `finish` with the exact JSON array of 16 objects (in the exact same order).

GRID COORDINATES:
Each image has a semi-transparent perspective grid with tile coordinates `r,c` printed inside each tile.
Cyan outlines = walkable ground tiles; yellow outlines = elevated high-ground tiles; red outlines = enemy spawn boxes; blue outlines = defense objective boxes.

STRICT ANNOTATION RULES:
1. `ok`: Set `false` ONLY if:
   - NOT active combat (menu, loading, pause overlay, victory/defeat screen, tutorial dialog), OR
   - Camera is shifted sideways (`view_side`) because an operator is selected (large operator portrait/skill box on the left side + yellow/orange attack-range diamond covering tiles, causing the grid to shift off brick seams!).
   Otherwise set `ok: true` (even if 0 enemies are currently visible — return empty `g:[], air:[], boss:[]`).

2. THREE MUTUALLY EXCLUSIVE ENEMY CHANNELS (DO NOT double-count the same enemy in both `g` and `boss`!):
   - `g`: Normal/regular GROUND enemies as `[r, c, count]` (soldiers, slugs, hounds, crossbowmen, casters, defenders, spiders, crawlers, seaborn, ghosts, ink spirits, etc.). Count stacked enemies accurately (`count = 1, 2, 3, ...`).
   - `air`: FLYING / AERIAL enemies as `[r, c, count]` (drones, arts master drones, bomb drones, flying casters, airborne units). Anchor to the tile directly under their shadow/visual body `(r,c)` (may be above elevated tiles).
   - `boss`: BOSSES & VISIBLY GIANT ELITES as `[r, c, count]` (e.g., Pompeii giant volcanic slug in OF-8, FrostNova in 6-16, Talulah in JT8-2, Patriot in 7-18, Mudrock Colossus/Giant Golems in TW-8, Giant Crocodile/High Priest in RI-8, Giant Ink Spirit in WR-8, Ice Shieldguards/Commanders with boss HP bar or visibly oversized sprite).
     * Mobile boss/giant: anchor to the SINGLE tile `(r,c)` where its FEET / base shadow touch the ground (NOT where its head extends upward!).
     * Fixed multi-tile boss: mark every hittable body tile with `count=1`.

3. STRICT ZERO FALSE POSITIVES (NEVER label these as enemies!):
   - ALLIED OPERATORS (standing inside a square white/blue/orange deployment pad, green HP bar, blue SP bar, yellow ready-skill badge, or facing arrow).
   - MAP DEVICES / TERRAIN / PROPS: red/blue spawn/goal boxes, roadblocks (1-7), Gramophone towers (TW-8), volcanic lava geysers (OF-8), Originium Ice Altars (6-5), mushrooms/stumps (RI-8), puddles/bridges/ink tiles (WR-8), civilians, mines, or allied summons/turrets.
   - COMBAT VFX: explosions, fire, ice shards, cyan slashes, lightning, death-shatter particles, red enemy path preview lines, damage numbers. Set `vfx: 1` if heavy combat VFX appears on screen, else `0`.

4. FEET-ANCHORING: For tall sprites whose body extends into the row above, ALWAYS assign the tile `(r,c)` of their FEET / red HP bar / ground shadow.
"""


async def run_one_batch(b):
    bid = b["batch_id"]
    out_p = LABELS_DIR / f"{bid}.json"
    if out_p.exists():
        data = json.loads(out_p.read_text())
        if isinstance(data, list) and len(data) == len(b["frames"]):
            return (bid, True, len(data))

    lines = [f"- `{fr['f']}` ({fr['stage']}, {fr['rows']}x{fr['cols']}): {fr['som']}" for fr in b["frames"]]
    prompt = (
        f"Batch {bid}: Annotate these {len(b['frames'])} Arknights SoM frames.\n\n"
        + INSTRUCTIONS
        + "\nFILES TO READ IN PARALLEL:\n"
        + "\n".join(lines)
    )

    last_err = None
    for attempt in range(2):
        try:
            res = await agent(
                prompt,
                schema=BATCH_SCHEMA,
                role=f"Flash SoM {bid}" + (" (retry)" if attempt else ""),
                type_name="research",
                model="flash",
            )
            if isinstance(res, list) and len(res) == len(b["frames"]):
                # Attach metadata from manifest
                by_f = {fr["f"]: fr for fr in b["frames"]}
                enriched = []
                for item in res:
                    fid = item["f"]
                    meta = by_f.get(fid, {})
                    enriched.append({
                        **item,
                        "stage": meta.get("stage", ""),
                        "split_role": meta.get("split_role", ""),
                        "raw": meta.get("raw", ""),
                        "som": meta.get("som", ""),
                        "bg": meta.get("bg", ""),
                        "rows": meta.get("rows", 0),
                        "cols": meta.get("cols", 0),
                    })
                out_p.write_text(json.dumps(enriched, indent=2, ensure_ascii=False))
                return (bid, True, len(enriched))
            last_err = f"wrong length: got {len(res) if isinstance(res, list) else type(res)} expected {len(b['frames'])}"
        except Exception as e:
            last_err = str(e)
    log(f"FAILED {bid}: {last_err}")
    return (bid, False, last_err)


phase("Parallel Flash 3-Channel SoM Annotation (38 batches / 608 frames)")
WAVE_SIZE = 10
all_status = []
for start in range(0, len(batches), WAVE_SIZE):
    wave = batches[start:start + WAVE_SIZE]
    wave_idx = start // WAVE_SIZE + 1
    log(f"Starting Wave {wave_idx}: {[b['batch_id'] for b in wave]}")
    res = await parallel(wave, run_one_batch)
    ok_cnt = sum(1 for _, ok, _ in res if ok)
    log(f"Wave {wave_idx} done: {ok_cnt}/{len(wave)} batches OK")
    all_status.extend(res)

phase("Merge & Summary")
merged = []
for b in batches:
    p = LABELS_DIR / f"{b['batch_id']}.json"
    if p.exists():
        merged.extend(json.loads(p.read_text()))

merged_path = OUT_DIR / "all_labels_phase1.json"
merged_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
ok_frames = sum(1 for r in merged if r.get("ok"))
g_tot = sum(sum(x[2] for x in r["g"]) for r in merged if r.get("ok"))
a_tot = sum(sum(x[2] for x in r["air"]) for r in merged if r.get("ok"))
b_tot = sum(sum(x[2] for x in r["boss"]) for r in merged if r.get("ok"))
log(f"MERGED {len(merged)}/{manifest['n_frames']} frames -> {merged_path}")
log(f"ok=True: {ok_frames} | ground_instances={g_tot} | air_instances={a_tot} | boss_instances={b_tot}")
print(json.dumps({
    "batches_ok": sum(1 for _, ok, _ in all_status if ok),
    "batches_total": len(batches),
    "frames_merged": len(merged),
    "ok_frames": ok_frames,
    "ground_instances": g_tot,
    "air_instances": a_tot,
    "boss_instances": b_tot,
    "merged_path": str(merged_path),
}))
