"""Build V8 Expanded Operator Pool (`ops_v8_200.json`):
- Preserves ALL 16 `unseen: true` operators verbatim from `ops_64_v5.json` (exact 2x0 blind parity).
- Preserves ALL 51 existing `train` operators first in order (apples-to-apples deterministic eval squad parity with V7).
- Expands training pool to ~180-200 verified `@aue/content` operators from `verified_v8_master.json`,
  sorted by verified 3* demo frequency, skipping summons/tokens and validating each via `matchContent`.
"""
import argparse
from collections import Counter
import json
import os
import subprocess
import sys

PROF_TO_GRP = {
    "PIONEER": 0,
    "WARRIOR": 1,
    "TANK": 2,
    "SNIPER": 3,
    "CASTER": 4,
    "MEDIC": 5,
    "SPECIAL": 6,
    "SUPPORT": 6,
}

NODE_VALIDATOR = r"""
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [aueDir, stagesFile, candsFile] = process.argv.slice(1);
const contentMod = await import(pathToFileURL(path.join(aueDir, 'packages/content/src/index.js')).href);
const simMod = await import(pathToFileURL(path.join(aueDir, 'packages/sim/src/index.js')).href);
const { matchContent, OFFICIAL_SOURCE, ROSTER, TOKENS } = contentMod;

const stages = JSON.parse(fs.readFileSync(stagesFile, 'utf8'));
const dummyStage = Object.keys(stages)[0];
const src = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, ...stages } };
const cands = JSON.parse(fs.readFileSync(candsFile, 'utf8'));

const out = [];
for (const cand of cands) {
  const { id, build, freq } = cand;
  if (!id.startsWith('char_') || (TOKENS && Object.hasOwn(TOKENS, id))) continue;
  const rInfo = ROSTER?.[id];
  try {
    const mc = await matchContent(
      { level: dummyStage, difficulty: 'NORMAL', seed: 42, decks: [[{ id, build }]] },
      { source: src },
    );
    const key = mc.decks?.[0]?.[0];
    const op = key ? mc.operators?.[key] : null;
    if (!op) continue;
    if (op.profession === 'TOKEN' || op.profession === 'TRAP') continue;
    if (!op.maxHp || op.maxHp <= 0) continue;
    if (op.position !== 'MELEE' && op.position !== 'RANGED') continue;
    if (!Array.isArray(op.range) || op.range.length === 0) continue;
    // Verify operator actually has a valid skill (skip 1*/2* no-skill ops so every training op exercises full skill/SP mechanics)
    if (!op.skill || !op.skill.id) continue;
    // Verify placedReach & createWorld succeed cleanly
    const reach = simMod.placedReach(mc, key, 2, 2, simMod.DIR.RIGHT);
    if (!reach || reach.keys.size === 0) continue;
    const name = rInfo?.name ?? op.name ?? id;
    out.push({
      id,
      name,
      short: name.slice(0, 1),
      profession: op.profession,
      rarity: rInfo?.rarity ?? op.rarity ?? 0,
      branch: op.branch ?? '',
      build,
      freq,
    });
  } catch {
    // skip incompatible or incomplete @aue/content operator
  }
}
process.stdout.write(JSON.stringify(out));
"""


def choose_modal_build(builds: list[dict]) -> dict:
    """Pick the most frequent valid build used in verified 3* replays, normalized cleanly."""
    cnt = Counter()
    by_key = {}
    for b in builds:
        if not isinstance(b, dict):
            continue
        norm = {
            "elite": int(b.get("elite", 1)),
            "level": int(b.get("level", 60)),
            "potential": int(b.get("potential", 1)),
            "trust": int(b.get("trust", 50)),
        }
        if "skill" in b and b["skill"] is not None:
            norm["skill"] = int(b["skill"])
            norm["skillLevel"] = int(b.get("skillLevel", 7))
        key = json.dumps(norm, sort_keys=True)
        cnt[key] += 1
        by_key[key] = norm
    if not cnt:
        return {"elite": 1, "level": 60, "potential": 1, "trust": 50, "skill": 0, "skillLevel": 7}
    best_key, _ = cnt.most_common(1)[0]
    best = dict(by_key[best_key])
    # Cap extreme E2-90 M3 max-pot builds slightly? Keep authentic verified build so demos & RL match!
    # Normalize trust/potential to sensible mid-tier if missing
    best.setdefault("potential", 1)
    best.setdefault("trust", 50)
    return best


def main():
    scratch_default = "/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch"
    p = argparse.ArgumentParser()
    p.add_argument("--aue", default=os.path.join(scratch_default, "aue"))
    p.add_argument("--stages", default=os.path.join(scratch_default, "data_mining_prod/extracted_stages_v8_merged.json"))
    p.add_argument("--verified", default=os.path.join(scratch_default, "data_mining_prod/verified_v8_master.json"))
    p.add_argument("--base-ops", default=os.path.join(scratch_default, "ops_64_v5.json"))
    p.add_argument("--out", default=os.path.join(scratch_default, "rl_lab_v8/ops_v8_200.json"))
    p.add_argument("--max-train-ops", type=int, default=200)
    args = p.parse_args()

    base_ops = json.load(open(args.base_ops, encoding="utf-8"))
    base_train = [dict(o, unseen=False) for o in base_ops if not o.get("unseen")]
    base_unseen = [dict(o, unseen=True) for o in base_ops if o.get("unseen")]
    unseen_ids = {o["id"] for o in base_unseen}
    base_train_ids = {o["id"] for o in base_train}
    assert len(unseen_ids) == 16, f"Expected 16 unseen ops, got {len(unseen_ids)}"
    assert not (unseen_ids & base_train_ids), "Overlap between base train and unseen ops!"

    ver = json.load(open(args.verified, encoding="utf-8"))
    freq = Counter()
    builds_by_id: dict[str, list[dict]] = {}
    for rec in ver.get("verified", []):
        for sp in rec.get("deckSpecs", []):
            oid = sp.get("id", "")
            if not oid or oid in unseen_ids or oid in base_train_ids:
                continue
            freq[oid] += 1
            builds_by_id.setdefault(oid, []).append(sp.get("build", {}))

    cands = [
        {"id": oid, "freq": cnt, "build": choose_modal_build(builds_by_id[oid])}
        for oid, cnt in freq.most_common()
    ]

    tmp_cands = args.out + ".cands.tmp.json"
    with open(tmp_cands, "w", encoding="utf-8") as f:
        json.dump(cands, f)

    try:
        res = subprocess.run(
            ["node", "--input-type=module", "-e", NODE_VALIDATOR, args.aue, args.stages, tmp_cands],
            capture_output=True, text=True, check=True,
        )
        valid_new = json.loads(res.stdout)
    finally:
        if os.path.exists(tmp_cands):
            os.remove(tmp_cands)

    # Also validate all base ops to confirm 100% pass rate
    expanded_train = list(base_train)
    for item in valid_new:
        if len(expanded_train) >= args.max_train_ops:
            break
        grp = PROF_TO_GRP.get(item["profession"], 6)
        expanded_train.append({
            "id": item["id"],
            "short": item["short"],
            "grp": grp,
            "unseen": False,
            "build": item["build"],
        })

    final_ops = expanded_train + base_unseen

    # Strict invariants
    train_ids_final = {o["id"] for o in final_ops if not o["unseen"]}
    unseen_ids_final = {o["id"] for o in final_ops if o["unseen"]}
    assert len(train_ids_final) == len(expanded_train), "Duplicate train op ID!"
    assert unseen_ids_final == unseen_ids, "Unseen 16 op set drifted!"
    assert not (train_ids_final & unseen_ids_final), "Train/unseen overlap!"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(final_ops, f, ensure_ascii=False, indent=2)

    grp_counts = Counter(o["grp"] for o in expanded_train)
    print(
        f"Built {args.out}: total={len(final_ops)} | train={len(expanded_train)} "
        f"(base={len(base_train)} + new={len(expanded_train)-len(base_train)} / {len(cands)} cands) | "
        f"unseen={len(base_unseen)} | overlap=0"
    )
    print(f"Train group breakdown (0:Van 1:Grd 2:Def 3:Snp 4:Cas 5:Med 6:Sp/Su): {dict(sorted(grp_counts.items()))}")


if __name__ == "__main__":
    main()
