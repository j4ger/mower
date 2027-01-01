/**
 * V12.0 Playable Operator Roster, Compositional Primitives, Range-Grid & Per-Skill Builder (`build_ops_v12.mjs`).
 *
 * Generates:
 *  - `ops_v12.json`: All @aue/sim-verified playable 3★-6★ operators (~415 total: ~391 train + 24 balanced unseen)
 *    with BOTH natural `build` AND uniform `e2_30_build`.
 *  - `ops_skills_v12.json`: Exact 60-dim `op_static_by_skill[3][60]` + 32-dim `skill_feats[3][32]`
 *    + `skill_mask[3]` + flattened `[2, 9, 11]` `range_grid_by_skill[3][198]` (0/1 uint8 ints).
 *
 * Preserves exact `UNSEEN_24_SET` (`ORIGINAL_UNSEEN_16 + EXTRA_UNSEEN_8`) for apples-to-apples longitudinal comparison with V11.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  OP_STATIC_DIM,
  RANGE_CH,
  RANGE_H,
  RANGE_W,
  RANGE_GRID_ONE_U8,
  MAX_SKILLS,
  SKILL_FEAT_DIM,
  SKILL_FEAT_NAMES,
  patchBearerBlockZero,
  patchSingleBearerOp,
  extractOpStaticAndMeta,
  buildSkillFeats32,
} from './obs_encoder_v12.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SCRATCH_ROOT = path.resolve(__dirname, '..');

function arg(name, def) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}

const AUE_DIR = path.resolve(arg('--aue', path.join(SCRATCH_ROOT, 'aue')));
const STAGES_FILE = path.resolve(arg('--stages', path.join(__dirname, 'extracted_stages_v8_clean.json')));
const LEGACY_OPS_FILE = path.resolve(arg('--legacy-ops', path.join(__dirname, 'ops_v8_200.json')));
const OUT_OPS_FILE = path.resolve(arg('--out-ops', path.join(__dirname, 'ops_v12.json')));
const OUT_SKILLS_FILE = path.resolve(arg('--out-skills', path.join(__dirname, 'ops_skills_v12.json')));

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const opsMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/operators.js')).href);

const { createWorld, step } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;
const { ROSTER, loadTraining } = opsMod;

const PROF_TO_GRP = {
  PIONEER: 0,
  WARRIOR: 1,
  TANK: 2,
  SNIPER: 3,
  CASTER: 4,
  MEDIC: 5,
  SUPPORT: 6,
  SPECIAL: 6,
};

// Original 16 unseen ops (preserved 100% for longitudinal continuity)
const ORIGINAL_UNSEEN_16 = [
  'char_115_headbr', // Zima (PIONEER, 5★)
  'char_017_huang',  // Blaze (WARRIOR, 6★)
  'char_143_ghost',  // Specter (WARRIOR, 5★)
  'char_148_nearl',  // Nearl (TANK, 5★)
  'char_129_bluep',  // Blue Poison (SNIPER, 5★)
  'char_133_mm',     // May (SNIPER, 4★)
  'char_134_ifrit',  // Ifrit (CASTER, 6★)
  'char_179_cgbird', // Nightingale (MEDIC, 6★)
  'char_220_grani',  // Grani (PIONEER, 5★)
  'char_479_sleach', // Saileach (PIONEER, 6★)
  'char_106_franka', // Franka (WARRIOR, 5★)
  'char_188_helage', // Hellagur (WARRIOR, 6★)
  'char_311_mudrok', // Mudrock (TANK, 6★)
  'char_340_shwaz',  // Schwarz (SNIPER, 6★)
  'char_2013_cerber',// Ceobe (CASTER, 6★)
  'char_171_bldsk',  // Warfarin (MEDIC, 5★)
];

// 8 carefully chosen unseen ops to balance ALL 8 classes (Supporters, Specialists, AoE Caster, 3★-4★)
const EXTRA_UNSEEN_8 = [
  'char_195_glassb', // Istina (SUPPORT slower, 5★)
  'char_174_slbell', // Pramanix (SUPPORT hexer, 5★)
  'char_183_skgoat', // Earthspirit (SUPPORT slower, 4★)
  'char_243_waaifu', // Waai Fu (SPECIAL fast-redeploy executor, 5★)
  'char_4036_forcer',// Enforcer (SPECIAL pusher, 5★)
  'char_4105_almond',// Almond (SPECIAL hookmaster, 5★)
  'char_373_lionhd', // Leonhardt (CASTER AoE splashcaster, 5★)
  'char_209_ardign', // Cardigan (TANK protector, 3★)
];

const UNSEEN_24_SET = new Set([...ORIGINAL_UNSEEN_16, ...EXTRA_UNSEEN_8]);

function isExcludedNpc(id) {
  // Filter out IS reserve NPCs (char_504..514) and Stronghold Protocol NPCs (char_600..617)
  if (/^char_(50[4-9]|51[0-4]|6\d\d)_/.test(id)) return true;
  return false;
}

function getTalentDesc(tr) {
  const parts = [];
  for (const group of tr.talents ?? []) {
    const last = group?.[group.length - 1];
    if (last?.description) parts.push(last.description);
  }
  return parts.join(' ');
}

function getSkillDesc(tr, sIdx, skillLevel) {
  const slot = tr.skills?.[sIdx];
  if (!slot || !Array.isArray(slot.levels) || slot.levels.length === 0) return '';
  const lvIdx = Math.min(Math.max(1, skillLevel ?? 7), slot.levels.length) - 1;
  return slot.levels[lvIdx]?.description ?? '';
}

function makeE230Build(tr, defaultSkill) {
  const maxElite = Math.max(0, (tr.phases?.length ?? 1) - 1);
  const elite = Math.min(maxElite, 2);
  const maxLv = tr.phases?.[elite]?.maxLevel ?? 30;
  const level = Math.min(maxLv, 30);
  const skSlot = tr.skills?.[defaultSkill];
  const maxSkLv = skSlot?.levels?.length ?? 7;
  const skillLevel = Math.min(maxSkLv, 7);
  return {
    elite,
    level,
    potential: 1,
    trust: 50,
    skill: defaultSkill,
    skillLevel,
  };
}

function makeNaturalBuild(tr, legacyEntry) {
  if (legacyEntry?.build) {
    const b = { ...legacyEntry.build };
    const slot = tr.skills?.[b.skill];
    if (!slot || slot.phase > b.elite) {
      const unlocked = tr.skills.map((s, i) => (s && s.phase <= b.elite ? i : -1)).filter((i) => i >= 0);
      b.skill = unlocked[unlocked.length - 1] ?? 0;
    }
    return b;
  }
  const maxElite = Math.max(0, (tr.phases?.length ?? 1) - 1);
  let elite = maxElite;
  let level = 30;
  if (tr.rarity >= 4) {
    elite = Math.min(maxElite, 2);
    level = Math.min(tr.phases[elite].maxLevel, 30);
  } else {
    elite = Math.min(maxElite, 1);
    level = Math.min(tr.phases[elite].maxLevel, 55);
  }
  const unlocked = tr.skills.map((s, i) => (s && s.phase <= elite ? i : -1)).filter((i) => i >= 0);
  const defaultSkill = unlocked[unlocked.length - 1] ?? 0;
  const maxSkLv = tr.skills?.[defaultSkill]?.levels?.length ?? 7;
  return {
    elite,
    level,
    potential: 1,
    trust: 50,
    skill: defaultSkill,
    skillLevel: Math.min(maxSkLv, 7),
  };
}

// =========================================================================
// Main build
// =========================================================================
const t0 = performance.now();
const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const dummyStageId = 'main_00-11' in allStages ? 'main_00-11' : Object.keys(allStages)[0];
const customSource = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, ...allStages } };

const legacyOps = fs.existsSync(LEGACY_OPS_FILE) ? JSON.parse(fs.readFileSync(LEGACY_OPS_FILE, 'utf8')) : [];
const legacyById = new Map(legacyOps.map((o) => [o.id, o]));

const candidateIds = Object.keys(ROSTER)
  .filter((id) => !isExcludedNpc(id) && (ROSTER[id].rarity ?? 0) >= 3)
  .sort();

const verifiedOps = [];
const verifiedSkillRecs = [];
const skipped = [];

const profCountsAll = {};
const profCountsUnseen = {};
const rarityCountsAll = {};
const primCounts = new Array(15).fill(0);

for (const id of candidateIds) {
  let tr;
  try {
    tr = await loadTraining(id);
  } catch (e) {
    skipped.push({ id, reason: `loadTraining: ${e.message}` });
    continue;
  }

  const legacy = legacyById.get(id);
  const natBuild = makeNaturalBuild(tr, legacy);
  const e230Build = makeE230Build(tr, natBuild.skill);

  const maxElite = Math.max(natBuild.elite, e230Build.elite);
  const unlockedNat = [];
  const unlockedAll = [];
  for (let s = 0; s < MAX_SKILLS; s++) {
    const slot = tr.skills[s] ?? null;
    if (slot && slot.phase <= natBuild.elite) unlockedNat.push(s);
    if (slot && slot.phase <= maxElite) unlockedAll.push(s);
  }
  if (unlockedNat.length === 0) {
    skipped.push({ id, reason: 'no unlocked skills' });
    continue;
  }

  let ok = true;
  const opStaticBySkill = [
    new Array(OP_STATIC_DIM).fill(0),
    new Array(OP_STATIC_DIM).fill(0),
    new Array(OP_STATIC_DIM).fill(0),
  ];
  const skillFeats = [
    new Array(SKILL_FEAT_DIM).fill(0),
    new Array(SKILL_FEAT_DIM).fill(0),
    new Array(SKILL_FEAT_DIM).fill(0),
  ];
  const rangeGridBySkill = [
    new Array(RANGE_GRID_ONE_U8).fill(0),
    new Array(RANGE_GRID_ONE_U8).fill(0),
    new Array(RANGE_GRID_ONE_U8).fill(0),
  ];
  const skillMask = [0, 0, 0];
  const skillMeta = [null, null, null];
  const talentDesc = getTalentDesc(tr);
  const grp = legacy?.grp ?? (PROF_TO_GRP[tr.profession] ?? 6);
  const shortName = legacy?.short ?? (tr.name ? tr.name.slice(0, 1) : id.slice(-2));

  try {
    const decks = unlockedAll.map((s) => {
      const slot = tr.skills[s];
      const useBuild = (slot && slot.phase <= natBuild.elite) ? natBuild : e230Build;
      return [{ id, build: { ...useBuild, skill: s } }];
    });
    decks.push([{ id, build: { ...e230Build } }]);
    let mc = await matchContent(
      { level: dummyStageId, difficulty: 'NORMAL', seed: 42, decks },
      { source: customSource },
    );
    mc = patchBearerBlockZero(mc);

    const summonOwners = new Set();
    for (const [, sDef] of Object.entries(mc.operators)) {
      if (sDef && sDef.summoner) summonOwners.add(sDef.summoner);
    }

    // 10-frame live sim smoke test with the default skill deck
    const defDi = Math.max(0, unlockedAll.indexOf(natBuild.skill));
    const soloContent = { ...mc, decks: [mc.decks[defDi]] };
    const w = createWorld(soloContent, { seed: 42, players: 1 });
    for (let f = 0; f < 10; f++) step(w, soloContent, []);

    for (let ui = 0; ui < unlockedAll.length; ui++) {
      const sIdx = unlockedAll[ui];
      const slot = tr.skills[sIdx];
      const isNatUnlocked = !!(slot && slot.phase <= natBuild.elite);
      const useBuild = isNatUnlocked ? natBuild : e230Build;
      const key = mc.decks[ui][0];
      const opDef = patchSingleBearerOp(mc.operators[key]);
      const rawDesc = getSkillDesc(tr, sIdx, useBuild.skillLevel);
      const hasSummons = summonOwners.has(key);
      const { feats, meta } = extractOpStaticAndMeta(simMod, opDef, shortName, grp, rawDesc, talentDesc, hasSummons);
      for (let fi = 0; fi < OP_STATIC_DIM; fi++) {
        if (!Number.isFinite(feats[fi])) throw new Error(`Non-finite op_static[${fi}]`);
      }
      if (!meta.rangeGrid198 || meta.rangeGrid198.length !== RANGE_GRID_ONE_U8) {
        throw new Error(`Bad rangeGrid198 len for ${id}`);
      }
      for (let ri = 0; ri < RANGE_GRID_ONE_U8; ri++) {
        const v = meta.rangeGrid198[ri];
        if (v !== 0 && v !== 1) throw new Error(`Bad rangeGrid byte ${v} for ${id}`);
      }

      skillMask[sIdx] = isNatUnlocked ? 1 : 0;
      opStaticBySkill[sIdx] = Array.from(feats, (v) => +v.toFixed(6));
      skillFeats[sIdx] = buildSkillFeats32(feats, opDef);
      rangeGridBySkill[sIdx] = Array.from(meta.rangeGrid198);
      if (sIdx === natBuild.skill) {
        for (let pi = 0; pi < 15; pi++) {
          if (feats[45 + pi] > 0.5) primCounts[pi]++;
        }
      }
      skillMeta[sIdx] = {
        skillId: opDef.skill?.id ?? tr.skills[sIdx]?.id ?? '',
        name: tr.skills[sIdx]?.name ?? '',
        phase: tr.skills[sIdx]?.phase ?? 0,
        type: opDef.skill?.type ?? 'PASSIVE',
        spType: opDef.skill?.sp ?? 'none',
        spCost: opDef.skill?.cost ?? 0,
        initSp: opDef.skill?.init ?? 0,
        duration: opDef.skill?.duration ?? 0,
        forever: !!meta.isForever,
        stoppable: !!meta.canStop,
        ammo: !!meta.isAmmo,
        dpsMult: +meta.skillDpsMult.toFixed(4),
        cycleUptime: +feats[23].toFixed(4),
        baseTaunt: meta.baseTaunt,
        hasSelfShieldOrInvuln: !!meta.hasSelfShieldOrInvuln,
        hasGlobalRange: !!meta.hasGlobalRange,
        hasSummonOrToken: !!meta.hasSummonOrToken,
      };
    }
  } catch (e) {
    ok = false;
    skipped.push({ id, reason: `simVerify: ${e.message}` });
  }

  if (!ok) continue;

  const isUnseen = UNSEEN_24_SET.has(id);
  profCountsAll[tr.profession] = (profCountsAll[tr.profession] ?? 0) + 1;
  rarityCountsAll[tr.rarity] = (rarityCountsAll[tr.rarity] ?? 0) + 1;
  if (isUnseen) profCountsUnseen[tr.profession] = (profCountsUnseen[tr.profession] ?? 0) + 1;

  verifiedOps.push({
    id,
    name: tr.name,
    short: shortName,
    grp,
    profession: tr.profession,
    branch: tr.branch,
    rarity: tr.rarity,
    unseen: isUnseen,
    build: natBuild,
    e2_30_build: e230Build,
  });

  verifiedSkillRecs.push({
    id,
    name: tr.name,
    short: shortName,
    grp,
    unseen: isUnseen,
    rarity: tr.rarity,
    profession: tr.profession,
    branch: tr.branch,
    build: natBuild,
    e2_30_build: e230Build,
    default_skill: natBuild.skill,
    unlocked_skills: unlockedNat.length,
    skill_mask: skillMask,
    op_static_by_skill: opStaticBySkill,
    skill_feats: skillFeats,
    range_grid_by_skill: rangeGridBySkill,
    skill_meta: skillMeta,
  });
}

// Verify all 24 unseen ops are present!
const foundUnseen = verifiedOps.filter((o) => o.unseen);
if (foundUnseen.length !== 24) {
  throw new Error(`Expected 24 unseen ops, got ${foundUnseen.length}`);
}

fs.writeFileSync(OUT_OPS_FILE, JSON.stringify(verifiedOps, null, 2));
fs.writeFileSync(OUT_SKILLS_FILE, JSON.stringify({
  version: 'v12',
  op_static_dim: OP_STATIC_DIM,
  skill_feat_dim: SKILL_FEAT_DIM,
  skill_feat_names: SKILL_FEAT_NAMES,
  range_ch: RANGE_CH,
  range_h: RANGE_H,
  range_w: RANGE_W,
  range_grid_one_u8: RANGE_GRID_ONE_U8,
  total_ops: verifiedOps.length,
  train_ops: verifiedOps.length - foundUnseen.length,
  unseen_ops: foundUnseen.length,
  operators: verifiedSkillRecs,
}));

const dt = ((performance.now() - t0) / 1000).toFixed(2);
console.log(`[build_ops_v12] Done in ${dt}s`);
console.log(`  Total verified playable ops: ${verifiedOps.length} (train=${verifiedOps.length - foundUnseen.length}, unseen=${foundUnseen.length}, skipped=${skipped.length})`);
console.log(`  By profession (all):`, profCountsAll);
console.log(`  By profession (unseen 24):`, profCountsUnseen);
console.log(`  By rarity (all):`, rarityCountsAll);
console.log(`  V12 default-skill primitive counts [45..59]:`, {
  trueDmg: primCounts[0], elemDmg: primCounts[1], stun: primCounts[2], slowBind: primCounts[3],
  shift: primCounts[4], shred: primCounts[5], allyBuff: primCounts[6], stealthCamo: primCounts[7],
  multiTgt: primCounts[8], tgtNormGt05: primCounts[9], globalRng: primCounts[10], summonToken: primCounts[11],
  dodgeReduct: primCounts[12], reviveUndying: primCounts[13], rngAreaGt05: primCounts[14],
});
if (skipped.length > 0) console.log(`  Skipped sample:`, skipped.slice(0, 10));
