/**
 * V11 Expanded Playable Operator Roster & Per-Skill Feature Builder (`build_ops_v11.mjs`).
 *
 * Generates:
 *  - `ops_v11.json`: All @aue/sim-verified playable 3★-6★ operators (~400+ total: ~390+ train + 24 balanced unseen)
 *    with BOTH original/natural `build` AND uniform `e2_30_build` (`elite=min(maxElite,2), level=min(maxLv,30), skillLevel=7, potential=1, trust=50`).
 *  - `ops_skills_v11.json`: Exact 45-dim `op_static_by_skill[3][45]` + 24-dim `skill_feats[3][24]` with V11 fixes
 *    (isForever, skillDpsMult, baseTauntNorm, hasSelfShieldOrInvuln).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  OP_STATIC_DIM,
  patchBearerBlockZero,
  patchSingleBearerOp,
  extractOpStaticAndMeta,
} from './obs_encoder_v11.mjs';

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
const OUT_OPS_FILE = path.resolve(arg('--out-ops', path.join(__dirname, 'ops_v11.json')));
const OUT_SKILLS_FILE = path.resolve(arg('--out-skills', path.join(__dirname, 'ops_skills_v11.json')));

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const opsMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/operators.js')).href);

const { createWorld, step } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;
const { ROSTER, loadTraining } = opsMod;

const MAX_SKILLS = 3;
const SKILL_FEAT_DIM = 24;
const SKILL_FEAT_NAMES = [
  'spCostNorm', 'initSpNorm', 'initSpRatio', 'durationNorm', 'isForever',
  'isManual', 'isAuto', 'isPassive', 'spTypeTime', 'spTypeAttack',
  'spTypeHurt', 'canStop', 'isAmmo', 'dpsMultNorm', 'cycleUptime',
  'rangeExpand', 'rangeDeltaNorm', 'isDpGen', 'hasHeal', 'dropsBlock',
  'addsDefOrBlock', 'isAoe', 'isArtsOrTrue', 'canHitAir',
];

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
    // Ensure skill is unlocked at b.elite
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
  if (tr.rarity >= 6) {
    elite = Math.min(maxElite, 2);
    level = Math.min(tr.phases[elite].maxLevel, 30);
  } else if (tr.rarity === 5) {
    elite = Math.min(maxElite, 2);
    level = Math.min(tr.phases[elite].maxLevel, 30);
  } else if (tr.rarity === 4) {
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

function buildSkillFeats24(feats45, opDef) {
  const sk = opDef.skill ?? {};
  const arr = [
    feats45[26], // spCostNorm
    Math.min(2.0, (sk.init ?? 0) / 50.0), // initSpNorm
    feats45[27], // initSpRatio
    feats45[28], // durationNorm
    feats45[29], // isForever
    feats45[12], // isManual
    feats45[30], // isAuto
    feats45[31], // isPassive
    feats45[32], // spTypeTime
    feats45[33], // spTypeAttack
    feats45[34], // spTypeHurt
    feats45[13], // canStop
    feats45[35], // isAmmo
    feats45[22], // dpsMultNorm
    feats45[23], // cycleUptime
    feats45[25], // rangeExpand
    feats45[36], // rangeDeltaNorm
    feats45[21], // isDpGen
    feats45[19], // hasHeal
    feats45[18], // dropsBlock
    feats45[37], // addsDefOrBlock
    feats45[17], // isAoe
    feats45[3],  // isArtsOrTrue
    feats45[16], // canHitAir
  ];
  return arr.map((v) => {
    if (!Number.isFinite(v)) throw new Error(`Non-finite skill feat for ${opDef.char}`);
    return +v.toFixed(6);
  });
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

// Collect candidate playable 3★-6★ operators
const candidateIds = Object.keys(ROSTER)
  .filter((id) => !isExcludedNpc(id) && (ROSTER[id].rarity ?? 0) >= 3)
  .sort();

const verifiedOps = [];
const verifiedSkillRecs = [];
const skipped = [];

const profCountsAll = {};
const profCountsUnseen = {};
const rarityCountsAll = {};

// Validate each candidate via matchContent + 10-frame live sim boot smoke test!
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

  // Test ALL skills with slot.phase <= max(natBuild.elite, e230Build.elite) AND default e2_30 build in @aue/sim!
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
      const { feats, meta } = extractOpStaticAndMeta(simMod, opDef, shortName, grp, rawDesc, talentDesc);
      for (let fi = 0; fi < OP_STATIC_DIM; fi++) {
        if (!Number.isFinite(feats[fi])) throw new Error(`Non-finite op_static[${fi}]`);
      }
      skillMask[sIdx] = isNatUnlocked ? 1 : 0;
      opStaticBySkill[sIdx] = Array.from(feats, (v) => +v.toFixed(6));
      skillFeats[sIdx] = buildSkillFeats24(feats, opDef);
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
  version: 'v11',
  op_static_dim: OP_STATIC_DIM,
  skill_feat_dim: SKILL_FEAT_DIM,
  skill_feat_names: SKILL_FEAT_NAMES,
  total_ops: verifiedOps.length,
  train_ops: verifiedOps.length - foundUnseen.length,
  unseen_ops: foundUnseen.length,
  operators: verifiedSkillRecs,
}));

const dt = ((performance.now() - t0) / 1000).toFixed(2);
console.log(`[build_ops_v11] Done in ${dt}s`);
console.log(`  Total verified playable ops: ${verifiedOps.length} (train=${verifiedOps.length - foundUnseen.length}, unseen=${foundUnseen.length}, skipped=${skipped.length})`);
console.log(`  By profession (all):`, profCountsAll);
console.log(`  By profession (unseen 24):`, profCountsUnseen);
console.log(`  By rarity (all):`, rarityCountsAll);
if (skipped.length > 0) console.log(`  Skipped sample:`, skipped.slice(0, 10));
