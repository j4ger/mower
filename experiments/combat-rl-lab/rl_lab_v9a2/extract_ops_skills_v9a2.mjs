/**
 * V9a-2 Operator + Per-Skill Metadata Extractor (`extract_ops_skills_v9a2.mjs`).
 *
 * Extracts real per-skill metadata from @aue/content & @aue/sim for ALL 216 operators
 * in `ops_v8_200.json` (200 train + 16 unseen 2x0 operators) into `ops_skills_v9a2.json`.
 *
 * Key guarantees:
 *  - ZERO crashes across 3★ (1 skill), 4★/5★ (2 skills), 6★ (3 skills), and E1 5★/6★
 *    whose S3 is not yet unlocked at `build.elite` (`slot.phase <= build.elite`).
 *  - For every unlocked (op, skill_j), extracts:
 *      1. Exact 26-dim `op_static_26` via `extractOpStaticAndMeta` (100% parity with
 *         CommanderV9Policy's `squad[8, 37]` slots `0..25`!).
 *      2. Rich 24-dim `skill_feats[3][24]` dedicated to `DraftSkillHeadV9a2`.
 *      3. Strict `skill_mask[3]` (`1` iff skill exists and `slot.phase <= build.elite`).
 *  - Reports full coverage statistics (1/2/3 skills, range/arts/block/heal/DP-gen shifts).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function arg(name, def) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}

const SCRATCH_ROOT = path.resolve(__dirname, '..');
const AUE_DIR = path.resolve(arg('--aue', path.join(SCRATCH_ROOT, 'aue')));
const V9_DIR = path.resolve(arg('--v9-dir', path.join(SCRATCH_ROOT, 'rl_lab_v9')));
const OPS_FILE = path.resolve(arg('--ops', path.join(V9_DIR, 'ops_v8_200.json')));
const STAGES_FILE = path.resolve(arg('--stages', path.join(V9_DIR, 'extracted_stages_v8_clean.json')));
const OUT_FILE = path.resolve(arg('--out', path.join(__dirname, 'ops_skills_v9a2.json')));

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const opsMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/operators.js')).href);
const obsMod = await import(pathToFileURL(path.join(V9_DIR, 'obs_encoder_v8.mjs')).href);

const { matchContent, OFFICIAL_SOURCE } = contentMod;
const { loadTraining } = opsMod;
const { extractOpStaticAndMeta, patchSingleBearerOp, OP_STATIC_DIM } = obsMod;

export const MAX_SKILLS = 3;
export const SKILL_FEAT_DIM = 24;
export const SKILL_FEAT_NAMES = [
  'spCostNorm',
  'initSpNorm',
  'initSpRatio',
  'durationNorm',
  'isForever',
  'isManual',
  'isAuto',
  'isPassive',
  'spTypeTime',
  'spTypeAttack',
  'spTypeHurt',
  'canStop',
  'isAmmo',
  'dpsMultNorm',
  'cycleUptime',
  'rangeExpand',
  'rangeDeltaNorm',
  'isDpGen',
  'hasHeal',
  'dropsBlock',
  'addsDefOrBlock',
  'isAoe',
  'isArtsOrTrue',
  'canHitAir',
];

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function num(v, def = 0) {
  return Number.isFinite(v) ? v : def;
}

/**
 * Extract 24-dim normalized skill feature vector + structured diagnostic flags
 * from a live @aue/sim OperatorDef and its corresponding @aue/content SkillLevel description.
 */
function extractSkillFeatures(opDef, skillSlot, build) {
  const tr = simMod.traits.traitOfDef(opDef) ?? {};
  const sk = opDef.skill ?? {};
  const bb = sk.bb ?? {};
  const ex = sk.extra ?? {};
  const exMods = ex.mods ?? {};
  const exAtk = ex.attack ?? {};
  const prof = opDef.profession ?? '';
  const branch = opDef.branch ?? '';

  const lvIdx = skillSlot ? Math.min(Math.max(1, build.skillLevel ?? 7), skillSlot.levels.length) - 1 : 0;
  const rawDesc = (skillSlot?.levels?.[lvIdx]?.description ?? '').replace(/<[^>]*>/g, '');

  const spCost = Math.max(0, num(sk.cost, 0));
  const initSp = Math.max(0, num(sk.init, 0));
  const spCostDenom = Math.max(1, spCost);
  const dur = num(sk.duration, 0);
  const isForever = (!!sk.forever || dur < 0) ? 1 : 0;

  const skType = sk.type ?? 'PASSIVE';
  const isManual = skType === 'MANUAL' ? 1 : 0;
  const isAuto = skType === 'AUTO' ? 1 : 0;
  const isPassive = skType === 'PASSIVE' ? 1 : 0;

  const spType = sk.sp ?? 'none';
  const spTypeTime = spType === 'time' ? 1 : 0;
  const spTypeAttack = spType === 'attack' ? 1 : 0;
  const spTypeHurt = spType === 'hurt' ? 1 : 0;

  const canStop = sk.stoppable ? 1 : 0;
  const isAmmo = sk.ammo ? 1 : 0;

  // DPS multiplier estimate (handles both plain keys and `attack@*` keys + extra.mods!)
  const bat = Math.max(0.4, num(opDef.baseAttackTime ?? opDef.attackInterval, 1.2));
  const rawAtkScale = num(bb.atk_scale ?? bb['attack@atk_scale'], 1.0);
  const rawAtkPct = Math.max(0, num(bb.atk, 0), num(exMods.atkPct, 0));
  const atkScale = Math.max(1.0, rawAtkScale * (1.0 + rawAtkPct));
  const hits = Math.max(
    1.0,
    num(bb.times ?? bb['attack@times'] ?? bb.attack_times ?? exAtk.times ?? exAtk.hits, 1.0),
  );
  const aspdBonus = Math.max(0, num(bb.attack_speed, 0), num(exMods.aspd, 0));
  const aspdMul = 1.0 + aspdBonus / 100.0;
  const rawBatDelta = num(bb.base_attack_time, 0);
  const batMul = rawBatDelta !== 0
    ? clamp(bat / Math.max(0.3, bat + rawBatDelta), 0.5, 2.5)
    : (num(exMods.batMul, 0) > 0 ? clamp(1.0 / exMods.batMul, 0.5, 2.5) : 1.0);
  const skillDpsMult = clamp(atkScale * hits * aspdMul * batMul, 1.0, 5.0);
  const dpsMultNorm = skillDpsMult / 5.0;

  const cycleUptime = isForever
    ? 1.0
    : (dur > 0 ? dur / (dur + spCostDenom) : 1.0 / (1.0 + spCostDenom * 0.25));

  // Range changes (expand, shrink, or global map!)
  const baseRangeCells = Array.isArray(opDef.range) ? opDef.range.length : 1;
  const rangeAll = !!sk.rangeAll;
  const rangeExtend = Math.max(0, num(bb.ability_range_forward_extend, 0), num(exMods.rangeExtend, 0));
  const hasExplicitRange = Array.isArray(sk.range) && sk.range.length > 0;
  const skillRangeCells = rangeAll
    ? 140
    : hasExplicitRange
      ? sk.range.length
      : (baseRangeCells + rangeExtend);
  const rangeChanged = (rangeAll || hasExplicitRange || rangeExtend > 0) ? 1 : 0;
  const rangeExpand = (rangeAll || skillRangeCells > baseRangeCells || rangeExtend > 0) ? 1 : 0;
  const rangeShrink = (!rangeAll && hasExplicitRange && skillRangeCells < baseRangeCells) ? 1 : 0;
  const rangeDeltaNorm = rangeAll
    ? 2.0
    : clamp((skillRangeCells - baseRangeCells) / 12.0, -1.0, 2.0);

  // DP generation (explicitly excludes cost-spending skills via `!sk.spend`)
  const hasCostSpend = num(sk.spend, 0) > 0;
  const isDpGen = (
    !hasCostSpend && (
      !!ex.costGain ||
      num(ex.cost, 0) > 0 ||
      num(bb.cost, 0) > 0 ||
      branch === 'bearer' ||
      /回复.*部署费用|获得.*部署费用/.test(rawDesc)
    )
  ) ? 1 : 0;

  // Healing (medic / ally heal / self regen / self heal on hit)
  const isHealPure = (prof === 'MEDIC' || !!tr.heal) ? 1 : 0;
  const hasHeal = (
    isHealPure ||
    !!ex.heal ||
    !!ex.allyHeal ||
    !!sk.heal ||
    num(bb.heal_scale, 0) > 0 ||
    num(bb['attack@heal_scale'], 0) > 0 ||
    num(bb.hp_recovery_per_sec, 0) > 0 ||
    num(bb.hp_recovery_per_sec_by_max_hp_ratio, 0) > 0 ||
    num(exAtk.selfHeal, 0) > 0 ||
    /治疗|恢复.*生命/.test(rawDesc)
  ) ? 1 : 0;

  // Block / Defensive changes
  const dropsBlock = (
    branch === 'bearer' ||
    exMods.blockCntMul === 0 ||
    num(bb.block_cnt, 0) < 0 ||
    num(exMods.blockCnt, 0) < 0 ||
    /阻挡数变为0|阻挡数-/.test(rawDesc)
  ) ? 1 : 0;

  const addsDefOrBlock = (
    num(bb.block_cnt, 0) > 0 ||
    num(exMods.blockCnt, 0) > 0 ||
    num(bb.def, 0) > 0 ||
    num(exMods.defPct, 0) > 0 ||
    num(exMods.defFlat, 0) > 0 ||
    num(bb.max_hp, 0) > 0 ||
    num(exMods.hpPct, 0) > 0 ||
    !!ex.barrier ||
    !!ex.flags?.undying
  ) ? 1 : 0;

  // AoE / multi-target
  const isAoe = (
    tr.splash != null ||
    tr.chain != null ||
    num(tr.fortress, 0) > 0 ||
    tr.targets === 'all' ||
    tr.targets === 'blockCnt' ||
    (typeof tr.targets === 'number' && tr.targets > 1) ||
    num(bb.max_target ?? bb['attack@max_target'], 1) > 1 ||
    num(exAtk.more, 0) > 0 ||
    !!exAtk.blocked ||
    (ex.bursts?.length ?? 0) > 0 ||
    (ex.opening?.length ?? 0) > 0
  ) ? 1 : 0;

  // Arts or True damage (base or skill-converted!)
  const isBaseArts = (opDef.dmgType === 'arts' || prof === 'CASTER' || prof === 'SUPPORT') ? 1 : 0;
  const skillMakesArts = (
    !!tr.skillArts ||
    exAtk.type === 'arts' ||
    exAtk.type === 'true' ||
    (ex.bursts?.some((b) => b.type === 'arts' || b.type === 'true') ?? false) ||
    /法术伤害|真实伤害/.test(rawDesc)
  ) ? 1 : 0;
  const isArtsOrTrue = (isBaseArts || skillMakesArts) ? 1 : 0;

  // Anti-air capability
  const canHitAir = (!isHealPure && !tr.noAttack && (!!tr.antiAir || /空中/.test(rawDesc))) ? 1 : 0;

  const feats = [
    clamp(spCost / 50.0, 0.0, 2.0),
    clamp(initSp / 50.0, 0.0, 2.0),
    clamp(initSp / spCostDenom, 0.0, 1.0),
    isForever ? 1.5 : clamp(dur / 40.0, 0.0, 2.0),
    isForever,
    isManual,
    isAuto,
    isPassive,
    spTypeTime,
    spTypeAttack,
    spTypeHurt,
    canStop,
    isAmmo,
    dpsMultNorm,
    cycleUptime,
    rangeExpand,
    rangeDeltaNorm,
    isDpGen,
    hasHeal,
    dropsBlock,
    addsDefOrBlock,
    isAoe,
    isArtsOrTrue,
    canHitAir,
  ];

  // Guarantee zero NaN/Inf
  for (let i = 0; i < feats.length; i++) {
    if (!Number.isFinite(feats[i])) {
      throw new Error(`Non-finite feature [${i}=${SKILL_FEAT_NAMES[i]}] for ${opDef.char} ${sk.id}`);
    }
    feats[i] = +feats[i].toFixed(6);
  }

  return {
    feats,
    flags: {
      rangeChanged,
      rangeExpand,
      rangeShrink,
      rangeAll: rangeAll ? 1 : 0,
      isArtsOrTrue,
      skillMakesArts,
      dropsBlock,
      addsDefOrBlock,
      hasHeal,
      isDpGen,
      isAoe,
      isManual,
      canHitAir,
    },
    meta: {
      skillId: sk.id ?? skillSlot?.id ?? '',
      name: skillSlot?.name ?? '',
      phase: skillSlot?.phase ?? 0,
      type: skType,
      spType,
      spCost,
      initSp,
      duration: dur,
      forever: !!isForever,
      stoppable: !!canStop,
      ammo: !!isAmmo,
      baseRangeCells,
      skillRangeCells,
      dpsMult: +skillDpsMult.toFixed(4),
    },
  };
}

// =========================================================================
// Main Extraction
// =========================================================================
const t0 = performance.now();
const allOps = JSON.parse(fs.readFileSync(OPS_FILE, 'utf8'));
const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const dummyStageId = Object.keys(allStages)[0];
const customSource = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, ...allStages } };

const trainings = new Array(allOps.length);
const decks = [];
const deckRefs = []; // { opIdx, skillIdx }

const definedSkillHist = { 1: 0, 2: 0, 3: 0 };
const unlockedSkillHist = { 1: 0, 2: 0, 3: 0 };
const rarityHist = {};

for (let oi = 0; oi < allOps.length; oi++) {
  const o = allOps[oi];
  const tr = await loadTraining(o.id);
  trainings[oi] = tr;
  rarityHist[tr.rarity] = (rarityHist[tr.rarity] ?? 0) + 1;

  let nDefined = 0;
  let nUnlocked = 0;
  for (let sj = 0; sj < MAX_SKILLS; sj++) {
    const slot = tr.skills[sj] ?? null;
    if (slot) {
      nDefined++;
      if (slot.phase <= o.build.elite) {
        nUnlocked++;
        decks.push([{ id: o.id, build: { ...o.build, skill: sj } }]);
        deckRefs.push({ opIdx: oi, skillIdx: sj });
      }
    }
  }
  definedSkillHist[nDefined] = (definedSkillHist[nDefined] ?? 0) + 1;
  unlockedSkillHist[nUnlocked] = (unlockedSkillHist[nUnlocked] ?? 0) + 1;
}

// Batch-instantiate ALL unlocked (op, skill) definitions through real @aue/content matchContent!
const mc = await matchContent(
  { level: dummyStageId, difficulty: 'NORMAL', seed: 42, decks },
  { source: customSource },
);

const perOpRecords = allOps.map((o, oi) => {
  const tr = trainings[oi];
  return {
    id: o.id,
    name: tr.name,
    short: o.short ?? '',
    grp: o.grp ?? 0,
    unseen: !!o.unseen,
    rarity: tr.rarity,
    profession: tr.profession,
    branch: tr.branch,
    build: o.build,
    default_skill: o.build.skill,
    total_defined_skills: tr.skills.filter(Boolean).length,
    unlocked_skills: 0,
    skill_mask: [0, 0, 0],
    base_static_26: null,
    op_static_by_skill: [
      new Array(OP_STATIC_DIM).fill(0),
      new Array(OP_STATIC_DIM).fill(0),
      new Array(OP_STATIC_DIM).fill(0),
    ],
    skill_feats: [
      new Array(SKILL_FEAT_DIM).fill(0),
      new Array(SKILL_FEAT_DIM).fill(0),
      new Array(SKILL_FEAT_DIM).fill(0),
    ],
    skill_meta: [null, null, null],
    _flags: [null, null, null],
  };
});

let errors = 0;
const skillFlagTotals = {
  rangeChanged: 0,
  rangeExpand: 0,
  rangeShrink: 0,
  rangeAll: 0,
  isArtsOrTrue: 0,
  skillMakesArts: 0,
  dropsBlock: 0,
  addsDefOrBlock: 0,
  hasHeal: 0,
  isDpGen: 0,
  isAoe: 0,
  isManual: 0,
  canHitAir: 0,
};

for (let di = 0; di < decks.length; di++) {
  const { opIdx, skillIdx } = deckRefs[di];
  const o = allOps[opIdx];
  const rec = perOpRecords[opIdx];
  const tr = trainings[opIdx];
  try {
    const key = mc.decks[di][0];
    let def = mc.operators[key];
    def = patchSingleBearerOp(def);

    const { feats } = extractOpStaticAndMeta(simMod, def, o.short ?? '', o.grp ?? 0);
    const staticArr = Array.from(feats, (v) => +v.toFixed(6));
    const skOut = extractSkillFeatures(def, tr.skills[skillIdx], o.build);

    rec.skill_mask[skillIdx] = 1;
    rec.unlocked_skills += 1;
    rec.op_static_by_skill[skillIdx] = staticArr;
    rec.skill_feats[skillIdx] = skOut.feats;
    rec.skill_meta[skillIdx] = skOut.meta;
    rec._flags[skillIdx] = skOut.flags;
    if (skillIdx === o.build.skill) {
      rec.base_static_26 = staticArr;
    }

    for (const k of Object.keys(skillFlagTotals)) {
      if (skOut.flags[k]) skillFlagTotals[k]++;
    }
  } catch (err) {
    errors++;
    console.error(`[extract_ops_skills_v9a2] ERROR op=${o.id} skill=${skillIdx}:`, err);
  }
}

// Compute intra-operator skill variation stats (how many ops actually SWITCH a capability across skills!)
const opSwitches = {
  range: 0,
  arts: 0,
  dropsBlock: 0,
  addsDefOrBlock: 0,
  heal: 0,
  dpGen: 0,
  aoe: 0,
  manualVsAuto: 0,
  antiAir: 0,
  anyOpStaticDiff: 0,
};

for (const rec of perOpRecords) {
  if (!rec.base_static_26) {
    const firstValid = rec.skill_mask.indexOf(1);
    rec.base_static_26 = rec.op_static_by_skill[Math.max(0, firstValid)];
  }
  const validFlags = rec._flags.filter(Boolean);
  if (validFlags.length >= 2) {
    const varies = (fn) => new Set(validFlags.map(fn)).size > 1;
    if (varies((f) => `${f.rangeExpand}_${f.rangeShrink}_${f.rangeAll}`) || new Set(rec.skill_meta.filter(Boolean).map((m) => m.skillRangeCells)).size > 1) opSwitches.range++;
    if (varies((f) => f.isArtsOrTrue)) opSwitches.arts++;
    if (varies((f) => f.dropsBlock)) opSwitches.dropsBlock++;
    if (varies((f) => f.addsDefOrBlock)) opSwitches.addsDefOrBlock++;
    if (varies((f) => f.hasHeal)) opSwitches.heal++;
    if (varies((f) => f.isDpGen)) opSwitches.dpGen++;
    if (varies((f) => f.isAoe)) opSwitches.aoe++;
    if (varies((f) => f.isManual)) opSwitches.manualVsAuto++;
    if (varies((f) => f.canHitAir)) opSwitches.antiAir++;

    const validStatics = rec.skill_mask
      .map((m, j) => (m ? rec.op_static_by_skill[j] : null))
      .filter(Boolean);
    let differs = false;
    for (let i = 1; i < validStatics.length && !differs; i++) {
      for (let d = 0; d < OP_STATIC_DIM; d++) {
        if (Math.abs(validStatics[i][d] - validStatics[0][d]) > 1e-5) {
          differs = true;
          break;
        }
      }
    }
    if (differs) opSwitches.anyOpStaticDiff++;
  }
  delete rec._flags;
}

const elapsedMs = +(performance.now() - t0).toFixed(1);
const stats = {
  total_ops: allOps.length,
  train_ops: allOps.filter((o) => !o.unseen).length,
  unseen_ops: allOps.filter((o) => o.unseen).length,
  total_unlocked_pairs: decks.length,
  errors,
  elapsed_ms: elapsedMs,
  op_static_dim: OP_STATIC_DIM,
  skill_feat_dim: SKILL_FEAT_DIM,
  max_skills: MAX_SKILLS,
  rarity_hist: rarityHist,
  defined_skills_per_op: definedSkillHist,
  unlocked_skills_per_op: unlockedSkillHist,
  skill_flag_totals: skillFlagTotals,
  ops_switching_capability_across_skills: opSwitches,
};

const payload = {
  version: 'v9a2',
  skill_feat_names: SKILL_FEAT_NAMES,
  stats,
  operators: perOpRecords,
};

fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });
fs.writeFileSync(OUT_FILE, JSON.stringify(payload, null, 2));

console.log(JSON.stringify(stats, null, 2));
if (errors > 0) process.exit(1);
