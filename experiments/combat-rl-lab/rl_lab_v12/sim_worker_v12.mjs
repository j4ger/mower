/**
 * V12.0 @aue/sim Vectorized Environment Worker
 *
 * Frozen V12.0 Contract:
 *  - H_PAD=10, W_PAD=14, TILES_PAD=140, N_SLOTS=12, GRID_CH=38
 *  - OP_STATIC_DIM=60, SQUAD_DIM=74 (60+14), STAGE_PREVIEW_DIM=16, GLOBAL_DIM=36 (20+16, glob[19]=is_vision_coarse)
 *  - N_ENTITIES=16, ENTITY_DIM=18, N_EVENTS=64, EVENT_DIM=15, DIR_GEOM_DIMS=12, PRIV_DIM=36, SKILL_FEAT_DIM=32
 *  - RANGE_GRID_U8 = 12 * 2 * 9 * 11 = 2,376 bytes
 *  - F32_OBS_LEN=9260, ENV_META_FLOATS=16, F32_PER_ENV=9276 (37,104 B), I16_OBS_LEN=92 (184 B)
 *  - dir_hdr: 4 bytes (uint16LE deploySlotMask at +0..+1, zeros at +2..+3)
 *  - ENV_FIXED_BYTES = 39,668 bytes (4-byte aligned) + sparse popcount(deploySlotMask_u16) * 6,720 bytes dir_bias
 *  - V12 Upgrades:
 *      * Full 12-slot squads (and <12-op mini/8-op squads cleanly zeroed with squad_tiles = -1)
 *      * Default pbrs_scale = 0.80 (configurable via --pbrs-scale / set_config)
 *      * Explicit glob[19] = visionCoarse ? 1.0 : 0.0
 *      * Try-2 event clock jitter ONLY when visionCoarse === true (disabled during clean obs)
 *      * Bounded Operator Remix (opRemixProb, --op-remix-prob, default 0.0, set_config):
 *        same-position, never mixing medic with non-medic, train pool only, alpha in [0.25, 0.75], +/-15% jitter,
 *        cost clamped [6, 36], bat clamped [0.5, 3.5]; updates @aue/sim op, 60D static, [2,9,11] range_grid, and op_reach
 *        from the exact same cloned op object (never mutating cached OP_POOL).
 *      * reset / reset_specs supports up to 12-op custom specs (`ops: [...]` or `squad_ids: [...]`)
 *      * `get_stage_previews` returns 16D stage preview vectors
 */
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  H_PAD, W_PAD, TILES_PAD, N_SLOTS, GRID_CH, OP_STATIC_DIM, SQUAD_DIM,
  RANGE_CH, RANGE_H, RANGE_W, RANGE_GRID_ONE_U8, RANGE_GRID_U8,
  STAGE_PREVIEW_DIM, GLOBAL_DIM, N_ENTITIES, ENTITY_DIM, N_EVENTS, EVENT_DIM,
  DIR_GEOM_DIMS, PRIV_DIM, MAX_SKILLS, SKILL_FEAT_DIM, MAX_FRAMES, ETA,
  F32_OBS_LEN, I16_OBS_LEN, DIR_BIAS_ALL_U8, DIR_BIAS_ONE_U8, ENV_META_FLOATS,
  EV_WAVE_SPAWN, EV_AIR_WAVE, EV_ELITE_SPAWN, EV_LEAK, EV_OP_DIED,
  isEnemyDefRanged, enemyWeightOf, patchBearerBlockZero, patchSingleBearerOp,
  extractOpStaticAndMeta, buildSkillFeats32, buildStaticStageGeometry, getOpSkillReach,
  encodeObservationV12, buildEventBankAndHeatmap,
} from './obs_encoder_v12.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SCRATCH_ROOT = path.resolve(__dirname, '..');

function arg(name, def) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}
function hasFlag(name) {
  return process.argv.includes(name);
}
function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

const AUE_DIR = path.resolve(arg('--aue', path.join(SCRATCH_ROOT, 'aue')));
const STAGES_FILE = path.resolve(arg('--stages', path.join(__dirname, 'extracted_stages_v8_clean.json')));
const REMIX_STAGES_ARG = arg('--remix-stages', '');
const OPS_FILE = path.resolve(arg('--ops', path.join(__dirname, 'ops_v12.json')));
const OPS_SKILLS_ARG = arg('--ops-skills', '');
const OPS_SKILLS_FILE = OPS_SKILLS_ARG && OPS_SKILLS_ARG !== 'none' ? path.resolve(OPS_SKILLS_ARG) : '';
const STAGE_LIST = arg('--stage-list', '').split(',').filter(Boolean);
const OP_SPLIT = arg('--op-split', 'train'); // 'train' | 'unseen' | 'all'
const N_ENVS = parseInt(arg('--envs', '12'), 10);
const STEP_FRAMES = parseInt(arg('--step-frames', '30'), 10);
const MAX_SKIP_FRAMES = parseInt(arg('--max-skip-frames', '300'), 10);
const DOMAIN_RAND = parseFloat(arg('--domain-rand', '0.08'));
const RANDOM_SQUAD = arg('--random-squad', '1') === '1';
const SEED_BASE = parseInt(arg('--seed', '1000'), 10);
const BEARER_PATCH = arg('--bearer-patch', '1') === '1';

const F32_PER_ENV = F32_OBS_LEN + ENV_META_FLOATS; // 9276 floats = 37,104 bytes
const ENV_FIXED_BYTES = F32_PER_ENV * 4 + I16_OBS_LEN * 2 + RANGE_GRID_U8 + 4; // 37104 + 184 + 2376 + 4 = 39,668 bytes
const MAX_BYTES_PER_ENV = ENV_FIXED_BYTES + DIR_BIAS_ALL_U8; // 39668 + 80640 = 120,308 bytes

if (ENV_FIXED_BYTES !== 39668 || ENV_FIXED_BYTES % 4 !== 0) {
  throw new Error(`V12 wire contract mismatch: ENV_FIXED_BYTES=${ENV_FIXED_BYTES} !== 39668`);
}

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const opsMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/operators.js')).href);
const { createWorld, step, deployProblem, fitsTile, DIR, KIND, routes, skills, deck, traits, attrs } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;
const { teamTalentsAt } = opsMod;
const DIRS = [DIR.UP, DIR.RIGHT, DIR.DOWN, DIR.LEFT];

const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const mergedLevels = { ...OFFICIAL_SOURCE.levels, ...allStages };
let remixIdsFromFile = [];
if (REMIX_STAGES_ARG) {
  const remixFile = path.resolve(REMIX_STAGES_ARG);
  if (fs.existsSync(remixFile)) {
    const remixData = JSON.parse(fs.readFileSync(remixFile, 'utf8'));
    Object.assign(mergedLevels, remixData);
    remixIdsFromFile = Object.keys(remixData);
  }
}

const baseActiveStages = STAGE_LIST.length ? STAGE_LIST.slice() : Object.keys(allStages);
const activeStageSet = new Set(baseActiveStages);
const activeStages = baseActiveStages.slice();
for (const rid of remixIdsFromFile) {
  if (!activeStageSet.has(rid)) {
    activeStageSet.add(rid);
    activeStages.push(rid);
  }
}

const remixIdSet = new Set(remixIdsFromFile);
const isRemixStageId = (sid) => sid.startsWith('remix_') || sid.startsWith('procgen_') || remixIdSet.has(sid);
const realStageIndices = [];
const remixStageIndices = [];
for (let i = 0; i < activeStages.length; i++) {
  if (isRemixStageId(activeStages[i])) remixStageIndices.push(i);
  else realStageIndices.push(i);
}

const allOps = JSON.parse(fs.readFileSync(OPS_FILE, 'utf8'));
const OP_POOL = OP_SPLIT === 'unseen'
  ? allOps.filter((o) => o.unseen)
  : OP_SPLIT === 'train'
    ? allOps.filter((o) => !o.unseen)
    : allOps;
const POOL_BY_ID = new Map(OP_POOL.map((o, i) => [o.id, i]));

const skillFeatsById = new Map();
const skillMaskById = new Map();
if (OPS_SKILLS_FILE && fs.existsSync(OPS_SKILLS_FILE)) {
  const skPayload = JSON.parse(fs.readFileSync(OPS_SKILLS_FILE, 'utf8'));
  for (const rec of skPayload.operators ?? []) {
    if (rec?.id && Array.isArray(rec.skill_feats)) {
      skillFeatsById.set(rec.id, rec.skill_feats);
    }
    if (rec?.id && Array.isArray(rec.skill_mask)) {
      skillMaskById.set(rec.id, rec.skill_mask);
    }
  }
}

const customSource = { ...OFFICIAL_SOURCE, levels: mergedLevels };

// Dynamic runtime training config (mutable via set_config)
let difficultyScale = 1.0;
let enableTry2 = false;
let multiTrialK = 3;
let biasedSquadProb = 0.0;
let visionCoarseProb = 0.0;
let randomSkillProb = parseFloat(arg('--random-skill-prob', '0.50'));
let miniRosterProb = parseFloat(arg('--mini-roster-prob', '0.25'));
let threeStarBonus = parseFloat(arg('--three-star-bonus', '12.0'));
let lowRaritySimProb = parseFloat(arg('--low-rarity-sim-prob', '0.20'));
let pbrsScale = parseFloat(arg('--pbrs-scale', '0.80'));
let levelTierDrProb = parseFloat(arg('--level-tier-dr-prob', '0.35'));
let evalE230Default = hasFlag('--e2-30') || arg('--eval-e2-30', '0') === '1';
let evalModeDefault = hasFlag('--eval-mode') || arg('--eval-mode', '0') === '1';
let remixProb = parseFloat(arg('--remix-prob', '0.0'));
let opRemixProb = parseFloat(arg('--op-remix-prob', '0.0'));
let defaultSquadSize = clamp(parseInt(arg('--squad-size', String(N_SLOTS)), 10) || N_SLOTS, 1, N_SLOTS);
let stageWeights = new Float64Array(activeStages.length).fill(1.0);
let stageWeightSum = activeStages.length;

function makeRng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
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

function makeE230BuildFallback(tr, baseBuild) {
  const maxElite = Math.max(0, (tr.phases?.length ?? 1) - 1);
  const elite = Math.min(maxElite, 2);
  const maxLv = tr.phases?.[elite]?.maxLevel ?? 30;
  const level = Math.min(maxLv, 30);
  const sk = baseBuild?.skill ?? 0;
  const maxSkLv = tr.skills?.[sk]?.levels?.length ?? 7;
  return {
    elite, level, potential: 1, trust: 50, skill: sk, skillLevel: Math.min(maxSkLv, 7),
  };
}

// =========================================================================
// FAST BOOT STEP 1: Pre-build ALL unlocked (op, skill_j) defs, summons,
// 60-dim static feats, 32-dim skill feats, [2,9,11] range grids & metas!
// =========================================================================
const DUMMY_STAGE_ID = activeStages[0];
const opSeat0Keys = new Array(OP_POOL.length);
const opDefaultSkill = new Uint8Array(OP_POOL.length);
const opTrainings = new Array(OP_POOL.length);
const opTalentDescs = new Array(OP_POOL.length);
const opE230Builds = new Array(OP_POOL.length);
const opPrimaryBuilds = new Array(OP_POOL.length);
const opSkillMask = Array.from({ length: OP_POOL.length }, () => [0, 0, 0]);
const opUnlockedSkillList = Array.from({ length: OP_POOL.length }, () => []);
const opSkillDefs = Array.from({ length: OP_POOL.length }, () => [null, null, null]);
const opSkillSummons = Array.from({ length: OP_POOL.length }, () => [[], [], []]);
const opSkillStatic = Array.from({ length: OP_POOL.length }, () => [null, null, null]);
const opSkillMeta = Array.from({ length: OP_POOL.length }, () => [null, null, null]);
const opSkillFeats32 = Array.from({ length: OP_POOL.length }, () => [
  new Array(SKILL_FEAT_DIM).fill(0),
  new Array(SKILL_FEAT_DIM).fill(0),
  new Array(SKILL_FEAT_DIM).fill(0),
]);
const opHasDeckTalent = new Uint8Array(OP_POOL.length);

// Lazy cache for alternate E2-30 builds when not booted with --e2-30
const opSkillMaskE230 = Array.from({ length: OP_POOL.length }, () => [0, 0, 0]);
const opUnlockedSkillListE230 = Array.from({ length: OP_POOL.length }, () => []);
const opDefaultSkillE230 = new Uint8Array(OP_POOL.length);
const opSkillDefsE230 = Array.from({ length: OP_POOL.length }, () => [null, null, null]);
const opSkillSummonsE230 = Array.from({ length: OP_POOL.length }, () => [[], [], []]);
const opSkillStaticE230 = Array.from({ length: OP_POOL.length }, () => [null, null, null]);
const opSkillMetaE230 = Array.from({ length: OP_POOL.length }, () => [null, null, null]);
const opSkillFeats32E230 = Array.from({ length: OP_POOL.length }, () => [
  new Array(SKILL_FEAT_DIM).fill(0),
  new Array(SKILL_FEAT_DIM).fill(0),
  new Array(SKILL_FEAT_DIM).fill(0),
]);
const opStaticDefaultE230 = new Array(OP_POOL.length).fill(null);
const opMetaDefaultE230 = new Array(OP_POOL.length).fill(null);
let rangeGridsBySkillE230 = null;
let e230DraftContextReady = false;

const opStaticDefault = new Array(OP_POOL.length);
const opMetaDefault = new Array(OP_POOL.length);

{
  const bootDecks = [];
  const bootRefs = [];

  for (let pIdx = 0; pIdx < OP_POOL.length; pIdx++) {
    const spec = OP_POOL[pIdx];
    opSeat0Keys[pIdx] = `${spec.id}#0`;
    const tr = await customSource.training(spec.id);
    opTrainings[pIdx] = tr;
    opTalentDescs[pIdx] = getTalentDesc(tr);
    const e230B = spec.e2_30_build ?? makeE230BuildFallback(tr, spec.build);
    opE230Builds[pIdx] = e230B;
    for (let sIdx = 0; sIdx < MAX_SKILLS; sIdx++) {
      const slot = tr.skills[sIdx] ?? null;
      if (slot && slot.phase <= e230B.elite) {
        opSkillMaskE230[pIdx][sIdx] = 1;
        opUnlockedSkillListE230[pIdx].push(sIdx);
      }
    }
    const rawDefSkE230 = e230B.skill ?? 0;
    opDefaultSkillE230[pIdx] = opSkillMaskE230[pIdx][rawDefSkE230]
      ? rawDefSkE230
      : (opUnlockedSkillListE230[pIdx][0] ?? 0);

    const primaryB = evalE230Default ? e230B : spec.build;
    opPrimaryBuilds[pIdx] = primaryB;
    opDefaultSkill[pIdx] = primaryB.skill ?? 0;

    for (let sIdx = 0; sIdx < MAX_SKILLS; sIdx++) {
      const slot = tr.skills[sIdx] ?? null;
      if (slot && slot.phase <= primaryB.elite) {
        opSkillMask[pIdx][sIdx] = 1;
        opUnlockedSkillList[pIdx].push(sIdx);
        bootDecks.push([{ id: spec.id, build: { ...primaryB, skill: sIdx } }]);
        bootRefs.push({ pIdx, sIdx });
      }
    }
    try {
      const tt = teamTalentsAt(tr, primaryB);
      opHasDeckTalent[pIdx] = (tt.deck && tt.deck.length > 0) ? 1 : 0;
    } catch {
      opHasDeckTalent[pIdx] = 0;
    }
  }

  let soloContent = await matchContent({
    level: DUMMY_STAGE_ID, difficulty: 'NORMAL', seed: 42,
    decks: bootDecks,
  }, { source: customSource });
  if (BEARER_PATCH) soloContent = patchBearerBlockZero(soloContent);

  const summonsByOwner = new Map();
  for (const [k, def] of Object.entries(soloContent.operators)) {
    if (def && def.summoner) {
      let arr = summonsByOwner.get(def.summoner);
      if (!arr) { arr = []; summonsByOwner.set(def.summoner, arr); }
      arr.push([k, def]);
    }
  }

  for (let di = 0; di < bootDecks.length; di++) {
    const { pIdx, sIdx } = bootRefs[di];
    const spec = OP_POOL[pIdx];
    const tr = opTrainings[pIdx];
    const primaryB = opPrimaryBuilds[pIdx];
    const oldKey = soloContent.decks[di][0];
    const seat0Key = opSeat0Keys[pIdx];
    let def = soloContent.operators[oldKey];
    if (BEARER_PATCH) def = patchSingleBearerOp(def);

    opSkillDefs[pIdx][sIdx] = def;
    const rawSummons = summonsByOwner.get(oldKey) ?? [];
    opSkillSummons[pIdx][sIdx] = rawSummons.map(([, sDef]) => {
      const sKey0 = `${sDef.char}#0`;
      return [sKey0, { ...sDef, summoner: seat0Key }];
    });

    const rawDesc = getSkillDesc(tr, sIdx, primaryB.skillLevel);
    const hasSummons = rawSummons.length > 0;
    const { feats, meta } = extractOpStaticAndMeta(simMod, def, spec.short ?? '', spec.grp ?? 0, rawDesc, opTalentDescs[pIdx], hasSummons);
    meta.key = seat0Key;
    meta.skillIdx = sIdx;
    meta.skillId = def.skill?.id ?? '';
    opSkillStatic[pIdx][sIdx] = feats;
    opSkillMeta[pIdx][sIdx] = meta;

    const extSkFeats = skillFeatsById.get(spec.id);
    const extSkillMask = skillMaskById.get(spec.id);
    if (
      !evalE230Default &&
      extSkFeats &&
      extSkillMask?.[sIdx] === 1 &&
      Array.isArray(extSkFeats[sIdx]) &&
      extSkFeats[sIdx].length === SKILL_FEAT_DIM &&
      extSkFeats[sIdx].some((v) => v !== 0)
    ) {
      opSkillFeats32[pIdx][sIdx] = extSkFeats[sIdx].slice();
    } else {
      opSkillFeats32[pIdx][sIdx] = buildSkillFeats32(feats, def);
    }

    if (evalE230Default) {
      opSkillDefsE230[pIdx][sIdx] = def;
      opSkillSummonsE230[pIdx][sIdx] = opSkillSummons[pIdx][sIdx];
      opSkillStaticE230[pIdx][sIdx] = feats;
      opSkillMetaE230[pIdx][sIdx] = meta;
      opSkillFeats32E230[pIdx][sIdx] = opSkillFeats32[pIdx][sIdx];
    }
  }

  for (let pIdx = 0; pIdx < OP_POOL.length; pIdx++) {
    const defSk = opSkillMask[pIdx][opDefaultSkill[pIdx]]
      ? opDefaultSkill[pIdx]
      : (opUnlockedSkillList[pIdx][0] ?? 0);
    opDefaultSkill[pIdx] = defSk;
    opStaticDefault[pIdx] = opSkillStatic[pIdx][defSk];
    opMetaDefault[pIdx] = opSkillMeta[pIdx][defSk];
    if (evalE230Default) {
      opStaticDefaultE230[pIdx] = opStaticDefault[pIdx];
      opMetaDefaultE230[pIdx] = opMetaDefault[pIdx];
    }
  }
}

// Precompute train-only donor buckets for Bounded Operator Remix:
// same position (MELEE/RANGED), never mixing medic with non-medic, train pool only (!unseen).
const remixDonorBuckets = new Map();
for (let pIdx = 0; pIdx < OP_POOL.length; pIdx++) {
  if (OP_POOL[pIdx].unseen) continue;
  const def = opSkillDefs[pIdx][opDefaultSkill[pIdx]];
  const meta = opMetaDefault[pIdx];
  if (!def || !meta) continue;
  const pos = def.position ?? (meta.isRanged ? 'RANGED' : 'MELEE');
  const bKey = `${pos}_${meta.isHeal ? 'HEAL' : 'NONHEAL'}`;
  let arr = remixDonorBuckets.get(bKey);
  if (!arr) { arr = []; remixDonorBuckets.set(bKey, arr); }
  arr.push(pIdx);
}

async function ensureOpSkillE230(pIdx, sIdx) {
  if (opSkillDefsE230[pIdx][sIdx]) return;
  const spec = OP_POOL[pIdx];
  const tr = opTrainings[pIdx];
  const b = { ...opE230Builds[pIdx], skill: sIdx };
  const slot = tr.skills?.[sIdx];
  if (!slot || slot.phase > b.elite) {
    opSkillDefsE230[pIdx][sIdx] = opSkillDefs[pIdx][sIdx];
    opSkillSummonsE230[pIdx][sIdx] = opSkillSummons[pIdx][sIdx];
    opSkillStaticE230[pIdx][sIdx] = opSkillStatic[pIdx][sIdx];
    opSkillMetaE230[pIdx][sIdx] = opSkillMeta[pIdx][sIdx];
    return;
  }
  let mc = await matchContent({
    level: DUMMY_STAGE_ID, difficulty: 'NORMAL', seed: 42,
    decks: [[{ id: spec.id, build: b }]],
  }, { source: customSource });
  if (BEARER_PATCH) mc = patchBearerBlockZero(mc);
  const oldKey = mc.decks[0][0];
  const seat0Key = opSeat0Keys[pIdx];
  let def = mc.operators[oldKey];
  if (BEARER_PATCH) def = patchSingleBearerOp(def);
  const sums = [];
  for (const [, sDef] of Object.entries(mc.operators)) {
    if (sDef && sDef.summoner === oldKey) {
      sums.push([`${sDef.char}#0`, { ...sDef, summoner: seat0Key }]);
    }
  }
  const rawDesc = getSkillDesc(tr, sIdx, b.skillLevel);
  const { feats, meta } = extractOpStaticAndMeta(simMod, def, spec.short ?? '', spec.grp ?? 0, rawDesc, opTalentDescs[pIdx], sums.length > 0);
  meta.key = seat0Key;
  meta.skillIdx = sIdx;
  meta.skillId = def.skill?.id ?? '';
  opSkillDefsE230[pIdx][sIdx] = def;
  opSkillSummonsE230[pIdx][sIdx] = sums;
  opSkillStaticE230[pIdx][sIdx] = feats;
  opSkillMetaE230[pIdx][sIdx] = meta;
  opSkillFeats32E230[pIdx][sIdx] = buildSkillFeats32(feats, def);
}

async function ensureAllE230DraftContext() {
  if (e230DraftContextReady) return;
  const pendingDecks = [];
  const pendingRefs = [];
  for (let pIdx = 0; pIdx < OP_POOL.length; pIdx++) {
    const spec = OP_POOL[pIdx];
    const e230B = opE230Builds[pIdx];
    for (let sIdx = 0; sIdx < MAX_SKILLS; sIdx++) {
      if (opSkillMaskE230[pIdx][sIdx] === 1 && !opSkillDefsE230[pIdx][sIdx]) {
        pendingDecks.push([{ id: spec.id, build: { ...e230B, skill: sIdx } }]);
        pendingRefs.push({ pIdx, sIdx });
      }
    }
  }
  if (pendingDecks.length > 0) {
    let soloContent = await matchContent({
      level: DUMMY_STAGE_ID, difficulty: 'NORMAL', seed: 42,
      decks: pendingDecks,
    }, { source: customSource });
    if (BEARER_PATCH) soloContent = patchBearerBlockZero(soloContent);

    const summonsByOwner = new Map();
    for (const [k, def] of Object.entries(soloContent.operators)) {
      if (def && def.summoner) {
        let arr = summonsByOwner.get(def.summoner);
        if (!arr) { arr = []; summonsByOwner.set(def.summoner, arr); }
        arr.push([k, def]);
      }
    }

    for (let di = 0; di < pendingDecks.length; di++) {
      const { pIdx, sIdx } = pendingRefs[di];
      const spec = OP_POOL[pIdx];
      const tr = opTrainings[pIdx];
      const e230B = opE230Builds[pIdx];
      const oldKey = soloContent.decks[di][0];
      const seat0Key = opSeat0Keys[pIdx];
      let def = soloContent.operators[oldKey];
      if (BEARER_PATCH) def = patchSingleBearerOp(def);

      opSkillDefsE230[pIdx][sIdx] = def;
      const rawSummons = summonsByOwner.get(oldKey) ?? [];
      opSkillSummonsE230[pIdx][sIdx] = rawSummons.map(([, sDef]) => {
        const sKey0 = `${sDef.char}#0`;
        return [sKey0, { ...sDef, summoner: seat0Key }];
      });

      const rawDesc = getSkillDesc(tr, sIdx, e230B.skillLevel);
      const hasSummons = rawSummons.length > 0;
      const { feats, meta } = extractOpStaticAndMeta(simMod, def, spec.short ?? '', spec.grp ?? 0, rawDesc, opTalentDescs[pIdx], hasSummons);
      meta.key = seat0Key;
      meta.skillIdx = sIdx;
      meta.skillId = def.skill?.id ?? '';
      opSkillStaticE230[pIdx][sIdx] = feats;
      opSkillMetaE230[pIdx][sIdx] = meta;
      opSkillFeats32E230[pIdx][sIdx] = buildSkillFeats32(feats, def);
    }
  }
  const zeroRange198 = new Array(RANGE_GRID_ONE_U8).fill(0);
  for (let pIdx = 0; pIdx < OP_POOL.length; pIdx++) {
    const defSk = opDefaultSkillE230[pIdx];
    opStaticDefaultE230[pIdx] = opSkillStaticE230[pIdx][defSk];
    opMetaDefaultE230[pIdx] = opSkillMetaE230[pIdx][defSk];
  }
  rangeGridsBySkillE230 = OP_POOL.map((_, i) =>
    [0, 1, 2].map((s) => (opSkillMaskE230[i][s] && opSkillMetaE230[i][s]?.rangeGrid198 ? Array.from(opSkillMetaE230[i][s].rangeGrid198) : zeroRange198)),
  );
  e230DraftContextReady = true;
}

function resolveValidSkill(pIdx, reqSkill, strict = false, useE230 = evalE230Default) {
  const mask = useE230 ? opSkillMaskE230[pIdx] : opSkillMask[pIdx];
  const defSk = useE230 ? opDefaultSkillE230[pIdx] : opDefaultSkill[pIdx];
  if (reqSkill === undefined || reqSkill === null) {
    return defSk;
  }
  const s = parseInt(reqSkill, 10);
  if (s >= 0 && s < MAX_SKILLS && mask[s] === 1) {
    return s;
  }
  if (strict) {
    throw new RangeError(`Operator ${OP_POOL[pIdx].id} does not have unlocked skillIndex=${reqSkill} (e2_30=${!!useE230}, mask=${mask.join(',')})`);
  }
  return defSk;
}

// =========================================================================
// FAST BOOT STEP 2: Cache each stage lazily (eagerly cache base stages at boot)
// =========================================================================
const stageCache = new Map();
async function getStageCache(stageId) {
  if (stageCache.has(stageId)) return stageCache.get(stageId);
  const baseContent = await matchContent({
    level: stageId, difficulty: 'NORMAL', seed: 42, decks: [],
  }, { source: customSource });
  const geom = buildStaticStageGeometry(simMod, baseContent);
  const sc = {
    stageId,
    code: baseContent.level.code,
    baseContent,
    geom,
    reachCache: new Array(OP_POOL.length * MAX_SKILLS).fill(null),
    squadContentCache: new Map(),
  };
  stageCache.set(stageId, sc);
  return sc;
}

function getCachedOpSkillReach(sc, pIdx, sIdx, useE230 = false) {
  const rk = pIdx * MAX_SKILLS + sIdx;
  if (!useE230) {
    let tbl = sc.reachCache[rk];
    if (!tbl) {
      tbl = getOpSkillReach(sc.geom, opSkillMeta[pIdx][sIdx]);
      sc.reachCache[rk] = tbl;
    }
    return tbl;
  }
  const metaE = opSkillMetaE230[pIdx][sIdx] ?? opSkillMeta[pIdx][sIdx];
  return getOpSkillReach(sc.geom, metaE);
}

for (const sid of baseActiveStages) await getStageCache(sid);

const grpIndices = [0, 1, 2, 3, 4, 5, 6].map((g) => OP_POOL.map((o, i) => (o.grp === g ? i : -1)).filter((i) => i >= 0));
const rangedPoolIdx = OP_POOL.map((_, i) => (opMetaDefault[i].isRanged ? i : -1)).filter((i) => i >= 0);
const meleePoolIdx = OP_POOL.map((_, i) => (!opMetaDefault[i].isRanged ? i : -1)).filter((i) => i >= 0);
const airPoolIdx = OP_POOL.map((_, i) => (opMetaDefault[i].canHitAir ? i : -1)).filter((i) => i >= 0);
const artsPoolIdx = OP_POOL.map((_, i) => (opStaticDefault[i][3] > 0.5 ? i : -1)).filter((i) => i >= 0);
const medicPoolIdx = OP_POOL.map((_, i) => (opMetaDefault[i].isHeal ? i : -1)).filter((i) => i >= 0);
const allPoolIdx = OP_POOL.map((_, i) => i);

function pickFrom(arr, n, used, rng) {
  const avail = arr.filter((i) => !used.has(i));
  for (let i = avail.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [avail[i], avail[j]] = [avail[j], avail[i]];
  }
  const res = [];
  for (let i = 0; i < Math.min(n, avail.length); i++) {
    used.add(avail[i]);
    res.push(avail[i]);
  }
  return res;
}

function sampleSquadPoolIdx(sc, rng, useRandom, allowBiased, targetSize = N_SLOTS) {
  const capSize = clamp(targetSize, 1, Math.min(N_SLOTS, OP_POOL.length));
  if (!useRandom || OP_POOL.length <= capSize) {
    const chosen = [
      grpIndices[0][0], grpIndices[0][1], grpIndices[1][0], grpIndices[1][1],
      grpIndices[2][0], grpIndices[2][1], grpIndices[3][0], grpIndices[3][1],
      grpIndices[4][0], grpIndices[4][1], grpIndices[5][0], grpIndices[6][0],
    ].filter((x) => x !== undefined);
    const seen = new Set(chosen);
    for (let i = 0; i < OP_POOL.length && chosen.length < capSize; i++) {
      if (!seen.has(i)) { chosen.push(i); seen.add(i); }
    }
    return { indices: chosen.slice(0, capSize), isBalanced: true };
  }

  const miniPoolCap = Math.max(16, capSize + 6);
  const doMiniRoster = allowBiased && OP_POOL.length > miniPoolCap && miniRosterProb > 0 && rng() < miniRosterProb;
  let poolAll = allPoolIdx;
  let poolGrp = grpIndices;
  let poolRanged = rangedPoolIdx;
  let poolMelee = meleePoolIdx;
  let poolAir = airPoolIdx;
  let poolArts = artsPoolIdx;
  let poolMedic = medicPoolIdx;

  if (doMiniRoster) {
    const subUsed = new Set();
    poolAll = pickFrom(allPoolIdx, miniPoolCap, subUsed, rng);
    poolGrp = [0, 1, 2, 3, 4, 5, 6].map((g) => poolAll.filter((i) => OP_POOL[i].grp === g));
    poolRanged = poolAll.filter((i) => opMetaDefault[i].isRanged);
    poolMelee = poolAll.filter((i) => !opMetaDefault[i].isRanged);
    poolAir = poolAll.filter((i) => opMetaDefault[i].canHitAir);
    poolArts = poolAll.filter((i) => opStaticDefault[i][3] > 0.5);
    poolMedic = poolAll.filter((i) => opMetaDefault[i].isHeal);
  }

  const used = new Set();
  const chosen = [];
  const g = sc.geom;
  const doBiased = allowBiased && biasedSquadProb > 0 && rng() < biasedSquadProb;

  if (doBiased) {
    const mode = rng();
    if (mode < 0.40 && g.nRangedTiles >= 6 && poolRanged.length >= 6) {
      chosen.push(...pickFrom(poolAir, Math.min(5, capSize), used, rng));
      chosen.push(...pickFrom(poolMedic, Math.min(2, Math.max(0, capSize - chosen.length)), used, rng));
      chosen.push(...pickFrom(poolRanged, Math.min(3, Math.max(0, capSize - chosen.length)), used, rng));
    } else if (mode < 0.70 && g.nMeleeTiles >= 5 && g.airRatio < 0.35 && poolMelee.length >= 5) {
      chosen.push(...pickFrom(poolGrp[0], Math.min(2, capSize), used, rng));
      chosen.push(...pickFrom(poolMelee, Math.min(5, Math.max(0, capSize - chosen.length)), used, rng));
      chosen.push(...pickFrom(poolArts, Math.min(2, Math.max(0, capSize - chosen.length)), used, rng));
    } else {
      chosen.push(...pickFrom(poolGrp[0], Math.min(2, capSize), used, rng));
      if (g.airRatio > 0.15) chosen.push(...pickFrom(poolAir, Math.min(3, Math.max(0, capSize - chosen.length)), used, rng));
      chosen.push(...pickFrom(poolArts, Math.min(2, Math.max(0, capSize - chosen.length)), used, rng));
    }
    const curAir = chosen.filter((i) => opMetaDefault[i].canHitAir).length;
    if (g.airRatio > 0.15 && curAir < 2) {
      const need = 2 - curAir;
      const addedAir = pickFrom(poolAir, need, used, rng);
      while (chosen.length + addedAir.length > capSize) {
        const dropIdx = chosen.findIndex((i) => !opMetaDefault[i].canHitAir);
        if (dropIdx >= 0) chosen.splice(dropIdx, 1);
        else break;
      }
      chosen.push(...addedAir);
    }
    const remPool = (g.nMeleeTiles <= 3 && poolRanged.length >= capSize) ? poolRanged : poolAll;
    if (chosen.length < capSize) chosen.push(...pickFrom(remPool, capSize - chosen.length, used, rng));
    if (chosen.length < capSize) chosen.push(...pickFrom(poolAll, capSize - chosen.length, used, rng));
    for (let i = chosen.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [chosen[i], chosen[j]] = [chosen[j], chosen[i]];
    }
    return { indices: chosen.slice(0, capSize), isBalanced: false };
  }

  for (const grp of [0, 1, 2, 3, 4, 5]) {
    if (chosen.length < capSize) chosen.push(...pickFrom(poolGrp[grp], 1, used, rng));
  }
  if (chosen.length < capSize && poolGrp[6].length > 0) {
    chosen.push(...pickFrom(poolGrp[6], 1, used, rng));
  }
  if (chosen.length < capSize) chosen.push(...pickFrom(poolAll, capSize - chosen.length, used, rng));
  for (let i = chosen.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [chosen[i], chosen[j]] = [chosen[j], chosen[i]];
  }
  return { indices: chosen.slice(0, capSize), isBalanced: !doMiniRoster };
}

function mergeCumulativeEvents(prevEvents, curEvents) {
  const prio = (t) => (t === EV_LEAK ? 5 : t === EV_OP_DIED ? 4 : t === EV_ELITE_SPAWN ? 3 : t === EV_AIR_WAVE ? 2 : 1);
  const failures = [];
  const waveMap = new Map();
  const pushOne = (ev) => {
    if (ev.type === EV_LEAK || ev.type === EV_OP_DIED) {
      failures.push(ev);
    } else {
      const wKey = `${ev.type}_${ev.r}_${ev.c}_${Math.round((ev.tSec ?? 0) / 5)}`;
      if (!waveMap.has(wKey)) waveMap.set(wKey, ev);
    }
  };
  for (const ev of prevEvents) pushOne(ev);
  for (const ev of curEvents) pushOne(ev);
  const combined = failures.concat(Array.from(waveMap.values()));
  combined.sort((a, b) => prio(b.type) - prio(a.type) || (a.tSec ?? 0) - (b.tSec ?? 0));
  return combined.slice(0, 192);
}

/**
 * Bounded Operator Remix helper (V12.0):
 * Produces a freshly cloned, convexly interpolated operator def (same position, never mixing medic/non-medic,
 * train pool only) with alpha in [0.25, 0.75], +/-15% jitter, cost clamped [6, 36], bat clamped [0.5, 3.5].
 * NEVER mutates `origDef` or `donorDef`!
 */
function buildRemixedOpDef(origDef, donorDef, rng) {
  const alpha = 0.25 + rng() * 0.50;
  const jit = () => 0.85 + rng() * 0.30;
  const lerp = (a, b) => (1.0 - alpha) * a + alpha * b;

  const newMaxHp = Math.max(100, Math.round(lerp(origDef.maxHp ?? 1500, donorDef.maxHp ?? 1500) * jit()));
  const newAtk = Math.max(50, Math.round(lerp(origDef.atk ?? 400, donorDef.atk ?? 400) * jit()));
  const newDef = Math.max(0, Math.round(lerp(origDef.def ?? 200, donorDef.def ?? 200) * jit()));
  const newRes = clamp(Math.round(lerp(origDef.res ?? 0, donorDef.res ?? 0) * jit()), 0, 90);
  const newCost = clamp(Math.round(lerp(origDef.cost ?? 12, donorDef.cost ?? 12) * jit()), 6, 36);

  const origBat = Number.isFinite(origDef.baseAttackTime ?? origDef.attackInterval)
    ? (origDef.baseAttackTime ?? origDef.attackInterval)
    : 1.2;
  const donorBat = Number.isFinite(donorDef.baseAttackTime ?? donorDef.attackInterval)
    ? (donorDef.baseAttackTime ?? donorDef.attackInterval)
    : 1.2;
  const newBat = +clamp(lerp(origBat, donorBat) * jit(), 0.5, 3.5).toFixed(3);

  let newSkill = origDef.skill;
  if (origDef.skill && typeof origDef.skill === 'object') {
    newSkill = { ...origDef.skill };
    if (origDef.skill.type !== 'PASSIVE' && (origDef.skill.cost ?? 0) > 0) {
      const dSk = donorDef.skill ?? origDef.skill;
      const dCost = (dSk.cost ?? 0) > 0 ? dSk.cost : origDef.skill.cost;
      const newSkCost = clamp(Math.round(lerp(origDef.skill.cost, dCost) * jit()), 2, 120);
      const dInit = Math.min(dCost, dSk.init ?? 0);
      const newSkInit = clamp(Math.round(lerp(origDef.skill.init ?? 0, dInit) * jit()), 0, newSkCost);
      newSkill.cost = newSkCost;
      newSkill.init = newSkInit;
      if ((origDef.skill.duration ?? 0) > 0 && !origDef.skill.forever) {
        const dDur = (dSk.duration ?? 0) > 0 ? dSk.duration : origDef.skill.duration;
        newSkill.duration = clamp(Math.round(lerp(origDef.skill.duration, dDur) * jit()), 1, 90);
      }
    }
  }

  const out = {
    ...origDef,
    maxHp: newMaxHp,
    atk: newAtk,
    def: newDef,
    res: newRes,
    cost: newCost,
    baseAttackTime: newBat,
    skill: newSkill,
  };
  if (origDef.attackInterval !== undefined) out.attackInterval = newBat;
  return out;
}

class SingleEnvV12 {
  constructor(seed) {
    this.rng = makeRng(seed);
    this.sc = null;
    this.stageIdx = 0;
    this.content = null;
    this.w = null;
    this.squadPoolIdx = [];
    this.squadSkills = [];
    this.deckKeys = [];
    this.opStaticList = [];
    this.opMetaList = [];
    this.opReachTables = [];
    this.remixedSlots = [];
    this.lastRemixedBundle = null; // reused across Try-2/3 when reuse_dr=true
    this.isBalanced = true;
    this.isTry2 = false;
    this.trialNum = 1;
    this.cumRawEvents = [];
    this.trialInfo = null;
    this.visionCoarse = false;
    this.useE230 = false;
    this.drEnemies = null;
    this.lowRarityScale = 1.0;
    this.levelTierLabel = 'base';
    this.drInitialCost = null;
    this.enemyHasFiredRanged = new Set();
    this.obsStateCache = { spawnCursor: 0, lastFrame: -1, enemyHasFiredRanged: this.enemyHasFiredRanged };
    this.rawEvents = [];
    this.lastSpawnBucket = new Set();
    this.opLastDmgFrame = new Map();
    this.opLastRangedHitFrame = new Map();
    this.recentRangedHitTiles = [];
    this.rangedEnemyIds = new Set();
    this.opDeployFrame = new Map();
    this.opPrevHp = new Map();
    this.opTrackMap = new Map();
    this.enemyTrackMap = new Map();
    this.deployedSet = new Set();
    this.seenEnemies = new Set();
    this.opPerf = null;
    this.lastTrialReport = null;
    this.unspawnedPot = 0;
    this.prevPotential = 0;
    this.kills = 0;
    this.leaks = 0;
    this.spawned = 0;
    this.frame = 0;
    this.deploys = 0;
    this.skillOnCasts = 0;
    this.skillOffCasts = 0;
    this.retreats = 0;
    this.epRet = 0;
    this.recordReplay = false;
    this.replayFrames = [];
    this._cmdDeployCheck = { type: 'deploy', op: '', row: 0, col: 0, dir: DIR.RIGHT };
  }

  pickWeightedFrom(indices) {
    let sum = 0;
    for (let i = 0; i < indices.length; i++) sum += stageWeights[indices[i]];
    let r = this.rng() * sum;
    for (let i = 0; i < indices.length; i++) {
      r -= stageWeights[indices[i]];
      if (r <= 0) return indices[i];
    }
    return indices[indices.length - 1];
  }

  pickStageIdx() {
    if (remixStageIndices.length > 0 && realStageIndices.length > 0) {
      if (remixProb > 0) {
        return this.rng() < remixProb
          ? this.pickWeightedFrom(remixStageIndices)
          : this.pickWeightedFrom(realStageIndices);
      }
      if (remixIdsFromFile.length > 0) {
        return this.pickWeightedFrom(realStageIndices);
      }
    }
    let r = this.rng() * stageWeightSum;
    for (let i = 0; i < activeStages.length; i++) {
      r -= stageWeights[i];
      if (r <= 0) return i;
    }
    return activeStages.length - 1;
  }

  async buildContentForSquad(
    sc, squadPoolIdx, squadSkills, domainRand,
    reuseDrEnemies = null, statScale = 1.0, reuseInitialCost = null, useE230 = false,
    allowOpRemix = false, reuseRemixBundle = null,
  ) {
    if (useE230) {
      for (let i = 0; i < squadPoolIdx.length; i++) {
        await ensureOpSkillE230(squadPoolIdx[i], squadSkills[i]);
      }
    }
    const defsTbl = useE230 ? opSkillDefsE230 : opSkillDefs;
    const sumsTbl = useE230 ? opSkillSummonsE230 : opSkillSummons;
    const staticTbl = useE230 ? opSkillStaticE230 : opSkillStatic;
    const metaTbl = useE230 ? opSkillMetaE230 : opSkillMeta;

    let anyDeckTalent = false;
    for (let i = 0; i < squadPoolIdx.length; i++) {
      if (opHasDeckTalent[squadPoolIdx[i]]) { anyDeckTalent = true; break; }
    }

    const deckKeys = squadPoolIdx.map((i) => opSeat0Keys[i]);
    let baseOperators;
    let baseEnemies = sc.baseContent.enemies;
    let baseObj = sc.baseContent;

    if (!anyDeckTalent) {
      baseOperators = { ...sc.baseContent.operators };
      for (let i = 0; i < squadPoolIdx.length; i++) {
        const pIdx = squadPoolIdx[i];
        const sIdx = squadSkills[i];
        baseOperators[opSeat0Keys[pIdx]] = defsTbl[pIdx][sIdx];
        const sums = sumsTbl[pIdx][sIdx];
        for (let si = 0; si < sums.length; si++) {
          baseOperators[sums[si][0]] = sums[si][1];
        }
      }
    } else {
      const pairs = squadPoolIdx.map((pIdx, k) => [pIdx, squadSkills[k]]);
      pairs.sort((a, b) => a[0] - b[0]);
      const cacheKey = `${useE230 ? 'e230:' : ''}${pairs.map(([p, s]) => `${p}:${s}`).join(',')}`;
      let cached = sc.squadContentCache.get(cacheKey);
      if (!cached) {
        cached = await matchContent({
          level: sc.stageId, difficulty: 'NORMAL', seed: 42,
          decks: [pairs.map(([p, s]) => ({
            id: OP_POOL[p].id,
            build: { ...(useE230 ? opE230Builds[p] : opPrimaryBuilds[p]), skill: s },
          }))],
        }, { source: customSource });
        if (BEARER_PATCH) cached = patchBearerBlockZero(cached);
        if (sc.squadContentCache.size >= 256) {
          const oldest = sc.squadContentCache.keys().next().value;
          sc.squadContentCache.delete(oldest);
        }
        sc.squadContentCache.set(cacheKey, cached);
      }
      baseObj = cached;
      baseOperators = cached.operators;
      baseEnemies = cached.enemies;
    }

    let operators = baseOperators;
    let opStaticList = squadPoolIdx.map((pIdx, k) => staticTbl[pIdx][squadSkills[k]]);
    let opMetaList = squadPoolIdx.map((pIdx, k) => metaTbl[pIdx][squadSkills[k]]);
    let opReachTables = squadPoolIdx.map((pIdx, k) => getCachedOpSkillReach(sc, pIdx, squadSkills[k], useE230));
    let remixedSlots = [];
    let remixedBundle = null;

    // 1. Optional Bounded Operator Remix (train-only, never mutates cached OP_POOL)
    if (reuseRemixBundle) {
      operators = { ...baseOperators };
      remixedBundle = reuseRemixBundle;
      remixedSlots = reuseRemixBundle.slots.slice();
      for (const item of reuseRemixBundle.items) {
        const { k, dk, remixedDef, feats, meta, reach } = item;
        if (k < squadPoolIdx.length && deckKeys[k] === dk) {
          operators[dk] = remixedDef;
          opStaticList[k] = feats;
          opMetaList[k] = meta;
          opReachTables[k] = reach;
        }
      }
    } else if (allowOpRemix && opRemixProb > 0 && squadPoolIdx.length >= 2 && this.rng() < opRemixProb) {
      const nPick = Math.min(squadPoolIdx.length, 2 + Math.floor(this.rng() * 3)); // 2..4 slots
      const slotOrder = Array.from({ length: squadPoolIdx.length }, (_, i) => i);
      for (let i = slotOrder.length - 1; i > 0; i--) {
        const j = Math.floor(this.rng() * (i + 1));
        [slotOrder[i], slotOrder[j]] = [slotOrder[j], slotOrder[i]];
      }
      const pickedSlots = slotOrder.slice(0, nPick);
      const items = [];
      operators = { ...baseOperators };

      for (const k of pickedSlots) {
        const pIdx = squadPoolIdx[k];
        if (OP_POOL[pIdx].unseen) continue;
        const sIdx = squadSkills[k];
        const dk = deckKeys[k];
        const origDef = operators[dk];
        const origMeta = opMetaList[k];
        if (!origDef || !origMeta) continue;
        const pos = origDef.position ?? (origMeta.isRanged ? 'RANGED' : 'MELEE');
        const bKey = `${pos}_${origMeta.isHeal ? 'HEAL' : 'NONHEAL'}`;
        const bucket = remixDonorBuckets.get(bKey);
        if (!bucket || bucket.length < 2) continue;
        let donorIdx = bucket[Math.floor(this.rng() * bucket.length)];
        if (donorIdx === pIdx) {
          donorIdx = bucket[(bucket.indexOf(pIdx) + 1) % bucket.length];
        }
        const donorDef = defsTbl[donorIdx]?.[opDefaultSkill[donorIdx]] ?? opSkillDefs[donorIdx][opDefaultSkill[donorIdx]];
        if (!donorDef) continue;

        const remixedDef = buildRemixedOpDef(origDef, donorDef, this.rng);
        const spec = OP_POOL[pIdx];
        const tr = opTrainings[pIdx];
        const useB = useE230 ? opE230Builds[pIdx] : opPrimaryBuilds[pIdx];
        const rawDesc = getSkillDesc(tr, sIdx, useB.skillLevel);
        const hasSummons = (sumsTbl[pIdx][sIdx]?.length ?? 0) > 0;
        const { feats, meta } = extractOpStaticAndMeta(
          simMod, remixedDef, spec.short ?? '', spec.grp ?? 0, rawDesc, opTalentDescs[pIdx], hasSummons,
        );
        meta.key = dk;
        meta.skillIdx = sIdx;
        meta.skillId = remixedDef.skill?.id ?? '';
        const reach = getOpSkillReach(sc.geom, meta);

        operators[dk] = remixedDef;
        opStaticList[k] = feats;
        opMetaList[k] = meta;
        opReachTables[k] = reach;
        remixedSlots.push(k);
        items.push({ k, dk, remixedDef, feats, meta, reach });
      }
      if (items.length > 0) {
        remixedBundle = { slots: remixedSlots.slice(), items };
      }
    }

    // 2. Sim-matched Low-Rarity / Level-Tier Op-Stat DR: scale actual sim maxHp/atk/def AND matching opStatic/opMeta
    if (statScale !== 1.0) {
      if (operators === baseOperators) operators = { ...baseOperators };
      for (let k = 0; k < squadPoolIdx.length; k++) {
        const dk = deckKeys[k];
        const origDef = operators[dk];
        const origStatic = opStaticList[k];
        const origMeta = opMetaList[k];
        if (origDef) {
          const newMaxHp = Math.max(1, Math.round((origDef.maxHp ?? 1500) * statScale));
          const newAtk = Math.max(1, Math.round((origDef.atk ?? 400) * statScale));
          const newDef = Math.max(0, Math.round((origDef.def ?? 200) * statScale));
          operators[dk] = { ...origDef, maxHp: newMaxHp, atk: newAtk, def: newDef };
          const scaledStatic = new Float32Array(origStatic);
          const newDpsNorm = Math.min(2.5, (newAtk / (origMeta.bat ?? 1.2)) / 1000.0);
          scaledStatic[8] = newAtk / 1000.0;
          scaledStatic[9] = newDef / 1000.0;
          scaledStatic[14] = Math.min(2.5, newMaxHp / 4000.0);
          scaledStatic[15] = newDpsNorm;
          opStaticList[k] = scaledStatic;
          opMetaList[k] = { ...origMeta, baseDpsNorm: newDpsNorm };
        }
      }
    }

    let enemies;
    if (reuseDrEnemies) {
      enemies = reuseDrEnemies;
    } else if (!domainRand && difficultyScale === 1.0) {
      enemies = baseEnemies;
    } else {
      enemies = {};
      for (const [ek, ev] of Object.entries(baseEnemies)) {
        const sHp = difficultyScale * (domainRand ? (1.0 + (this.rng() * 2 - 1) * DOMAIN_RAND) : 1.0);
        const sAtk = difficultyScale * (domainRand ? (1.0 + (this.rng() * 2 - 1) * DOMAIN_RAND) : 1.0);
        const sDef = difficultyScale * (domainRand ? (1.0 + (this.rng() * 2 - 1) * (DOMAIN_RAND * 0.5)) : 1.0);
        const sSpd = domainRand ? (1.0 + (this.rng() * 2 - 1) * 0.10) : 1.0;
        enemies[ek] = {
          ...ev,
          maxHp: Math.max(1, Math.round((ev.maxHp ?? 100) * sHp)),
          atk: Math.max(1, Math.round((ev.atk ?? 10) * sAtk)),
          def: Math.max(0, Math.round((ev.def ?? 0) * sDef)),
          moveSpeed: Math.max(0.1, (ev.moveSpeed ?? 0.8) * sSpd),
        };
      }
    }

    let levelObj = baseObj.level;
    let drInitialCost = null;
    if (domainRand) {
      if (reuseInitialCost !== null) {
        drInitialCost = reuseInitialCost;
      } else {
        const baseInitCost = baseObj.level.options?.initialCost ?? 10;
        const dpJitter = Math.floor(this.rng() * 5) - 2;
        drInitialCost = Math.max(0, baseInitCost + dpJitter);
      }
      levelObj = {
        ...baseObj.level,
        options: { ...(baseObj.level.options ?? {}), initialCost: drInitialCost },
      };
    }

    const content = { ...baseObj, level: levelObj, operators, enemies, decks: [deckKeys] };
    return { content, deckKeys, drEnemies: enemies, drInitialCost, opStaticList, opMetaList, opReachTables, remixedSlots, remixedBundle };
  }

  canFastForwardEmptyBoard() {
    const w = this.w;
    if (w.result >= 0 || this.frame >= MAX_FRAMES) return false;
    const p = w.players[0];
    if (p.deployed.length > 0) return false;

    const g = this.sc.geom;
    const charLimit = deck?.deployLimit ? deck.deployLimit(this.content, 0) : (this.content.level.options.characterLimit ?? 8);
    const cmd = this._cmdDeployCheck;
    for (let k = 0; k < this.deckKeys.length; k++) {
      const key = this.deckKeys[k];
      if (!key) continue;
      const card = p.cards[key];
      if (w.frame < (card?.ready ?? 0)) continue;
      const opDef = this.content.operators[key];
      const curCost = (deck?.deployCost && opDef) ? deck.deployCost(this.content, p, key, w) : this.opMetaList[k].cost;
      if (p.cost < curCost) continue;
      const tr = (traits?.traitOfDef && opDef) ? (traits.traitOfDef(opDef) ?? {}) : {};
      if (!tr.free && charLimit <= 0) continue;
      const bTiles = this.opReachTables[k]?.validDeployTiles ?? (this.opMetaList[k].isRanged ? g.buildableRangedTiles : g.buildableMeleeTiles);
      cmd.op = key;
      for (let ti = 0; ti < bTiles.length; ti++) {
        const idx = bTiles[ti];
        const r = (idx / W_PAD) | 0;
        const c = idx % W_PAD;
        if (fitsTile && !fitsTile(this.content, key, r, c)) continue;
        cmd.row = r; cmd.col = c;
        if (deployProblem(w, this.content, 0, cmd) === null) return false;
      }
    }

    for (let ui = 0; ui < w.units.length; ui++) {
      const u = w.units[ui];
      if (u.kind !== KIND.ENEMY) continue;
      const remD = Math.max(0, routes.pathDistance(this.content, u) ?? 99);
      if (remD <= 3.0) return false;
    }
    return true;
  }

  advanceFrames(nFrames, firstCmds) {
    const w = this.w, g = this.sc.geom;
    let opDiedStep = 0;
    let steppedFrames = 0;
    let goalEventsRecorded = 0;

    for (let s = 0; s < nFrames && w.result < 0 && this.frame < MAX_FRAMES; s++) {
      const units = w.units;
      for (let ui = 0; ui < units.length; ui++) {
        const u = units[ui];
        if (u.kind === KIND.OPERATOR) {
          let tr = this.opTrackMap.get(u.id);
          const rr = Math.round(u.y), cc = Math.round(u.x);
          if (!tr) {
            tr = { key: u.key, r: rr, c: cc };
            this.opTrackMap.set(u.id, tr);
            this.opDeployFrame.set(u.id, this.frame);
          } else {
            tr.r = rr; tr.c = cc;
          }
          const prevHp = this.opPrevHp.get(u.id);
          if (prevHp !== undefined && u.hp < prevHp - 1e-3) this.opLastDmgFrame.set(u.id, this.frame);
          this.opPrevHp.set(u.id, u.hp);
        }
      }

      let evs;
      try {
        evs = step(w, this.content, s === 0 ? firstCmds : []);
      } catch {
        w.result = 0;
        break;
      }
      this.frame++;
      steppedFrames++;

      const unitsAfter = w.units;
      for (let ui = 0; ui < unitsAfter.length; ui++) {
        const u = unitsAfter[ui];
        if (u.kind === KIND.ENEMY && !this.seenEnemies.has(u.id)) {
          this.seenEnemies.add(u.id);
          this.spawned++;
          const eDef = this.content.enemies[u.key];
          if (isEnemyDefRanged(eDef, u.base)) {
            this.rangedEnemyIds.add(u.id);
          }
          const ew = enemyWeightOf(eDef);
          const rIdx = Math.max(0, Math.min(g.routeInitDist.length - 1, u.route ?? 0));
          this.unspawnedPot = Math.max(0, this.unspawnedPot - ew * Math.pow(ETA, g.routeInitDist[rIdx] ?? 10));

          const rr = Math.max(0, Math.min(g.H - 1, Math.round(u.y)));
          const cc = Math.max(0, Math.min(g.W - 1, Math.round(u.x)));
          const isFly = u.base?.motion === 'FLY' ? 1 : 0;
          const defN = (eDef?.def ?? 0) / 1000.0;
          const resN = (eDef?.res ?? 0) / 100.0;

          const rt = this.content.level.routes?.[u.route ?? 0];
          this.enemyTrackMap.set(u.id, {
            r: rt?.end?.row ?? rr,
            c: rt?.end?.col ?? cc,
            isFly, defN, resN, weight: 3.0 * ew,
          });

          const isEliteOrBoss = (eDef?.levelType === 'ELITE' || eDef?.levelType === 'BOSS');
          const evType = isEliteOrBoss ? EV_ELITE_SPAWN : (isFly ? EV_AIR_WAVE : EV_WAVE_SPAWN);
          const bKey = (evType << 20) | (rr << 14) | (cc << 8) | ((this.frame / 60) | 0);
          if (isEliteOrBoss || !this.lastSpawnBucket.has(bKey)) {
            this.lastSpawnBucket.add(bKey);
            this.rawEvents.push({
              type: evType, tSec: this.frame / 30.0, r: rr, c: cc, isFly,
              defN, resN, weight: ew,
            });
          }
        }
      }

      for (let ei = 0; ei < evs.length; ei++) {
        const ev = evs[ei];
        if (ev.type === 'attack') {
          if (this.rangedEnemyIds.has(ev.id)) {
            const opInfo = this.opTrackMap.get(ev.target);
            if (opInfo) {
              this.enemyHasFiredRanged.add(ev.id);
              this.opLastRangedHitFrame.set(ev.target, this.frame);
              if (opInfo.r >= 0 && opInfo.r < g.H && opInfo.c >= 0 && opInfo.c < g.W) {
                this.recentRangedHitTiles.push({ tileIdx: opInfo.r * W_PAD + opInfo.c, frame: this.frame });
              }
            }
          }
        } else if (ev.type === 'death') {
          const opInfo = this.opTrackMap.get(ev.id);
          if (opInfo) {
            opDiedStep++;
            this.opTrackMap.delete(ev.id);
            this.opDeployFrame.delete(ev.id);
            this.opPrevHp.delete(ev.id);
            this.opLastRangedHitFrame.delete(ev.id);
            const sIdx = this.deckKeys.indexOf(opInfo.key);
            if (sIdx >= 0 && this.opPerf?.[sIdx]) this.opPerf[sIdx].died = 1;
            this.rawEvents.push({
              type: EV_OP_DIED, tSec: this.frame / 30.0, r: opInfo.r, c: opInfo.c,
              isFly: 0, defN: 0, resN: 0, weight: 2.0,
            });
          } else {
            this.kills++;
            this.enemyTrackMap.delete(ev.id);
            this.rangedEnemyIds.delete(ev.id);
            this.enemyHasFiredRanged.delete(ev.id);
          }
        } else if (ev.type === 'goal') {
          this.rangedEnemyIds.delete(ev.id);
          this.enemyHasFiredRanged.delete(ev.id);
          const eiInfo = this.enemyTrackMap.get(ev.id);
          if (eiInfo) {
            this.enemyTrackMap.delete(ev.id);
            goalEventsRecorded++;
            this.rawEvents.push({
              type: EV_LEAK, tSec: this.frame / 30.0, r: eiInfo.r, c: eiInfo.c,
              isFly: eiInfo.isFly, defN: eiInfo.defN, resN: eiInfo.resN, weight: eiInfo.weight,
            });
          }
        }
      }
    }

    if (this.recentRangedHitTiles.length > 0) {
      let keep = 0;
      for (let i = 0; i < this.recentRangedHitTiles.length; i++) {
        if (this.frame - this.recentRangedHitTiles[i].frame <= 90) {
          this.recentRangedHitTiles[keep++] = this.recentRangedHitTiles[i];
        }
      }
      this.recentRangedHitTiles.length = keep;
    }

    return { opDiedStep, steppedFrames, goalEventsRecorded };
  }

  async reset(domainRand = true, forceStageId = null, recordReplay = false, spec = null) {
    let sid = spec?.stage_id ?? forceStageId;
    if (sid) {
      const foundIdx = activeStages.indexOf(sid);
      if (foundIdx < 0) {
        throw new Error(`Requested stage_id "${sid}" is not in activeStages (${activeStages.length} stages loaded)`);
      }
      this.stageIdx = foundIdx;
    } else {
      this.stageIdx = this.pickStageIdx();
      sid = activeStages[this.stageIdx];
    }
    this.sc = await getStageCache(sid);

    if (spec?.seed != null) this.rng = makeRng(spec.seed);

    const reqSkills = spec?.squadSkills ?? spec?.squad_skills ?? null;
    const strictSkills = !!(spec?.strict_skills);
    this.useE230 = spec?.e2_30 !== undefined ? !!spec.e2_30 : evalE230Default;
    const defSkillTbl = this.useE230 ? opDefaultSkillE230 : opDefaultSkill;
    const unlockedTbl = this.useE230 ? opUnlockedSkillListE230 : opUnlockedSkillList;

    // Support both `spec.squad_ids` AND `spec.ops` (array of strings OR `{ id, skill, build }` objects, length 1..12)
    const customOpsList = (Array.isArray(spec?.ops) && spec.ops.length > 0)
      ? spec.ops
      : (Array.isArray(spec?.squad_ids) && spec.squad_ids.length > 0 ? spec.squad_ids : null);

    if (customOpsList) {
      const paired = [];
      for (let i = 0; i < customOpsList.length && paired.length < N_SLOTS; i++) {
        const item = customOpsList[i];
        const opId = typeof item === 'string' ? item : item?.id;
        const itemSkill = typeof item === 'object' && item !== null
          ? (item.skill ?? item.build?.skill ?? (reqSkills ? reqSkills[i] : undefined))
          : (reqSkills ? reqSkills[i] : undefined);
        const pIdx = POOL_BY_ID.get(opId);
        if (pIdx !== undefined) {
          paired.push([pIdx, resolveValidSkill(pIdx, itemSkill, strictSkills, this.useE230)]);
        }
      }
      this.squadPoolIdx = paired.map(([p]) => p);
      this.squadSkills = paired.map(([, s]) => s);
      this.isBalanced = false;
    } else if (spec?.keep_squad && this.squadPoolIdx.length > 0) {
      if (reqSkills) {
        this.squadSkills = this.squadPoolIdx.map((pIdx, k) => resolveValidSkill(pIdx, reqSkills[k], strictSkills, this.useE230));
      } else if (this.squadSkills.length !== this.squadPoolIdx.length) {
        this.squadSkills = this.squadPoolIdx.map((pIdx) => defSkillTbl[pIdx]);
      }
    } else {
      const targetSize = clamp(
        parseInt(spec?.squad_size ?? spec?.squadSize ?? defaultSquadSize, 10) || defaultSquadSize,
        1,
        N_SLOTS,
      );
      const sq = sampleSquadPoolIdx(this.sc, this.rng, RANDOM_SQUAD && domainRand, domainRand, targetSize);
      this.squadPoolIdx = sq.indices;
      this.isBalanced = sq.isBalanced;
      if (reqSkills) {
        this.squadSkills = this.squadPoolIdx.map((pIdx, k) => resolveValidSkill(pIdx, reqSkills[k], strictSkills, this.useE230));
      } else if (domainRand && randomSkillProb > 0) {
        this.squadSkills = this.squadPoolIdx.map((pIdx) => {
          if (this.rng() < randomSkillProb) {
            const unlocked = unlockedTbl[pIdx];
            return unlocked[Math.floor(this.rng() * unlocked.length)] ?? defSkillTbl[pIdx];
          }
          return defSkillTbl[pIdx];
        });
      } else {
        this.squadSkills = this.squadPoolIdx.map((pIdx) => defSkillTbl[pIdx]);
      }
    }

    const useDr = spec?.domain_rand !== undefined ? spec.domain_rand : domainRand;
    const reuseDr = spec?.reuse_dr ? this.drEnemies : null;
    const reuseInitCost = spec?.reuse_dr ? this.drInitialCost : null;
    const reuseRemix = spec?.reuse_dr ? this.lastRemixedBundle : null;

    const isEvalMode = evalModeDefault || OP_SPLIT === 'unseen' || !useDr || !!(spec?.eval_mode);
    const allowOpRemix = !isEvalMode && !spec?.reuse_dr;

    if (spec?.low_rarity_scale !== undefined) {
      this.lowRarityScale = Number(spec.low_rarity_scale);
      this.levelTierLabel = 'explicit';
    } else if (spec?.stat_scale !== undefined) {
      this.lowRarityScale = Number(spec.stat_scale);
      this.levelTierLabel = 'explicit';
    } else if (spec?.reuse_dr) {
      // Keep Try-1 scale consistent across Try-2/3
    } else if (useDr && lowRaritySimProb > 0 && this.rng() < lowRaritySimProb) {
      this.lowRarityScale = 0.65 + this.rng() * 0.20;
      this.levelTierLabel = 'low_rarity';
    } else if (useDr && levelTierDrProb > 0 && this.rng() < levelTierDrProb) {
      const tier = Math.floor(this.rng() * 3);
      if (tier === 0) {
        this.lowRarityScale = 0.72 + this.rng() * 0.10; // E1-60
        this.levelTierLabel = 'E1-60';
      } else if (tier === 1) {
        this.lowRarityScale = 0.90 + this.rng() * 0.10; // E2-30
        this.levelTierLabel = 'E2-30';
      } else {
        this.lowRarityScale = 1.05 + this.rng() * 0.13; // E2-60
        this.levelTierLabel = 'E2-60';
      }
    } else {
      this.lowRarityScale = 1.0;
      this.levelTierLabel = 'base';
    }

    const built = await this.buildContentForSquad(
      this.sc, this.squadPoolIdx, this.squadSkills, useDr, reuseDr,
      this.lowRarityScale, reuseInitCost, this.useE230, allowOpRemix, reuseRemix,
    );
    this.content = built.content;
    this.deckKeys = built.deckKeys;
    this.drEnemies = built.drEnemies;
    this.drInitialCost = built.drInitialCost;
    this.opStaticList = built.opStaticList;
    this.opMetaList = built.opMetaList;
    this.opReachTables = built.opReachTables;
    this.remixedSlots = built.remixedSlots;
    this.lastRemixedBundle = built.remixedBundle;

    this.trialNum = spec?.trial_num ?? (spec?.is_try2 ? 2 : 1);
    this.isTry2 = !!(spec?.is_try2) || this.trialNum >= 2;
    this.cumRawEvents = spec?.cum_raw_events ? spec.cum_raw_events.slice() : [];
    this.trialInfo = spec?.trial_info ?? null;
    this.visionCoarse = !!(useDr && visionCoarseProb > 0 && this.rng() < visionCoarseProb);
    if (spec?.vision_coarse !== undefined) this.visionCoarse = !!spec.vision_coarse;

    this.w = createWorld(this.content, { seed: (this.rng() * 0x7fffffff) | 0, players: 1 });
    this.obsStateCache.spawnCursor = 0;
    this.obsStateCache.lastFrame = -1;
    this.seenEnemies.clear();
    this.rawEvents.length = 0;
    this.lastSpawnBucket.clear();
    this.opLastDmgFrame.clear();
    this.opLastRangedHitFrame.clear();
    this.recentRangedHitTiles.length = 0;
    this.rangedEnemyIds.clear();
    this.enemyHasFiredRanged.clear();
    this.opDeployFrame.clear();
    this.opPrevHp.clear();
    this.opTrackMap.clear();
    this.enemyTrackMap.clear();
    this.opPerf = this.deckKeys.map(() => ({ deployedFrames: 0, affordableUnusedFrames: 0, died: 0, dmgShare: 0 }));
    this.unspawnedPot = this.sc.geom.totalInitPot;
    this.kills = 0; this.leaks = 0; this.spawned = 0; this.frame = 0;
    this.deploys = 0; this.skillOnCasts = 0; this.skillOffCasts = 0; this.retreats = 0;
    this.epRet = 0;
    this.recordReplay = recordReplay;
    this.replayFrames = [];
    if (recordReplay) this.pushReplayFrame();

    if (MAX_SKIP_FRAMES > 0 && !spec?.no_fast_forward) {
      let skipped = 0;
      while (skipped < MAX_SKIP_FRAMES && this.canFastForwardEmptyBoard()) {
        const res = this.advanceFrames(STEP_FRAMES, []);
        skipped += res.steppedFrames;
        if (recordReplay) this.pushReplayFrame();
        if (res.steppedFrames < STEP_FRAMES) break;
      }
    }
    this.prevPotential = this.computePotential();
  }

  computePotential() {
    let activePot = 0;
    const units = this.w.units;
    for (let i = 0; i < units.length; i++) {
      const u = units[i];
      if (u.kind !== KIND.ENEMY) continue;
      const eDef = this.content.enemies[u.key];
      const remD = Math.max(0, routes.pathDistance(this.content, u) ?? 0);
      const hpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
      activePot += enemyWeightOf(eDef) * hpR * Math.pow(ETA, remD);
    }
    return -14.0 * (activePot + this.unspawnedPot) / Math.max(1.0, this.sc.geom.totalPoolWeight);
  }

  pushReplayFrame() {
    const ops = [], foes = [];
    for (const u of this.w.units) {
      if (u.kind === KIND.OPERATOR) {
        const sIdx = this.deckKeys.indexOf(u.key);
        const opM = sIdx >= 0 ? this.opMetaList[sIdx] : null;
        ops.push([
          opM?.short ?? u.key.slice(-2), Math.round(u.x), Math.round(u.y), u.dir,
          +(u.hp / Math.max(1, u.maxHp)).toFixed(2), u.skill?.active ? 1 : 0,
          opM && u.skill ? +Math.min(1, u.skill.sp / opM.skillCost).toFixed(2) : 0,
        ]);
      } else if (u.kind === KIND.ENEMY && !u.hidden) {
        foes.push([+u.x.toFixed(2), +u.y.toFixed(2), +(u.hp / Math.max(1, u.maxHp)).toFixed(2), u.blockedBy >= 0 ? 1 : 0, u.base?.motion === 'FLY' ? 1 : 0]);
      }
    }
    this.replayFrames.push({ f: this.frame, dp: this.w.players[0].cost, life: this.w.players[0].life, k: this.kills, ops, foes });
  }

  buildCurrentTrialSummary(applyClockJitter = false, eventsOverride = null, trialIdxVal = 1) {
    const maxLife = this.content.level.options.maxLifePoint ?? 3;
    const tEndSec = this.frame / 30.0;
    const kr = this.kills / Math.max(1, this.sc.geom.totalEnemies);
    const leaksNorm = this.leaks / Math.max(1, maxLife);
    let evs = eventsOverride ?? this.rawEvents;
    // V12: ONLY apply Try-2 event clock jitter when applyClockJitter === true (i.e. visionCoarse === true)
    if (applyClockJitter) {
      const rate = 0.92 + this.rng() * 0.16;
      const shift = (this.rng() * 2 - 1) * 6.0;
      evs = evs.map((ev) => ({ ...ev, tSec: Math.max(0, ev.tSec * rate + shift) }));
    }
    const { evFeats, evTiles, failHeatmap } = buildEventBankAndHeatmap(evs, this.sc.geom, {
      tEndSec, airRatio: this.sc.geom.airRatio, highDefRatio: this.sc.geom.highDefRatio, leaksNorm, killsRatio: kr,
    });
    return {
      trialIdx: trialIdxVal,
      prevWin: this.w.result === 1 ? 1.0 : 0.0,
      prevLeaksNorm: leaksNorm,
      prevKillsRatio: kr,
      prevAirRatio: this.sc.geom.airRatio,
      prevHighDefRatio: this.sc.geom.highDefRatio,
      tTry1EndNorm: Math.min(1.0, tEndSec / 300.0),
      prevFailHeatmap: failHeatmap,
      evFeats, evTiles,
    };
  }

  buildTrialReportPayload() {
    const tInfo = this.buildCurrentTrialSummary(false);
    const totalF = Math.max(1, this.frame);
    const perf = this.deckKeys.map((dk, si) => ({
      id: OP_POOL[this.squadPoolIdx[si]]?.id ?? dk,
      skill: this.squadSkills[si],
      skill_id: this.content.operators[dk]?.skill?.id ?? '',
      deployed_ratio: this.opPerf[si].deployedFrames / totalF,
      could_afford_unused: this.opPerf[si].affordableUnusedFrames >= 300 ? 1.0 : (this.opPerf[si].affordableUnusedFrames / 300.0),
      died: this.opPerf[si].died,
    }));
    const opPerfMat = Array.from({ length: N_SLOTS }, (_, si) => (
      si < perf.length
        ? [perf[si].deployed_ratio, perf[si].could_afford_unused, perf[si].died, 1.0]
        : [0.0, 0.0, 0.0, 0.0]
    ));
    return {
      stage_id: this.sc.stageId,
      stage_preview: Array.from(this.sc.geom.stagePreview),
      prev_win: this.w.result === 1 ? 1.0 : 0.0,
      prev_leaks: this.leaks,
      prev_kills_ratio: this.kills / Math.max(1, this.sc.geom.totalEnemies),
      squad_ids: this.squadPoolIdx.map((pIdx) => OP_POOL[pIdx].id),
      squad_skills: this.squadSkills.slice(),
      ev_feats: Array.from(tInfo.evFeats),
      ev_tiles: Array.from(tInfo.evTiles),
      op_perf_mat: opPerfMat,
      op_perf: perf,
      trial_info: {
        ...tInfo,
        prevFailHeatmap: Array.from(tInfo.prevFailHeatmap),
        evFeats: Array.from(tInfo.evFeats),
        evTiles: Array.from(tInfo.evTiles),
      },
    };
  }

  async stepAction(a5, slot, tilePad, dirIdx, autoReset = true, domainRand = true, forceStageId = null, recordReplay = false, resetSpec = null) {
    const w = this.w, p = w.players[0], g = this.sc.geom;
    if (w.result >= 0 || this.frame >= MAX_FRAMES) {
      const win0 = w.result === 1;
      const maxLife0 = this.content.level.options.maxLifePoint ?? 3;
      const threeStar0 = win0 && p.life >= maxLife0 && this.leaks === 0;
      const kr0 = this.kills / Math.max(1, g.totalEnemies);
      const meta0 = [
        0.0, 1, win0 ? 1 : 0, threeStar0 ? 1 : 0, kr0, this.leaks,
        this.skillOnCasts, 0, 0, this.stageIdx, this.isTry2 ? 1 : 0,
        this.isBalanced ? 1 : 0, this.epRet, this.trialInfo ? 1 : 0,
      ];
      if (autoReset) {
        await this.reset(domainRand, forceStageId, recordReplay, resetSpec ?? null);
      }
      return meta0;
    }

    const cmds = [];
    let acted = false;
    let retreatPen = 0.0;

    const k = (slot >= 0 && slot < this.deckKeys.length) ? slot : -1;
    const key = k >= 0 ? this.deckKeys[k] : null;
    const opM = k >= 0 ? this.opMetaList[k] : null;

    if (a5 === 1 && key) {
      const row = (tilePad / W_PAD) | 0, col = tilePad % W_PAD;
      const cmd = { type: 'deploy', op: key, row, col, dir: DIRS[dirIdx] ?? DIR.RIGHT };
      if (row < g.H && col < g.W && deployProblem(w, this.content, 0, cmd) === null) {
        cmds.push([0, cmd]); acted = true; this.deploys++;
      }
    } else if ((a5 === 2 || a5 === 3) && key) {
      let u = null;
      for (let ui = 0; ui < w.units.length; ui++) {
        const x = w.units[ui];
        if (x.kind === KIND.OPERATOR && x.key === key) { u = x; break; }
      }
      if (u && u.skill) {
        if (a5 === 2 && (skills?.canStart ? skills.canStart(this.content, u, 'MANUAL') : (opM.isManual && !u.skill.active && u.skill.sp >= (u.skill.cost ?? opM.skillCost)))) {
          cmds.push([0, { type: 'skill', unit: u.id }]); acted = true; this.skillOnCasts++;
        } else if (a5 === 3 && (skills?.canClose ? skills.canClose(this.content, u) : (opM.canStop && u.skill.active))) {
          cmds.push([0, { type: 'skill', unit: u.id }]); acted = true; this.skillOffCasts++;
        }
      }
    } else if (a5 === 4 && key) {
      let u = null;
      for (let ui = 0; ui < w.units.length; ui++) {
        const x = w.units[ui];
        if (x.kind === KIND.OPERATOR && x.key === key) { u = x; break; }
      }
      if (u) {
        cmds.push([0, { type: 'retreat', unit: u.id }]); acted = true; this.retreats++;
        const charLimitNow = deck?.deployLimit ? deck.deployLimit(this.content, 0) : (this.content.level.options.characterLimit ?? 8);
        const deployedNow = p.deployed.length;
        const depFrame = this.opDeployFrame.get(u.id) ?? 0;
        const aliveFrames = this.frame - depFrame;
        const hpR = u.hp / Math.max(1, u.maxHp);
        const lastDmg = this.opLastDmgFrame.get(u.id) ?? -999;
        const isEmergency = (hpR < 0.30) && (this.frame - lastDmg <= 90);
        if (isEmergency || deployedNow >= charLimitNow - 1 || (opM.isDpGenerator && this.frame > 1500)) {
          retreatPen = 0.0;
        } else if (aliveFrames < 150) {
          retreatPen = 0.06;
        } else {
          retreatPen = 0.0;
        }
        this.opTrackMap.delete(u.id);
        this.opDeployFrame.delete(u.id);
        this.opPrevHp.delete(u.id);
        this.opLastRangedHitFrame.delete(u.id);
      }
    }

    const lifeBefore = p.life;
    const r0 = this.advanceFrames(STEP_FRAMES, cmds);
    let opDiedStep = r0.opDiedStep;
    let steppedFrames = r0.steppedFrames;
    let goalEventsRecorded = r0.goalEventsRecorded;
    if (this.recordReplay) this.pushReplayFrame();

    if (MAX_SKIP_FRAMES > 0 && w.result < 0 && this.frame < MAX_FRAMES) {
      let skipped = 0;
      while (skipped < MAX_SKIP_FRAMES && this.canFastForwardEmptyBoard()) {
        const rExtra = this.advanceFrames(STEP_FRAMES, []);
        opDiedStep += rExtra.opDiedStep;
        steppedFrames += rExtra.steppedFrames;
        goalEventsRecorded += rExtra.goalEventsRecorded;
        skipped += rExtra.steppedFrames;
        if (this.recordReplay) this.pushReplayFrame();
        if (rExtra.steppedFrames < STEP_FRAMES) break;
      }
    }

    const charLimit = deck?.deployLimit ? deck.deployLimit(this.content, 0) : (this.content.level.options.characterLimit ?? 8);
    this.deployedSet.clear();
    for (let ui = 0; ui < w.units.length; ui++) {
      const u = w.units[ui];
      if (u.kind === KIND.OPERATOR) this.deployedSet.add(u.key);
    }
    for (let si = 0; si < this.deckKeys.length; si++) {
      const dk = this.deckKeys[si];
      const curCost = (deck?.deployCost && this.content.operators[dk]) ? deck.deployCost(this.content, p, dk, w) : this.opMetaList[si].cost;
      if (this.deployedSet.has(dk)) {
        this.opPerf[si].deployedFrames += steppedFrames;
      } else if (p.cost >= curCost && p.deployed.length < charLimit && (p.cards[dk]?.ready ?? 0) <= w.frame) {
        this.opPerf[si].affordableUnusedFrames += steppedFrames;
      }
    }

    const leaksStep = Math.max(0, lifeBefore - p.life);
    if (leaksStep > 0) {
      this.leaks += leaksStep;
      if (goalEventsRecorded === 0) {
        let br = Math.floor(g.H / 2), bc = Math.floor(g.W / 2);
        for (let r = 0; r < g.H; r++) for (let c = 0; c < g.W; c++) {
          if (g.staticCh0_6[4 * TILES_PAD + r * W_PAD + c] > 0.5) { br = r; bc = c; }
        }
        this.rawEvents.push({
          type: EV_LEAK, tSec: this.frame / 30.0, r: br, c: bc, isFly: 0, defN: 0, resN: 0, weight: 3.0 * leaksStep,
        });
      }
    }

    const done = w.result >= 0 || this.frame >= MAX_FRAMES;
    const win = w.result === 1;
    const maxLife = this.content.level.options.maxLifePoint ?? 3;
    const threeStar = win && p.life >= maxLife && this.leaks === 0;
    const kr = this.kills / Math.max(1, g.totalEnemies);

    const GAMMA_PBRS = 0.995;
    const nextPotential = done ? (win ? 0.0 : this.computePotential()) : this.computePotential();
    let pbrsStep = (done ? 0.0 : GAMMA_PBRS * nextPotential) - this.prevPotential;
    if (done && !win) pbrsStep = nextPotential - this.prevPotential;
    if (leaksStep > 0 && pbrsStep > 0) pbrsStep = 0.0;
    this.prevPotential = nextPotential;

    let reward = pbrsScale * pbrsStep;
    reward -= Math.max(1.5, 6.0 / Math.max(3, maxLife)) * leaksStep;
    reward -= 0.40 * opDiedStep;
    reward -= retreatPen;
    if (acted) reward -= 0.004;
    if (done) reward += win ? (threeStar ? threeStarBonus : 4.0) : -4.0;
    this.epRet += reward;

    const meta = [
      reward, done ? 1 : 0, win ? 1 : 0, threeStar ? 1 : 0, kr, this.leaks,
      this.skillOnCasts, opDiedStep > 0 ? 1 : 0, leaksStep > 0 ? 1 : 0,
      this.stageIdx, this.isTry2 ? 1 : 0, this.isBalanced ? 1 : 0,
      this.epRet, this.trialInfo ? 1 : 0,
    ];

    if (done) {
      this.lastTrialReport = this.buildTrialReportPayload();
    }

    if (done && autoReset) {
      if (resetSpec) {
        await this.reset(domainRand, forceStageId, recordReplay, resetSpec);
      } else if (enableTry2 && this.trialNum < multiTrialK && !threeStar) {
        const mergedEvs = mergeCumulativeEvents(this.cumRawEvents, this.rawEvents);
        // V12 FIX: Disable Try-2 event clock jitter during clean obs (visionCoarse == false)!
        const nextVisionCoarse = !!(domainRand && visionCoarseProb > 0 && this.rng() < visionCoarseProb);
        const tInfo = this.buildCurrentTrialSummary(nextVisionCoarse, mergedEvs, this.trialNum);
        await this.reset(domainRand, this.sc.stageId, recordReplay, {
          stage_id: this.sc.stageId,
          keep_squad: true,
          reuse_dr: true,
          is_try2: true,
          trial_num: this.trialNum + 1,
          cum_raw_events: mergedEvs,
          trial_info: tInfo,
          vision_coarse: nextVisionCoarse,
        });
      } else {
        await this.reset(domainRand, forceStageId, recordReplay, null);
      }
    }
    return meta;
  }

  writeSparseInto(outAb, outBuf, bytePos, meta) {
    const f32View = new Float32Array(outAb, bytePos, F32_PER_ENV);
    const i16OffBytes = bytePos + F32_PER_ENV * 4;
    const i16View = new Int16Array(outAb, i16OffBytes, I16_OBS_LEN);
    const rgOffBytes = i16OffBytes + I16_OBS_LEN * 2;
    const rangeGridView = new Uint8Array(outAb, rgOffBytes, RANGE_GRID_U8);
    const dirHdrPos = rgOffBytes + RANGE_GRID_U8;
    const dirDataPos = bytePos + ENV_FIXED_BYTES;
    const dirU8View = new Uint8Array(outAb, dirDataPos, DIR_BIAS_ALL_U8);

    const encRes = encodeObservationV12({
      simMod, w: this.w, content: this.content, geom: this.sc.geom,
      deckKeys: this.deckKeys, opStaticFeatsList: this.opStaticList, opMetaList: this.opMetaList,
      opReachTables: this.opReachTables,
      kills: this.kills, leaks: this.leaks, spawned: this.spawned, frame: this.frame,
      trialInfo: this.trialInfo, visionCoarse: this.visionCoarse, rng: this.rng,
      f32Out: f32View, f32Off: 0,
      i16Out: i16View, i16Off: 0,
      rangeGridU8Out: rangeGridView, rangeGridU8Off: 0,
      dirU8Out: dirU8View, dirU8Off: 0, onlySlot: -1,
      sparseDirBias: true,
      stateCache: this.obsStateCache,
      opLastRangedHitFrame: this.opLastRangedHitFrame,
      recentRangedHitTiles: this.recentRangedHitTiles,
    });
    for (let j = 0; j < 14; j++) f32View[F32_OBS_LEN + j] = meta ? meta[j] : 0.0;
    f32View[F32_OBS_LEN + 14] = this.stageIdx;
    f32View[F32_OBS_LEN + 15] = this.visionCoarse ? 1.0 : 0.0;
    // V12: 4-byte dir_hdr = uint16LE deploySlotMask (covers all 12 slots 0..11) + 2 zero bytes
    outBuf[dirHdrPos + 0] = encRes.deploySlotMask & 0xff;
    outBuf[dirHdrPos + 1] = (encRes.deploySlotMask >>> 8) & 0xff;
    outBuf[dirHdrPos + 2] = 0;
    outBuf[dirHdrPos + 3] = 0;
    return ENV_FIXED_BYTES + encRes.dirBytesWritten;
  }
}

const envs = Array.from({ length: N_ENVS }, (_, i) => new SingleEnvV12(SEED_BASE + i * 7919));
for (let i = 0; i < N_ENVS; i++) await envs[i].reset(true, null, false, null);

const OUT_AB = new ArrayBuffer(4 + N_ENVS * MAX_BYTES_PER_ENV);
const OUT_BUF = Buffer.from(OUT_AB);

async function sendRange(startIdx, endIdx, metas) {
  let bytePos = 4;
  for (let i = startIdx; i < endIdx; i++) {
    const m = metas ? metas[i - startIdx] : null;
    bytePos += envs[i].writeSparseInto(OUT_AB, OUT_BUF, bytePos, m);
  }
  OUT_BUF.writeUInt32LE(bytePos - 4, 0);
  await new Promise((res, rej) => {
    process.stdout.write(OUT_BUF.subarray(0, bytePos), (err) => (err ? rej(err) : res()));
  });
}

async function sendBatch(metas) {
  await sendRange(0, N_ENVS, metas);
}

process.stdout.write(JSON.stringify({
  ready: true, version: 'v12', multi_skill: true, sparse_dir_bias: true,
  n_envs: N_ENVS, half_n: Math.floor(N_ENVS / 2),
  n_slots: N_SLOTS, n_entities: N_ENTITIES,
  grid_ch: GRID_CH, op_static_dim: OP_STATIC_DIM, squad_dim: SQUAD_DIM,
  stage_preview_dim: STAGE_PREVIEW_DIM, global_dim: GLOBAL_DIM,
  entity_dim: ENTITY_DIM, priv_dim: PRIV_DIM, dir_geom_dims: DIR_GEOM_DIMS,
  skill_feat_dim: SKILL_FEAT_DIM,
  range_ch: RANGE_CH, range_h: RANGE_H, range_w: RANGE_W,
  range_grid_one_u8: RANGE_GRID_ONE_U8, range_grid_u8: RANGE_GRID_U8,
  f32_obs_len: F32_OBS_LEN, f32_per_env: F32_PER_ENV,
  i16_obs_len: I16_OBS_LEN, dir_bias_one_u8: DIR_BIAS_ONE_U8, dir_bias_u8_len: DIR_BIAS_ALL_U8,
  env_fixed_bytes: ENV_FIXED_BYTES, bytes_per_env_max: MAX_BYTES_PER_ENV,
  pbrs_scale: pbrsScale, op_remix_prob: opRemixProb, squad_size: defaultSquadSize,
  num_stages: activeStages.length, num_real_stages: realStageIndices.length, num_remix_stages: remixStageIndices.length,
  num_ops: OP_POOL.length, eval_e2_30: evalE230Default,
  stage_ids: activeStages,
}) + '\n');

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
let lineChain = Promise.resolve();
rl.on('line', (line) => {
  lineChain = lineChain.then(() => handleLine(line)).catch((err) => {
    console.error('[sim_worker_v12] fatal error:', err);
    process.exit(1);
  });
});

async function handleLine(line) {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.cmd === 'reset') {
    const specs = msg.specs ?? msg.reset_specs ?? null;
    for (let i = 0; i < N_ENVS; i++) {
      await envs[i].reset(msg.domain_rand ?? true, msg.stage_id ?? null, msg.record_replay ?? false, specs ? specs[i] : null);
    }
    await sendBatch(null);
  } else if (msg.cmd === 'reset_slots' || msg.cmd === 'reset_specs') {
    const specs = msg.specs ?? msg.reset_specs ?? [];
    for (let i = 0; i < N_ENVS; i++) {
      if (specs[i] != null) {
        await envs[i].reset(msg.domain_rand ?? true, msg.stage_id ?? null, msg.record_replay ?? false, specs[i]);
      }
    }
    await sendBatch(null);
  } else if (msg.cmd === 'step') {
    const acts = msg.actions;
    const resetSpecs = msg.reset_specs ?? null;
    const metas = new Array(N_ENVS);
    for (let i = 0; i < N_ENVS; i++) {
      const a = acts[i];
      metas[i] = await envs[i].stepAction(
        a[0], a[1], a[2], a[3],
        msg.auto_reset ?? true, msg.domain_rand ?? true, msg.stage_id ?? null, msg.record_replay ?? false,
        resetSpecs ? resetSpecs[i] : null,
      );
    }
    await sendBatch(metas);
  } else if (msg.cmd === 'step_half') {
    const half = msg.half === 1 ? 1 : 0;
    const halfN = Math.floor(N_ENVS / 2);
    const startIdx = half === 0 ? 0 : halfN;
    const endIdx = half === 0 ? halfN : N_ENVS;
    const count = endIdx - startIdx;
    const acts = msg.actions;
    const resetSpecs = msg.reset_specs ?? null;
    const metas = new Array(count);
    for (let idx = 0; idx < count; idx++) {
      const a = acts[idx];
      metas[idx] = await envs[startIdx + idx].stepAction(
        a[0], a[1], a[2], a[3],
        msg.auto_reset ?? true, msg.domain_rand ?? true, msg.stage_id ?? null, msg.record_replay ?? false,
        resetSpecs ? resetSpecs[idx] : null,
      );
    }
    await sendRange(startIdx, endIdx, metas);
  } else if (msg.cmd === 'set_stage_weights') {
    const wArr = msg.weights;
    stageWeightSum = 0;
    for (let i = 0; i < activeStages.length; i++) {
      const v = Math.max(0.05, Number(wArr[i] ?? 1.0));
      stageWeights[i] = v;
      stageWeightSum += v;
    }
    process.stdout.write('{"ok":true}\n');
  } else if (msg.cmd === 'set_config') {
    if (msg.difficulty_scale !== undefined) difficultyScale = Math.max(0.3, Math.min(1.5, Number(msg.difficulty_scale)));
    if (msg.enable_try2 !== undefined) enableTry2 = !!msg.enable_try2;
    if (msg.multi_trial_k !== undefined) multiTrialK = Math.max(1, Math.min(5, parseInt(msg.multi_trial_k, 10)));
    if (msg.biased_squad_prob !== undefined) biasedSquadProb = Math.max(0, Math.min(1, Number(msg.biased_squad_prob)));
    if (msg.vision_coarse_prob !== undefined) visionCoarseProb = Math.max(0, Math.min(1, Number(msg.vision_coarse_prob)));
    if (msg.random_skill_prob !== undefined) randomSkillProb = Math.max(0, Math.min(1, Number(msg.random_skill_prob)));
    else if (msg.random_skills !== undefined) randomSkillProb = msg.random_skills ? 1.0 : 0.0;
    if (msg.mini_roster_prob !== undefined) miniRosterProb = Math.max(0, Math.min(1, Number(msg.mini_roster_prob)));
    if (msg.three_star_bonus !== undefined) threeStarBonus = Math.max(0, Math.min(30, Number(msg.three_star_bonus)));
    if (msg.low_rarity_sim_prob !== undefined) lowRaritySimProb = Math.max(0, Math.min(1, Number(msg.low_rarity_sim_prob)));
    if (msg.pbrs_scale !== undefined) pbrsScale = Math.max(0.0, Math.min(2.0, Number(msg.pbrs_scale)));
    if (msg.level_tier_dr_prob !== undefined) levelTierDrProb = Math.max(0.0, Math.min(1.0, Number(msg.level_tier_dr_prob)));
    if (msg.eval_e2_30 !== undefined) evalE230Default = !!msg.eval_e2_30;
    if (msg.eval_mode !== undefined) evalModeDefault = !!msg.eval_mode;
    if (msg.remix_prob !== undefined) remixProb = Math.max(0.0, Math.min(1.0, Number(msg.remix_prob)));
    if (msg.op_remix_prob !== undefined) opRemixProb = Math.max(0.0, Math.min(1.0, Number(msg.op_remix_prob)));
    if (msg.squad_size !== undefined) defaultSquadSize = clamp(parseInt(msg.squad_size, 10) || N_SLOTS, 1, N_SLOTS);
    process.stdout.write('{"ok":true}\n');
  } else if (msg.cmd === 'get_stage_previews') {
    const reqIds = (Array.isArray(msg.stage_ids) && msg.stage_ids.length > 0) ? msg.stage_ids : activeStages;
    const stagePreviewsMap = {};
    const previewsList = [];
    for (const sid of reqIds) {
      const sc = await getStageCache(sid);
      const pv = Array.from(sc.geom.stagePreview);
      stagePreviewsMap[sid] = pv;
      previewsList.push(pv);
    }
    process.stdout.write(JSON.stringify({
      stage_preview_dim: STAGE_PREVIEW_DIM,
      stage_ids: reqIds,
      stage_previews: stagePreviewsMap,
      previews: previewsList,
    }) + '\n');
  } else if (msg.cmd === 'get_squad_debug') {
    const i = msg.env_idx ?? 0;
    const e = envs[i];
    const deployed = e.w.units
      .filter((u) => u.kind === KIND.OPERATOR)
      .map((u) => {
        const st = attrs.statsOf(u);
        return {
          key: u.key,
          row: Math.round(u.y),
          col: Math.round(u.x),
          hp: u.hp,
          maxHp: u.maxHp,
          atk: st.atk,
          def: st.def,
          taunt: st.taunt,
          born: u.born,
          blockCnt: st.blockCnt,
          interval: +st.interval.toFixed(4),
          skillId: e.content.operators[u.key]?.skill?.id ?? '',
          skillActive: !!(u.skill?.active),
          skillAt: u.skill?.at ?? -1,
          sp: u.skill?.sp ?? 0,
          spCost: u.skill?.cost ?? e.content.operators[u.key]?.skill?.cost ?? 0,
          rangeLen: (u.skill?.active && e.content.operators[u.key]?.skill?.range)
            ? e.content.operators[u.key].skill.range.length
            : (e.content.operators[u.key]?.range?.length ?? 0),
        };
      });
    process.stdout.write(JSON.stringify({
      stage_id: e.sc.stageId,
      frame: e.frame,
      dp: e.w.players[0].cost,
      initial_cost: e.content.level.options?.initialCost ?? 0,
      low_rarity_scale: e.lowRarityScale,
      level_tier_label: e.levelTierLabel,
      eval_e2_30: e.useE230,
      vision_coarse: e.visionCoarse,
      remixed_slots: e.remixedSlots,
      life: e.w.players[0].life,
      squad_ids: e.squadPoolIdx.map((p) => OP_POOL[p].id),
      squad_skills: e.squadSkills,
      skill_ids: e.deckKeys.map((dk) => e.content.operators[dk]?.skill?.id ?? ''),
      squad_stats: e.deckKeys.map((dk) => {
        const d = e.content.operators[dk];
        return d ? { maxHp: d.maxHp, atk: d.atk, def: d.def, cost: d.cost, bat: d.baseAttackTime } : null;
      }),
      deployed,
    }) + '\n');
  } else if (msg.cmd === 'get_trial_report') {
    const i = msg.env_idx ?? 0;
    const e = envs[i];
    const payload = (msg.prefer_last && e.lastTrialReport)
      ? e.lastTrialReport
      : ((e.frame === 0 && e.lastTrialReport) ? e.lastTrialReport : e.buildTrialReportPayload());
    process.stdout.write(JSON.stringify(payload) + '\n');
  } else if (msg.cmd === 'get_env_trial_context') {
    const indices = Array.isArray(msg.env_indices) ? msg.env_indices : [0];
    const live = !!msg.live;
    const reports = indices.map((ei) => {
      const e = envs[ei];
      return (!live && e.lastTrialReport) ? e.lastTrialReport : e.buildTrialReportPayload();
    });
    process.stdout.write(JSON.stringify({ reports }) + '\n');
  } else if (msg.cmd === 'get_stage_draft_context') {
    const sid = msg.stage_id;
    const sc = await getStageCache(sid);
    const useE230 = msg.eval_e2_30 !== undefined ? !!msg.eval_e2_30 : evalE230Default;
    if (useE230) {
      await ensureAllE230DraftContext();
    }
    const grid0 = new Float32Array(GRID_CH * TILES_PAD);
    grid0.set(sc.geom.staticCh0_6, 0);
    grid0.set(sc.geom.isHighland, 26 * TILES_PAD);
    grid0.set(sc.geom.isStartFly, 27 * TILES_PAD);
    grid0.set(sc.geom.airPathMask, 28 * TILES_PAD);
    const zeroStatic = new Array(OP_STATIC_DIM).fill(0);
    const zeroSkill32 = new Array(SKILL_FEAT_DIM).fill(0);
    const zeroRange198 = new Array(RANGE_GRID_ONE_U8).fill(0);
    const skMaskTbl = useE230 ? opSkillMaskE230 : opSkillMask;
    const defSkTbl = useE230 ? opDefaultSkillE230 : opDefaultSkill;
    const staticDefTbl = useE230 ? opStaticDefaultE230 : opStaticDefault;
    const staticBySkTbl = useE230 ? opSkillStaticE230 : opSkillStatic;
    const skFeatsTbl = useE230 ? opSkillFeats32E230 : opSkillFeats32;
    const rangeGridsBySkill = useE230
      ? rangeGridsBySkillE230
      : OP_POOL.map((_, i) =>
          [0, 1, 2].map((s) => (opSkillMask[i][s] && opSkillMeta[i][s]?.rangeGrid198 ? Array.from(opSkillMeta[i][s].rangeGrid198) : zeroRange198)),
        );
    process.stdout.write(JSON.stringify({
      stage_id: sid,
      eval_e2_30: useE230,
      stage_preview: Array.from(sc.geom.stagePreview),
      grid0: Array.from(grid0),
      op_ids: OP_POOL.map((o) => o.id),
      op_static: OP_POOL.map((_, i) => Array.from(staticDefTbl[i])),
      op_static_by_skill: OP_POOL.map((_, i) =>
        [0, 1, 2].map((s) => (skMaskTbl[i][s] ? Array.from(staticBySkTbl[i][s]) : zeroStatic)),
      ),
      skill_feats: OP_POOL.map((_, i) =>
        [0, 1, 2].map((s) => (skMaskTbl[i][s] ? skFeatsTbl[i][s] : zeroSkill32)),
      ),
      range_grids: rangeGridsBySkill,
      range_grid_by_skill: rangeGridsBySkill,
      skill_mask: OP_POOL.map((_, i) => skMaskTbl[i]),
      default_skill: OP_POOL.map((_, i) => defSkTbl[i]),
    }) + '\n');
  } else if (msg.cmd === 'extract_op_feats') {
    const reqSpecs = msg.specs ?? [];
    const sid = activeStages[0];
    const out = {};
    const outRange = {};
    for (const sp of reqSpecs) {
      try {
        const tr = await customSource.training(sp.id);
        const mc = await matchContent({ level: sid, difficulty: 'NORMAL', seed: 42, decks: [[sp]] }, { source: customSource });
        const key = mc.decks[0][0];
        const hasSummons = Object.values(mc.operators).some((d) => d && d.summoner === key);
        const rawDesc = getSkillDesc(tr, sp.build?.skill ?? 0, sp.build?.skillLevel ?? 7);
        const talDesc = getTalentDesc(tr);
        const { feats, meta } = extractOpStaticAndMeta(simMod, patchSingleBearerOp(mc.operators[key]), '', 0, rawDesc, talDesc, hasSummons);
        const kStr = `${sp.id}#s${sp.build?.skill ?? 0}`;
        out[kStr] = Array.from(feats);
        outRange[kStr] = Array.from(meta.rangeGrid198);
      } catch {}
    }
    process.stdout.write(JSON.stringify({ feats: out, range_grids: outRange }) + '\n');
  } else if (msg.cmd === 'get_replay') {
    const e = envs[msg.env_idx ?? 0];
    process.stdout.write(JSON.stringify({
      stage: e.sc.stageId, code: e.sc.code, rows: e.sc.geom.H, cols: e.sc.geom.W, tiles: e.sc.geom.tileGrid,
      squad_ids: e.squadPoolIdx.map((p) => OP_POOL[p].id),
      squad_skills: e.squadSkills,
      result: e.w.result, life: e.w.players[0].life, maxLife: e.content.level.options.maxLifePoint ?? 3,
      kills: e.kills, totalEnemies: e.sc.geom.totalEnemies,
      deploys: e.deploys, skillOnCasts: e.skillOnCasts, skillOffCasts: e.skillOffCasts, retreats: e.retreats,
      frames: e.replayFrames,
    }) + '\n');
  } else if (msg.cmd === 'close') {
    process.exit(0);
  }
}
