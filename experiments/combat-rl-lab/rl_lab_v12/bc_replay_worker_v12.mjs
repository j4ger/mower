/**
 * V12.0 BC Replay Worker — Single-Source obs_encoder_v12.mjs
 *  - N_SLOTS=12, GRID_CH=38, OP_STATIC_DIM=60, SQUAD_DIM=74, STAGE_PREVIEW_DIM=16, GLOBAL_DIM=36
 *  - N_ENTITIES=16, ENTITY_DIM=18, N_EVENTS=64, EVENT_DIM=15, PRIV_DIM=36, DIR_GEOM_DIMS=12
 *  - F32_OBS_LEN=9260, F32_PER_STEP=9267 (37,068 B), I16_OBS_LEN=92 (184 B)
 *  - RANGE_GRID_U8=2376 B, DIR_BIAS_ONE_U8=6720 B
 *  - BC_STEP_BYTES = 37068 + 184 + 2376 + 6720 = 46,348 bytes/step (4-byte aligned).
 *  - Verified BC replays with 8 ops pad inactive slots with zeros (squad=0, range_grid=0, mask_slot/mask_tile=0, squad_tiles=-1).
 */
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  W_PAD, N_SLOTS, GRID_CH, OP_STATIC_DIM, SQUAD_DIM,
  RANGE_CH, RANGE_H, RANGE_W, RANGE_GRID_ONE_U8, RANGE_GRID_U8,
  STAGE_PREVIEW_DIM, GLOBAL_DIM, N_ENTITIES, ENTITY_DIM, PRIV_DIM, DIR_GEOM_DIMS, MAX_FRAMES, ETA,
  F32_OBS_LEN, I16_OBS_LEN, DIR_BIAS_ONE_U8,
  EV_WAVE_SPAWN, EV_AIR_WAVE, EV_ELITE_SPAWN,
  isEnemyDefRanged, enemyWeightOf, patchBearerBlockZero, extractOpStaticAndMeta,
  buildStaticStageGeometry, getOpSkillReach, encodeObservationV12, buildEventBankAndHeatmap,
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
const VERIFIED_FILE = path.resolve(arg('--verified', path.join(__dirname, 'verified_v8_master.json')));
const STAGE_LIST = arg('--stage-list', '').split(',').filter(Boolean);
const EXCLUDE_OPS = new Set(arg('--exclude-ops', '').split(',').filter(Boolean));
const STEP_FRAMES = parseInt(arg('--step-frames', '30'), 10);
const SEED_BASE = parseInt(arg('--seed', '42'), 10);
const BEARER_PATCH = arg('--bearer-patch', '1') === '1';
const EV_AUG_PROB = parseFloat(arg('--ev-aug-prob', '0.0'));
const VISION_COARSE_PROB = parseFloat(arg('--vision-coarse-prob', '0.25'));
const THREE_STAR_BONUS = parseFloat(arg('--three-star-bonus', '12.0'));
const PBRS_SCALE = parseFloat(arg('--pbrs-scale', '0.80'));

const F32_PER_STEP = F32_OBS_LEN + 7; // 9267 floats = 37,068 bytes
const BYTES_PER_STEP = F32_PER_STEP * 4 + I16_OBS_LEN * 2 + RANGE_GRID_U8 + DIR_BIAS_ONE_U8; // 37068 + 184 + 2376 + 6720 = 46,348 bytes

if (BYTES_PER_STEP !== 46348 || BYTES_PER_STEP % 4 !== 0) {
  throw new Error(`V12 BC wire contract mismatch: BYTES_PER_STEP=${BYTES_PER_STEP} !== 46348`);
}

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const { createWorld, step, deployProblem, DIR, KIND, routes, skills, deck } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;
const DIRS = [DIR.UP, DIR.RIGHT, DIR.DOWN, DIR.LEFT];
const GAMMA = 0.995;

const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const customSource = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, ...allStages } };
const manifest = JSON.parse(fs.readFileSync(VERIFIED_FILE, 'utf8'));
const stageAllowSet = STAGE_LIST.length ? new Set(STAGE_LIST) : null;
const STAGE_IDX_MAP = new Map(STAGE_LIST.map((sid, i) => [sid, i]));

let droppedStage = 0, droppedOp = 0;
const REPLAYS = (manifest.verified ?? []).filter((r) => {
  if (!allStages[r.stageId] || !r.trace?.length || !r.deckSpecs?.length || r.deckSpecs.length > N_SLOTS) return false;
  if (stageAllowSet && !stageAllowSet.has(r.stageId)) { droppedStage++; return false; }
  if (EXCLUDE_OPS.size > 0 && r.deckSpecs.some((sp) => EXCLUDE_OPS.has(sp.id))) { droppedOp++; return false; }
  return true;
});

function makeRng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}
const rng = makeRng(SEED_BASE);

const weights = REPLAYS.map((r) => Math.max(0.25, r.weight ?? 1.0));
const weightSum = weights.reduce((a, b) => a + b, 0);
function pickReplay() {
  let x = rng() * weightSum;
  for (let i = 0; i < REPLAYS.length; i++) { x -= weights[i]; if (x <= 0) return REPLAYS[i]; }
  return REPLAYS[REPLAYS.length - 1];
}

const stageGeomCache = new Map();
const stageWaveEventsCache = new Map();
const replayContentCache = new Map();
const trainingCache = new Map();

async function getOpDescs(id, skillIdx, skillLevel) {
  let tr = trainingCache.get(id);
  if (!tr) {
    try { tr = await customSource.training(id); } catch { tr = null; }
    trainingCache.set(id, tr);
  }
  if (!tr) return { rawDesc: '', talDesc: '' };
  const slot = tr.skills?.[skillIdx];
  const lvIdx = slot?.levels?.length ? Math.min(Math.max(1, skillLevel ?? 7), slot.levels.length) - 1 : 0;
  const rawDesc = slot?.levels?.[lvIdx]?.description ?? '';
  const talParts = [];
  for (const g of tr.talents ?? []) {
    const last = g?.[g.length - 1];
    if (last?.description) talParts.push(last.description);
  }
  return { rawDesc, talDesc: talParts.join(' ') };
}

function getStageGeom(stageId, fullContent) {
  if (!stageGeomCache.has(stageId)) {
    const geom = buildStaticStageGeometry(simMod, fullContent);
    stageGeomCache.set(stageId, geom);
    const level = fullContent.level;
    const rawWaves = [];
    let waveCursor = 0;
    for (const wave of level.waves ?? []) {
      waveCursor += (wave.preDelay ?? 0);
      let fragCursor = waveCursor;
      let waveMaxEnd = waveCursor;
      for (const frag of wave.fragments ?? []) {
        const fragStart = fragCursor + (frag.preDelay ?? 0);
        let fragMaxEnd = fragStart;
        for (const act of frag.actions ?? []) {
          const actStart = fragStart + (act.preDelay ?? 0);
          const cnt = act.count ?? 1;
          const actEnd = actStart + Math.max(0, cnt - 1) * (act.interval ?? 0);
          if (actEnd > fragMaxEnd) fragMaxEnd = actEnd;
          if (act.type !== 'SPAWN') continue;
          const rIdx = Math.max(0, Math.min((level.routes?.length ?? 1) - 1, act.route ?? 0));
          const rt = level.routes?.[rIdx];
          const eDef = fullContent.enemies[act.key];
          const isFly = (eDef?.motion === 'FLY' || rt?.motion === 'FLY') ? 1 : 0;
          const isElite = (eDef?.levelType === 'ELITE' || eDef?.levelType === 'BOSS');
          rawWaves.push({
            type: isElite ? EV_ELITE_SPAWN : (isFly ? EV_AIR_WAVE : EV_WAVE_SPAWN),
            tSec: actStart,
            r: rt?.start?.row ?? 0,
            c: rt?.start?.col ?? 0,
            isFly,
            defN: (eDef?.def ?? 0) / 1000.0,
            resN: (eDef?.res ?? 0) / 100.0,
            weight: enemyWeightOf(eDef) * Math.min(3, cnt),
          });
        }
        fragCursor = fragMaxEnd;
        if (fragMaxEnd > waveMaxEnd) waveMaxEnd = fragMaxEnd;
      }
      waveCursor = waveMaxEnd + (wave.postDelay ?? 0);
    }
    stageWaveEventsCache.set(stageId, rawWaves);
  }
  return stageGeomCache.get(stageId);
}

const _opByKey = new Map();
const _opIdsBefore = new Set();

async function getReplayAssets(rec) {
  const deckKey = rec.deckSpecs
    .map((s) => `${s.id}:s${s.build?.skill ?? 0}:e${s.build?.elite ?? 2}:l${s.build?.level ?? 90}:sl${s.build?.skillLevel ?? 7}`)
    .join(',');
  const cKey = `${rec.id ?? rec.stageId}_${deckKey}`;
  let cached = replayContentCache.get(cKey);
  if (cached) return cached;

  let content = await matchContent({
    level: rec.stageId, difficulty: 'NORMAL', seed: 42, decks: [rec.deckSpecs],
  }, { source: customSource });
  if (BEARER_PATCH) content = patchBearerBlockZero(content);

  const summonOwners = new Set();
  for (const [, sDef] of Object.entries(content.operators)) {
    if (sDef && sDef.summoner) summonOwners.add(sDef.summoner);
  }

  const geom = getStageGeom(rec.stageId, content);
  const origDeckKeys = content.decks[0];
  const nOps = origDeckKeys.length;
  const origFeats = new Array(nOps);
  const origMeta = new Array(nOps);
  const origReach = new Array(nOps);
  for (let oi = 0; oi < nOps; oi++) {
    const key = origDeckKeys[oi];
    const sp = rec.deckSpecs[oi];
    const { rawDesc, talDesc } = await getOpDescs(sp.id, sp.build?.skill ?? 0, sp.build?.skillLevel ?? 7);
    const { feats, meta } = extractOpStaticAndMeta(
      simMod, content.operators[key], '', 0, rawDesc, talDesc, summonOwners.has(key),
    );
    meta.key = key;
    origFeats[oi] = feats;
    origMeta[oi] = meta;
    origReach[oi] = getOpSkillReach(geom, meta);
  }
  cached = { content, geom, origDeckKeys, origFeats, origMeta, origReach };
  if (replayContentCache.size >= 512) {
    replayContentCache.delete(replayContentCache.keys().next().value);
  }
  replayContentCache.set(cKey, cached);
  return cached;
}

async function replayEpisode(rec, augment = true) {
  const { content, geom, origDeckKeys, origFeats, origMeta, origReach } = await getReplayAssets(rec);
  const nOps = origDeckKeys.length;

  const perm = Array.from({ length: N_SLOTS }, (_, i) => i);
  if (augment) {
    for (let i = N_SLOTS - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [perm[i], perm[j]] = [perm[j], perm[i]];
    }
  }
  const origToNew = new Array(nOps);
  const deckKeys = new Array(N_SLOTS).fill(null);
  const opStaticList = new Array(N_SLOTS).fill(null);
  const opMetaList = new Array(N_SLOTS).fill(null);
  const opReachTables = new Array(N_SLOTS).fill(null);

  for (let oi = 0; oi < nOps; oi++) {
    const ns = perm[oi];
    origToNew[oi] = ns;
    deckKeys[ns] = origDeckKeys[oi];
    opStaticList[ns] = origFeats[oi];
    opMetaList[ns] = origMeta[oi];
    opReachTables[ns] = origReach[oi];
  }

  const visionCoarse = augment && VISION_COARSE_PROB > 0 && rng() < VISION_COARSE_PROB;

  let trialInfo = null;
  if (augment && EV_AUG_PROB > 0 && rng() < EV_AUG_PROB) {
    const rawWaves = stageWaveEventsCache.get(rec.stageId) ?? [];
    const maxT = Math.max(60, (rec.frames ?? 3600) / 30.0);
    const tCut = (rng() < 0.5 ? (0.35 + rng() * 0.65) : 1.0) * maxT;
    const kept = [];
    for (const ev of rawWaves) {
      if (ev.tSec > tCut) continue;
      if (ev.type !== EV_ELITE_SPAWN && rng() < 0.25) continue;
      // V12: Only jitter event clock when visionCoarse === true
      const jit = visionCoarse ? ((rng() * 2 - 1) * 10.0) : 0.0;
      kept.push({ ...ev, tSec: Math.max(0, ev.tSec + jit) });
    }
    if (kept.length > 0) {
      const { evFeats, evTiles, failHeatmap } = buildEventBankAndHeatmap(kept, geom, {
        tEndSec: tCut, airRatio: geom.airRatio, highDefRatio: geom.highDefRatio, leaksNorm: 0, killsRatio: 0.7,
      });
      trialInfo = {
        trialIdx: 1, prevWin: 0.0, prevLeaksNorm: 0.0, prevKillsRatio: 0.7,
        prevAirRatio: geom.airRatio, prevHighDefRatio: geom.highDefRatio,
        tTry1EndNorm: Math.min(1.0, tCut / 300.0),
        prevFailHeatmap: failHeatmap, evFeats, evTiles,
      };
    }
  }

  const w = createWorld(content, { seed: 42, players: 1 });
  const p = w.players[0];
  const queue = rec.trace.slice().sort((a, b) => a.f - b.f);
  let qIdx = 0;
  let frame = 0, kills = 0, leaks = 0, spawned = 0;
  const seenEnemies = new Set();
  const rangedEnemyIds = new Set();
  const enemyHasFiredRanged = new Set();
  const opLastDmgFrame = new Map();
  const opLastRangedHitFrame = new Map();
  const recentRangedHitTiles = [];
  const opPosMap = new Map();
  const opDeployFrame = new Map();
  const opPrevHp = new Map();
  const obsStateCache = { spawnCursor: 0, lastFrame: -1, enemyHasFiredRanged };
  let unspawnedPot = geom.totalInitPot;

  const computePotential = () => {
    let activePot = 0;
    for (let ui = 0; ui < w.units.length; ui++) {
      const u = w.units[ui];
      if (u.kind !== KIND.ENEMY) continue;
      const eDef = content.enemies[u.key];
      const remD = Math.max(0, routes.pathDistance(content, u) ?? 0);
      const hpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
      activePot += enemyWeightOf(eDef) * hpR * Math.pow(ETA, remD);
    }
    return -14.0 * (activePot + unspawnedPot) / Math.max(1.0, geom.totalPoolWeight);
  };
  let prevPotential = computePotential();

  const stepPackets = [];
  const stepRewards = [];
  const stageIdxVal = STAGE_IDX_MAP.has(rec.stageId) ? STAGE_IDX_MAP.get(rec.stageId) : 0;

  while (w.result < 0 && frame < MAX_FRAMES) {
    let act5 = 0, aSlot = 0, aTile = 0, aDir = 0;
    const cmds = [];
    let retreatPen = 0.0;
    _opByKey.clear();
    for (let ui = 0; ui < w.units.length; ui++) {
      const u = w.units[ui];
      if (u.kind === KIND.OPERATOR) _opByKey.set(u.key, u);
    }

    if (qIdx < queue.length && queue[qIdx].f <= frame + Math.floor(STEP_FRAMES / 2)) {
      const ta = queue[qIdx];
      const ns = origToNew[ta.slot];
      const key = deckKeys[ns];
      const opM = opMetaList[ns];
      if (ta.type === 'Deploy' && key) {
        const dIdx = DIRS.indexOf(ta.dir);
        const cmd = { type: 'deploy', op: key, row: ta.row, col: ta.col, dir: ta.dir };
        if (deployProblem(w, content, 0, cmd) === null) {
          cmds.push([0, cmd]);
          act5 = 1; aSlot = ns; aTile = ta.row * W_PAD + ta.col; aDir = dIdx >= 0 ? dIdx : 1;
          qIdx++;
        }
      } else if ((ta.type === 'Skill' || ta.type === 'SkillOn') && key) {
        const u = _opByKey.get(key);
        if (u && (skills?.canStart ? skills.canStart(content, u, 'MANUAL') : (opM.isManual && u.skill && !u.skill.active && u.skill.sp >= (u.skill.cost ?? opM.skillCost)))) {
          cmds.push([0, { type: 'skill', unit: u.id }]);
          act5 = 2; aSlot = ns; qIdx++;
        } else if (frame - ta.f > 180) { qIdx++; }
      } else if (ta.type === 'SkillOff' && key) {
        const u = _opByKey.get(key);
        if (u && (skills?.canClose ? skills.canClose(content, u) : (opM.canStop && u.skill && u.skill.active))) {
          cmds.push([0, { type: 'skill', unit: u.id }]);
          act5 = 3; aSlot = ns; qIdx++;
        } else if (frame - ta.f > 180) { qIdx++; }
      } else if (ta.type === 'Retreat' && key) {
        const u = _opByKey.get(key);
        if (u) {
          cmds.push([0, { type: 'retreat', unit: u.id }]);
          act5 = 4; aSlot = ns; qIdx++;
          const charLimitNow = deck?.deployLimit ? deck.deployLimit(content, 0) : (content.level.options.characterLimit ?? 8);
          const deployedNow = p.deployed.length;
          const depFrame = opDeployFrame.get(u.id) ?? 0;
          const aliveFrames = frame - depFrame;
          const hpR = u.hp / Math.max(1, u.maxHp);
          const isEmerg = (hpR < 0.30) && (frame - (opLastDmgFrame.get(u.id) ?? -999) <= 90);
          if (isEmerg || deployedNow >= charLimitNow - 1 || (opM.isDpGenerator && frame > 1500)) {
            retreatPen = 0.0;
          } else if (aliveFrames < 150) {
            retreatPen = 0.06;
          } else {
            retreatPen = 0.0;
          }
          opDeployFrame.delete(u.id);
          opLastRangedHitFrame.delete(u.id);
          opPosMap.delete(u.id);
        } else { qIdx++; }
      } else { qIdx++; }
    }

    const pkt = Buffer.allocUnsafe(BYTES_PER_STEP);
    const f32 = new Float32Array(pkt.buffer, pkt.byteOffset, F32_PER_STEP);
    const i16OffBytes = pkt.byteOffset + F32_PER_STEP * 4;
    const i16 = new Int16Array(pkt.buffer, i16OffBytes, I16_OBS_LEN);
    const rgOffBytes = i16OffBytes + I16_OBS_LEN * 2;
    const rgU8 = new Uint8Array(pkt.buffer, rgOffBytes, RANGE_GRID_U8);
    const dirU8 = new Uint8Array(pkt.buffer, rgOffBytes + RANGE_GRID_U8, DIR_BIAS_ONE_U8);

    encodeObservationV12({
      simMod, w, content, geom,
      deckKeys, opStaticFeatsList: opStaticList, opMetaList, opReachTables,
      kills, leaks, spawned, frame, trialInfo, visionCoarse, rng,
      f32Out: f32, f32Off: 0,
      i16Out: i16, i16Off: 0,
      rangeGridU8Out: rgU8, rangeGridU8Off: 0,
      dirU8Out: dirU8, dirU8Off: 0,
      onlySlot: act5 === 1 ? aSlot : 0,
      sparseDirBias: false,
      stateCache: obsStateCache,
      opLastRangedHitFrame,
      recentRangedHitTiles,
    });
    f32[F32_OBS_LEN + 0] = act5;
    f32[F32_OBS_LEN + 1] = aSlot;
    f32[F32_OBS_LEN + 2] = aTile;
    f32[F32_OBS_LEN + 3] = aDir;
    f32[F32_OBS_LEN + 5] = rec.weight ?? 1.0;
    f32[F32_OBS_LEN + 6] = stageIdxVal;
    stepPackets.push(pkt);

    const lifeBefore = p.life;
    let opDiedStep = 0;
    for (let s = 0; s < STEP_FRAMES && w.result < 0 && frame < MAX_FRAMES; s++) {
      _opIdsBefore.clear();
      for (let ui = 0; ui < w.units.length; ui++) {
        const u = w.units[ui];
        if (u.kind === KIND.OPERATOR) {
          _opIdsBefore.add(u.id);
          opPosMap.set(u.id, { r: Math.round(u.y), c: Math.round(u.x) });
          if (!opDeployFrame.has(u.id)) opDeployFrame.set(u.id, frame);
          const prevHp = opPrevHp.get(u.id);
          if (prevHp !== undefined && u.hp < prevHp - 1e-3) opLastDmgFrame.set(u.id, frame);
          opPrevHp.set(u.id, u.hp);
        }
      }
      const evs = step(w, content, s === 0 ? cmds : []);
      frame++;
      for (let ui = 0; ui < w.units.length; ui++) {
        const u = w.units[ui];
        if (u.kind === KIND.ENEMY && !seenEnemies.has(u.id)) {
          seenEnemies.add(u.id);
          spawned++;
          const eDef = content.enemies[u.key];
          if (isEnemyDefRanged(eDef, u.base)) rangedEnemyIds.add(u.id);
          const rIdx = Math.max(0, Math.min(geom.routeInitDist.length - 1, u.route ?? 0));
          unspawnedPot = Math.max(0, unspawnedPot - enemyWeightOf(eDef) * Math.pow(ETA, geom.routeInitDist[rIdx] ?? 10));
        }
      }
      for (let ei = 0; ei < evs.length; ei++) {
        const ev = evs[ei];
        if (ev.type === 'attack') {
          if (rangedEnemyIds.has(ev.id) && _opIdsBefore.has(ev.target)) {
            enemyHasFiredRanged.add(ev.id);
            opLastRangedHitFrame.set(ev.target, frame);
            const pos = opPosMap.get(ev.target);
            if (pos && pos.r >= 0 && pos.r < geom.H && pos.c >= 0 && pos.c < geom.W) {
              recentRangedHitTiles.push({ tileIdx: pos.r * W_PAD + pos.c, frame });
            }
          }
        } else if (ev.type === 'death') {
          if (_opIdsBefore.has(ev.id)) {
            opDiedStep++;
            opLastRangedHitFrame.delete(ev.id);
            opPosMap.delete(ev.id);
          } else {
            kills++;
            rangedEnemyIds.delete(ev.id);
            enemyHasFiredRanged.delete(ev.id);
          }
        } else if (ev.type === 'goal') {
          rangedEnemyIds.delete(ev.id);
          enemyHasFiredRanged.delete(ev.id);
        }
      }
    }
    if (recentRangedHitTiles.length > 0) {
      let keep = 0;
      for (let i = 0; i < recentRangedHitTiles.length; i++) {
        if (frame - recentRangedHitTiles[i].frame <= 90) recentRangedHitTiles[keep++] = recentRangedHitTiles[i];
      }
      recentRangedHitTiles.length = keep;
    }

    const leaksStep = Math.max(0, lifeBefore - p.life);
    leaks += leaksStep;

    const done = w.result >= 0 || frame >= MAX_FRAMES;
    const win = w.result === 1;
    const maxLife = content.level.options.maxLifePoint ?? 3;
    const threeStar = win && p.life >= maxLife && leaks === 0;
    const nextPotential = done ? (win ? 0.0 : computePotential()) : computePotential();
    let pbrsStep = (done ? 0.0 : GAMMA * nextPotential) - prevPotential;
    if (done && !win) pbrsStep = nextPotential - prevPotential;
    if (leaksStep > 0 && pbrsStep > 0) pbrsStep = 0.0;
    prevPotential = nextPotential;

    let rStep = PBRS_SCALE * pbrsStep;
    rStep -= Math.max(1.5, 6.0 / Math.max(3, maxLife)) * leaksStep;
    rStep -= 0.40 * opDiedStep;
    rStep -= retreatPen;
    if (act5 > 0) rStep -= 0.004;
    if (done) rStep += win ? (threeStar ? THREE_STAR_BONUS : 4.0) : -4.0;
    stepRewards.push(rStep);
  }

  const maxLife = content.level.options.maxLifePoint ?? 3;
  if (!(w.result === 1 && p.life >= maxLife && leaks === 0)) return null;

  let G = 0.0;
  for (let t = stepPackets.length - 1; t >= 0; t--) {
    G = stepRewards[t] + GAMMA * G;
    const f32 = new Float32Array(stepPackets[t].buffer, stepPackets[t].byteOffset, F32_PER_STEP);
    f32[F32_OBS_LEN + 4] = G;
  }
  return Buffer.concat(stepPackets);
}

process.stdout.write(JSON.stringify({
  ready: true, version: 'v12', n_slots: N_SLOTS, n_entities: N_ENTITIES,
  grid_ch: GRID_CH, op_static_dim: OP_STATIC_DIM, squad_dim: SQUAD_DIM,
  stage_preview_dim: STAGE_PREVIEW_DIM, global_dim: GLOBAL_DIM,
  entity_dim: ENTITY_DIM, priv_dim: PRIV_DIM, dir_geom_dims: DIR_GEOM_DIMS,
  range_ch: RANGE_CH, range_h: RANGE_H, range_w: RANGE_W,
  range_grid_one_u8: RANGE_GRID_ONE_U8, range_grid_u8: RANGE_GRID_U8,
  num_replays: REPLAYS.length, dropped_stage: droppedStage, dropped_unseen_op: droppedOp,
  f32_obs_len: F32_OBS_LEN, f32_per_step: F32_PER_STEP, i16_obs_len: I16_OBS_LEN,
  dir_bias_one_u8: DIR_BIAS_ONE_U8, bytes_per_step: BYTES_PER_STEP,
  pbrs_scale: PBRS_SCALE,
}) + '\n');

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
let lineChain = Promise.resolve();
rl.on('line', (line) => {
  lineChain = lineChain.then(() => handleLine(line)).catch((err) => {
    console.error('[bc_replay_worker_v12] fatal error:', err);
    process.exit(1);
  });
});

async function handleLine(line) {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.cmd === 'sample_episode') {
    let buf = null;
    for (let tries = 0; tries < 6 && !buf; tries++) {
      try { buf = await replayEpisode(pickReplay(), msg.augment ?? true); } catch { buf = null; }
    }
    const hdr = Buffer.allocUnsafe(4);
    hdr.writeUInt32LE(buf ? buf.length : 0, 0);
    process.stdout.write(hdr);
    if (buf) process.stdout.write(buf);
  } else if (msg.cmd === 'verify_sample') {
    const nCheck = Math.min(REPLAYS.length, msg.count ?? 20);
    let ok = 0, fail = 0;
    for (let i = 0; i < nCheck; i++) {
      try {
        const b = await replayEpisode(REPLAYS[i], false);
        if (b && b.length > 0 && b.length % BYTES_PER_STEP === 0) ok++; else fail++;
      } catch { fail++; }
    }
    process.stdout.write(JSON.stringify({ checked: nCheck, total: REPLAYS.length, ok, fail, dropped_stage: droppedStage, dropped_unseen_op: droppedOp, bytes_per_step: BYTES_PER_STEP }) + '\n');
  } else if (msg.cmd === 'verify_all') {
    let ok = 0, fail = 0;
    for (const r of REPLAYS) {
      try {
        const b = await replayEpisode(r, false);
        if (b && b.length > 0 && b.length % BYTES_PER_STEP === 0) ok++; else fail++;
      } catch { fail++; }
    }
    process.stdout.write(JSON.stringify({ total: REPLAYS.length, ok, fail, dropped_stage: droppedStage, dropped_unseen_op: droppedOp, bytes_per_step: BYTES_PER_STEP }) + '\n');
  } else if (msg.cmd === 'close') {
    process.exit(0);
  }
}
