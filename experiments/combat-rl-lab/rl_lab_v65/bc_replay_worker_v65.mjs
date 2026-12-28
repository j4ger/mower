// On-the-fly 3-Star Human Copilot -> Exact V5/V6 Observation + Action Trajectory Streamer
// Replays verified_132.json at 30-frame RL cadence with random slot permutation & optional ±5% domain rand,
// emitting exact [grid(26x140), squad(8x24), global(12), dir_bias(8x140x4x6), masks, teacher_act(4), mc_ret(1), weight(1)]!
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { pathToFileURL } from 'node:url';

function arg(name, dflt) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : dflt;
}

const AUE_DIR = path.resolve(arg('--aue', '../aue'));
const STAGES_FILE = path.resolve(arg('--stages', '../extracted_stages_v5.json'));
const VERIFIED_FILE = path.resolve(arg('--verified', './copilot_cache/verified_132.json'));
const STEP_FRAMES = parseInt(arg('--step-frames', '30'), 10);
const MAX_FRAMES = parseInt(arg('--max-frames', '9000'), 10);
const SEED_BASE = parseInt(arg('--seed', '42'), 10);
const STAGE_LIST = arg('--stage-list', '').split(',').filter(Boolean);

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const { createWorld, step, deployProblem, placedReach, DIR, KIND } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;

const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const customSource = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, ...allStages } };
const manifest = JSON.parse(fs.readFileSync(VERIFIED_FILE, 'utf8'));
const REPLAYS = (manifest.verified ?? []).filter((r) => allStages[r.stageId] && r.trace?.length > 0 && r.deckSpecs?.length > 0 && r.deckSpecs.length <= 8);

const H_PAD = 10, W_PAD = 14, TILES_PAD = H_PAD * W_PAD;
const N_SLOTS = 8, GRID_CH = 26, SQUAD_DIM = 24, GLOBAL_DIM = 12, DIR_GEOM_DIMS = 6;
const DIRS = [DIR.UP, DIR.RIGHT, DIR.DOWN, DIR.LEFT];
const ETA = 0.92, GAMMA = 0.995;

// Exact same obs layout as sim_worker_v5.mjs, plus 6 trailing teacher floats: [act5, slot, tilePad, dir, mc_ret, weight]
const OBS_FLOATS =
  GRID_CH * TILES_PAD +
  N_SLOTS * SQUAD_DIM +
  GLOBAL_DIM +
  N_SLOTS * TILES_PAD * 4 * DIR_GEOM_DIMS +
  4 + 4 * N_SLOTS + N_SLOTS * TILES_PAD;
const STEP_FLOATS = OBS_FLOATS + 7; // [act5, slot, tilePad, dir, pbrs_mc_ret, weight, stage_idx]

const enemyWeightOf = (eDef) => !eDef ? 1.0 : (eDef.levelType === 'BOSS' ? 5.0 : (eDef.levelType === 'ELITE' ? 2.5 : 1.0));

function makeRng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}
const rng = makeRng(SEED_BASE);

// Weighted CDF over verified 3* replays
const totalW = REPLAYS.reduce((s, r) => s + (r.weight ?? 1.0), 0) || 1;
const cdf = [];
let acc = 0;
for (const r of REPLAYS) { acc += (r.weight ?? 1.0) / totalW; cdf.push(acc); }

function pickReplayIdx() {
  const u = rng();
  for (let i = 0; i < cdf.length; i++) if (u <= cdf[i]) return i;
  return REPLAYS.length - 1;
}

// Cache static stage terrain + compiled matchContent per replay ID
const stageGeomCache = new Map();
const replayContentCache = new Map();
const reachCache = new Map();

function getStageGeom(stageId, fc) {
  let g = stageGeomCache.get(stageId);
  if (g) return g;
  const H = fc.level.height, W = fc.level.width;
  const routePoints = [], routeCumRem = [], pathTileMask = new Float32Array(TILES_PAD), goalTiles = [];
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (fc.level.tiles[r][c].key === 'tile_end') goalTiles.push([r, c]);
  for (const rt of fc.level.routes) {
    const pts = [{ x: rt.start.col, y: rt.start.row }];
    for (const cp of rt.checkpoints ?? []) if (cp.type === 'MOVE' || cp.type === 'APPEAR_AT_POS') pts.push({ x: cp.col, y: cp.row });
    pts.push({ x: rt.end.col, y: rt.end.row });
    routePoints.push(pts);
    const rem = new Array(pts.length).fill(0);
    for (let i = pts.length - 2; i >= 0; i--) {
      const dx = pts[i + 1].x - pts[i].x, dy = pts[i + 1].y - pts[i].y;
      const segLen = Math.hypot(dx, dy);
      rem[i] = rem[i + 1] + segLen;
      const steps = Math.max(1, Math.ceil(segLen * 3));
      for (let s = 0; s <= steps; s++) {
        const rx = Math.round(pts[i].x + (dx * s) / steps), ry = Math.round(pts[i].y + (dy * s) / steps);
        if (ry >= 0 && ry < H && rx >= 0 && rx < W) pathTileMask[ry * W_PAD + rx] = 1.0;
      }
    }
    routeCumRem.push(rem);
  }
  const distField = new Float32Array(TILES_PAD);
  let maxDist = 1;
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    const d = goalTiles.length ? Math.min(...goalTiles.map(([gr, gc]) => Math.abs(r - gr) + Math.abs(c - gc))) : 0;
    distField[r * W_PAD + c] = d;
    if (d > maxDist) maxDist = d;
  }
  for (let i = 0; i < TILES_PAD; i++) distField[i] /= maxDist;
  const staticTerrain = new Float32Array(7 * TILES_PAD);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    const pIdx = r * W_PAD + c, t = fc.level.tiles[r][c];
    staticTerrain[0 * TILES_PAD + pIdx] = 1.0;
    staticTerrain[1 * TILES_PAD + pIdx] = (t.buildable === 'MELEE' || t.buildable === 'ALL') ? 1 : 0;
    staticTerrain[2 * TILES_PAD + pIdx] = (t.buildable === 'RANGED' || t.buildable === 'ALL') ? 1 : 0;
    staticTerrain[3 * TILES_PAD + pIdx] = t.key === 'tile_start' ? 1 : 0;
    staticTerrain[4 * TILES_PAD + pIdx] = t.key === 'tile_end' ? 1 : 0;
    staticTerrain[5 * TILES_PAD + pIdx] = pathTileMask[pIdx];
    staticTerrain[6 * TILES_PAD + pIdx] = distField[pIdx];
  }
  let totalEnemies = 0, totalPoolWeight = 0, totalInitPot = 0;
  for (const wv of fc.level.waves) for (const fr of wv.fragments) for (const a of fr.actions) {
    if (a.type !== 'SPAWN') continue;
    const cnt = a.count ?? 1;
    const ew = enemyWeightOf(fc.enemies[a.key]);
    const rIdx = Math.max(0, Math.min(routeCumRem.length - 1, a.route ?? 0));
    const sd = routeCumRem[rIdx]?.[0] ?? 10;
    totalEnemies += cnt;
    totalPoolWeight += cnt * ew;
    totalInitPot += cnt * ew * Math.pow(ETA, sd);
  }
  g = { H, W, routePoints, routeCumRem, pathTileMask, staticTerrain, totalEnemies, totalPoolWeight, totalInitPot };
  stageGeomCache.set(stageId, g);
  return g;
}

function getReachTable(stageId, opKey, fc, sg) {
  const ck = `${stageId}|${opKey}`;
  let tbl = reachCache.get(ck);
  if (tbl) return tbl;
  tbl = new Array(TILES_PAD).fill(null);
  for (let r = 0; r < sg.H; r++) for (let c = 0; c < sg.W; c++) {
    const padIdx = r * W_PAD + c;
    const perDir = new Array(4);
    for (let d = 0; d < 4; d++) {
      const res = placedReach(fc, opKey, r, c, DIRS[d]);
      const padKeys = [];
      let pathCov = 0;
      for (const rawKey of res.keys) {
        const rr = Math.floor(rawKey / sg.W), cc = rawKey % sg.W;
        if (rr >= 0 && rr < sg.H && cc >= 0 && cc < sg.W) {
          const pk = rr * W_PAD + cc;
          padKeys.push(pk);
          pathCov += sg.pathTileMask[pk];
        }
      }
      perDir[d] = { keys: padKeys, heal: !!res.heal, pathCov: pathCov / 8.0 };
    }
    tbl[padIdx] = perDir;
  }
  reachCache.set(ck, tbl);
  return tbl;
}

async function getReplayContent(rec) {
  let fc = replayContentCache.get(rec.id);
  if (fc) return fc;
  fc = await matchContent({ level: rec.stageId, difficulty: 'NORMAL', seed: 42, decks: [rec.deckSpecs] }, { source: customSource });
  replayContentCache.set(rec.id, fc);
  return fc;
}

function opStaticMeta(fc, key) {
  const op = fc.operators[key];
  const prof = op.profession;
  const isHeal = prof === 'MEDIC' ? 1 : 0;
  const isManual = op.skill?.type === 'MANUAL' ? 1 : 0;
  const canStop = op.skill?.stoppable ? 1 : 0;
  const isAmmo = op.skill?.ammo ? 1 : 0;
  const skillCost = Math.max(1, op.skill?.cost ?? 1);
  const maxAmmo = op.skill?.bb?.ammo ?? op.skill?.bb?.times ?? 1;
  const feats = new Float32Array(14);
  feats[0] = (op.cost ?? 10) / 35.0;
  feats[1] = op.position === 'MELEE' ? 1 : 0;
  feats[2] = op.position === 'RANGED' ? 1 : 0;
  feats[3] = (prof === 'CASTER' || prof === 'SUPPORT') ? 1 : 0;
  feats[4] = isHeal;
  feats[5] = prof === 'PIONEER' ? 1 : 0;
  feats[6] = (op.respawnTime ?? 70) <= 25 ? 1 : 0;
  feats[7] = (op.blockCnt ?? 1) / 3.0;
  feats[8] = (op.atk ?? 400) / 1000.0;
  feats[9] = (op.def ?? 200) / 1000.0;
  feats[10] = (op.res ?? 0) / 50.0;
  feats[11] = Math.min(1.5, (op.range?.length ?? 1) / 12.0);
  feats[12] = isManual;
  feats[13] = canStop;
  return { key, isHeal, isManual, canStop, isAmmo, skillCost, maxAmmo, cost: op.cost ?? 10, feats };
}

async function rolloutTeacherEpisode(rec, augment = true) {
  const baseFc = await getReplayContent(rec);
  const sg = getStageGeom(rec.stageId, baseFc);
  const origKeys = baseFc.decks[0];
  const nOps = origKeys.length;

  // Random permutation into N_SLOTS=8 (unused slots stay empty = zeroed!)
  const perm = [0, 1, 2, 3, 4, 5, 6, 7];
  if (augment) {
    for (let i = perm.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [perm[i], perm[j]] = [perm[j], perm[i]];
    }
  }
  const origToNewSlot = perm.slice(0, nOps);
  const slotToKey = new Array(N_SLOTS).fill(null);
  const slotMeta = new Array(N_SLOTS).fill(null);
  const slotReach = new Array(N_SLOTS).fill(null);
  for (let oi = 0; oi < nOps; oi++) {
    const ns = origToNewSlot[oi];
    slotToKey[ns] = origKeys[oi];
    slotMeta[ns] = opStaticMeta(baseFc, origKeys[oi]);
    slotReach[ns] = getReachTable(rec.stageId, origKeys[oi], baseFc, sg);
  }

  let content = baseFc;
  if (augment) {
    const enemies = {};
    for (const [k, e] of Object.entries(baseFc.enemies)) {
      const hm = 1.0 + (rng() * 2 - 1) * 0.05;
      const am = 1.0 + (rng() * 2 - 1) * 0.05;
      enemies[k] = { ...e, maxHp: Math.max(50, Math.round(e.maxHp * hm)), atk: Math.max(10, Math.round(e.atk * am)) };
    }
    content = { ...baseFc, enemies };
  }

  const w = createWorld(content, { seed: 42, players: 1 });
  const queue = rec.trace.slice();
  let qIdx = 0, frame = 0, kills = 0, leaks = 0, spawned = 0;
  const seenEnemies = new Set();
  const framesBuf = [];
  const stepRewards = [];
  let unspawnedPot = sg.totalInitPot;
  const computePotential = () => {
    let active = 0;
    for (const u of w.units) {
      if (u.kind !== KIND.ENEMY) continue;
      const ew = enemyWeightOf(content.enemies[u.key]);
      const hpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
      active += ew * hpR * Math.pow(ETA, enemyRemDist(u));
    }
    return -10.0 * (active + unspawnedPot) / Math.max(1.0, sg.totalPoolWeight);
  };
  let prevPot = computePotential();
  const realStageIdx = STAGE_LIST.length ? Math.max(0, STAGE_LIST.indexOf(rec.stageId)) : 0;

  const enemyRemDist = (e) => {
    const rIdx = Math.max(0, Math.min(sg.routePoints.length - 1, e.route ?? 0));
    const pts = sg.routePoints[rIdx], rem = sg.routeCumRem[rIdx];
    if (!pts || pts.length < 2) return 0;
    const tIdx = Math.max(1, Math.min(pts.length - 1, (e.leg ?? 0) + 1));
    return Math.hypot(pts[tIdx].x - e.x, pts[tIdx].y - e.y) + (rem[tIdx] ?? 0);
  };

  while (w.result < 0 && frame < MAX_FRAMES) {
    // 1. Encode current observation BEFORE acting (exact V5 layout)
    const rowBuf = new Float32Array(STEP_FLOATS);
    let off = 0;
    rowBuf.set(sg.staticTerrain, 0);
    const p = w.players[0];
    const opByKey = new Map();
    const atkCov = new Float32Array(TILES_PAD);
    const healCov = new Float32Array(TILES_PAD);
    const allyInjured = new Float32Array(TILES_PAD);

    for (const u of w.units) {
      if (u.kind !== KIND.OPERATOR) continue;
      opByKey.set(u.key, u);
      const r = Math.round(u.y), c = Math.round(u.x);
      if (r < 0 || r >= sg.H || c < 0 || c >= sg.W) continue;
      const idx = r * W_PAD + c;
      const hpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
      allyInjured[idx] = 0.35 + (1.0 - hpR);
      const sIdx = slotToKey.indexOf(u.key);
      const opM = sIdx >= 0 ? slotMeta[sIdx] : null;
      const dIdx = DIRS.indexOf(u.dir);
      rowBuf[7 * TILES_PAD + idx] = 1.0;
      if (dIdx >= 0) rowBuf[(8 + dIdx) * TILES_PAD + idx] = 1.0;
      rowBuf[12 * TILES_PAD + idx] = hpR;
      rowBuf[13 * TILES_PAD + idx] = u.skill?.active ? 1.0 : (opM && u.skill && u.skill.sp >= opM.skillCost ? 0.5 : 0.0);
      let blk = 0;
      for (const e of w.units) if (e.kind === KIND.ENEMY && e.blockedBy === u.id) blk++;
      rowBuf[14 * TILES_PAD + idx] = blk / Math.max(1, u.base?.blockCnt ?? 1);
      if (sIdx >= 0) {
        const reach = slotReach[sIdx][idx]?.[dIdx >= 0 ? dIdx : 1];
        if (reach) {
          if (reach.heal || opM.isHeal) for (const tk of reach.keys) healCov[tk] += 0.5;
          else for (const tk of reach.keys) atkCov[tk] += 0.33;
        }
      }
    }

    const groundTile = new Float32Array(TILES_PAD), airTile = new Float32Array(TILES_PAD);
    const maxDefTile = new Float32Array(TILES_PAD), maxResTile = new Float32Array(TILES_PAD);
    let activeEnemies = 0;
    for (const u of w.units) {
      if (u.kind !== KIND.ENEMY) continue;
      activeEnemies++;
      const r = Math.max(0, Math.min(sg.H - 1, Math.round(u.y))), c = Math.max(0, Math.min(sg.W - 1, Math.round(u.x)));
      const idx = r * W_PAD + c, hpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
      const eDef = content.enemies[u.key];
      if (u.base?.motion === 'FLY') airTile[idx] += 1; else groundTile[idx] += 1;
      if (hpR > rowBuf[17 * TILES_PAD + idx]) rowBuf[17 * TILES_PAD + idx] = hpR;
      rowBuf[18 * TILES_PAD + idx] += hpR;
      if (u.blockedBy != null) rowBuf[19 * TILES_PAD + idx] += 1;
      const defN = Math.min(2.0, (eDef?.def ?? 0) / 1000.0), resN = Math.min(1.0, (eDef?.res ?? 0) / 100.0);
      if (defN > maxDefTile[idx]) maxDefTile[idx] = defN;
      if (resN > maxResTile[idx]) maxResTile[idx] = resN;
      if (eDef?.levelType === 'ELITE' || eDef?.levelType === 'BOSS') rowBuf[22 * TILES_PAD + idx] = 1.0;
      rowBuf[25 * TILES_PAD + idx] += enemyWeightOf(eDef) * hpR * Math.pow(ETA, enemyRemDist(u)) * 0.5;
    }
    for (let i = 0; i < TILES_PAD; i++) {
      const totE = groundTile[i] + airTile[i];
      rowBuf[15 * TILES_PAD + i] = Math.log1p(groundTile[i]) * 0.5;
      rowBuf[16 * TILES_PAD + i] = Math.log1p(airTile[i]) * 0.5;
      if (totE > 0) rowBuf[19 * TILES_PAD + i] /= totE;
      rowBuf[20 * TILES_PAD + i] = maxDefTile[i];
      rowBuf[21 * TILES_PAD + i] = maxResTile[i];
      rowBuf[23 * TILES_PAD + i] = Math.min(2.0, atkCov[i]);
      rowBuf[24 * TILES_PAD + i] = Math.min(2.0, healCov[i]);
      rowBuf[25 * TILES_PAD + i] = Math.min(3.0, rowBuf[25 * TILES_PAD + i]);
    }
    off += GRID_CH * TILES_PAD;

    const mDeploySlot = new Float32Array(N_SLOTS), mSkillOnSlot = new Float32Array(N_SLOTS);
    const mSkillOffSlot = new Float32Array(N_SLOTS), mRetreatSlot = new Float32Array(N_SLOTS);
    const mDeployTile = new Float32Array(N_SLOTS * TILES_PAD);
    let readyManualCount = 0;
    const charLimit = content.level.options.characterLimit ?? 8;

    for (let k = 0; k < N_SLOTS; k++) {
      const key = slotToKey[k];
      if (!key) continue; // empty zero-padded slot
      const opM = slotMeta[k];
      const u = opByKey.get(key);
      const card = p.cards[key];
      const readyFrame = card?.ready ?? 0;
      const deployed = u != null;
      const redeploying = !deployed && w.frame < readyFrame;
      const ready = !deployed && !redeploying;
      const sBase = off + k * SQUAD_DIM;
      rowBuf.set(opM.feats, sBase);
      rowBuf[sBase + 14] = ready ? 1 : 0;
      rowBuf[sBase + 15] = deployed ? 1 : 0;
      rowBuf[sBase + 16] = redeploying ? 1 : 0;
      rowBuf[sBase + 17] = Math.max(-1.0, Math.min(1.0, (p.cost - opM.cost) / 30.0));
      rowBuf[sBase + 18] = deployed ? Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp))) : 0;
      rowBuf[sBase + 19] = (deployed && u.skill) ? Math.min(1.0, u.skill.sp / opM.skillCost) : 0;
      rowBuf[sBase + 20] = (deployed && u.skill?.active) ? 1 : 0;
      rowBuf[sBase + 21] = (deployed && u.skill?.active && opM.isAmmo) ? Math.min(1.0, (u.skill.ammo ?? 0) / Math.max(1, opM.maxAmmo)) : 0;
      rowBuf[sBase + 22] = redeploying ? Math.min(1.0, (readyFrame - w.frame) / (70 * 30)) : 0;
      rowBuf[sBase + 23] = (deployed && u.skill?.active && opM.canStop) ? 1 : 0;

      if (ready && p.cost >= opM.cost && p.deployed.length < charLimit) {
        let anyTile = false;
        for (let r = 0; r < sg.H; r++) for (let c = 0; c < sg.W; c++) {
          if (deployProblem(w, content, 0, { type: 'deploy', op: key, row: r, col: c, dir: DIR.RIGHT }) === null) {
            mDeployTile[k * TILES_PAD + r * W_PAD + c] = 1.0;
            anyTile = true;
          }
        }
        if (anyTile) mDeploySlot[k] = 1.0;
      }
      if (deployed) {
        mRetreatSlot[k] = 1.0;
        if (opM.isManual && u.skill && !u.skill.active && u.skill.sp >= opM.skillCost) { mSkillOnSlot[k] = 1.0; readyManualCount++; }
        if (opM.canStop && u.skill && u.skill.active) mSkillOffSlot[k] = 1.0;
      }
    }
    off += N_SLOTS * SQUAD_DIM;

    const maxLife = content.level.options.maxLifePoint ?? 3;
    const dpRate = 1.0 / Math.max(0.5, content.level.options.costIncreaseTime ?? 1.0);
    rowBuf[off + 0] = p.cost / 99.0;
    rowBuf[off + 1] = Math.min(1.0, dpRate);
    rowBuf[off + 2] = p.life / Math.max(1, maxLife);
    rowBuf[off + 3] = kills / Math.max(1, sg.totalEnemies);
    rowBuf[off + 4] = leaks / Math.max(1, maxLife);
    rowBuf[off + 5] = Math.min(1.0, frame / MAX_FRAMES);
    rowBuf[off + 6] = Math.max(0, charLimit - p.deployed.length) / Math.max(1, charLimit);
    rowBuf[off + 7] = Math.min(1.0, activeEnemies / 15.0);
    rowBuf[off + 8] = Math.max(0, sg.totalEnemies - spawned) / Math.max(1, sg.totalEnemies);
    rowBuf[off + 9] = p.deployed.length / N_SLOTS;
    rowBuf[off + 10] = readyManualCount / N_SLOTS;
    rowBuf[off + 11] = (sg.H * sg.W) / TILES_PAD;
    off += GLOBAL_DIM;

    for (let k = 0; k < N_SLOTS; k++) {
      const perTile = slotReach[k];
      if (!perTile) continue;
      for (let t = 0; t < TILES_PAD; t++) {
        if (mDeployTile[k * TILES_PAD + t] === 0 || !perTile[t]) continue;
        const base = off + (k * TILES_PAD + t) * 4 * DIR_GEOM_DIMS;
        const perDir = perTile[t];
        for (let d = 0; d < 4; d++) {
          const rObj = perDir[d];
          let gSum = 0, aSum = 0, defMax = 0, resMax = 0, injSum = 0;
          for (const tk of rObj.keys) {
            gSum += groundTile[tk]; aSum += airTile[tk];
            if (maxDefTile[tk] > defMax) defMax = maxDefTile[tk];
            if (maxResTile[tk] > resMax) resMax = maxResTile[tk];
            injSum += allyInjured[tk];
          }
          const db = base + d * DIR_GEOM_DIMS;
          rowBuf[db + 0] = rObj.pathCov;
          rowBuf[db + 1] = Math.min(2.0, gSum / 3.0);
          rowBuf[db + 2] = Math.min(2.0, aSum / 2.0);
          rowBuf[db + 3] = defMax;
          rowBuf[db + 4] = resMax;
          rowBuf[db + 5] = Math.min(2.0, injSum / 3.0);
        }
      }
    }
    off += N_SLOTS * TILES_PAD * 4 * DIR_GEOM_DIMS;

    rowBuf[off + 0] = mDeploySlot.some((v) => v > 0) ? 1 : 0;
    rowBuf[off + 1] = mSkillOnSlot.some((v) => v > 0) ? 1 : 0;
    rowBuf[off + 2] = mSkillOffSlot.some((v) => v > 0) ? 1 : 0;
    rowBuf[off + 3] = mRetreatSlot.some((v) => v > 0) ? 1 : 0;
    off += 4;
    rowBuf.set(mDeploySlot, off); off += N_SLOTS;
    rowBuf.set(mSkillOnSlot, off); off += N_SLOTS;
    rowBuf.set(mSkillOffSlot, off); off += N_SLOTS;
    rowBuf.set(mRetreatSlot, off); off += N_SLOTS;
    rowBuf.set(mDeployTile, off); off += N_SLOTS * TILES_PAD;

    // 2. Pick teacher action if next trace action is ready at or before frame + STEP_FRAMES/2
    let act5 = 0, aSlot = 0, aTile = 0, aDir = 0;
    const cmds = [];
    if (qIdx < queue.length && queue[qIdx].f <= frame + Math.floor(STEP_FRAMES / 2)) {
      const ta = queue[qIdx];
      const ns = origToNewSlot[ta.slot];
      const key = slotToKey[ns];
      if (ta.type === 'Deploy') {
        const dIdx = DIRS.indexOf(ta.dir);
        const cmd = { type: 'deploy', op: key, row: ta.row, col: ta.col, dir: ta.dir };
        const tPad = ta.row * W_PAD + ta.col;
        if (mDeployTile[ns * TILES_PAD + tPad] > 0.5 && deployProblem(w, content, 0, cmd) === null) {
          cmds.push([0, cmd]);
          act5 = 1; aSlot = ns; aTile = tPad; aDir = dIdx >= 0 ? dIdx : 1;
          qIdx++;
        }
      } else if (ta.type === 'Skill' || ta.type === 'SkillOn') {
        const u = opByKey.get(key);
        if (u && mSkillOnSlot[ns] > 0.5) {
          cmds.push([0, { type: 'skill', unit: u.id }]);
          act5 = 2; aSlot = ns; qIdx++;
        } else if (frame - ta.f > 180) { qIdx++; }
      } else if (ta.type === 'SkillOff') {
        const u = opByKey.get(key);
        if (u && mSkillOffSlot[ns] > 0.5) {
          cmds.push([0, { type: 'skill', unit: u.id }]);
          act5 = 3; aSlot = ns; qIdx++;
        } else if (frame - ta.f > 180) { qIdx++; }
      } else if (ta.type === 'Retreat') {
        const u = opByKey.get(key);
        if (u) {
          cmds.push([0, { type: 'retreat', unit: u.id }]);
          act5 = 4; aSlot = ns; qIdx++;
        } else { qIdx++; }
      } else { qIdx++; }
    }

    rowBuf[off + 0] = act5;
    rowBuf[off + 1] = aSlot;
    rowBuf[off + 2] = aTile;
    rowBuf[off + 3] = aDir;
    rowBuf[off + 5] = rec.weight ?? 1.0;
    framesBuf.push(rowBuf);

    // 3. Step 30 frames
    const lifeBefore = p.life;
    for (let s = 0; s < STEP_FRAMES && w.result < 0 && frame < MAX_FRAMES; s++) {
      const opIdsBefore = new Set();
      for (const u of w.units) if (u.kind === KIND.OPERATOR) opIdsBefore.add(u.id);
      const evs = step(w, content, s === 0 ? cmds : []);
      frame++;
      for (const u of w.units) if (u.kind === KIND.ENEMY && !seenEnemies.has(u.id)) {
        seenEnemies.add(u.id); spawned++;
        const ew = enemyWeightOf(content.enemies[u.key]);
        const rIdx = Math.max(0, Math.min(sg.routeCumRem.length - 1, u.route ?? 0));
        const sd = sg.routeCumRem[rIdx]?.[0] ?? 10;
        unspawnedPot = Math.max(0, unspawnedPot - ew * Math.pow(ETA, sd));
      }
      for (const ev of evs) if (ev.type === 'death' && !opIdsBefore.has(ev.id)) kills++;
    }
    const leaksStep = Math.max(0, lifeBefore - p.life);
    leaks += leaksStep;
    const doneNow = w.result >= 0 || frame >= MAX_FRAMES;
    const winNow = w.result === 1;
    const nextPot = doneNow ? (winNow ? 0.0 : computePotential()) : computePotential();
    let stepRew = (doneNow ? 0.0 : GAMMA * nextPot) - prevPot;
    if (doneNow && !winNow) stepRew = nextPot - prevPot;
    if (leaksStep > 0 && stepRew > 0) stepRew = 0.0;
    prevPot = nextPot;
    stepRew -= 0.004 * (act5 > 0 ? 1 : 0);
    if (doneNow && winNow) stepRew += (w.players[0].life >= (content.level.options.maxLifePoint ?? 3) ? 8.0 : 4.0);
    stepRewards.push(stepRew);
    framesBuf[framesBuf.length - 1][OBS_FLOATS + 6] = realStageIdx;
  }

  const maxLife = content.level.options.maxLifePoint ?? 3;
  const threeStar = w.result === 1 && w.players[0].life >= maxLife;
  if (!threeStar) return null;

  // Backfill EXACT PBRS-aligned discounted MC returns (identical [+13..+17] scale as sim_worker_v65.mjs!)
  const T = framesBuf.length;
  let G = 0.0;
  for (let t = T - 1; t >= 0; t--) {
    G = stepRewards[t] + GAMMA * G;
    framesBuf[t][OBS_FLOATS + 4] = G;
  }
  return framesBuf;
}

process.stdout.write(JSON.stringify({ ready: true, n_replays: REPLAYS.length, step_floats: STEP_FLOATS, obs_floats: OBS_FLOATS }) + '\n');

const headerBuf = Buffer.alloc(4);
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', async (line) => {
  if (!line) return;
  const msg = JSON.parse(line);
  if (msg.cmd === 'close') process.exit(0);
  if (msg.cmd === 'sample_episode') {
    const aug = msg.augment !== false;
    let frames = null;
    for (let tries = 0; tries < 6 && !frames; tries++) {
      const rec = REPLAYS[pickReplayIdx()];
      frames = await rolloutTeacherEpisode(rec, aug && tries < 3);
    }
    const T = frames ? frames.length : 0;
    const flat = new Float32Array(T * STEP_FLOATS);
    for (let t = 0; t < T; t++) flat.set(frames[t], t * STEP_FLOATS);
    const bytes = Buffer.from(flat.buffer, flat.byteOffset, flat.byteLength);
    headerBuf.writeUInt32LE(bytes.byteLength, 0);
    process.stdout.write(headerBuf);
    process.stdout.write(bytes);
  }
});
