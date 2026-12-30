/**
 * V11 Training-Only Remix & Constrained Procgen Stage Pool Builder (`generate_remix_pool_v11.mjs`).
 *
 * Generates `remix_stages_v11.json` containing EXACTLY 320 verified training-only stages:
 *  - 256 (80%) Real-Map Remixes derived strictly from the 157 real train stages (ZERO unseen stages!):
 *      * Wave timing rescale (0.85..1.15x) + fragment offset jitter (±10s)
 *      * Verified-enemy substitution matched by (motion, ranged/melee, DEF/RES tier, levelType)
 *      * Economy perturbation (initialCost ±4, costIncreaseTime ±10%, characterLimit max(5, ±1))
 *      * Topology micro-mutator (toggle 1-2 non-articulation tiles preserving BFS connectivity on every route
 *        and >= 2 melee + >= 2 ranged path-covering tiles)
 *  - 64 (20%) Constrained Procgen stages (H in [6..9], W in [9..13]) across 4 Arknights archetypes:
 *      * Y-merge (16), parallel-2lane (16), high-ground-island (16), corridor-choke (16)
 *      * Populated strictly with @aue/sim-verified enemies from the 157 train stages.
 *
 * Strict Solvability Gate (EVERY stage must pass ALL):
 *  1. `levelAt()` succeeds WITHOUT `testing: true` (ZERO uncovered abilities or devices!)
 *  2. `H <= 10 && W <= 14`
 *  3. BFS connectivity on EVERY ground route (`simMod.paths.routeTiles` non-empty for every leg)
 *  4. `>= 2` melee buildable tiles covering routes AND `>= 2` ranged buildable tiles covering routes
 *  5. Live 10-step `@aue/sim` boot smoke test (`matchContent` + `createWorld` + 10x `step`)
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SCRATCH_ROOT = path.resolve(__dirname, '..');

function arg(name, def) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}

const AUE_DIR = path.resolve(arg('--aue', path.join(SCRATCH_ROOT, 'aue')));
const STAGES_FILE = path.resolve(arg('--stages', path.join(__dirname, 'extracted_stages_v8_clean.json')));
const OUT_FILE = path.resolve(arg('--out', path.join(__dirname, 'remix_stages_v11.json')));
const N_REMIX = parseInt(arg('--n-remix', '256'), 10);
const N_PROCGEN = parseInt(arg('--n-procgen', '64'), 10);
const SEED = parseInt(arg('--seed', '202611'), 10);

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const levelsMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/levels.js')).href);
const foesMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/foes.js')).href);

const { createWorld, step, paths } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;
const { levelAt } = levelsMod;
const { uncoveredAbilities, withFoeExtras } = foesMod;

// STRICTLY EXCLUDED unseen stages (NEVER read, NEVER remixed, NEVER mined for enemies!)
const ALL_UNSEEN_16 = new Set([
  'main_03-08', 'main_04-04', 'main_05-06', 'main_06-05',
  'wk_melee_6', 'wk_toxic_5', 'wk_armor_5', 'wk_fly_5',
  'main_07-04', 'main_07-11', 'sub_04-2-3', 'sub_05-4-2',
  'sub_06-1-2', 'pro_a_2', 'pro_b_2', 'pro_c_2',
]);

function makeRng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}
const rng = makeRng(SEED);
const randInt = (lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));
const pick = (arr) => arr[Math.floor(rng() * arr.length)];
const clone = (x) => JSON.parse(JSON.stringify(x));

function isEnemyRanged(e) {
  return e.applyWay === 'RANGED' || e.applyWay === 'ALL' || (e.rangeRadius ?? 0) > 0.5;
}

function enemyBucketKey(e) {
  const motion = e.motion === 'FLY' ? 'FLY' : 'WALK';
  const ranged = isEnemyRanged(e) ? 'R' : 'M';
  const defTier = (e.def ?? 0) >= 450 ? 'HD' : ((e.def ?? 0) >= 180 ? 'MD' : 'LD');
  const resTier = (e.res ?? 0) >= 30 ? 'HR' : 'LR';
  const lt = e.levelType === 'BOSS' ? 'BOSS' : (e.levelType === 'ELITE' ? 'ELITE' : 'NORMAL');
  return `${motion}_${ranged}_${defTier}_${resTier}_${lt}`;
}

function enemyCoarseBucketKey(e) {
  const motion = e.motion === 'FLY' ? 'FLY' : 'WALK';
  const ranged = isEnemyRanged(e) ? 'R' : 'M';
  const lt = e.levelType === 'BOSS' ? 'BOSS' : (e.levelType === 'ELITE' ? 'ELITE' : 'NORMAL');
  return `${motion}_${ranged}_${lt}`;
}

// =========================================================================
// Load ONLY the 157 real train stages & build verified enemy catalog
// =========================================================================
const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const trainIds = Object.keys(allStages).filter((sid) => !ALL_UNSEEN_16.has(sid));
console.log(`[generate_remix_pool_v11] Loaded ${trainIds.length} real train stages (strictly excluding ${ALL_UNSEEN_16.size} unseen stages)`);

// Verify which real train stages pass levelAt() cleanly WITHOUT testing: true
const cleanTrainIds = [];
const verifiedEnemyPool = new Map(); // key -> enemyDef
const verifiedByExactBucket = new Map();
const verifiedByCoarseBucket = new Map();

for (const sid of trainIds) {
  const raw = clone(allStages[sid]);
  delete raw.testing;
  try {
    const la = levelAt(sid, 'NORMAL', () => ({}), { [sid]: raw });
    if (la.level.height <= 10 && la.level.width <= 14 && !(la.level.uncovered?.length > 0)) {
      cleanTrainIds.push(sid);
    }
  } catch {
    // Stage has testing-only device/enemy ability; skip as remix base!
  }

  // Mine individual verified enemies (no uncovered abilities & no external summon dependency)
  for (const [ek, ev] of Object.entries(allStages[sid].enemies ?? {})) {
    if (verifiedEnemyPool.has(ek)) continue;
    const miss = uncoveredAbilities([withFoeExtras(ek, ev)]);
    if (miss.length > 0) continue;
    // Skip enemies that summon another enemy key not carried along
    const refs = [...Object.values(ev.talents ?? {}), ...(ev.skills ?? []).map((x) => x.bb ?? {})]
      .flatMap((bb) => Object.values(bb))
      .filter((v) => typeof v === 'string' && v.startsWith('enemy_'));
    if (refs.length > 0) continue;
    // Keep clean combat enemies (skip unharmful / neutral / zero-hp props)
    if (ev.neutral || (ev.maxHp ?? 0) < 100) continue;
    verifiedEnemyPool.set(ek, clone(ev));
  }
}

for (const [ek, ev] of verifiedEnemyPool.entries()) {
  const eb = enemyBucketKey(ev);
  if (!verifiedByExactBucket.has(eb)) verifiedByExactBucket.set(eb, []);
  verifiedByExactBucket.get(eb).push(ek);
  const cb = enemyCoarseBucketKey(ev);
  if (!verifiedByCoarseBucket.has(cb)) verifiedByCoarseBucket.set(cb, []);
  verifiedByCoarseBucket.get(cb).push(ek);
}

console.log(`  Clean non-testing train base stages: ${cleanTrainIds.length}`);
console.log(`  Verified standalone enemies from train stages: ${verifiedEnemyPool.size}`);

// =========================================================================
// Solvability Gate Helper (BFS connectivity + >=2 melee & >=2 ranged route coverage + levelAt + 10-step sim!)
// =========================================================================
function checkRouteAndTileCoverage(level) {
  const H = level.height;
  const W = level.width;
  if (H < 4 || H > 10 || W < 5 || W > 14) return { ok: false, reason: 'dim out of bounds' };
  if (!Array.isArray(level.routes) || level.routes.length === 0) return { ok: false, reason: 'no routes' };

  const routeTilesSet = new Set();
  for (let rIdx = 0; rIdx < level.routes.length; rIdx++) {
    const rt = level.routes[rIdx];
    const isFly = rt.motion === 'FLY';
    const diag = rt.allowDiagonal ?? true;
    let cur = { row: rt.start.row, col: rt.start.col };
    const cps = [...(rt.checkpoints ?? []), { type: 'MOVE', row: rt.end.row, col: rt.end.col }];
    let hidden = false;
    for (const cp of cps) {
      if (cp.type === 'DISAPPEAR') { hidden = true; continue; }
      if (cp.type === 'APPEAR_AT_POS') { cur = { row: cp.row, col: cp.col }; hidden = false; continue; }
      if (cp.type !== 'MOVE') continue;
      const nxt = { row: cp.row, col: cp.col };
      if (!hidden) {
        if (isFly) {
          const dx = nxt.col - cur.col, dy = nxt.row - cur.row;
          const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) * 3));
          for (let s = 0; s <= steps; s++) {
            const rx = Math.round(cur.col + (dx * s) / steps);
            const ry = Math.round(cur.row + (dy * s) / steps);
            if (ry >= 0 && ry < H && rx >= 0 && rx < W) routeTilesSet.add(ry * W + rx);
          }
        } else {
          const aKey = cur.row * W + cur.col;
          const bKey = nxt.row * W + nxt.col;
          const tKeys = paths.routeTiles(level, aKey, bKey, { fly: false, diagonal: diag });
          if (!tKeys || tKeys.length === 0) {
            return { ok: false, reason: `disconnected ground route ${rIdx}` };
          }
          // Verify actual end reached
          if (tKeys[tKeys.length - 1] !== bKey) {
            return { ok: false, reason: `route ${rIdx} did not reach checkpoint/end` };
          }
          for (const tk of tKeys) routeTilesSet.add(tk);
        }
      }
      cur = nxt;
    }
  }

  let meleeCov = 0;
  let rangedCov = 0;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const t = level.tiles[r][c];
      const canM = t.buildable === 'MELEE' || t.buildable === 'ALL';
      const canR = t.buildable === 'RANGED' || t.buildable === 'ALL';
      if (canM) {
        // Melee covers route if on route or orthogonally adjacent to route
        if (
          routeTilesSet.has(r * W + c) ||
          (r > 0 && routeTilesSet.has((r - 1) * W + c)) ||
          (r + 1 < H && routeTilesSet.has((r + 1) * W + c)) ||
          (c > 0 && routeTilesSet.has(r * W + (c - 1))) ||
          (c + 1 < W && routeTilesSet.has(r * W + (c + 1)))
        ) {
          meleeCov++;
        }
      }
      if (canR) {
        let covers = false;
        for (let dr = -2; dr <= 2 && !covers; dr++) {
          for (let dc = -2; dc <= 2 && !covers; dc++) {
            const nr = r + dr, nc = c + dc;
            if (nr >= 0 && nr < H && nc >= 0 && nc < W && routeTilesSet.has(nr * W + nc)) {
              covers = true;
            }
          }
        }
        if (covers) rangedCov++;
      }
    }
  }

  if (meleeCov < 2 || rangedCov < 2) {
    return { ok: false, reason: `insufficient coverage melee=${meleeCov}, ranged=${rangedCov}` };
  }
  return { ok: true, meleeCov, rangedCov, routeTilesSet };
}

async function fullSolvabilityGate(stageId, stageObj) {
  // 1. NEVER allow testing: true
  if (stageObj.testing) return { ok: false, reason: 'testing flag set' };
  // 2. levelAt() without testing
  let la;
  try {
    la = levelAt(stageId, 'NORMAL', () => ({}), { [stageId]: stageObj });
    if (la.level.uncovered && la.level.uncovered.length > 0) {
      return { ok: false, reason: `uncovered: ${la.level.uncovered.join(',')}` };
    }
  } catch (e) {
    return { ok: false, reason: `levelAt: ${e.message}` };
  }
  // 3. Route BFS connectivity & >=2 melee + >=2 ranged route coverage
  const cov = checkRouteAndTileCoverage(la.level);
  if (!cov.ok) return cov;

  // 4. Verify at least 4 enemies spawn in NORMAL waves
  let spawnCnt = 0;
  for (const wv of la.level.waves ?? []) {
    for (const fr of wv.fragments ?? []) {
      for (const act of fr.actions ?? []) {
        if (act.type === 'SPAWN') spawnCnt += (act.count ?? 1);
      }
    }
  }
  if (spawnCnt < 4) return { ok: false, reason: `too few enemies (${spawnCnt})` };

  // 5. Live 10-step @aue/sim boot + deployProblem smoke test with real operator!
  try {
    const src = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, [stageId]: stageObj } };
    const mc = await matchContent({
      level: stageId, difficulty: 'NORMAL', seed: 42,
      decks: [[{ id: 'char_122_beagle', build: { elite: 1, level: 30, potential: 1, trust: 50, skill: 0, skillLevel: 7 } }]],
    }, { source: src });
    const w = createWorld(mc, { seed: 42, players: 1 });
    const opKey = mc.decks[0][0];
    simMod.deployProblem(w, mc, 0, { type: 'deploy', op: opKey, row: 0, col: 0, dir: simMod.DIR.RIGHT });
    for (let f = 0; f < 10; f++) step(w, mc, []);
  } catch (e) {
    return { ok: false, reason: `simBoot: ${e.message}` };
  }

  return { ok: true };
}

// =========================================================================
// PART 1: Real-Map Remixes (256 stages, 80%)
// =========================================================================
function buildRemixCandidate(baseSid, remixId) {
  const st = clone(allStages[baseSid]);
  delete st.testing;
  st.level.id = remixId;
  st.level.code = `RMX-${remixId.slice(-3)}`;
  st.level.name = `Remix of ${baseSid}`;
  // Strip unused FOUR_STAR difficulties if any unsupported runes exist, keep clean NORMAL
  st.difficulties = { NORMAL: clone(st.difficulties.NORMAL) };

  const level = st.level;
  const opts = level.options;
  const H = level.height;
  const W = level.width;

  // 1. Economy perturbation (initialCost ±4, costIncreaseTime ±10%, characterLimit max(5, ±1))
  const initCostDelta = randInt(-4, 4);
  opts.initialCost = Math.max(4, Math.min(99, (opts.initialCost ?? 10) + initCostDelta));
  const citMul = 0.90 + rng() * 0.20;
  opts.costIncreaseTime = +Math.max(0.5, (opts.costIncreaseTime ?? 1.0) * citMul).toFixed(3);
  const clDelta = randInt(-1, 1);
  opts.characterLimit = Math.max(5, Math.min(12, (opts.characterLimit ?? 8) + clDelta));

  // 2. Wave timing rescale (0.85..1.15x) + fragment offset jitter (±10s)
  const timeScale = 0.85 + rng() * 0.30;
  for (const wv of level.waves ?? []) {
    if (wv.preDelay > 0) wv.preDelay = +(wv.preDelay * timeScale).toFixed(2);
    if (wv.postDelay > 0) wv.postDelay = +(wv.postDelay * timeScale).toFixed(2);
    for (const fr of wv.fragments ?? []) {
      const jitter = (rng() * 2 - 1) * 10.0;
      fr.preDelay = +Math.max(0, (fr.preDelay ?? 0) * timeScale + jitter).toFixed(2);
      for (const act of fr.actions ?? []) {
        if (act.type !== 'SPAWN') continue;
        act.preDelay = +Math.max(0, (act.preDelay ?? 0) * timeScale).toFixed(2);
        if (act.interval > 0) act.interval = +Math.max(0.3, act.interval * timeScale).toFixed(2);
      }
    }
  }

  // 3. Verified-enemy substitution matched by (motion, ranged/melee, DEF/RES tier)
  const subMap = new Map();
  const presentKeys = new Set();
  for (const wv of level.waves ?? []) {
    for (const fr of wv.fragments ?? []) {
      for (const act of fr.actions ?? []) {
        if (act.type === 'SPAWN') presentKeys.add(act.key);
      }
    }
  }
  for (const ek of presentKeys) {
    const origDef = st.enemies[ek];
    if (!origDef || origDef.levelType === 'BOSS') continue;
    // Substitute ~45% of non-boss enemy types with a verified equivalent
    if (rng() > 0.45) continue;
    const exactPool = (verifiedByExactBucket.get(enemyBucketKey(origDef)) ?? []).filter((k) => k !== ek);
    const coarsePool = (verifiedByCoarseBucket.get(enemyCoarseBucketKey(origDef)) ?? []).filter((k) => k !== ek);
    const pool = exactPool.length > 0 ? exactPool : coarsePool;
    if (pool.length === 0) continue;
    const repKey = pick(pool);
    subMap.set(ek, repKey);
    if (!st.enemies[repKey]) {
      st.enemies[repKey] = clone(verifiedEnemyPool.get(repKey));
    }
  }
  if (subMap.size > 0) {
    for (const wv of level.waves ?? []) {
      for (const fr of wv.fragments ?? []) {
        for (const act of fr.actions ?? []) {
          if (act.type === 'SPAWN' && subMap.has(act.key)) {
            act.key = subMap.get(act.key);
          }
        }
      }
    }
  }

  // 4. Topology micro-mutator: toggle 1-2 non-articulation buildable/road/wall tiles preserving BFS + coverage!
  const protectedCoords = new Set();
  for (const rt of level.routes ?? []) {
    protectedCoords.add(`${rt.start.row},${rt.start.col}`);
    protectedCoords.add(`${rt.end.row},${rt.end.col}`);
    for (const cp of rt.checkpoints ?? []) {
      if (cp.row !== undefined && cp.col !== undefined) protectedCoords.add(`${cp.row},${cp.col}`);
    }
  }
  for (const pd of level.predefines ?? []) {
    if (pd.row !== undefined && pd.col !== undefined) protectedCoords.add(`${pd.row},${pd.col}`);
  }

  const targetToggles = randInt(1, 2);
  let toggled = 0;
  for (let attempt = 0; attempt < 24 && toggled < targetToggles; attempt++) {
    const r = randInt(0, H - 1);
    const c = randInt(0, W - 1);
    if (protectedCoords.has(`${r},${c}`)) continue;
    const t = level.tiles[r][c];
    if (t.key !== 'tile_road' && t.key !== 'tile_wall' && t.key !== 'tile_floor') continue;

    const backup = clone(t);
    if (t.key === 'tile_wall' && t.buildable === 'RANGED') {
      // Toggle ranged high-ground -> forbidden high-ground OR melee road
      if (rng() < 0.5) {
        level.tiles[r][c] = { key: 'tile_forbidden', height: 'HIGHLAND', buildable: 'NONE', passable: 'FLY_ONLY', side: 'ALL' };
      } else {
        level.tiles[r][c] = { key: 'tile_road', height: 'LOWLAND', buildable: 'MELEE', passable: 'ALL', side: 'ALL' };
      }
    } else if (t.key === 'tile_road' && t.buildable === 'MELEE') {
      // Toggle melee road -> ranged high-ground wall OR unbuildable floor
      if (rng() < 0.5) {
        level.tiles[r][c] = { key: 'tile_wall', height: 'HIGHLAND', buildable: 'RANGED', passable: 'FLY_ONLY', side: 'ALL' };
      } else {
        level.tiles[r][c] = { key: 'tile_floor', height: 'LOWLAND', buildable: 'NONE', passable: 'ALL', side: 'ALL' };
      }
    } else if (t.key === 'tile_floor' && t.buildable === 'NONE') {
      level.tiles[r][c] = { key: 'tile_road', height: 'LOWLAND', buildable: 'MELEE', passable: 'ALL', side: 'ALL' };
    } else {
      continue;
    }

    const chk = checkRouteAndTileCoverage(level);
    if (chk.ok) {
      toggled++;
      protectedCoords.add(`${r},${c}`);
    } else {
      level.tiles[r][c] = backup;
    }
  }

  return st;
}

// =========================================================================
// PART 2: Constrained Procgen Stages (64 stages, 20%, 4 Arknights archetypes)
// =========================================================================
const T_FORBID = () => ({ key: 'tile_forbidden', height: 'HIGHLAND', buildable: 'NONE', passable: 'FLY_ONLY', side: 'ALL' });
const T_WALL = () => ({ key: 'tile_wall', height: 'HIGHLAND', buildable: 'RANGED', passable: 'FLY_ONLY', side: 'ALL' });
const T_ROAD = () => ({ key: 'tile_road', height: 'LOWLAND', buildable: 'MELEE', passable: 'ALL', side: 'ALL' });
const T_FLOOR = () => ({ key: 'tile_floor', height: 'LOWLAND', buildable: 'NONE', passable: 'ALL', side: 'ALL' });
const T_START = () => ({ key: 'tile_start', height: 'LOWLAND', buildable: 'NONE', passable: 'ALL', side: 'ALL' });
const T_FLYSTART = () => ({ key: 'tile_flystart', height: 'HIGHLAND', buildable: 'NONE', passable: 'FLY_ONLY', side: 'ALL' });
const T_END = () => ({ key: 'tile_end', height: 'LOWLAND', buildable: 'NONE', passable: 'ALL', side: 'ALL' });

// Curated verified enemy role subsets from verifiedEnemyPool
const meleeNormalEnemies = [...verifiedEnemyPool.entries()]
  .filter(([, e]) => e.motion !== 'FLY' && !isEnemyRanged(e) && e.levelType === 'NORMAL' && (e.def ?? 0) < 350)
  .map(([k]) => k);
const heavyMeleeEnemies = [...verifiedEnemyPool.entries()]
  .filter(([, e]) => e.motion !== 'FLY' && !isEnemyRanged(e) && (e.def ?? 0) >= 350 && e.levelType !== 'BOSS')
  .map(([k]) => k);
const rangedGroundEnemies = [...verifiedEnemyPool.entries()]
  .filter(([, e]) => e.motion !== 'FLY' && isEnemyRanged(e) && e.levelType !== 'BOSS')
  .map(([k]) => k);
const airEnemies = [...verifiedEnemyPool.entries()]
  .filter(([, e]) => e.motion === 'FLY' && e.levelType !== 'BOSS')
  .map(([k]) => k);
const eliteEnemies = [...verifiedEnemyPool.entries()]
  .filter(([, e]) => e.motion !== 'FLY' && e.levelType === 'ELITE')
  .map(([k]) => k);

function makeGrid(H, W, fillFn = T_FORBID) {
  return Array.from({ length: H }, () => Array.from({ length: W }, () => fillFn()));
}

function carveH(tiles, r, c0, c1, tileFn = T_ROAD) {
  const lo = Math.min(c0, c1), hi = Math.max(c0, c1);
  for (let c = lo; c <= hi; c++) tiles[r][c] = tileFn();
}

function carveV(tiles, c, r0, r1, tileFn = T_ROAD) {
  const lo = Math.min(r0, r1), hi = Math.max(r0, r1);
  for (let r = lo; r <= hi; r++) tiles[r][c] = tileFn();
}

function sprinkleRangedWalls(tiles, H, W, prob = 0.72) {
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (tiles[r][c].key !== 'tile_forbidden') continue;
      let adjRoad = false;
      for (let dr = -1; dr <= 1 && !adjRoad; dr++) {
        for (let dc = -1; dc <= 1 && !adjRoad; dc++) {
          const nr = r + dr, nc = c + dc;
          if (nr >= 0 && nr < H && nc >= 0 && nc < W && tiles[nr][nc].passable === 'ALL') adjRoad = true;
        }
      }
      if (adjRoad && rng() < prob) tiles[r][c] = T_WALL();
    }
  }
}

function buildProcgenLayout(archetype) {
  const H = randInt(6, 9);
  const W = randInt(9, 13);
  const tiles = makeGrid(H, W, T_FORBID);
  const routes = [];
  const hasAirRoute = airEnemies.length > 0 && rng() < 0.45;

  if (archetype === 'Y-merge') {
    const rTop = randInt(1, Math.max(1, Math.floor(H / 2) - 2));
    const rBot = randInt(Math.min(H - 2, Math.floor(H / 2) + 2), H - 2);
    const rMid = Math.floor((rTop + rBot) / 2);
    const cMerge = randInt(Math.floor(W * 0.4), Math.floor(W * 0.65));

    carveH(tiles, rTop, 0, cMerge);
    carveV(tiles, cMerge, rTop, rMid);
    carveH(tiles, rBot, 0, cMerge);
    carveV(tiles, cMerge, rMid, rBot);
    carveH(tiles, rMid, cMerge, W - 1);

    tiles[rTop][0] = T_START();
    tiles[rBot][0] = T_START();
    tiles[rMid][W - 1] = T_END();

    routes.push({
      start: { row: rTop, col: 0 }, end: { row: rMid, col: W - 1 },
      checkpoints: [
        { type: 'MOVE', row: rTop, col: cMerge, time: 0, dx: 0, dy: 0 },
        { type: 'MOVE', row: rMid, col: cMerge, time: 0, dx: 0, dy: 0 },
      ],
      motion: 'WALK', allowDiagonal: false,
    });
    routes.push({
      start: { row: rBot, col: 0 }, end: { row: rMid, col: W - 1 },
      checkpoints: [
        { type: 'MOVE', row: rBot, col: cMerge, time: 0, dx: 0, dy: 0 },
        { type: 'MOVE', row: rMid, col: cMerge, time: 0, dx: 0, dy: 0 },
      ],
      motion: 'WALK', allowDiagonal: false,
    });
    sprinkleRangedWalls(tiles, H, W, 0.75);
    if (hasAirRoute) {
      tiles[rMid][0] = T_FLYSTART();
      routes.push({
        start: { row: rMid, col: 0 }, end: { row: rMid, col: W - 1 },
        checkpoints: [], motion: 'FLY', allowDiagonal: true,
      });
    }
  } else if (archetype === 'parallel-2lane') {
    const rTop = randInt(1, Math.max(1, Math.floor(H / 2) - 1));
    const rBot = Math.min(H - 2, Math.max(rTop + 2, randInt(Math.floor(H / 2) + 1, H - 2)));
    carveH(tiles, rTop, 0, W - 1);
    carveH(tiles, rBot, 0, W - 1);
    // Optional cross connector in middle
    if (rng() < 0.5) {
      const cX = randInt(3, W - 4);
      carveV(tiles, cX, rTop, rBot);
    }
    tiles[rTop][0] = T_START();
    tiles[rBot][0] = T_START();
    tiles[rTop][W - 1] = T_END();
    tiles[rBot][W - 1] = T_END();

    routes.push({
      start: { row: rTop, col: 0 }, end: { row: rTop, col: W - 1 },
      checkpoints: [], motion: 'WALK', allowDiagonal: false,
    });
    routes.push({
      start: { row: rBot, col: 0 }, end: { row: rBot, col: W - 1 },
      checkpoints: [], motion: 'WALK', allowDiagonal: false,
    });
    // Guarantee rich central high-ground spine between lanes
    for (let r = rTop + 1; r < rBot; r++) {
      for (let c = 1; c < W - 1; c++) {
        if (tiles[r][c].key === 'tile_forbidden') tiles[r][c] = T_WALL();
      }
    }
    sprinkleRangedWalls(tiles, H, W, 0.7);
    if (hasAirRoute && rTop + 1 < rBot) {
      const rFly = rTop + 1;
      tiles[rFly][0] = T_FLYSTART();
      routes.push({
        start: { row: rFly, col: 0 }, end: { row: rTop, col: W - 1 },
        checkpoints: [{ type: 'MOVE', row: rFly, col: Math.floor(W / 2), time: 0, dx: 0, dy: 0 }],
        motion: 'FLY', allowDiagonal: true,
      });
    }
  } else if (archetype === 'high-ground-island') {
    const rTop = 1;
    const rBot = H - 2;
    const cLeft = 2;
    const cRight = W - 3;
    const rMid = Math.floor(H / 2);

    // Entry -> splits around central high-ground island -> rejoins to exit
    carveH(tiles, rMid, 0, cLeft);
    carveV(tiles, cLeft, rTop, rBot);
    carveH(tiles, rTop, cLeft, cRight);
    carveH(tiles, rBot, cLeft, cRight);
    carveV(tiles, cRight, rTop, rBot);
    carveH(tiles, rMid, cRight, W - 1);

    // Fill central island with ranged high-ground tiles
    for (let r = rTop + 1; r < rBot; r++) {
      for (let c = cLeft + 1; c < cRight; c++) {
        tiles[r][c] = T_WALL();
      }
    }
    tiles[rMid][0] = T_START();
    tiles[rMid][W - 1] = T_END();

    routes.push({
      start: { row: rMid, col: 0 }, end: { row: rMid, col: W - 1 },
      checkpoints: [
        { type: 'MOVE', row: rMid, col: cLeft, time: 0, dx: 0, dy: 0 },
        { type: 'MOVE', row: rTop, col: cLeft, time: 0, dx: 0, dy: 0 },
        { type: 'MOVE', row: rTop, col: cRight, time: 0, dx: 0, dy: 0 },
        { type: 'MOVE', row: rMid, col: cRight, time: 0, dx: 0, dy: 0 },
      ],
      motion: 'WALK', allowDiagonal: false,
    });
    routes.push({
      start: { row: rMid, col: 0 }, end: { row: rMid, col: W - 1 },
      checkpoints: [
        { type: 'MOVE', row: rMid, col: cLeft, time: 0, dx: 0, dy: 0 },
        { type: 'MOVE', row: rBot, col: cLeft, time: 0, dx: 0, dy: 0 },
        { type: 'MOVE', row: rBot, col: cRight, time: 0, dx: 0, dy: 0 },
        { type: 'MOVE', row: rMid, col: cRight, time: 0, dx: 0, dy: 0 },
      ],
      motion: 'WALK', allowDiagonal: false,
    });
    sprinkleRangedWalls(tiles, H, W, 0.55);
    if (hasAirRoute) {
      tiles[0][0] = T_FLYSTART();
      routes.push({
        start: { row: 0, col: 0 }, end: { row: rMid, col: W - 1 },
        checkpoints: [{ type: 'MOVE', row: rMid, col: Math.floor(W / 2), time: 0, dx: 0, dy: 0 }],
        motion: 'FLY', allowDiagonal: true,
      });
    }
  } else {
    // corridor-choke: wide entry arena narrowing into a 1-tile corridor choke flanked by walls
    const rMid = Math.floor(H / 2);
    const cChokeStart = randInt(Math.floor(W * 0.35), Math.floor(W * 0.5));
    const cChokeEnd = Math.min(W - 3, cChokeStart + randInt(2, 3));

    // Wide entry (3 rows)
    for (let r = Math.max(1, rMid - 1); r <= Math.min(H - 2, rMid + 1); r++) {
      carveH(tiles, r, 1, cChokeStart - 1);
    }
    // Single-tile bottleneck corridor
    carveH(tiles, rMid, cChokeStart, W - 1);
    // Optional post-choke alcove
    if (cChokeEnd + 1 < W - 1 && rMid + 1 < H - 1) {
      tiles[rMid + 1][cChokeEnd + 1] = T_ROAD();
    }
    // Flanking high-ground perches right above and below the choke
    for (let c = cChokeStart; c <= cChokeEnd; c++) {
      if (rMid - 1 >= 0) tiles[rMid - 1][c] = T_WALL();
      if (rMid + 1 < H) tiles[rMid + 1][c] = T_WALL();
    }

    const rStartA = Math.max(1, rMid - 1);
    const rStartB = Math.min(H - 2, rMid + 1);
    tiles[rStartA][0] = T_START();
    tiles[rStartB][0] = T_START();
    tiles[rMid][W - 1] = T_END();

    routes.push({
      start: { row: rStartA, col: 0 }, end: { row: rMid, col: W - 1 },
      checkpoints: [
        { type: 'MOVE', row: rStartA, col: cChokeStart - 1, time: 0, dx: 0, dy: 0 },
        { type: 'MOVE', row: rMid, col: cChokeStart, time: 0, dx: 0, dy: 0 },
      ],
      motion: 'WALK', allowDiagonal: false,
    });
    routes.push({
      start: { row: rStartB, col: 0 }, end: { row: rMid, col: W - 1 },
      checkpoints: [
        { type: 'MOVE', row: rStartB, col: cChokeStart - 1, time: 0, dx: 0, dy: 0 },
        { type: 'MOVE', row: rMid, col: cChokeStart, time: 0, dx: 0, dy: 0 },
      ],
      motion: 'WALK', allowDiagonal: false,
    });
    sprinkleRangedWalls(tiles, H, W, 0.70);
    if (hasAirRoute) {
      tiles[0][Math.max(1, cChokeStart - 2)] = T_FLYSTART();
      routes.push({
        start: { row: 0, col: Math.max(1, cChokeStart - 2) }, end: { row: rMid, col: W - 1 },
        checkpoints: [], motion: 'FLY', allowDiagonal: true,
      });
    }
  }

  return { H, W, tiles, routes };
}

function buildProcgenCandidate(archetype, procgenId) {
  const { H, W, tiles, routes } = buildProcgenLayout(archetype);
  const groundRouteIndices = routes.map((r, i) => (r.motion !== 'FLY' ? i : -1)).filter((i) => i >= 0);
  const flyRouteIndices = routes.map((r, i) => (r.motion === 'FLY' ? i : -1)).filter((i) => i >= 0);

  const enemies = {};
  const addEnemy = (ek) => {
    if (!enemies[ek]) enemies[ek] = clone(verifiedEnemyPool.get(ek));
    return ek;
  };

  const eBasic1 = addEnemy(pick(meleeNormalEnemies));
  const eBasic2 = addEnemy(pick(meleeNormalEnemies));
  const eRanged = addEnemy(pick(rangedGroundEnemies));
  const eHeavy = heavyMeleeEnemies.length > 0 ? addEnemy(pick(heavyMeleeEnemies)) : eBasic2;
  const eElite = eliteEnemies.length > 0 ? addEnemy(pick(eliteEnemies)) : eHeavy;
  const eFly = (flyRouteIndices.length > 0 && airEnemies.length > 0) ? addEnemy(pick(airEnemies)) : null;

  // Build 3-4 structured Arknights waves (opener, ranged pressure, heavy/air mid-wave, elite finale)
  const actions1 = [
    { type: 'SPAWN', key: eBasic1, route: pick(groundRouteIndices), count: randInt(4, 7), preDelay: 2.0, interval: +(2.0 + rng() * 1.5).toFixed(2) },
    { type: 'SPAWN', key: eBasic2, route: pick(groundRouteIndices), count: randInt(3, 5), preDelay: 8.0, interval: +(2.5 + rng() * 1.5).toFixed(2) },
  ];
  const actions2 = [
    { type: 'SPAWN', key: eRanged, route: pick(groundRouteIndices), count: randInt(2, 4), preDelay: 1.0, interval: +(3.0 + rng() * 2.0).toFixed(2) },
    { type: 'SPAWN', key: eBasic1, route: pick(groundRouteIndices), count: randInt(4, 8), preDelay: 3.0, interval: +(1.6 + rng() * 1.2).toFixed(2) },
  ];
  if (eFly) {
    actions2.push({
      type: 'SPAWN', key: eFly, route: pick(flyRouteIndices), count: randInt(3, 6), preDelay: 4.0, interval: +(2.5 + rng() * 1.5).toFixed(2),
    });
  }
  const actions3 = [
    { type: 'SPAWN', key: eHeavy, route: pick(groundRouteIndices), count: randInt(2, 4), preDelay: 1.0, interval: +(4.0 + rng() * 2.0).toFixed(2) },
    { type: 'SPAWN', key: eRanged, route: pick(groundRouteIndices), count: randInt(2, 4), preDelay: 2.5, interval: +(3.0 + rng() * 1.5).toFixed(2) },
    { type: 'SPAWN', key: eBasic2, route: pick(groundRouteIndices), count: randInt(5, 8), preDelay: 4.0, interval: +(1.5 + rng() * 1.0).toFixed(2) },
  ];
  const actions4 = [
    { type: 'SPAWN', key: eElite, route: pick(groundRouteIndices), count: randInt(1, 2), preDelay: 1.0, interval: 6.0 },
    { type: 'SPAWN', key: eRanged, route: pick(groundRouteIndices), count: randInt(2, 3), preDelay: 3.0, interval: 3.0 },
    { type: 'SPAWN', key: eBasic1, route: pick(groundRouteIndices), count: randInt(4, 6), preDelay: 2.0, interval: 1.5 },
  ];
  if (eFly && rng() < 0.7) {
    actions4.push({
      type: 'SPAWN', key: eFly, route: pick(flyRouteIndices), count: randInt(2, 4), preDelay: 3.0, interval: 2.5,
    });
  }

  const waves = [
    { preDelay: 2.0, postDelay: 4.0, maxWait: -1, fragments: [{ preDelay: 0.0, actions: actions1 }] },
    { preDelay: 3.0, postDelay: 4.0, maxWait: -1, fragments: [{ preDelay: 0.0, actions: actions2 }] },
    { preDelay: 3.0, postDelay: 4.0, maxWait: -1, fragments: [{ preDelay: 0.0, actions: actions3 }] },
    { preDelay: 3.0, postDelay: 0.0, maxWait: -1, fragments: [{ preDelay: 0.0, actions: actions4 }] },
  ];

  return {
    source: { procgen: true, archetype },
    level: {
      id: procgenId,
      code: `PG-${procgenId.slice(-3)}`,
      name: `Procgen ${archetype} ${procgenId}`,
      width: W,
      height: H,
      options: {
        characterLimit: randInt(7, 9),
        maxLifePoint: randInt(3, 5),
        initialCost: randInt(10, 16),
        maxCost: 99,
        costIncreaseTime: +(0.9 + rng() * 0.2).toFixed(3),
        moveMultiplier: 0.5,
        steeringEnabled: true,
        functionDisableMask: 'None',
      },
      tiles,
      routes,
      waves,
      predefines: [],
      stages: [],
      cards: { operators: [], tokens: [] },
      bgm: '',
    },
    difficulties: {
      NORMAL: {
        hiddenGroups: [],
        enemyMul: [],
        replace: {},
        unsupported: [],
      },
    },
    enemies,
    devices: {},
  };
}

// =========================================================================
// Main Generation Loop with Strict Solvability Gate
// =========================================================================
const t0 = performance.now();
const outStages = {};
let remixCount = 0;
let remixRejected = 0;

// Cycle evenly across cleanTrainIds so all clean train stages are well-represented!
for (let i = 0; remixCount < N_REMIX && i < N_REMIX * 10; i++) {
  const baseSid = cleanTrainIds[(i + randInt(0, cleanTrainIds.length - 1)) % cleanTrainIds.length];
  const remixId = `remix_${String(remixCount).padStart(3, '0')}`;
  const cand = buildRemixCandidate(baseSid, remixId);
  const gate = await fullSolvabilityGate(remixId, cand);
  if (gate.ok) {
    outStages[remixId] = cand;
    remixCount++;
  } else {
    remixRejected++;
  }
}

if (remixCount !== N_REMIX) {
  throw new Error(`Failed to generate ${N_REMIX} remixes (got ${remixCount}, rejected ${remixRejected})`);
}

const ARCHETYPES = ['Y-merge', 'parallel-2lane', 'high-ground-island', 'corridor-choke'];
let procgenCount = 0;
let procgenRejected = 0;
const archCounts = { 'Y-merge': 0, 'parallel-2lane': 0, 'high-ground-island': 0, 'corridor-choke': 0 };

for (let i = 0; procgenCount < N_PROCGEN && i < N_PROCGEN * 20; i++) {
  const arch = ARCHETYPES[procgenCount % ARCHETYPES.length];
  const procgenId = `procgen_${String(procgenCount).padStart(3, '0')}`;
  const cand = buildProcgenCandidate(arch, procgenId);
  const gate = await fullSolvabilityGate(procgenId, cand);
  if (gate.ok) {
    outStages[procgenId] = cand;
    procgenCount++;
    archCounts[arch]++;
  } else {
    procgenRejected++;
  }
}

if (procgenCount !== N_PROCGEN) {
  throw new Error(`Failed to generate ${N_PROCGEN} procgen stages (got ${procgenCount}, rejected ${procgenRejected})`);
}

// Final paranoid check: ZERO overlap with ALL_UNSEEN_16 and ZERO testing flags!
for (const [sid, st] of Object.entries(outStages)) {
  if (ALL_UNSEEN_16.has(sid)) throw new Error(`Unseen stage leaked into remix pool: ${sid}`);
  if (st.testing) throw new Error(`testing flag found on ${sid}`);
}

fs.writeFileSync(OUT_FILE, JSON.stringify(outStages));
const dt = ((performance.now() - t0) / 1000).toFixed(2);
console.log(`[generate_remix_pool_v11] Done in ${dt}s -> ${OUT_FILE}`);
console.log(`  Total verified stages: ${Object.keys(outStages).length} (remix=${remixCount} [rej=${remixRejected}], procgen=${procgenCount} [rej=${procgenRejected}])`);
console.log(`  Procgen archetypes:`, archCounts);
