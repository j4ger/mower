/**
 * V8 Turbo @aue/sim Vectorized Environment Worker.
 * Speedups & Upgrades over V7:
 *  - GRID_CH = 36 with 4 analytical spatial coverage channels (ch32..35) via obs_encoder_v8.mjs.
 *  - Zero-matchContent 0.01 ms reset: builds all ~200 op defs/meta/range-offsets ONCE at boot on 1 dummy stage,
 *    and caches each stage ONCE with decks:[]. Resets assemble content directly in O(8), falling back to
 *    sorted-deck-key cached matchContent ONLY when a squad includes a deck-wide talent op (e.g. Bagpipe/Skadi).
 *  - Zero per-frame GC storm: persistent per-env opTrackMap / enemyTrackMap / deployedSet (no per-frame new Map()).
 *  - Empty-board forced-NOOP fast-forward: auto-advances up to maxSkip=300 frames in 30-frame chunks ONLY when
 *    deployedCount === 0 && !anyDeployable && minEnemyRemDist > 3 && w.result < 0.
 */
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { pathToFileURL } from 'node:url';
import {
  H_PAD, W_PAD, TILES_PAD, N_SLOTS, GRID_CH, SQUAD_DIM, GLOBAL_DIM,
  N_ENTITIES, ENTITY_DIM, N_EVENTS, EVENT_DIM, DIR_GEOM_DIMS, MAX_FRAMES, ETA,
  F32_OBS_LEN, I16_OBS_LEN, DIR_BIAS_ALL_U8, ENV_META_FLOATS,
  EV_WAVE_SPAWN, EV_AIR_WAVE, EV_ELITE_SPAWN, EV_LEAK, EV_OP_DIED,
  enemyWeightOf, patchBearerBlockZero, patchSingleBearerOp, extractOpStaticAndMeta,
  buildStaticStageGeometry, computeOpReachTableFromOffsets, encodeObservationV8, buildEventBankAndHeatmap,
} from './obs_encoder_v8.mjs';

function arg(name, def) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}

const AUE_DIR = path.resolve(arg('--aue', './aue'));
const STAGES_FILE = path.resolve(arg('--stages', './extracted_stages_v8_merged.json'));
const OPS_FILE = path.resolve(arg('--ops', './ops_v8_200.json'));
const STAGE_LIST = arg('--stage-list', '').split(',').filter(Boolean);
const OP_SPLIT = arg('--op-split', 'train'); // 'train' | 'unseen' | 'all'
const N_ENVS = parseInt(arg('--envs', '12'), 10);
const STEP_FRAMES = parseInt(arg('--step-frames', '30'), 10);
const MAX_SKIP_FRAMES = parseInt(arg('--max-skip-frames', '300'), 10);
const DOMAIN_RAND = parseFloat(arg('--domain-rand', '0.08'));
const RANDOM_SQUAD = arg('--random-squad', '1') === '1';
const SEED_BASE = parseInt(arg('--seed', '1000'), 10);
const BEARER_PATCH = arg('--bearer-patch', '1') === '1';

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const opsMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/operators.js')).href);
const { createWorld, step, deployProblem, fitsTile, DIR, KIND, routes, skills, deck, traits } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;
const { teamTalentsAt } = opsMod;
const DIRS = [DIR.UP, DIR.RIGHT, DIR.DOWN, DIR.LEFT];

const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const activeStages = STAGE_LIST.length ? STAGE_LIST : Object.keys(allStages);
const allOps = JSON.parse(fs.readFileSync(OPS_FILE, 'utf8'));
const OP_POOL = OP_SPLIT === 'unseen'
  ? allOps.filter((o) => o.unseen)
  : OP_SPLIT === 'train'
    ? allOps.filter((o) => !o.unseen)
    : allOps;
const POOL_BY_ID = new Map(OP_POOL.map((o, i) => [o.id, i]));

const customSource = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, ...allStages } };

// Dynamic runtime training config (mutable via set_config!)
let difficultyScale = 1.0;
let enableTry2 = false;
let biasedSquadProb = 0.0;
let visionCoarseProb = 0.0;
let stageWeights = new Float64Array(activeStages.length).fill(1.0);
let stageWeightSum = activeStages.length;

function makeRng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

// =========================================================================
// FAST BOOT STEP 1: Build ALL ~200 op defs, summons, static feats, meta &
// rotated range offsets ONCE on 1 dummy stage (NOT 174 x 200)!
// =========================================================================
const DUMMY_STAGE_ID = activeStages[0];
const opSeat0Keys = new Array(OP_POOL.length);
const opSeat0Defs = new Array(OP_POOL.length);
const opSeat0Summons = new Array(OP_POOL.length); // array of [summonKey, summonDef]
const opStaticGlobal = new Array(OP_POOL.length);
const opMetaGlobal = new Array(OP_POOL.length);
const opHasDeckTalent = new Uint8Array(OP_POOL.length);

{
  // Put each op in its own solo seat so deck talents never cross-contaminate static feats or defs!
  let soloContent = await matchContent({
    level: DUMMY_STAGE_ID, difficulty: 'NORMAL', seed: 42,
    decks: OP_POOL.map(({ id, build }) => [{ id, build }]),
  }, { source: customSource });
  if (BEARER_PATCH) soloContent = patchBearerBlockZero(soloContent);

  // Index summons by summoner key
  const summonsByOwner = new Map();
  for (const [k, def] of Object.entries(soloContent.operators)) {
    if (def && def.summoner) {
      let arr = summonsByOwner.get(def.summoner);
      if (!arr) { arr = []; summonsByOwner.set(def.summoner, arr); }
      arr.push([k, def]);
    }
  }

  for (let pIdx = 0; pIdx < OP_POOL.length; pIdx++) {
    const spec = OP_POOL[pIdx];
    const oldKey = soloContent.decks[pIdx][0]; // `${id}#${pIdx}`
    const seat0Key = `${spec.id}#0`;
    let def = soloContent.operators[oldKey];
    if (BEARER_PATCH) def = patchSingleBearerOp(def);
    opSeat0Keys[pIdx] = seat0Key;
    opSeat0Defs[pIdx] = def;

    const rawSummons = summonsByOwner.get(oldKey) ?? [];
    opSeat0Summons[pIdx] = rawSummons.map(([, sDef]) => {
      const sKey0 = `${sDef.char}#0`;
      return [sKey0, { ...sDef, summoner: seat0Key }];
    });

    const { feats, meta } = extractOpStaticAndMeta(simMod, def, spec.short ?? '', spec.grp ?? 0);
    meta.key = seat0Key;
    opStaticGlobal[pIdx] = feats;
    opMetaGlobal[pIdx] = meta;

    // Detect deck-wide talents (e.g. Bagpipe, Skadi, Nian, Sussurro, Rosa, etc.)
    try {
      const tr = await customSource.training(spec.id);
      const tt = teamTalentsAt(tr, spec.build);
      opHasDeckTalent[pIdx] = (tt.deck && tt.deck.length > 0) ? 1 : 0;
    } catch {
      opHasDeckTalent[pIdx] = 0;
    }
  }
}

// =========================================================================
// FAST BOOT STEP 2: Cache each stage ONCE with decks: [] (<1s for 174 stages!)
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
    reachCache: new Array(OP_POOL.length).fill(null),
    squadContentCache: new Map(), // sorted deck key -> baseContent (ONLY for squads w/ deck talents)
  };
  stageCache.set(stageId, sc);
  return sc;
}

function getOpReach(sc, pIdx) {
  let tbl = sc.reachCache[pIdx];
  if (!tbl) {
    tbl = computeOpReachTableFromOffsets(sc.geom, opMetaGlobal[pIdx]);
    sc.reachCache[pIdx] = tbl;
  }
  return tbl;
}

for (const sid of activeStages) await getStageCache(sid);

// Group indices in OP_POOL (0:Vanguard, 1:Guard, 2:Defender, 3:Sniper, 4:Caster, 5:Medic, 6:Specialist/Supporter)
const grpIndices = [0, 1, 2, 3, 4, 5, 6].map((g) => OP_POOL.map((o, i) => (o.grp === g ? i : -1)).filter((i) => i >= 0));
const rangedPoolIdx = OP_POOL.map((_, i) => (opMetaGlobal[i].isRanged ? i : -1)).filter((i) => i >= 0);
const meleePoolIdx = OP_POOL.map((_, i) => (!opMetaGlobal[i].isRanged ? i : -1)).filter((i) => i >= 0);
const airPoolIdx = OP_POOL.map((_, i) => (opMetaGlobal[i].canHitAir ? i : -1)).filter((i) => i >= 0);
const artsPoolIdx = OP_POOL.map((_, i) => (opStaticGlobal[i][3] > 0.5 ? i : -1)).filter((i) => i >= 0);
const medicPoolIdx = OP_POOL.map((_, i) => (opMetaGlobal[i].isHeal ? i : -1)).filter((i) => i >= 0);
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

function sampleSquadPoolIdx(sc, rng, useRandom, allowBiased) {
  if (!useRandom || OP_POOL.length <= N_SLOTS) {
    // Deterministic balanced 8-op eval squad (1 Van, 2 Guard, 1 Def, 2 Snp, 1 Cast, 1 Med — identical to V7!)
    const chosen = [
      grpIndices[0][0], grpIndices[1][0], grpIndices[1][1], grpIndices[2][0],
      grpIndices[3][0], grpIndices[3][1], grpIndices[4][0], grpIndices[5][0],
    ].filter((x) => x !== undefined);
    for (let i = 0; i < OP_POOL.length && chosen.length < N_SLOTS; i++) {
      if (!chosen.includes(i)) chosen.push(i);
    }
    return { indices: chosen.slice(0, N_SLOTS), isBalanced: true };
  }

  const used = new Set();
  const chosen = [];
  const g = sc.geom;
  const doBiased = allowBiased && biasedSquadProb > 0 && rng() < biasedSquadProb;

  if (doBiased) {
    const mode = rng();
    if (mode < 0.40 && g.nRangedTiles >= 6 && rangedPoolIdx.length >= 6) {
      chosen.push(...pickFrom(airPoolIdx, 4, used, rng));
      chosen.push(...pickFrom(medicPoolIdx, 1, used, rng));
      chosen.push(...pickFrom(rangedPoolIdx, 2, used, rng));
    } else if (mode < 0.70 && g.nMeleeTiles >= 5 && g.airRatio < 0.35 && meleePoolIdx.length >= 5) {
      chosen.push(...pickFrom(grpIndices[0], 1, used, rng));
      chosen.push(...pickFrom(meleePoolIdx, 4, used, rng));
      chosen.push(...pickFrom(artsPoolIdx, 2, used, rng));
    } else {
      chosen.push(...pickFrom(grpIndices[0], 2, used, rng));
      if (g.airRatio > 0.15) chosen.push(...pickFrom(airPoolIdx, 2, used, rng));
      chosen.push(...pickFrom(artsPoolIdx, 2, used, rng));
    }
    const curAir = chosen.filter((i) => opMetaGlobal[i].canHitAir).length;
    if (g.airRatio > 0.15 && curAir < 2) {
      const need = 2 - curAir;
      const addedAir = pickFrom(airPoolIdx, need, used, rng);
      while (chosen.length + addedAir.length > N_SLOTS) {
        const dropIdx = chosen.findIndex((i) => !opMetaGlobal[i].canHitAir);
        if (dropIdx >= 0) chosen.splice(dropIdx, 1);
        else break;
      }
      chosen.push(...addedAir);
    }
    const remPool = (g.nMeleeTiles <= 3 && rangedPoolIdx.length >= N_SLOTS) ? rangedPoolIdx : allPoolIdx;
    if (chosen.length < N_SLOTS) chosen.push(...pickFrom(remPool, N_SLOTS - chosen.length, used, rng));
    if (chosen.length < N_SLOTS) chosen.push(...pickFrom(allPoolIdx, N_SLOTS - chosen.length, used, rng));
    for (let i = chosen.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [chosen[i], chosen[j]] = [chosen[j], chosen[i]];
    }
    return { indices: chosen.slice(0, N_SLOTS), isBalanced: false };
  }

  for (const grp of [0, 1, 2, 3, 4, 5]) chosen.push(...pickFrom(grpIndices[grp], 1, used, rng));
  chosen.push(...pickFrom(allPoolIdx, N_SLOTS - chosen.length, used, rng));
  for (let i = chosen.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [chosen[i], chosen[j]] = [chosen[j], chosen[i]];
  }
  return { indices: chosen.slice(0, N_SLOTS), isBalanced: true };
}

class SingleEnvV8 {
  constructor(seed) {
    this.rng = makeRng(seed);
    this.sc = null;
    this.stageIdx = 0;
    this.content = null;
    this.w = null;
    this.squadPoolIdx = [];
    this.deckKeys = [];
    this.opStaticList = [];
    this.opMetaList = [];
    this.opReachTables = [];
    this.isBalanced = true;
    this.isTry2 = false;
    this.trialInfo = null;
    this.visionCoarse = false;
    this.drEnemies = null;
    this.lastActionFrame = -999;
    this.rawEvents = [];
    // Persistent per-env tracking containers (cleared on reset, ZERO per-frame new Map()!)
    this.lastSpawnBucket = new Set();
    this.opLastDmgFrame = new Map();
    this.opPrevHp = new Map();
    this.opTrackMap = new Map();     // unit.id -> { key, r, c }
    this.enemyTrackMap = new Map();  // unit.id -> { r, c, isFly, defN, resN, weight }
    this.deployedSet = new Set();
    this.seenEnemies = new Set();
    this.opPerf = null;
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

  pickStageIdx() {
    let r = this.rng() * stageWeightSum;
    for (let i = 0; i < activeStages.length; i++) {
      r -= stageWeights[i];
      if (r <= 0) return i;
    }
    return activeStages.length - 1;
  }

  async buildContentForSquad(sc, squadPoolIdx, domainRand, reuseDrEnemies = null) {
    let anyDeckTalent = false;
    for (let i = 0; i < squadPoolIdx.length; i++) {
      if (opHasDeckTalent[squadPoolIdx[i]]) { anyDeckTalent = true; break; }
    }

    const deckKeys = squadPoolIdx.map((i) => opSeat0Keys[i]);
    let baseOperators;
    let baseEnemies = sc.baseContent.enemies;
    let baseObj = sc.baseContent;

    if (!anyDeckTalent) {
      // Zero-matchContent 0.01 ms assembly!
      baseOperators = { ...sc.baseContent.operators };
      for (let i = 0; i < squadPoolIdx.length; i++) {
        const pIdx = squadPoolIdx[i];
        baseOperators[opSeat0Keys[pIdx]] = opSeat0Defs[pIdx];
        const sums = opSeat0Summons[pIdx];
        for (let si = 0; si < sums.length; si++) {
          baseOperators[sums[si][0]] = sums[si][1];
        }
      }
    } else {
      // Fallback to sorted-deck-key cached matchContent ONLY for squads with deck-wide talents!
      const sortedIdx = squadPoolIdx.slice().sort((a, b) => a - b);
      const cacheKey = sortedIdx.join(',');
      let cached = sc.squadContentCache.get(cacheKey);
      if (!cached) {
        cached = await matchContent({
          level: sc.stageId, difficulty: 'NORMAL', seed: 42,
          decks: [sortedIdx.map((i) => ({ id: OP_POOL[i].id, build: OP_POOL[i].build }))],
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
        enemies[ek] = {
          ...ev,
          maxHp: Math.max(1, Math.round((ev.maxHp ?? 100) * sHp)),
          atk: Math.max(1, Math.round((ev.atk ?? 10) * sAtk)),
          def: Math.max(0, Math.round((ev.def ?? 0) * sDef)),
        };
      }
    }

    const content = { ...baseObj, operators: baseOperators, enemies, decks: [deckKeys] };
    return { content, deckKeys, drEnemies: enemies };
  }

  /**
   * True ONLY when the board is completely empty (deployedCount === 0), NO operator is deployable
   * (mask_type == [0,0,0,0], so NOOP is the unique legal action), AND no enemy is within remDist <= 3!
   */
  canFastForwardEmptyBoard() {
    const w = this.w;
    if (w.result >= 0 || this.frame >= MAX_FRAMES) return false;
    const p = w.players[0];
    if (p.deployed.length > 0) return false;

    const g = this.sc.geom;
    // Check if any op in deck is currently deployable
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
      const bTiles = this.opMetaList[k].isRanged ? g.buildableRangedTiles : g.buildableMeleeTiles;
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

    // Stop fast-forward if any visible or hidden enemy approaches within remDist <= 3!
    for (let ui = 0; ui < w.units.length; ui++) {
      const u = w.units[ui];
      if (u.kind !== KIND.ENEMY) continue;
      const remD = Math.max(0, routes.pathDistance(this.content, u) ?? 99);
      if (remD <= 3.0) return false;
    }
    return true;
  }

  /** Advance up to nFrames using persistent Maps (zero per-frame Map/Object GC!). */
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
          } else {
            tr.r = rr; tr.c = cc;
          }
          const prevHp = this.opPrevHp.get(u.id);
          if (prevHp !== undefined && u.hp < prevHp - 1e-3) this.opLastDmgFrame.set(u.id, this.frame);
          this.opPrevHp.set(u.id, u.hp);
        }
      }

      const evs = step(w, this.content, s === 0 ? firstCmds : []);
      this.frame++;
      steppedFrames++;

      const unitsAfter = w.units;
      for (let ui = 0; ui < unitsAfter.length; ui++) {
        const u = unitsAfter[ui];
        if (u.kind === KIND.ENEMY && !this.seenEnemies.has(u.id)) {
          this.seenEnemies.add(u.id);
          this.spawned++;
          const eDef = this.content.enemies[u.key];
          const ew = enemyWeightOf(eDef);
          const rIdx = Math.max(0, Math.min(g.routeInitDist.length - 1, u.route ?? 0));
          this.unspawnedPot = Math.max(0, this.unspawnedPot - ew * Math.pow(ETA, g.routeInitDist[rIdx] ?? 10));

          const rr = Math.max(0, Math.min(g.H - 1, Math.round(u.y)));
          const cc = Math.max(0, Math.min(g.W - 1, Math.round(u.x)));
          const isFly = u.base?.motion === 'FLY' ? 1 : 0;
          const defN = (eDef?.def ?? 0) / 1000.0;
          const resN = (eDef?.res ?? 0) / 100.0;

          // Cache goal-tile metadata ONCE on enemy spawn (zero per-frame allocations!)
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
        if (ev.type === 'death') {
          const opInfo = this.opTrackMap.get(ev.id);
          if (opInfo) {
            opDiedStep++;
            this.opTrackMap.delete(ev.id);
            this.opPrevHp.delete(ev.id);
            const sIdx = this.deckKeys.indexOf(opInfo.key);
            if (sIdx >= 0 && this.opPerf?.[sIdx]) this.opPerf[sIdx].died = 1;
            this.rawEvents.push({
              type: EV_OP_DIED, tSec: this.frame / 30.0, r: opInfo.r, c: opInfo.c,
              isFly: 0, defN: 0, resN: 0, weight: 2.0,
            });
          } else {
            this.kills++;
            this.enemyTrackMap.delete(ev.id);
          }
        } else if (ev.type === 'goal') {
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
    return { opDiedStep, steppedFrames, goalEventsRecorded };
  }

  async reset(domainRand = true, forceStageId = null, recordReplay = false, spec = null) {
    let sid = spec?.stage_id ?? forceStageId;
    if (sid && stageCache.has(sid)) {
      this.stageIdx = Math.max(0, activeStages.indexOf(sid));
    } else {
      this.stageIdx = this.pickStageIdx();
      sid = activeStages[this.stageIdx];
    }
    this.sc = stageCache.get(sid);

    if (spec?.seed != null) this.rng = makeRng(spec.seed);

    if (spec?.squad_ids && spec.squad_ids.length > 0) {
      this.squadPoolIdx = spec.squad_ids.map((id) => POOL_BY_ID.get(id)).filter((i) => i !== undefined).slice(0, N_SLOTS);
      this.isBalanced = false;
    } else if (spec?.keep_squad && this.squadPoolIdx.length > 0) {
      // Keep Try-1 squad for Try-2!
    } else {
      const sq = sampleSquadPoolIdx(this.sc, this.rng, RANDOM_SQUAD && domainRand, domainRand);
      this.squadPoolIdx = sq.indices;
      this.isBalanced = sq.isBalanced;
    }

    const useDr = spec?.domain_rand !== undefined ? spec.domain_rand : domainRand;
    const reuseDr = spec?.reuse_dr ? this.drEnemies : null;

    const built = await this.buildContentForSquad(this.sc, this.squadPoolIdx, useDr, reuseDr);
    this.content = built.content;
    this.deckKeys = built.deckKeys;
    this.drEnemies = built.drEnemies;
    this.opStaticList = this.squadPoolIdx.map((i) => opStaticGlobal[i]);
    this.opMetaList = this.squadPoolIdx.map((i) => opMetaGlobal[i]);
    this.opReachTables = this.squadPoolIdx.map((i) => getOpReach(this.sc, i));

    this.isTry2 = !!(spec?.is_try2);
    this.trialInfo = spec?.trial_info ?? null;
    this.visionCoarse = !!(useDr && visionCoarseProb > 0 && this.rng() < visionCoarseProb);
    if (spec?.vision_coarse !== undefined) this.visionCoarse = !!spec.vision_coarse;

    this.w = createWorld(this.content, { seed: (this.rng() * 0x7fffffff) | 0, players: 1 });
    this.seenEnemies.clear();
    this.rawEvents.length = 0;
    this.lastSpawnBucket.clear();
    this.opLastDmgFrame.clear();
    this.opPrevHp.clear();
    this.opTrackMap.clear();
    this.enemyTrackMap.clear();
    this.opPerf = this.deckKeys.map(() => ({ deployedFrames: 0, affordableUnusedFrames: 0, died: 0, dmgShare: 0 }));
    this.unspawnedPot = this.sc.geom.totalInitPot;
    this.kills = 0; this.leaks = 0; this.spawned = 0; this.frame = 0;
    this.deploys = 0; this.skillOnCasts = 0; this.skillOffCasts = 0; this.retreats = 0;
    this.epRet = 0;
    this.lastActionFrame = -999;
    this.recordReplay = recordReplay;
    this.replayFrames = [];
    if (recordReplay) this.pushReplayFrame();

    // Empty-board forced-NOOP fast-forward right after reset (skip initial dead-DP frames!)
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

  buildCurrentTrialSummary(applyClockJitter = false) {
    const maxLife = this.content.level.options.maxLifePoint ?? 3;
    const tEndSec = this.frame / 30.0;
    const kr = this.kills / Math.max(1, this.sc.geom.totalEnemies);
    const leaksNorm = this.leaks / Math.max(1, maxLife);
    let evs = this.rawEvents;
    if (applyClockJitter) {
      const rate = 0.92 + this.rng() * 0.16;
      const shift = (this.rng() * 2 - 1) * 6.0;
      evs = evs.map((ev) => ({ ...ev, tSec: Math.max(0, ev.tSec * rate + shift) }));
    }
    const { evFeats, evTiles, failHeatmap } = buildEventBankAndHeatmap(evs, this.sc.geom, {
      tEndSec, airRatio: this.sc.geom.airRatio, highDefRatio: this.sc.geom.highDefRatio, leaksNorm, killsRatio: kr,
    });
    return {
      trialIdx: 1,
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

    const cooldownOk = !this.visionCoarse || (this.frame - this.lastActionFrame >= 15);
    const k = Math.max(0, Math.min(this.deckKeys.length - 1, slot));
    const key = this.deckKeys[k];
    const opM = this.opMetaList[k];

    if (cooldownOk && a5 === 1 && key) {
      const row = (tilePad / W_PAD) | 0, col = tilePad % W_PAD;
      const cmd = { type: 'deploy', op: key, row, col, dir: DIRS[dirIdx] ?? DIR.RIGHT };
      if (row < g.H && col < g.W && deployProblem(w, this.content, 0, cmd) === null) {
        cmds.push([0, cmd]); acted = true; this.deploys++; this.lastActionFrame = this.frame;
      }
    } else if (cooldownOk && (a5 === 2 || a5 === 3) && key) {
      let u = null;
      for (let ui = 0; ui < w.units.length; ui++) {
        const x = w.units[ui];
        if (x.kind === KIND.OPERATOR && x.key === key) { u = x; break; }
      }
      if (u && u.skill) {
        if (a5 === 2 && (skills?.canStart ? skills.canStart(this.content, u, 'MANUAL') : (opM.isManual && !u.skill.active && u.skill.sp >= (u.skill.cost ?? opM.skillCost)))) {
          cmds.push([0, { type: 'skill', unit: u.id }]); acted = true; this.skillOnCasts++; this.lastActionFrame = this.frame;
        } else if (a5 === 3 && (skills?.canClose ? skills.canClose(this.content, u) : (opM.canStop && u.skill.active))) {
          cmds.push([0, { type: 'skill', unit: u.id }]); acted = true; this.skillOffCasts++; this.lastActionFrame = this.frame;
        }
      }
    } else if (cooldownOk && a5 === 4 && key) {
      let u = null;
      for (let ui = 0; ui < w.units.length; ui++) {
        const x = w.units[ui];
        if (x.kind === KIND.OPERATOR && x.key === key) { u = x; break; }
      }
      if (u) {
        cmds.push([0, { type: 'retreat', unit: u.id }]); acted = true; this.retreats++; this.lastActionFrame = this.frame;
        const hpR = u.hp / Math.max(1, u.maxHp);
        const lastDmg = this.opLastDmgFrame.get(u.id) ?? -999;
        const isEmergency = (hpR < 0.30) && (this.frame - lastDmg <= 90);
        if (isEmergency) retreatPen = 0.0;
        else retreatPen = this.opStaticList[k][6] > 0.5 ? 0.04 : 0.15;
        this.opTrackMap.delete(u.id);
        this.opPrevHp.delete(u.id);
      }
    }

    const lifeBefore = p.life;
    const r0 = this.advanceFrames(STEP_FRAMES, cmds);
    let opDiedStep = r0.opDiedStep;
    let steppedFrames = r0.steppedFrames;
    let goalEventsRecorded = r0.goalEventsRecorded;
    if (this.recordReplay) this.pushReplayFrame();

    // Empty-board forced-NOOP fast-forward (only when deployedCount === 0 && !anyDeployable && minEnemyRemDist > 3!)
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

    // Track per-slot deployment / could_afford_but_unused stats (zero allocation via persistent Set!)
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
    let reward = (done ? 0.0 : GAMMA_PBRS * nextPotential) - this.prevPotential;
    if (done && !win) reward = nextPotential - this.prevPotential;
    if (leaksStep > 0 && reward > 0) reward = 0.0;
    this.prevPotential = nextPotential;

    reward -= (6.0 / Math.max(3, maxLife)) * leaksStep;
    reward -= 0.40 * opDiedStep;
    reward -= retreatPen;
    if (acted) reward -= 0.004;
    if (done) reward += win ? (threeStar ? 8.0 : 4.0) : -4.0;
    this.epRet += reward;

    const meta = [
      reward, done ? 1 : 0, win ? 1 : 0, threeStar ? 1 : 0, kr, this.leaks,
      this.skillOnCasts, opDiedStep > 0 ? 1 : 0, leaksStep > 0 ? 1 : 0,
      this.stageIdx, this.isTry2 ? 1 : 0, this.isBalanced ? 1 : 0,
      this.epRet, this.trialInfo ? 1 : 0,
    ];

    if (done && autoReset) {
      if (resetSpec) {
        await this.reset(domainRand, forceStageId, recordReplay, resetSpec);
      } else if (enableTry2 && !this.isTry2 && !threeStar && kr >= 0.20) {
        const tInfo = this.buildCurrentTrialSummary(visionCoarseProb > 0);
        await this.reset(domainRand, this.sc.stageId, recordReplay, {
          stage_id: this.sc.stageId, keep_squad: true, reuse_dr: true, is_try2: true, trial_info: tInfo,
        });
      } else {
        await this.reset(domainRand, forceStageId, recordReplay, null);
      }
    }
    return meta;
  }

  writeInto(f32Out, f32Off, i16Out, i16Off, dirU8Out, dirU8Off, meta) {
    encodeObservationV8({
      simMod, w: this.w, content: this.content, geom: this.sc.geom,
      deckKeys: this.deckKeys, opStaticFeatsList: this.opStaticList, opMetaList: this.opMetaList,
      opReachTables: this.opReachTables,
      kills: this.kills, leaks: this.leaks, spawned: this.spawned, frame: this.frame,
      trialInfo: this.trialInfo, visionCoarse: this.visionCoarse, rng: this.rng,
      f32Out, f32Off, i16Out, i16Off, dirU8Out, dirU8Off, onlySlot: -1,
    });
    for (let j = 0; j < ENV_META_FLOATS; j++) f32Out[f32Off + F32_OBS_LEN + j] = meta ? meta[j] : 0.0;
  }
}

const envs = Array.from({ length: N_ENVS }, (_, i) => new SingleEnvV8(SEED_BASE + i * 7919));
for (let i = 0; i < N_ENVS; i++) await envs[i].reset(true, null, false, null);

// Pre-allocated binary response buffer (66.4 KB per env, 4-byte aligned!)
const F32_PER_ENV = F32_OBS_LEN + ENV_META_FLOATS;
const BYTES_PER_ENV = F32_PER_ENV * 4 + I16_OBS_LEN * 2 + DIR_BIAS_ALL_U8;
const OUT_BUF = Buffer.allocUnsafe(4 + N_ENVS * BYTES_PER_ENV);
// Pre-allocate TypedArray views ONCE per env slot!
const F32_VIEWS = Array.from({ length: N_ENVS }, (_, i) =>
  new Float32Array(OUT_BUF.buffer, OUT_BUF.byteOffset + 4 + i * BYTES_PER_ENV, F32_PER_ENV));
const I16_VIEWS = Array.from({ length: N_ENVS }, (_, i) =>
  new Int16Array(OUT_BUF.buffer, OUT_BUF.byteOffset + 4 + i * BYTES_PER_ENV + F32_PER_ENV * 4, I16_OBS_LEN));
const U8_VIEWS = Array.from({ length: N_ENVS }, (_, i) =>
  new Uint8Array(OUT_BUF.buffer, OUT_BUF.byteOffset + 4 + i * BYTES_PER_ENV + F32_PER_ENV * 4 + I16_OBS_LEN * 2, DIR_BIAS_ALL_U8));

function sendBatch(metas) {
  OUT_BUF.writeUInt32LE(N_ENVS * BYTES_PER_ENV, 0);
  for (let i = 0; i < N_ENVS; i++) {
    envs[i].writeInto(F32_VIEWS[i], 0, I16_VIEWS[i], 0, U8_VIEWS[i], 0, metas ? metas[i] : null);
  }
  process.stdout.write(OUT_BUF);
}

process.stdout.write(JSON.stringify({
  ready: true, n_envs: N_ENVS, grid_ch: GRID_CH, f32_obs_len: F32_OBS_LEN, f32_per_env: F32_PER_ENV,
  i16_obs_len: I16_OBS_LEN, dir_bias_u8_len: DIR_BIAS_ALL_U8, bytes_per_env: BYTES_PER_ENV,
  num_stages: activeStages.length, num_ops: OP_POOL.length,
}) + '\n');

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
let lineChain = Promise.resolve();
rl.on('line', (line) => {
  lineChain = lineChain.then(() => handleLine(line)).catch((err) => {
    console.error('[sim_worker_v8] fatal error:', err);
    process.exit(1);
  });
});

async function handleLine(line) {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.cmd === 'reset') {
    const specs = msg.specs ?? null;
    for (let i = 0; i < N_ENVS; i++) {
      await envs[i].reset(msg.domain_rand ?? true, msg.stage_id ?? null, msg.record_replay ?? false, specs ? specs[i] : null);
    }
    sendBatch(null);
  } else if (msg.cmd === 'reset_slots') {
    const specs = msg.specs ?? [];
    for (let i = 0; i < N_ENVS; i++) {
      if (specs[i] != null) {
        await envs[i].reset(msg.domain_rand ?? true, msg.stage_id ?? null, msg.record_replay ?? false, specs[i]);
      }
    }
    sendBatch(null);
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
    sendBatch(metas);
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
    if (msg.biased_squad_prob !== undefined) biasedSquadProb = Math.max(0, Math.min(1, Number(msg.biased_squad_prob)));
    if (msg.vision_coarse_prob !== undefined) visionCoarseProb = Math.max(0, Math.min(1, Number(msg.vision_coarse_prob)));
    process.stdout.write('{"ok":true}\n');
  } else if (msg.cmd === 'get_trial_report') {
    const i = msg.env_idx ?? 0;
    const e = envs[i];
    const tInfo = e.buildCurrentTrialSummary(false);
    const totalF = Math.max(1, e.frame);
    const perf = e.deckKeys.map((dk, si) => ({
      id: OP_POOL[e.squadPoolIdx[si]]?.id ?? dk,
      deployed_ratio: e.opPerf[si].deployedFrames / totalF,
      could_afford_unused: e.opPerf[si].affordableUnusedFrames >= 300 ? 1.0 : (e.opPerf[si].affordableUnusedFrames / 300.0),
      died: e.opPerf[si].died,
    }));
    process.stdout.write(JSON.stringify({
      stage_id: e.sc.stageId,
      stage_preview: Array.from(e.sc.geom.stagePreview),
      trial_info: {
        ...tInfo,
        prevFailHeatmap: Array.from(tInfo.prevFailHeatmap),
        evFeats: Array.from(tInfo.evFeats),
        evTiles: Array.from(tInfo.evTiles),
      },
      op_perf: perf,
    }) + '\n');
  } else if (msg.cmd === 'get_stage_draft_context') {
    const sid = msg.stage_id;
    const sc = stageCache.get(sid) ?? await getStageCache(sid);
    const grid0 = new Float32Array(GRID_CH * TILES_PAD);
    grid0.set(sc.geom.staticCh0_6, 0);
    grid0.set(sc.geom.isHighland, 26 * TILES_PAD);
    grid0.set(sc.geom.isStartFly, 27 * TILES_PAD);
    grid0.set(sc.geom.airPathMask, 28 * TILES_PAD);
    process.stdout.write(JSON.stringify({
      stage_id: sid,
      stage_preview: Array.from(sc.geom.stagePreview),
      grid0: Array.from(grid0),
      ops: OP_POOL.map((o, i) => ({ id: o.id, feats: Array.from(opStaticGlobal[i]) })),
    }) + '\n');
  } else if (msg.cmd === 'extract_op_feats') {
    const reqSpecs = msg.specs ?? [];
    const sid = activeStages[0];
    const out = {};
    for (const sp of reqSpecs) {
      try {
        const mc = await matchContent({ level: sid, difficulty: 'NORMAL', seed: 42, decks: [[sp]] }, { source: customSource });
        const key = mc.decks[0][0];
        const { feats } = extractOpStaticAndMeta(simMod, mc.operators[key], '', 0);
        out[sp.id] = Array.from(feats);
      } catch {}
    }
    process.stdout.write(JSON.stringify({ feats: out }) + '\n');
  } else if (msg.cmd === 'get_replay') {
    const e = envs[msg.env_idx ?? 0];
    process.stdout.write(JSON.stringify({
      stage: e.sc.stageId, code: e.sc.code, rows: e.sc.geom.H, cols: e.sc.geom.W, tiles: e.sc.geom.tileGrid,
      result: e.w.result, life: e.w.players[0].life, maxLife: e.content.level.options.maxLifePoint ?? 3,
      kills: e.kills, totalEnemies: e.sc.geom.totalEnemies,
      deploys: e.deploys, skillOnCasts: e.skillOnCasts, skillOffCasts: e.skillOffCasts, retreats: e.retreats,
      frames: e.replayFrames,
    }) + '\n');
  } else if (msg.cmd === 'close') {
    process.exit(0);
  }
}
