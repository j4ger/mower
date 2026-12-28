// V4 Benchmark Worker: 42 Official Stages + 32 Operators (24 Train / 8 Unseen) + PLR Stage Weights + 6-dim Range-Aware Geometry.
import fs from 'node:fs';
import readline from 'node:readline';
import { pathToFileURL } from 'node:url';
import path from 'node:path';

function arg(name, dflt) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : dflt;
}

const AUE_DIR = path.resolve(arg('--aue', './aue'));
const STAGES_FILE = path.resolve(arg('--stages', './extracted_stages_42.json'));
const OPS_FILE = path.resolve(arg('--ops', './ops_32_verified.json'));
const STAGE_LIST = arg('--stage-list', '').split(',').filter(Boolean);
const OP_SPLIT = arg('--op-split', 'train'); // 'train' (24 ops) | 'unseen' (8 ops) | 'all' (32 ops)
const N_ENVS = parseInt(arg('--envs', '4'), 10);
const STEP_FRAMES = parseInt(arg('--step-frames', '30'), 10);
const MAX_FRAMES = parseInt(arg('--max-frames', '9000'), 10);
const DOMAIN_RAND = parseFloat(arg('--domain-rand', '0.08'));
const RANDOM_SQUAD = arg('--random-squad', '1') === '1';
const SEED_BASE = parseInt(arg('--seed', '1000'), 10);

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const { createWorld, step, deployProblem, placedReach, DIR, KIND } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;

const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const activeStages = STAGE_LIST.length ? STAGE_LIST : Object.keys(allStages);
const allOps = JSON.parse(fs.readFileSync(OPS_FILE, 'utf8'));
const OP_POOL = OP_SPLIT === 'unseen'
  ? allOps.filter((o) => o.unseen)
  : OP_SPLIT === 'train'
    ? allOps.filter((o) => !o.unseen)
    : allOps;

const customSource = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, ...allStages } };

const H_PAD = 10;
const W_PAD = 14;
const TILES_PAD = H_PAD * W_PAD; // 140
const N_SLOTS = 8;
const DIRS = [DIR.UP, DIR.RIGHT, DIR.DOWN, DIR.LEFT];
const ETA = 0.92;
const GAMMA_PBRS = 0.995;

const enemyWeightOf = (eDef) => {
  if (!eDef) return 1.0;
  if (eDef.levelType === 'BOSS') return 5.0;
  if (eDef.levelType === 'ELITE') return 2.5;
  return 1.0;
};

// Precompile active stages with OP_POOL
const stageCache = new Map();
for (const stageId of activeStages) {
  const fullContent = await matchContent({
    level: stageId,
    difficulty: 'NORMAL',
    seed: 42,
    decks: [OP_POOL.map(({ id, build }) => ({ id, build }))],
  }, { source: customSource });

  const H = fullContent.level.height;
  const W = fullContent.level.width;
  const routePoints = [];
  const routeCumRem = [];
  const pathTileMask = new Float32Array(TILES_PAD);
  const goalTiles = [];

  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (fullContent.level.tiles[r][c].key === 'tile_end') goalTiles.push([r, c]);
    }
  }
  for (const rt of fullContent.level.routes) {
    const pts = [{ x: rt.start.col, y: rt.start.row }];
    for (const cp of rt.checkpoints ?? []) {
      if (cp.type === 'MOVE' || cp.type === 'APPEAR_AT_POS') pts.push({ x: cp.col, y: cp.row });
    }
    pts.push({ x: rt.end.col, y: rt.end.row });
    routePoints.push(pts);
    const rem = new Array(pts.length).fill(0);
    for (let i = pts.length - 2; i >= 0; i--) {
      const dx = pts[i + 1].x - pts[i].x, dy = pts[i + 1].y - pts[i].y;
      const segLen = Math.hypot(dx, dy);
      rem[i] = rem[i + 1] + segLen;
      const steps = Math.max(1, Math.ceil(segLen * 3));
      for (let s = 0; s <= steps; s++) {
        const rx = Math.round(pts[i].x + (dx * s) / steps);
        const ry = Math.round(pts[i].y + (dy * s) / steps);
        if (ry >= 0 && ry < H && rx >= 0 && rx < W) pathTileMask[ry * W_PAD + rx] = 1.0;
      }
    }
    routeCumRem.push(rem);
  }

  const distField = new Float32Array(TILES_PAD);
  let maxDist = 1;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const d = goalTiles.length ? Math.min(...goalTiles.map(([gr, gc]) => Math.abs(r - gr) + Math.abs(c - gc))) : 0;
      distField[r * W_PAD + c] = d;
      if (d > maxDist) maxDist = d;
    }
  }
  for (let i = 0; i < TILES_PAD; i++) distField[i] /= maxDist;

  const staticTerrain = new Float32Array(7 * TILES_PAD);
  const tileGrid = [];
  for (let r = 0; r < H; r++) {
    const rowArr = [];
    for (let c = 0; c < W; c++) {
      const pIdx = r * W_PAD + c;
      const t = fullContent.level.tiles[r][c];
      rowArr.push({ k: t.key, b: t.buildable, h: t.height });
      staticTerrain[0 * TILES_PAD + pIdx] = 1.0;
      staticTerrain[1 * TILES_PAD + pIdx] = (t.buildable === 'MELEE' || t.buildable === 'ALL') ? 1 : 0;
      staticTerrain[2 * TILES_PAD + pIdx] = (t.buildable === 'RANGED' || t.buildable === 'ALL') ? 1 : 0;
      staticTerrain[3 * TILES_PAD + pIdx] = t.key === 'tile_start' ? 1 : 0;
      staticTerrain[4 * TILES_PAD + pIdx] = t.key === 'tile_end' ? 1 : 0;
      staticTerrain[5 * TILES_PAD + pIdx] = pathTileMask[pIdx];
      staticTerrain[6 * TILES_PAD + pIdx] = distField[pIdx];
    }
    tileGrid.push(rowArr);
  }

  let totalPoolWeight = 0, totalEnemies = 0, totalInitPot = 0;
  for (const wave of fullContent.level.waves) {
    for (const frag of wave.fragments) {
      for (const act of frag.actions) {
        if (act.type !== 'SPAWN') continue;
        const cnt = act.count ?? 1;
        const w = enemyWeightOf(fullContent.enemies[act.key]);
        const rIdx = Math.max(0, Math.min(routeCumRem.length - 1, act.route ?? 0));
        const sd = routeCumRem[rIdx]?.[0] ?? 10;
        totalEnemies += cnt;
        totalPoolWeight += cnt * w;
        totalInitPot += cnt * w * Math.pow(ETA, sd);
      }
    }
  }

  const allDeckKeys = fullContent.decks[0];
  const staticOpFeats = new Float32Array(OP_POOL.length * 14);
  const reachByPoolIdx = new Array(OP_POOL.length).fill(null);
  const opMeta = [];

  for (let pIdx = 0; pIdx < OP_POOL.length; pIdx++) {
    const key = allDeckKeys[pIdx];
    const op = fullContent.operators[key];
    const prof = op.profession;
    const isHeal = prof === 'MEDIC' ? 1 : 0;
    const isManual = op.skill?.type === 'MANUAL' ? 1 : 0;
    const canStop = op.skill?.stoppable ? 1 : 0;
    const isAmmo = op.skill?.ammo ? 1 : 0;
    const skillCost = Math.max(1, op.skill?.cost ?? 1);
    const maxAmmo = op.skill?.bb?.ammo ?? op.skill?.bb?.times ?? 1;
    opMeta.push({ key, short: OP_POOL[pIdx].short, grp: OP_POOL[pIdx].grp, isHeal, isManual, canStop, isAmmo, skillCost, maxAmmo, cost: op.cost ?? 10 });

    const base = pIdx * 14;
    staticOpFeats[base + 0] = (op.cost ?? 10) / 35.0;
    staticOpFeats[base + 1] = op.position === 'MELEE' ? 1 : 0;
    staticOpFeats[base + 2] = op.position === 'RANGED' ? 1 : 0;
    staticOpFeats[base + 3] = (prof === 'CASTER' || prof === 'SUPPORT') ? 1 : 0;
    staticOpFeats[base + 4] = isHeal;
    staticOpFeats[base + 5] = prof === 'PIONEER' ? 1 : 0;
    staticOpFeats[base + 6] = (op.respawnTime ?? 70) <= 25 ? 1 : 0;
    staticOpFeats[base + 7] = (op.blockCnt ?? 1) / 3.0;
    staticOpFeats[base + 8] = (op.atk ?? 400) / 1000.0;
    staticOpFeats[base + 9] = (op.def ?? 200) / 1000.0;
    staticOpFeats[base + 10] = (op.res ?? 0) / 50.0;
    staticOpFeats[base + 11] = Math.min(1.5, (op.range?.length ?? 1) / 12.0);
    staticOpFeats[base + 12] = isManual;
    staticOpFeats[base + 13] = canStop;
  }

  stageCache.set(stageId, {
    stageId, code: fullContent.level.code, fullContent, H, W, tileGrid,
    routePoints, routeCumRem, pathTileMask, staticTerrain, totalPoolWeight, totalEnemies, totalInitPot,
    staticOpFeats, reachByPoolIdx, opMeta,
  });
}

// Lazy per-(stage, op) reach table cache so 148 stages x 51 ops boots in ~1s instead of 25s!
function getOpReach(sc, pIdx) {
  let perTile = sc.reachByPoolIdx[pIdx];
  if (perTile) return perTile;
  const key = sc.opMeta[pIdx].key;
  const { H, W, fullContent, pathTileMask } = sc;
  perTile = new Array(TILES_PAD).fill(null);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const padIdx = r * W_PAD + c;
      const perDir = new Array(4);
      for (let d = 0; d < 4; d++) {
        const res = placedReach(fullContent, key, r, c, DIRS[d]);
        const padKeys = [];
        let pathCov = 0;
        for (const rawKey of res.keys) {
          const rr = Math.floor(rawKey / W), cc = rawKey % W;
          if (rr >= 0 && rr < H && cc >= 0 && cc < W) {
            const pk = rr * W_PAD + cc;
            padKeys.push(pk);
            pathCov += pathTileMask[pk];
          }
        }
        perDir[d] = { keys: Int16Array.from(padKeys), heal: !!res.heal, pathCov: pathCov / 8.0 };
      }
      perTile[padIdx] = perDir;
    }
  }
  sc.reachByPoolIdx[pIdx] = perTile;
  return perTile;
}

function makeRng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

// Group indices by role for balanced random 8-op squad sampling
const grpBuckets = [[], [], [], [], [], [], []];
OP_POOL.forEach((o, i) => grpBuckets[o.grp]?.push(i));

function sampleSquadIndices(rng, randomize) {
  if (OP_POOL.length <= N_SLOTS) {
    const arr = OP_POOL.map((_, i) => i);
    if (randomize) {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
      }
    }
    return arr;
  }
  if (!randomize) {
    // Deterministic balanced 8-op eval squad from current pool
    const picks = [
      grpBuckets[0][0], grpBuckets[1][0], grpBuckets[1][1], grpBuckets[2][0],
      grpBuckets[3][0], grpBuckets[3][1], grpBuckets[4][0], grpBuckets[5][0],
    ].filter((x) => x !== undefined);
    for (let i = 0; picks.length < N_SLOTS && i < OP_POOL.length; i++) {
      if (!picks.includes(i)) picks.push(i);
    }
    return picks.slice(0, N_SLOTS);
  }
  const pickOne = (arr) => arr.length ? arr[Math.floor(rng() * arr.length)] : null;
  const chosen = new Set();
  for (const g of [0, 1, 2, 3, 4, 5]) { // 1 Vanguard, 1 Guard, 1 Defender, 1 Sniper, 1 Caster, 1 Medic
    const x = pickOne(grpBuckets[g]);
    if (x !== null) chosen.add(x);
  }
  const rest = [];
  for (let i = 0; i < OP_POOL.length; i++) if (!chosen.has(i)) rest.push(i);
  for (let i = rest.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [rest[i], rest[j]] = [rest[j], rest[i]];
  }
  while (chosen.size < N_SLOTS && rest.length) chosen.add(rest.pop());
  const arr = [...chosen];
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

// Dynamic PLR sampling weights & Progressive Difficulty Curriculum scale
let stageProbs = new Float32Array(activeStages.length).fill(1.0 / activeStages.length);
let difficultyScale = 1.0;

function sampleStageIdx(rng) {
  const u = rng();
  let acc = 0;
  for (let i = 0; i < stageProbs.length; i++) {
    acc += stageProbs[i];
    if (u <= acc) return i;
  }
  return stageProbs.length - 1;
}

// Packet layout (upgraded with 6-dim dir_geom!)
const GRID_CH = 26;
const SQUAD_DIM = 24;
const GLOBAL_DIM = 12;
const DIR_GEOM_DIMS = 6; // pathCov, groundFoes, airFoes, maxDef, maxRes, injuredAllies
const DIR_BIAS_SIZE = N_SLOTS * TILES_PAD * 4 * DIR_GEOM_DIMS;
const MASK_TYPE_SIZE = 4;
const MASK_SLOT_SIZE = 4 * N_SLOTS;
const MASK_TILE_SIZE = N_SLOTS * TILES_PAD;
const META_SIZE = 10;

const PACKET_FLOATS =
  GRID_CH * TILES_PAD +
  N_SLOTS * SQUAD_DIM +
  GLOBAL_DIM +
  DIR_BIAS_SIZE +
  MASK_TYPE_SIZE +
  MASK_SLOT_SIZE +
  MASK_TILE_SIZE +
  META_SIZE;

class BenchEnvV4 {
  constructor(envIdx) {
    this.envIdx = envIdx;
    this.epCount = 0;
    this.rng = makeRng(SEED_BASE + envIdx * 9973);
    this.reset(true, null);
  }

  reset(useRand = true, forceStageId = null) {
    this.epCount++;
    const sIdx = forceStageId
      ? Math.max(0, activeStages.indexOf(forceStageId))
      : sampleStageIdx(this.rng);
    this.stageIdx = sIdx;
    this.sc = stageCache.get(activeStages[sIdx]);
    this.squadPoolIdx = sampleSquadIndices(this.rng, RANDOM_SQUAD && useRand);
    this.deckKeys = this.squadPoolIdx.map((pi) => this.sc.opMeta[pi].key);

    let enemies = this.sc.fullContent.enemies;
    if (useRand && (DOMAIN_RAND > 0 || Math.abs(difficultyScale - 1.0) > 1e-4)) {
      enemies = {};
      for (const [k, e] of Object.entries(this.sc.fullContent.enemies)) {
        const hm = difficultyScale * (1.0 + (this.rng() * 2 - 1) * DOMAIN_RAND);
        const am = difficultyScale * (1.0 + (this.rng() * 2 - 1) * DOMAIN_RAND);
        enemies[k] = { ...e, maxHp: Math.max(50, Math.round(e.maxHp * hm)), atk: Math.max(10, Math.round(e.atk * am)) };
      }
    }
    this.content = { ...this.sc.fullContent, enemies, decks: [this.deckKeys] };
    const seed = ((SEED_BASE + this.envIdx * 100003 + this.epCount * 7919) >>> 0);
    this.w = createWorld(this.content, { seed, players: 1 });
    this.frame = 0;
    this.kills = 0;
    this.leaks = 0;
    this.opDeaths = 0;
    this.deploys = 0;
    this.skillOnCasts = 0;
    this.skillOffCasts = 0;
    this.retreats = 0;
    this.spawnedCount = 0;
    this.unspawnedPotential = this.sc.totalInitPot;
    this.seenEnemyIds = new Set();
    this.prevPotential = this.computePotential();
    this.replayFrames = null;
  }

  enemyRemDist(e) {
    const rIdx = Math.max(0, Math.min(this.sc.routePoints.length - 1, e.route ?? 0));
    const pts = this.sc.routePoints[rIdx];
    const rem = this.sc.routeCumRem[rIdx];
    if (!pts || pts.length < 2) return 0;
    const tIdx = Math.max(1, Math.min(pts.length - 1, (e.leg ?? 0) + 1));
    return Math.min(rem[0], Math.hypot(pts[tIdx].x - e.x, pts[tIdx].y - e.y) + rem[tIdx]);
  }

  computePotential() {
    let active = 0;
    for (const u of this.w.units) {
      if (u.kind !== KIND.ENEMY) continue;
      const w = enemyWeightOf(this.content.enemies[u.key]);
      const hpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
      active += w * hpR * Math.pow(ETA, this.enemyRemDist(u));
    }
    return -10.0 * ((this.unspawnedPotential + active) / Math.max(1e-6, this.sc.totalPoolWeight));
  }

  stepAction(act5, slot, tilePad, dir, recordReplay = false) {
    let acted = 0;
    let retreatPen = 0;
    const cmds = [];
    if (act5 === 1 && slot >= 0 && slot < N_SLOTS && tilePad >= 0 && tilePad < TILES_PAD) {
      const row = Math.floor(tilePad / W_PAD), col = tilePad % W_PAD;
      if (row < this.sc.H && col < this.sc.W) {
        const cmd = { type: 'deploy', op: this.deckKeys[slot], row, col, dir: DIRS[dir & 3] };
        if (deployProblem(this.w, this.content, 0, cmd) === null) { cmds.push([0, cmd]); acted = 1; this.deploys++; }
      }
    } else if (act5 === 2 && slot >= 0 && slot < N_SLOTS) {
      const key = this.deckKeys[slot];
      const u = this.w.units.find((x) => x.kind === KIND.OPERATOR && x.key === key);
      const meta = this.sc.opMeta[this.squadPoolIdx[slot]];
      if (u && u.skill && meta.isManual && !u.skill.active && u.skill.sp >= meta.skillCost) {
        cmds.push([0, { type: 'skill', unit: u.id }]); acted = 1; this.skillOnCasts++;
      }
    } else if (act5 === 3 && slot >= 0 && slot < N_SLOTS) {
      const key = this.deckKeys[slot];
      const u = this.w.units.find((x) => x.kind === KIND.OPERATOR && x.key === key);
      const meta = this.sc.opMeta[this.squadPoolIdx[slot]];
      if (u && u.skill && meta.canStop && u.skill.active) {
        cmds.push([0, { type: 'skill', unit: u.id }]); acted = 1; this.skillOffCasts++;
      }
    } else if (act5 === 4 && slot >= 0 && slot < N_SLOTS) {
      const key = this.deckKeys[slot];
      const u = this.w.units.find((x) => x.kind === KIND.OPERATOR && x.key === key);
      if (u) {
        cmds.push([0, { type: 'retreat', unit: u.id }]); acted = 1; this.retreats++;
        const isFast = this.sc.staticOpFeats[this.squadPoolIdx[slot] * 14 + 6] > 0.5;
        retreatPen = isFast ? 0.01 : 0.08;
      }
    }

    const lifeBefore = this.w.players[0].life;
    const opsBefore = new Set(this.w.units.filter((u) => u.kind === KIND.OPERATOR).map((u) => u.id));
    let opDiedStep = 0;

    for (let s = 0; s < STEP_FRAMES && this.w.result < 0 && this.frame < MAX_FRAMES; s++) {
      const evs = step(this.w, this.content, s === 0 ? cmds : []);
      this.frame++;
      for (const u of this.w.units) {
        if (u.kind === KIND.ENEMY && !this.seenEnemyIds.has(u.id)) {
          this.seenEnemyIds.add(u.id);
          this.spawnedCount++;
          const w = enemyWeightOf(this.content.enemies[u.key]);
          const rIdx = Math.max(0, Math.min(this.sc.routeCumRem.length - 1, u.route ?? 0));
          const sd = this.sc.routeCumRem[rIdx]?.[0] ?? 10;
          this.unspawnedPotential = Math.max(0, this.unspawnedPotential - w * Math.pow(ETA, sd));
        }
      }
      for (const e of evs) {
        if (e.type === 'death') {
          if (opsBefore.has(e.id)) { opDiedStep++; this.opDeaths++; opsBefore.delete(e.id); }
          else this.kills++;
        }
      }
    }

    const leaksStep = Math.max(0, lifeBefore - this.w.players[0].life);
    this.leaks += leaksStep;
    const done = this.w.result >= 0 || this.frame >= MAX_FRAMES;
    const win = this.w.result === 1 ? 1 : 0;
    const maxLife = this.content.level.options.maxLifePoint ?? 3;
    const threeStar = (win === 1 && this.w.players[0].life === maxLife) ? 1 : 0;

    const nextPotential = done ? (win ? 0.0 : this.computePotential()) : this.computePotential();
    let reward = (done ? 0.0 : GAMMA_PBRS * nextPotential) - this.prevPotential;
    if (done && !win) reward = nextPotential - this.prevPotential;
    // Prevent leaked enemy disappearing from w.units from creating a spurious positive PBRS delta!
    if (leaksStep > 0 && reward > 0) reward = 0.0;
    this.prevPotential = nextPotential;

    reward -= (6.0 / Math.max(3, maxLife)) * leaksStep;
    // Balanced death vs retreat penalty: prevents cowardly retreat-spam exploit while keeping fast-redeploy cycling cheap
    reward -= 0.10 * opDiedStep;
    reward -= retreatPen;
    reward -= 0.004 * acted;
    if (done) {
      if (win) reward += threeStar ? 8.0 : 4.0;
      else reward -= 3.0;
    }

    if (recordReplay && this.replayFrames) this.pushReplayFrame();
    return {
      reward, done: done ? 1 : 0, win, threeStar,
      killsRatio: this.kills / Math.max(1, this.sc.totalEnemies),
      leaks: this.leaks, opDiedStep, leakedStep: leaksStep > 0 ? 1 : 0,
      stageIdx: this.stageIdx, skillCasts: this.skillOnCasts + this.skillOffCasts,
    };
  }

  pushReplayFrame() {
    const ops = [], foes = [];
    for (const u of this.w.units) {
      if (u.kind === KIND.OPERATOR) {
        const k = this.deckKeys.indexOf(u.key);
        const meta = k >= 0 ? this.sc.opMeta[this.squadPoolIdx[k]] : null;
        ops.push([meta ? meta.short : '干', u.x, u.y, u.dir, +(u.hp / Math.max(1, u.maxHp)).toFixed(2), u.skill?.active ? 1 : 0, meta && u.skill ? +Math.min(1, u.skill.sp / meta.skillCost).toFixed(2) : 0]);
      } else if (u.kind === KIND.ENEMY) {
        foes.push([+u.x.toFixed(2), +u.y.toFixed(2), +(u.hp / Math.max(1, u.maxHp)).toFixed(2), u.blockedBy != null ? 1 : 0, u.base?.motion === 'FLY' ? 1 : 0]);
      }
    }
    this.replayFrames.push({ f: this.frame, dp: this.w.players[0].cost, life: this.w.players[0].life, k: this.kills, ops, foes });
  }

  writePacket(out, baseOffset, meta) {
    const w = this.w, p = w.players[0], sc = this.sc;
    let off = baseOffset;

    out.fill(0, off, off + GRID_CH * TILES_PAD);
    out.set(sc.staticTerrain, off);

    const opByKey = new Map();
    const atkCov = new Float32Array(TILES_PAD);
    const healCov = new Float32Array(TILES_PAD);
    const allyInjured = new Float32Array(TILES_PAD);

    for (const u of w.units) {
      if (u.kind !== KIND.OPERATOR) continue;
      opByKey.set(u.key, u);
      const r = Math.round(u.y), c = Math.round(u.x);
      if (r < 0 || r >= sc.H || c < 0 || c >= sc.W) continue;
      const idx = r * W_PAD + c;
      const hpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
      allyInjured[idx] = 0.35 + (1.0 - hpR); // allies exist (0.35) + extra urgency when injured
      const sIdx = this.deckKeys.indexOf(u.key);
      const opM = sIdx >= 0 ? sc.opMeta[this.squadPoolIdx[sIdx]] : null;

      out[off + 7 * TILES_PAD + idx] = 1.0;
      const dIdx = DIRS.indexOf(u.dir);
      out[off + (8 + (dIdx >= 0 ? dIdx : 1)) * TILES_PAD + idx] = 1.0;
      out[off + 12 * TILES_PAD + idx] = hpR;
      out[off + 13 * TILES_PAD + idx] = u.skill?.active ? 1.0 : (opM && u.skill && u.skill.sp >= opM.skillCost ? 0.5 : 0.0);
      let blk = 0;
      for (const e of w.units) if (e.kind === KIND.ENEMY && e.blockedBy === u.id) blk++;
      out[off + 14 * TILES_PAD + idx] = blk / Math.max(1, u.base?.blockCnt ?? 1);

      if (sIdx >= 0) {
        const reach = getOpReach(sc, this.squadPoolIdx[sIdx])[idx]?.[dIdx >= 0 ? dIdx : 1];
        if (reach) {
          if (reach.heal || opM.isHeal) for (const tk of reach.keys) healCov[tk] += 0.5;
          else for (const tk of reach.keys) atkCov[tk] += 0.33;
        }
      }
    }

    const groundTile = new Float32Array(TILES_PAD);
    const airTile = new Float32Array(TILES_PAD);
    const maxDefTile = new Float32Array(TILES_PAD);
    const maxResTile = new Float32Array(TILES_PAD);
    let activeEnemies = 0;

    for (const u of w.units) {
      if (u.kind !== KIND.ENEMY) continue;
      activeEnemies++;
      const r = Math.max(0, Math.min(sc.H - 1, Math.round(u.y)));
      const c = Math.max(0, Math.min(sc.W - 1, Math.round(u.x)));
      const idx = r * W_PAD + c;
      const hpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
      const eDef = this.content.enemies[u.key];
      if (u.base?.motion === 'FLY') airTile[idx] += 1;
      else groundTile[idx] += 1;
      if (hpR > out[off + 17 * TILES_PAD + idx]) out[off + 17 * TILES_PAD + idx] = hpR;
      out[off + 18 * TILES_PAD + idx] += hpR;
      if (u.blockedBy != null) out[off + 19 * TILES_PAD + idx] += 1;
      const defN = Math.min(2.0, (eDef?.def ?? 0) / 1000.0);
      const resN = Math.min(1.0, (eDef?.res ?? 0) / 100.0);
      if (defN > maxDefTile[idx]) maxDefTile[idx] = defN;
      if (resN > maxResTile[idx]) maxResTile[idx] = resN;
      if (eDef?.levelType === 'ELITE' || eDef?.levelType === 'BOSS') out[off + 22 * TILES_PAD + idx] = 1.0;
      out[off + 25 * TILES_PAD + idx] += enemyWeightOf(eDef) * hpR * Math.pow(ETA, this.enemyRemDist(u)) * 0.5;
    }
    for (let i = 0; i < TILES_PAD; i++) {
      const totE = groundTile[i] + airTile[i];
      out[off + 15 * TILES_PAD + i] = Math.log1p(groundTile[i]) * 0.5;
      out[off + 16 * TILES_PAD + i] = Math.log1p(airTile[i]) * 0.5;
      if (totE > 0) out[off + 19 * TILES_PAD + i] /= totE;
      out[off + 20 * TILES_PAD + i] = maxDefTile[i];
      out[off + 21 * TILES_PAD + i] = maxResTile[i];
      out[off + 23 * TILES_PAD + i] = Math.min(2.0, atkCov[i]);
      out[off + 24 * TILES_PAD + i] = Math.min(2.0, healCov[i]);
      out[off + 25 * TILES_PAD + i] = Math.min(3.0, out[off + 25 * TILES_PAD + i]);
    }
    off += GRID_CH * TILES_PAD;

    // 2. Squad [N_SLOTS, 24]
    const mDeploySlot = new Float32Array(N_SLOTS);
    const mSkillOnSlot = new Float32Array(N_SLOTS);
    const mSkillOffSlot = new Float32Array(N_SLOTS);
    const mRetreatSlot = new Float32Array(N_SLOTS);
    const mDeployTile = new Float32Array(N_SLOTS * TILES_PAD);
    let readyManualCount = 0;

    for (let k = 0; k < N_SLOTS; k++) {
      const pIdx = this.squadPoolIdx[k];
      const key = this.deckKeys[k];
      const opM = sc.opMeta[pIdx];
      const u = opByKey.get(key);
      const card = p.cards[key];
      const readyFrame = card?.ready ?? 0;
      const deployed = u != null;
      const redeploying = !deployed && w.frame < readyFrame;
      const ready = !deployed && !redeploying;

      const sBase = off + k * SQUAD_DIM;
      for (let j = 0; j < 14; j++) out[sBase + j] = sc.staticOpFeats[pIdx * 14 + j];
      out[sBase + 14] = ready ? 1 : 0;
      out[sBase + 15] = deployed ? 1 : 0;
      out[sBase + 16] = redeploying ? 1 : 0;
      out[sBase + 17] = Math.max(-1.0, Math.min(1.0, (p.cost - opM.cost) / 30.0));
      out[sBase + 18] = deployed ? Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp))) : 0;
      out[sBase + 19] = (deployed && u.skill) ? Math.min(1.0, u.skill.sp / opM.skillCost) : 0;
      out[sBase + 20] = (deployed && u.skill?.active) ? 1 : 0;
      out[sBase + 21] = (deployed && u.skill?.active && opM.isAmmo) ? Math.min(1.0, (u.skill.ammo ?? 0) / Math.max(1, opM.maxAmmo)) : 0;
      out[sBase + 22] = redeploying ? Math.min(1.0, (readyFrame - w.frame) / (70 * 30)) : 0;
      out[sBase + 23] = (deployed && u.skill?.active && opM.canStop) ? 1 : 0;

      if (ready && p.cost >= opM.cost && p.deployed.length < (this.content.level.options.characterLimit ?? 8)) {
        const wantCh = sc.staticOpFeats[pIdx * 14 + 1] > 0.5 ? 1 : 2; // 1=MELEE, 2=RANGED
        const chOff = wantCh * TILES_PAD;
        let anyTile = false;
        const cmd = { type: 'deploy', op: key, row: 0, col: 0, dir: DIR.RIGHT };
        for (let r = 0; r < sc.H; r++) {
          const rBase = r * W_PAD;
          for (let c = 0; c < sc.W; c++) {
            const idx = rBase + c;
            if (sc.staticTerrain[chOff + idx] === 0 || out[baseOffset + 7 * TILES_PAD + idx] > 0.5) continue;
            cmd.row = r; cmd.col = c;
            if (deployProblem(w, this.content, 0, cmd) === null) {
              mDeployTile[k * TILES_PAD + idx] = 1.0;
              anyTile = true;
            }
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

    // 3. Global [12]
    const maxLife = this.content.level.options.maxLifePoint ?? 3;
    const charLimit = this.content.level.options.characterLimit ?? 8;
    const dpRate = 1.0 / Math.max(0.5, this.content.level.options.costIncreaseTime ?? 1.0);
    out[off + 0] = p.cost / 99.0;
    out[off + 1] = Math.min(1.0, dpRate);
    out[off + 2] = p.life / Math.max(1, maxLife);
    out[off + 3] = this.kills / Math.max(1, sc.totalEnemies);
    out[off + 4] = this.leaks / Math.max(1, maxLife);
    out[off + 5] = Math.min(1.0, this.frame / MAX_FRAMES);
    out[off + 6] = Math.max(0, charLimit - p.deployed.length) / Math.max(1, charLimit);
    out[off + 7] = Math.min(1.0, activeEnemies / 15.0);
    out[off + 8] = Math.max(0, sc.totalEnemies - this.spawnedCount) / Math.max(1, sc.totalEnemies);
    out[off + 9] = p.deployed.length / N_SLOTS;
    out[off + 10] = readyManualCount / N_SLOTS;
    out[off + 11] = (sc.H * sc.W) / TILES_PAD;
    off += GLOBAL_DIM;

    // 4. 6-dim Range-Aware Dir Geometry [N_SLOTS, TILES_PAD, 4, 6]
    out.fill(0, off, off + DIR_BIAS_SIZE);
    for (let k = 0; k < N_SLOTS; k++) {
      if (mDeploySlot[k] === 0) continue;
      const pIdx = this.squadPoolIdx[k];
      const perTile = getOpReach(sc, pIdx);
      for (let t = 0; t < TILES_PAD; t++) {
        const base = off + (k * TILES_PAD + t) * 4 * DIR_GEOM_DIMS;
        if (mDeployTile[k * TILES_PAD + t] === 0 || !perTile[t]) continue;
        for (let d = 0; d < 4; d++) {
          const rInfo = perTile[t][d];
          let gF = 0, aF = 0, mDef = 0, mRes = 0, injA = 0;
          for (const tk of rInfo.keys) {
            gF += groundTile[tk];
            aF += airTile[tk];
            if (maxDefTile[tk] > mDef) mDef = maxDefTile[tk];
            if (maxResTile[tk] > mRes) mRes = maxResTile[tk];
            injA += allyInjured[tk];
          }
          const dBase = base + d * DIR_GEOM_DIMS;
          out[dBase + 0] = rInfo.pathCov;
          out[dBase + 1] = Math.min(2.0, gF / 3.0);
          out[dBase + 2] = Math.min(2.0, aF / 2.0);
          out[dBase + 3] = mDef;
          out[dBase + 4] = mRes;
          out[dBase + 5] = Math.min(2.0, injA / 3.0);
        }
      }
    }
    off += DIR_BIAS_SIZE;

    // 5. Masks
    out[off + 0] = mDeploySlot.some((v) => v > 0) ? 1 : 0;
    out[off + 1] = mSkillOnSlot.some((v) => v > 0) ? 1 : 0;
    out[off + 2] = mSkillOffSlot.some((v) => v > 0) ? 1 : 0;
    out[off + 3] = mRetreatSlot.some((v) => v > 0) ? 1 : 0;
    off += MASK_TYPE_SIZE;

    out.set(mDeploySlot, off); off += N_SLOTS;
    out.set(mSkillOnSlot, off); off += N_SLOTS;
    out.set(mSkillOffSlot, off); off += N_SLOTS;
    out.set(mRetreatSlot, off); off += N_SLOTS;
    out.set(mDeployTile, off); off += MASK_TILE_SIZE;

    // 6. Meta [10]
    out[off + 0] = meta.reward;
    out[off + 1] = meta.done;
    out[off + 2] = meta.win;
    out[off + 3] = meta.threeStar;
    out[off + 4] = meta.killsRatio;
    out[off + 5] = meta.leaks;
    out[off + 6] = meta.opDiedStep;
    out[off + 7] = meta.leakedStep;
    out[off + 8] = meta.stageIdx;
    out[off + 9] = meta.skillCasts;
  }
}

const envs = Array.from({ length: N_ENVS }, (_, i) => new BenchEnvV4(i));
const batchBuf = new Float32Array(N_ENVS * PACKET_FLOATS);
const headerBuf = Buffer.alloc(4);

function sendBatch() {
  const bytes = Buffer.from(batchBuf.buffer, batchBuf.byteOffset, batchBuf.byteLength);
  headerBuf.writeUInt32LE(bytes.byteLength, 0);
  process.stdout.write(headerBuf);
  process.stdout.write(bytes);
}

process.stdout.write(JSON.stringify({
  ready: true, stages: activeStages, n_ops: OP_POOL.length, op_split: OP_SPLIT,
  H: H_PAD, W: W_PAD, n_slots: N_SLOTS, dir_geom_dims: DIR_GEOM_DIMS, packet_floats: PACKET_FLOATS,
}) + '\n');

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line) return;
  const msg = JSON.parse(line);
  if (msg.cmd === 'set_difficulty_scale') {
    difficultyScale = Math.max(0.5, Math.min(1.5, Number(msg.scale) || 1.0));
    return;
  }
  if (msg.cmd === 'set_stage_weights') {
    const w = msg.weights;
    if (Array.isArray(w) && w.length === activeStages.length) {
      const sum = w.reduce((a, b) => a + b, 0) || 1;
      for (let i = 0; i < w.length; i++) stageProbs[i] = w[i] / sum;
    }
    return;
  }
  if (msg.cmd === 'reset') {
    const useRand = msg.domain_rand !== false;
    const forceStage = msg.stage_id ?? null;
    for (let i = 0; i < N_ENVS; i++) {
      envs[i].reset(useRand, forceStage);
      if (msg.record_replay && i === 0) { envs[0].replayFrames = []; envs[0].pushReplayFrame(); }
      envs[i].writePacket(batchBuf, i * PACKET_FLOATS, {
        reward: 0, done: 0, win: 0, threeStar: 0, killsRatio: 0, leaks: 0,
        opDiedStep: 0, leakedStep: 0, stageIdx: envs[i].stageIdx, skillCasts: 0,
      });
    }
    sendBatch();
  } else if (msg.cmd === 'step') {
    const actions = msg.actions;
    const autoReset = msg.auto_reset !== false;
    const recordReplay = !!msg.record_replay;
    for (let i = 0; i < N_ENVS; i++) {
      const [act5, slot, tilePad, dir] = actions[i];
      const meta = envs[i].stepAction(act5, slot, tilePad, dir, recordReplay && i === 0);
      if (meta.done && autoReset) envs[i].reset(msg.domain_rand !== false, msg.stage_id ?? null);
      envs[i].writePacket(batchBuf, i * PACKET_FLOATS, meta);
    }
    sendBatch();
  } else if (msg.cmd === 'get_replay') {
    const e0 = envs[0];
    const payload = Buffer.from(JSON.stringify({
      stage: e0.sc.stageId, code: e0.sc.code, rows: e0.sc.H, cols: e0.sc.W, tiles: e0.sc.tileGrid,
      result: e0.w.result, life: e0.w.players[0].life, maxLife: e0.content.level.options.maxLifePoint,
      kills: e0.kills, totalEnemies: e0.sc.totalEnemies,
      deploys: e0.deploys, skillOnCasts: e0.skillOnCasts, skillOffCasts: e0.skillOffCasts, retreats: e0.retreats,
      frames: e0.replayFrames ?? [],
    }));
    headerBuf.writeUInt32LE(payload.byteLength, 0);
    process.stdout.write(headerBuf);
    process.stdout.write(payload);
  } else if (msg.cmd === 'close') {
    process.exit(0);
  }
});
