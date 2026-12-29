/**
 * V7.0-Final Single-Source Observation & Geometry Encoder (shared by sim_worker_v7 & bc_replay_worker_v7).
 * Fixes ALL 6 @aue/sim bugs from V5/V6/V6.5 and implements the complete 2-round audited V7.0 tensor spec:
 *  - grid[32, 10, 14], squad[8, 37] (26 static + 11 dynamic), global[19]
 *  - entities[8, 16] + int16[8] tile_idx (pure visual-observable threat sorting!)
 *  - events[64, 15] + int16[64] tile_idx (Time-Aligned Event Bank; GPU computes ch6 delta_t!)
 *  - dir_bias_u8[8, 140, 4, 8] (Uint8 quantized val*64 -> -75% IPC, Node 22 native!)
 */

export const H_PAD = 10;
export const W_PAD = 14;
export const TILES_PAD = H_PAD * W_PAD; // 140
export const N_SLOTS = 8;
export const GRID_CH = 32;
export const OP_STATIC_DIM = 26;
export const SQUAD_DYN_DIM = 11;
export const SQUAD_DIM = OP_STATIC_DIM + SQUAD_DYN_DIM; // 37
export const GLOBAL_DIM = 19;
export const N_ENTITIES = 8;
export const ENTITY_DIM = 16;
export const N_EVENTS = 64;
export const EVENT_DIM = 15;
export const DIR_GEOM_DIMS = 8;
export const MAX_FRAMES = 9000;
export const ETA = 0.92;
export const URGENCY_ETA = 0.97; // gentle decay so CA-5 snipers don't hug blue box

export const F32_OBS_LEN =
  GRID_CH * TILES_PAD +      // 4480
  N_SLOTS * SQUAD_DIM +      // 296
  GLOBAL_DIM +               // 19
  N_ENTITIES * ENTITY_DIM +  // 128
  N_EVENTS * EVENT_DIM +     // 960
  4 +                        // mask_type
  4 * N_SLOTS +              // mask_slot (32)
  N_SLOTS * TILES_PAD;       // mask_tile (1120) -> total 7039 floats

export const I16_OBS_LEN = N_ENTITIES + N_EVENTS; // 72 int16 = 144 bytes
export const DIR_BIAS_ALL_U8 = N_SLOTS * TILES_PAD * 4 * DIR_GEOM_DIMS; // 35840 bytes
export const DIR_BIAS_ONE_U8 = TILES_PAD * 4 * DIR_GEOM_DIMS;           // 4480 bytes

export const ENV_META_FLOATS = 14;
// [rew, done, win, 3*, kr, leaks, skills, opDied, leaked, stageIdx, isTry2, isBalanced, trialRet, hasEv]

// Event types (6-dim one-hot in event[0..5])
export const EV_WAVE_SPAWN = 0;
export const EV_AIR_WAVE = 1;
export const EV_ELITE_SPAWN = 2;
export const EV_LEAK = 3;
export const EV_OP_DIED = 4;
export const EV_EP_SUMMARY = 5;

export function enemyWeightOf(eDef) {
  if (!eDef) return 1.0;
  if (eDef.levelType === 'BOSS') return 5.0;
  if (eDef.levelType === 'ELITE') return 2.5;
  return 1.0;
}

export function patchBearerBlockZero(content) {
  // Safely clone bearer operator defs (Myrtle/Elysium/Saileach) so blockCnt becomes 0 during skill without mutating OFFICIAL_SOURCE.
  // @aue/sim reads whiles strictly from op.trait.whiles (see traits.js & whiles.js).
  if (!content?.operators) return content;
  const ops = { ...content.operators };
  for (const [k, op] of Object.entries(ops)) {
    if (!op || op.branch !== 'bearer') continue;
    const prevTrait = op.trait ?? {};
    const prevWhiles = Array.isArray(prevTrait.whiles) ? prevTrait.whiles : [];
    const already = prevWhiles.some((wh) => wh?.when === 'inSkill' && wh?.mods?.blockCntMul === 0);
    if (!already) {
      ops[k] = {
        ...op,
        trait: {
          ...prevTrait,
          whiles: [{ when: 'inSkill', mods: { blockCntMul: 0 } }, ...prevWhiles],
        },
      };
    }
  }
  return { ...content, operators: ops };
}

export function extractOpStaticAndMeta(simMod, op, shortName = '', grp = 0) {
  const tr = simMod.traits.traitOfDef(op) ?? {};
  const prof = op.profession ?? '';
  const isHealPure = (prof === 'MEDIC' || !!tr.heal) ? 1 : 0;
  const isManual = op.skill?.type === 'MANUAL' ? 1 : 0;
  const canStop = op.skill?.stoppable ? 1 : 0;
  const isAmmo = op.skill?.ammo ? 1 : 0;
  const skillCost = Math.max(1, op.skill?.cost ?? 1);
  const bb = op.skill?.bb ?? {};
  const maxAmmo = Math.max(1, bb['attack@trigger_time'] ?? bb.trigger_time ?? bb.cnt ?? bb.ammo ?? bb.times ?? 1);

  // Accurate can_hit_air (exclude pure medics & noAttack!)
  const canHitAir = (!isHealPure && !tr.noAttack && !!tr.antiAir) ? 1 : 0;

  // Accurate is_arts (includes Arts Guards like Surtr/Mousse!)
  const isArts = (
    op.dmgType === 'arts' ||
    !!tr.skillArts ||
    op.skill?.extra?.attack?.type === 'arts' ||
    prof === 'CASTER' ||
    prof === 'SUPPORT'
  ) ? 1 : 0;

  // Accurate is_aoe_or_multi
  const isAoe = (
    tr.splash != null ||
    tr.chain != null ||
    (tr.fortress ?? 0) > 0 ||
    tr.targets === 'all' ||
    tr.targets === 'blockCnt' ||
    (typeof tr.targets === 'number' && tr.targets > 1) ||
    (bb.max_target ?? bb['attack@max_target'] ?? 1) > 1 ||
    (op.skill?.extra?.attack?.more ?? 0) > 0 ||
    !!op.skill?.extra?.attack?.blocked ||
    (op.skill?.extra?.bursts?.length ?? 0) > 0 ||
    (op.skill?.extra?.opening?.length ?? 0) > 0
  ) ? 1 : 0;

  const dropsBlockOnSkill = (
    op.branch === 'bearer' ||
    op.skill?.extra?.mods?.blockCntMul === 0 ||
    (bb.block_cnt ?? 0) < 0
  ) ? 1 : 0;

  // 7 rich DraftHead/2x0 generalization features (all derivable from ArknightsGameData!)
  const hasHealSkillOrTrait = (
    isHealPure ||
    op.branch === 'guardian' ||
    !!op.skill?.extra?.heal ||
    !!op.skill?.heal ||
    (bb.heal_scale ?? 0) > 0
  ) ? 1 : 0;

  const isUnhealableOrSelfSustain = (
    !!tr.unhealable ||
    op.branch === 'musha' ||
    op.branch === 'unyield' ||
    op.branch === 'reaper' ||
    (bb.hp_recovery_per_sec ?? 0) > 0 ||
    (bb.hp_recovery_per_sec_by_max_hp_ratio ?? 0) > 0
  ) ? 1 : 0;

  const isDpGenerator = (
    op.branch === 'bearer' ||
    op.branch === 'pioneer' ||
    (bb.cost ?? 0) > 0 ||
    (op.skill?.extra?.cost ?? 0) > 0
  ) ? 1 : 0;

  const bat = Math.max(0.4, op.baseAttackTime ?? op.attackInterval ?? 1.2);
  const atk = op.atk ?? 400;
  const dpsNorm = Math.min(2.5, (atk / bat) / 1000.0);

  // Estimate skill DPS burst multiplier cleanly from bb
  const atkScale = Math.max(1.0, (bb.atk_scale ?? 1.0) * (1.0 + Math.max(0, bb.atk ?? 0)));
  const hits = Math.max(1.0, bb.times ?? bb.attack_times ?? (op.skill?.extra?.attack?.hits ?? 1));
  const aspdMul = 1.0 + Math.max(0, (bb.attack_speed ?? 0) / 100.0);
  const batMul = bb.base_attack_time ? Math.min(2.5, bat / Math.max(0.3, bat + bb.base_attack_time)) : 1.0;
  const skillDpsMultEst = Math.min(5.0, Math.max(1.0, atkScale * hits * aspdMul * batMul)) / 5.0;

  const dur = op.skill?.duration ?? 0;
  const skillCycleUptime = dur < 0 ? 1.0 : (dur > 0 ? dur / (dur + skillCost) : (1.0 / (1.0 + skillCost * 0.25)));

  let maxDepth = 0;
  for (const cell of (op.range ?? [])) {
    const dx = Array.isArray(cell) ? cell[0] : (cell.dx ?? cell.col ?? 0);
    if (dx > maxDepth) maxDepth = dx;
  }
  const rangeDepthNorm = Math.min(1.5, maxDepth / 5.0);
  const skillExpandsRange = (op.skill?.range != null || op.skill?.rangeId != null) ? 1 : 0;

  const feats = new Float32Array(OP_STATIC_DIM);
  feats[0] = (op.cost ?? 10) / 35.0;
  feats[1] = op.position === 'MELEE' ? 1 : 0;
  feats[2] = op.position === 'RANGED' ? 1 : 0;
  feats[3] = isArts;
  feats[4] = isHealPure;
  feats[5] = prof === 'PIONEER' ? 1 : 0;
  feats[6] = (op.respawnTime ?? 70) <= 25 ? 1 : 0;
  feats[7] = (op.blockCnt ?? 1) / 3.0;
  feats[8] = atk / 1000.0;
  feats[9] = (op.def ?? 200) / 1000.0;
  feats[10] = (op.res ?? 0) / 50.0;
  feats[11] = Math.min(1.5, (op.range?.length ?? 1) / 12.0);
  feats[12] = isManual;
  feats[13] = canStop;
  feats[14] = Math.min(2.5, (op.maxHp ?? 1500) / 4000.0);
  feats[15] = dpsNorm;
  feats[16] = canHitAir;
  feats[17] = isAoe;
  feats[18] = dropsBlockOnSkill;
  feats[19] = hasHealSkillOrTrait;
  feats[20] = isUnhealableOrSelfSustain;
  feats[21] = isDpGenerator;
  feats[22] = skillDpsMultEst;
  feats[23] = skillCycleUptime;
  feats[24] = rangeDepthNorm;
  feats[25] = skillExpandsRange;

  const meta = {
    key: op.id ?? '',
    short: shortName,
    grp,
    isHeal: isHealPure,
    isRanged: op.position === 'RANGED' ? 1 : 0,
    canHitAir,
    dropsBlockOnSkill,
    isManual,
    canStop,
    isAmmo,
    skillCost,
    maxAmmo,
    cost: op.cost ?? 10,
  };
  return { feats, meta };
}

export function buildStaticStageGeometry(simMod, fullContent) {
  const level = fullContent.level;
  const H = level.height;
  const W = level.width;
  const goalTiles = [];
  const tileGrid = [];

  for (let r = 0; r < H; r++) {
    const rowArr = [];
    for (let c = 0; c < W; c++) {
      const t = level.tiles[r][c];
      rowArr.push({ k: t.key, b: t.buildable, h: t.height });
      if (t.key === 'tile_end') goalTiles.push([r, c]);
    }
    tileGrid.push(rowArr);
  }

  // Distance field to closest blue box
  const distRaw = new Float32Array(TILES_PAD);
  const distField = new Float32Array(TILES_PAD);
  let maxDist = 1;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const d = goalTiles.length ? Math.min(...goalTiles.map(([gr, gc]) => Math.abs(r - gr) + Math.abs(c - gc))) : 0;
      distRaw[r * W_PAD + c] = d;
      if (d > maxDist) maxDist = d;
    }
  }
  for (let i = 0; i < TILES_PAD; i++) distField[i] = distRaw[i] / maxDist;

  // Separate ground vs air route density using real @aue/sim routeTiles & rt.motion === 'FLY'!
  const groundPathRaw = new Float32Array(TILES_PAD);
  const airPathRaw = new Float32Array(TILES_PAD);
  const routeInitDist = [];

  // Count how many spawns use each route so main lanes get higher density weight!
  const routeSpawnCnt = new Float32Array(Math.max(1, level.routes?.length ?? 1));
  let totalEnemies = 0, totalPoolWeight = 0, totalInitPot = 0;
  let airEnemies = 0, highDefEnemies = 0, highResEnemies = 0, hasBoss = 0;
  let sumDef = 0, sumRes = 0;

  for (const wave of level.waves ?? []) {
    for (const frag of wave.fragments ?? []) {
      for (const act of frag.actions ?? []) {
        if (act.type !== 'SPAWN') continue;
        const cnt = act.count ?? 1;
        const rIdx = Math.max(0, Math.min(routeSpawnCnt.length - 1, act.route ?? 0));
        routeSpawnCnt[rIdx] += cnt;
      }
    }
  }

  for (let rIdx = 0; rIdx < (level.routes?.length ?? 0); rIdx++) {
    const rt = level.routes[rIdx];
    const isFly = rt.motion === 'FLY';
    const wRoute = Math.max(1.0, Math.log1p(routeSpawnCnt[rIdx]));
    const targetRaw = isFly ? airPathRaw : groundPathRaw;
    const diag = rt.allowDiagonal ?? true;

    // Build contiguous segments, breaking on DISAPPEAR -> APPEAR_AT_POS teleports!
    let cur = { row: rt.start.row, col: rt.start.col };
    let totalLen = 0;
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
          const segLen = Math.hypot(dx, dy);
          totalLen += segLen;
          const steps = Math.max(1, Math.ceil(segLen * 3));
          for (let s = 0; s <= steps; s++) {
            const rx = Math.round(cur.col + (dx * s) / steps);
            const ry = Math.round(cur.row + (dy * s) / steps);
            if (ry >= 0 && ry < H && rx >= 0 && rx < W) targetRaw[ry * W_PAD + rx] += wRoute;
          }
        } else {
          const aKey = cur.row * W + cur.col;
          const bKey = nxt.row * W + nxt.col;
          let keys = null;
          let segDist = null;
          try {
            keys = simMod.paths.routeTiles(level, aKey, bKey, { fly: false, diagonal: diag });
            const ff = simMod.paths.flowField(level, nxt.row, nxt.col, { fly: false, diagonal: diag });
            if (ff && Number.isFinite(ff.dist?.[aKey])) segDist = ff.dist[aKey];
          } catch { keys = null; }
          if (keys && keys.length > 0) {
            totalLen += segDist ?? Math.max(1, keys.length - 1);
            for (const tk of keys) {
              const rr = Math.floor(tk / W), cc = tk % W;
              if (rr >= 0 && rr < H && cc >= 0 && cc < W) targetRaw[rr * W_PAD + cc] += wRoute;
            }
          } else {
            const dx = nxt.col - cur.col, dy = nxt.row - cur.row;
            const segLen = Math.hypot(dx, dy);
            totalLen += segLen;
            const steps = Math.max(1, Math.ceil(segLen * 3));
            for (let s = 0; s <= steps; s++) {
              const rx = Math.round(cur.col + (dx * s) / steps);
              const ry = Math.round(cur.row + (dy * s) / steps);
              if (ry >= 0 && ry < H && rx >= 0 && rx < W) targetRaw[ry * W_PAD + rx] += wRoute;
            }
          }
        }
      }
      cur = nxt;
    }
    routeInitDist.push(totalLen || 10);
  }

  const groundPathMask = new Float32Array(TILES_PAD);
  const airPathMask = new Float32Array(TILES_PAD);
  let maxG = 1e-6, maxA = 1e-6;
  for (let i = 0; i < TILES_PAD; i++) {
    if (groundPathRaw[i] > maxG) maxG = groundPathRaw[i];
    if (airPathRaw[i] > maxA) maxA = airPathRaw[i];
  }
  for (let i = 0; i < TILES_PAD; i++) {
    groundPathMask[i] = groundPathRaw[i] > 0 ? Math.min(1.5, Math.log1p(groundPathRaw[i] / maxG * 3.0)) : 0;
    airPathMask[i] = airPathRaw[i] > 0 ? Math.min(1.5, Math.log1p(airPathRaw[i] / maxA * 3.0)) : 0;
  }

  for (const wave of level.waves ?? []) {
    for (const frag of wave.fragments ?? []) {
      for (const act of frag.actions ?? []) {
        if (act.type !== 'SPAWN') continue;
        const cnt = act.count ?? 1;
        const eDef = fullContent.enemies[act.key];
        const w = enemyWeightOf(eDef);
        const rIdx = Math.max(0, Math.min(routeInitDist.length - 1, act.route ?? 0));
        const sd = routeInitDist[rIdx] ?? 10;
        totalEnemies += cnt;
        totalPoolWeight += cnt * w;
        totalInitPot += cnt * w * Math.pow(ETA, sd);
        if (eDef?.motion === 'FLY' || level.routes?.[rIdx]?.motion === 'FLY') airEnemies += cnt;
        const dVal = eDef?.def ?? 0, rVal = eDef?.res ?? 0;
        if (dVal >= 500) highDefEnemies += cnt;
        if (rVal >= 30) highResEnemies += cnt;
        if (eDef?.levelType === 'BOSS') hasBoss = 1;
        sumDef += cnt * dVal;
        sumRes += cnt * rVal;
      }
    }
  }

  // Static terrain arrays: ch0..6 + ch26 (is_highland), ch27 (is_start_fly), ch28 (air_path_mask)
  const staticCh0_6 = new Float32Array(7 * TILES_PAD);
  const isHighland = new Float32Array(TILES_PAD);
  const isStartFly = new Float32Array(TILES_PAD);
  let nMeleeTiles = 0, nRangedTiles = 0;

  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const pIdx = r * W_PAD + c;
      const t = level.tiles[r][c];
      const canM = (t.buildable === 'MELEE' || t.buildable === 'ALL') ? 1 : 0;
      const canR = (t.buildable === 'RANGED' || t.buildable === 'ALL') ? 1 : 0;
      if (canM) nMeleeTiles++;
      if (canR) nRangedTiles++;
      staticCh0_6[0 * TILES_PAD + pIdx] = 1.0;
      staticCh0_6[1 * TILES_PAD + pIdx] = canM;
      staticCh0_6[2 * TILES_PAD + pIdx] = canR;
      staticCh0_6[3 * TILES_PAD + pIdx] = t.key === 'tile_start' ? 1 : 0;
      staticCh0_6[4 * TILES_PAD + pIdx] = t.key === 'tile_end' ? 1 : 0;
      staticCh0_6[5 * TILES_PAD + pIdx] = groundPathMask[pIdx];
      staticCh0_6[6 * TILES_PAD + pIdx] = distField[pIdx];
      isHighland[pIdx] = t.height === 'HIGHLAND' ? 1 : 0;
      isStartFly[pIdx] = t.key === 'tile_flystart' ? 1 : 0;
    }
  }

  const opts = level.options ?? {};
  const stagePreview = new Float32Array([
    (opts.initialCost ?? 10) / 30.0,
    Math.min(1.0, 1.0 / Math.max(0.5, opts.costIncreaseTime ?? 1.0)),
    (opts.characterLimit ?? 8) / 10.0,
    Math.min(1.0, (opts.maxLifePoint ?? 3) / 10.0),
    airEnemies / Math.max(1, totalEnemies),
    highDefEnemies / Math.max(1, totalEnemies),
    highResEnemies / Math.max(1, totalEnemies),
    hasBoss,
  ]);

  return {
    H, W, tileGrid, distRaw, distField,
    groundPathMask, airPathMask,
    staticCh0_6, isHighland, isStartFly,
    nMeleeTiles, nRangedTiles,
    airRatio: airEnemies / Math.max(1, totalEnemies),
    highDefRatio: highDefEnemies / Math.max(1, totalEnemies),
    avgDefNorm: Math.min(2.0, (sumDef / Math.max(1, totalEnemies)) / 1000.0),
    avgResNorm: Math.min(1.0, (sumRes / Math.max(1, totalEnemies)) / 100.0),
    routeInitDist, totalEnemies, totalPoolWeight, totalInitPot,
    stagePreview,
  };
}

export function computeOpReachTable(simMod, fullContent, geom, opKey, opMeta) {
  const { H, W, groundPathMask, airPathMask, distRaw, staticCh0_6 } = geom;
  const DIRS = [simMod.DIR.UP, simMod.DIR.RIGHT, simMod.DIR.DOWN, simMod.DIR.LEFT];
  const perTile = new Array(TILES_PAD).fill(null);

  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const padIdx = r * W_PAD + c;
      const perDir = new Array(4);
      for (let d = 0; d < 4; d++) {
        const res = simMod.placedReach(fullContent, opKey, r, c, DIRS[d]);
        const padKeys = [];
        let pathCov = 0;
        let meleeTileCov = 0;
        for (const rawKey of res.keys) {
          const rr = Math.floor(rawKey / W), cc = rawKey % W;
          if (rr >= 0 && rr < H && cc >= 0 && cc < W) {
            const pk = rr * W_PAD + cc;
            padKeys.push(pk);
            if (!opMeta.isHeal) {
              const pVal = opMeta.canHitAir ? (groundPathMask[pk] + airPathMask[pk]) : groundPathMask[pk];
              pathCov += pVal;
            }
            if (staticCh0_6[1 * TILES_PAD + pk] > 0.5 && groundPathMask[pk] > 0) meleeTileCov += 1;
          }
        }
        // Dampen bearer pathCov so Myrtle doesn't rush front-line chokepoints!
        const scaledPathCov = opMeta.isHeal ? 0.0 : (opMeta.dropsBlockOnSkill ? (pathCov / 8.0) * 0.15 : (pathCov / 8.0));
        perDir[d] = {
          keys: Int16Array.from(padKeys),
          heal: !!res.heal || !!opMeta.isHeal,
          pathCov: Math.min(3.5, scaledPathCov),
          meleeTileCov: Math.min(1.0, meleeTileCov / 4.0),
        };
      }
      perTile[padIdx] = perDir;
    }
  }
  return perTile;
}

function quantU8(v) {
  if (v <= 0) return 0;
  const q = (v * 64.0 + 0.5) | 0;
  return q > 255 ? 255 : q;
}

export function encodeObservationV7({
  simMod, w, content, geom,
  deckKeys, opStaticFeatsList, opMetaList, opReachTables,
  kills, leaks, spawned, frame,
  trialInfo,       // { trialIdx, prevWin, prevLeaksNorm, prevKillsRatio, prevAirRatio, prevHighDefRatio, tTry1EndNorm, prevFailHeatmap, evFeats, evTiles }
  visionCoarse,    // boolean: episode-level Android Sim-to-Real coarse mode
  rng,             // () => [0, 1)
  f32Out, f32Off,
  i16Out, i16Off,
  dirU8Out, dirU8Off,
  onlySlot = -1,   // >=0 for BC teacher (writes only chosen slot DIR_BIAS_ONE_U8!)
}) {
  const { KIND, DIR, attrs, blocking, routes, deployProblem, fitsTile, deck, skills, traits } = simMod;
  const DIRS = [DIR.UP, DIR.RIGHT, DIR.DOWN, DIR.LEFT];
  const DIR_NAMES = ['UP', 'RIGHT', 'DOWN', 'LEFT'];
  const p = w.players[0];
  let off = f32Off;

  // 1. Grid [32, 140]
  f32Out.fill(0, off, off + GRID_CH * TILES_PAD);
  f32Out.set(geom.staticCh0_6, off);
  f32Out.set(geom.isHighland, off + 26 * TILES_PAD);
  f32Out.set(geom.isStartFly, off + 27 * TILES_PAD);
  f32Out.set(geom.airPathMask, off + 28 * TILES_PAD);
  if (trialInfo?.prevFailHeatmap) {
    f32Out.set(trialInfo.prevFailHeatmap, off + 31 * TILES_PAD);
  }

  const opByKey = new Map();
  const atkCov = new Float32Array(TILES_PAD);
  const healCov = new Float32Array(TILES_PAD);
  const allyInjured = new Float32Array(TILES_PAD);
  const allyPresent = new Float32Array(TILES_PAD);
  const slotBlockLoad = new Float32Array(N_SLOTS);

  for (const u of w.units) {
    if (u.kind !== KIND.OPERATOR) continue;
    opByKey.set(u.key, u);
    const r = Math.round(u.y), c = Math.round(u.x);
    if (r < 0 || r >= geom.H || c < 0 || c >= geom.W) continue;
    const idx = r * W_PAD + c;
    let hpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
    if (visionCoarse && rng) hpR = Math.max(0, Math.min(1, hpR + (rng() * 2 - 1) * 0.04));

    allyPresent[idx] = 1.0;
    allyInjured[idx] = 0.35 + (1.0 - hpR);

    const sIdx = deckKeys.indexOf(u.key);
    const opM = sIdx >= 0 ? opMetaList[sIdx] : null;
    // @aue/sim stores u.dir as string ('UP'|'RIGHT'|'DOWN'|'LEFT'), NOT numeric DIR.* code!
    const dIdx = typeof u.dir === 'string' ? DIR_NAMES.indexOf(u.dir) : DIRS.indexOf(u.dir);
    const dirI = dIdx >= 0 ? dIdx : 1;

    // Exact effective block capacity via attrs.statsOf & blocking.canBlock!
    const os = attrs.statsOf(u);
    const cap = blocking.canBlock(os) ? Math.max(0, os.blockCnt ?? 0) : 0;
    let load = blocking.blockLoad(w, u);
    if (visionCoarse && rng && rng() < 0.15) load = Math.max(0, load + (rng() < 0.5 ? -1 : 1));
    const remBlk = Math.max(0, cap - load);
    if (sIdx >= 0) slotBlockLoad[sIdx] = cap > 0 ? Math.min(1.5, load / cap) : 0.0;

    f32Out[off + 7 * TILES_PAD + idx] = 1.0;
    f32Out[off + (8 + dirI) * TILES_PAD + idx] = 1.0;
    f32Out[off + 12 * TILES_PAD + idx] = hpR;
    f32Out[off + 13 * TILES_PAD + idx] = u.skill?.active ? 1.0 : (opM && u.skill && u.skill.sp >= (u.skill.cost ?? opM.skillCost) ? 0.5 : 0.0);
    f32Out[off + 14 * TILES_PAD + idx] = cap > 0 ? Math.min(1.5, load / cap) : 0.0;
    f32Out[off + 29 * TILES_PAD + idx] = Math.min(1.5, remBlk / 3.0);

    if (sIdx >= 0 && opReachTables[sIdx]) {
      const reach = opReachTables[sIdx][idx]?.[dirI];
      if (reach) {
        if (reach.heal || opM?.isHeal) {
          for (const tk of reach.keys) healCov[tk] += 0.5;
        } else {
          for (const tk of reach.keys) atkCov[tk] += 0.33;
        }
      }
    }
  }

  // Enemies: skip u.hidden! Fix u.blockedBy >= 0! Pure visual-observable Top-8 sorting!
  const groundTile = new Float32Array(TILES_PAD);
  const airTile = new Float32Array(TILES_PAD);
  const maxDefTile = new Float32Array(TILES_PAD);
  const maxResTile = new Float32Array(TILES_PAD);
  const enemyCands = [];
  let activeEnemies = 0;

  for (const u of w.units) {
    if (u.kind !== KIND.ENEMY || u.hidden) continue;
    activeEnemies++;
    const r = Math.max(0, Math.min(geom.H - 1, Math.round(u.y)));
    const c = Math.max(0, Math.min(geom.W - 1, Math.round(u.x)));
    const idx = r * W_PAD + c;
    let hpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
    if (visionCoarse && rng) hpR = Math.max(0, Math.min(1, hpR + (rng() * 2 - 1) * 0.04));

    const eDef = content.enemies[u.key];
    const isFly = u.base?.motion === 'FLY' ? 1 : 0;
    if (isFly) airTile[idx] += 1;
    else groundTile[idx] += 1;

    if (hpR > f32Out[off + 17 * TILES_PAD + idx]) f32Out[off + 17 * TILES_PAD + idx] = hpR;
    f32Out[off + 18 * TILES_PAD + idx] += hpR;

    // FIX P0 BUG: u.blockedBy === -1 when unblocked!
    let isBlocked = (u.blockedBy >= 0) ? 1 : 0;
    if (visionCoarse && rng && rng() < 0.12) isBlocked = 1 - isBlocked;
    if (isBlocked) f32Out[off + 19 * TILES_PAD + idx] += 1;

    const isElite = (eDef?.levelType === 'ELITE' || u.base?.levelType === 'ELITE') ? 1 : 0;
    const isBoss = (eDef?.levelType === 'BOSS' || u.base?.levelType === 'BOSS') ? 1 : 0;

    // Episode-level visionCoarse replaces oracle enemy species stats with stage prior / 0!
    const defN = visionCoarse ? geom.avgDefNorm : Math.min(2.0, (eDef?.def ?? 0) / 1000.0);
    const resN = visionCoarse ? geom.avgResNorm : Math.min(1.0, (eDef?.res ?? 0) / 100.0);
    const maxHpN = visionCoarse ? 0.0 : Math.min(2.5, (u.maxHp ?? 2000) / 20000.0);
    const atkN = visionCoarse ? 0.0 : Math.min(2.5, (eDef?.atk ?? 300) / 1500.0);
    const spdN = visionCoarse ? 0.0 : Math.min(1.5, ((attrs.statsOf(u)?.moveSpeed ?? eDef?.moveSpeed ?? 0.8) / 2.0));

    if (defN > maxDefTile[idx]) maxDefTile[idx] = defN;
    if (resN > maxResTile[idx]) maxResTile[idx] = resN;
    if (isElite || isBoss) f32Out[off + 22 * TILES_PAD + idx] = 1.0;

    const remDist = Math.max(0, routes.pathDistance(content, u) ?? geom.distRaw[idx]);
    const distNorm = Math.min(1.0, remDist / Math.max(1.0, geom.H + geom.W));
    // Pure visual-observable threat score (100% reproducible on real Android!)
    const visThreat = Math.pow(1.0 - distNorm, 2) * (1.0 + (isElite || isBoss ? 1.0 : 0.0) + 0.5 * isFly) * (0.5 + 0.5 * hpR);
    f32Out[off + 25 * TILES_PAD + idx] += visThreat;

    enemyCands.push({
      visThreat, r, c, idx, distNorm, hpR, maxHpN, atkN, defN, resN,
      isFly, isBlocked, isElite, isBoss, spdN,
    });
  }

  for (let i = 0; i < TILES_PAD; i++) {
    const gCnt = visionCoarse ? Math.min(3, groundTile[i]) : groundTile[i];
    const aCnt = visionCoarse ? Math.min(3, airTile[i]) : airTile[i];
    const totE = groundTile[i] + airTile[i];
    f32Out[off + 15 * TILES_PAD + i] = Math.log1p(gCnt) * 0.5;
    f32Out[off + 16 * TILES_PAD + i] = Math.log1p(aCnt) * 0.5;
    if (totE > 0) f32Out[off + 19 * TILES_PAD + i] /= totE;
    f32Out[off + 20 * TILES_PAD + i] = maxDefTile[i];
    f32Out[off + 21 * TILES_PAD + i] = maxResTile[i];
    f32Out[off + 23 * TILES_PAD + i] = Math.min(2.0, atkCov[i]);
    f32Out[off + 24 * TILES_PAD + i] = Math.min(2.0, healCov[i]);
    const thr = Math.min(3.0, f32Out[off + 25 * TILES_PAD + i]);
    f32Out[off + 25 * TILES_PAD + i] = thr;
    f32Out[off + 30 * TILES_PAD + i] = Math.max(0.0, thr - 0.5 * Math.min(2.0, atkCov[i]));
  }
  off += GRID_CH * TILES_PAD;

  // 2. Squad [8, 37] + Action Masks
  const mDeploySlot = new Float32Array(N_SLOTS);
  const mSkillOnSlot = new Float32Array(N_SLOTS);
  const mSkillOffSlot = new Float32Array(N_SLOTS);
  const mRetreatSlot = new Float32Array(N_SLOTS);
  const mDeployTile = new Float32Array(N_SLOTS * TILES_PAD);
  const charLimit = deck?.deployLimit ? deck.deployLimit(content, 0) : (content.level.options.characterLimit ?? 8);
  let readyManualCount = 0;

  for (let k = 0; k < N_SLOTS; k++) {
    const sBase = off + k * SQUAD_DIM;
    const key = deckKeys[k];
    if (!key) {
      f32Out.fill(0, sBase, sBase + SQUAD_DIM);
      continue;
    }
    const opM = opMetaList[k];
    const stFeats = opStaticFeatsList[k];
    const u = opByKey.get(key);
    const card = p.cards[key];
    const readyFrame = card?.ready ?? 0;
    const deployed = u != null;
    const redeploying = !deployed && w.frame < readyFrame;
    const ready = !deployed && !redeploying;
    const opDef = content.operators[key];
    const curCost = (deck?.deployCost && opDef) ? deck.deployCost(content, p, key, w) : opM.cost;
    const tr = (traits?.traitOfDef && opDef) ? (traits.traitOfDef(opDef) ?? {}) : {};

    // Action legality first so visionCoarse keeps sp >= 1.0 when mSkillOnSlot == 1!
    if (ready && p.cost >= curCost && (tr.free || p.deployed.length < charLimit)) {
      let anyTile = false;
      const cmd = { type: 'deploy', op: key, row: 0, col: 0, dir: DIR.RIGHT };
      for (let r = 0; r < geom.H; r++) {
        const rBase = r * W_PAD;
        for (let c = 0; c < geom.W; c++) {
          const idx = rBase + c;
          if (allyPresent[idx] > 0.5) continue;
          if (fitsTile ? !fitsTile(content, key, r, c) : geom.staticCh0_6[(stFeats[1] > 0.5 ? 1 : 2) * TILES_PAD + idx] === 0) continue;
          cmd.row = r; cmd.col = c;
          if (deployProblem(w, content, 0, cmd) === null) {
            mDeployTile[k * TILES_PAD + idx] = 1.0;
            anyTile = true;
          }
        }
      }
      if (anyTile) mDeploySlot[k] = 1.0;
    }
    if (deployed) {
      mRetreatSlot[k] = 1.0;
      if (skills?.canStart ? skills.canStart(content, u, 'MANUAL') : (opM.isManual && u.skill && !u.skill.active && u.skill.sp >= (u.skill.cost ?? opM.skillCost))) {
        mSkillOnSlot[k] = 1.0;
        readyManualCount++;
      }
      if (skills?.canClose ? skills.canClose(content, u) : (opM.canStop && u.skill && u.skill.active)) {
        mSkillOffSlot[k] = 1.0;
      }
    }

    f32Out.set(stFeats, sBase);
    let hpR = deployed ? Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp))) : 0;
    const skCostNow = Math.max(1, u?.skill?.cost ?? opM.skillCost);
    let spR = (deployed && u.skill) ? Math.min(1.0, u.skill.sp / skCostNow) : 0;
    let ammoR = (deployed && u.skill?.active && opM.isAmmo) ? Math.min(1.0, (u.skill.ammo ?? 0) / opM.maxAmmo) : 0;
    if (visionCoarse && rng) {
      if (deployed) hpR = Math.max(0, Math.min(1, hpR + (rng() * 2 - 1) * 0.04));
      if (deployed) spR = Math.max(0, Math.min(1, spR + (rng() * 2 - 1) * 0.04));
      if (mSkillOnSlot[k] > 0.5) spR = 1.0; // crisp ready icon on Android!
      ammoR = 0.0; // unreadable at 0.5x resolution
    }

    const dOff = sBase + OP_STATIC_DIM;
    f32Out[dOff + 0] = ready ? 1 : 0;
    f32Out[dOff + 1] = deployed ? 1 : 0;
    f32Out[dOff + 2] = redeploying ? 1 : 0;
    f32Out[dOff + 3] = Math.max(-1.0, Math.min(1.0, (p.cost - curCost) / 30.0));
    f32Out[dOff + 4] = hpR;
    f32Out[dOff + 5] = spR;
    f32Out[dOff + 6] = (deployed && u.skill?.active) ? 1 : 0;
    f32Out[dOff + 7] = ammoR;
    f32Out[dOff + 8] = redeploying ? Math.min(1.0, (readyFrame - w.frame) / (70 * 30)) : 0;
    f32Out[dOff + 9] = (deployed && u.skill?.active && opM.canStop) ? 1 : 0;
    f32Out[dOff + 10] = slotBlockLoad[k]; // NEW: Myrtle sees she is blocking -> holds S1!
  }
  off += N_SLOTS * SQUAD_DIM;

  // 3. Global [19]
  const maxLife = content.level.options.maxLifePoint ?? 3;
  const dpRate = 1.0 / Math.max(0.5, content.level.options.costIncreaseTime ?? 1.0);
  f32Out[off + 0] = p.cost / 99.0;
  f32Out[off + 1] = Math.min(1.0, dpRate);
  f32Out[off + 2] = p.life / Math.max(1, maxLife);
  f32Out[off + 3] = kills / Math.max(1, geom.totalEnemies);
  f32Out[off + 4] = leaks / Math.max(1, maxLife);
  f32Out[off + 5] = Math.min(1.0, frame / MAX_FRAMES);
  f32Out[off + 6] = Math.max(0, charLimit - p.deployed.length) / Math.max(1, charLimit);
  f32Out[off + 7] = Math.min(1.0, activeEnemies / 15.0);
  f32Out[off + 8] = Math.max(0, geom.totalEnemies - spawned) / Math.max(1, geom.totalEnemies);
  f32Out[off + 9] = p.deployed.length / N_SLOTS;
  f32Out[off + 10] = readyManualCount / N_SLOTS;
  f32Out[off + 11] = (geom.H * geom.W) / TILES_PAD;
  f32Out[off + 12] = (trialInfo?.trialIdx ?? 0) / 3.0;
  f32Out[off + 13] = trialInfo?.prevWin ?? 0.0;
  f32Out[off + 14] = trialInfo?.prevLeaksNorm ?? 0.0;
  f32Out[off + 15] = trialInfo?.prevKillsRatio ?? 0.0;
  f32Out[off + 16] = trialInfo?.prevAirRatio ?? 0.0;
  f32Out[off + 17] = trialInfo?.prevHighDefRatio ?? 0.0;
  f32Out[off + 18] = trialInfo?.tTry1EndNorm ?? 0.0;
  off += GLOBAL_DIM;

  // 4. Top-8 High-Threat Entities [8, 16] + int16 tile_idx[8]
  enemyCands.sort((a, b) => b.visThreat - a.visThreat);
  f32Out.fill(0, off, off + N_ENTITIES * ENTITY_DIM);
  i16Out.fill(0, i16Off, i16Off + N_ENTITIES);
  const topN = Math.min(N_ENTITIES, enemyCands.length);
  for (let i = 0; i < topN; i++) {
    const e = enemyCands[i];
    const eb = off + i * ENTITY_DIM;
    f32Out[eb + 0] = e.r / Math.max(1, geom.H - 1);
    f32Out[eb + 1] = e.c / Math.max(1, geom.W - 1);
    f32Out[eb + 2] = e.distNorm;
    f32Out[eb + 3] = e.hpR;
    f32Out[eb + 4] = e.maxHpN;
    f32Out[eb + 5] = e.atkN;
    f32Out[eb + 6] = e.defN;
    f32Out[eb + 7] = e.resN;
    f32Out[eb + 8] = e.isFly;
    f32Out[eb + 9] = e.isBlocked;
    f32Out[eb + 10] = e.isElite;
    f32Out[eb + 11] = e.isBoss;
    f32Out[eb + 12] = e.spdN;
    f32Out[eb + 13] = Math.min(2.0, atkCov[e.idx]);
    f32Out[eb + 14] = Math.min(2.0, healCov[e.idx]);
    f32Out[eb + 15] = 1.0; // valid flag (model derives pad_mask from feats[..., -1] < 0.5!)
    i16Out[i16Off + i] = e.idx;
  }
  off += N_ENTITIES * ENTITY_DIM;

  // 5. Event Bank [64, 15] + int16 tile_idx[64]
  if (trialInfo?.evFeats && trialInfo?.evTiles) {
    f32Out.set(trialInfo.evFeats, off);
    i16Out.set(trialInfo.evTiles, i16Off + N_ENTITIES);
  } else {
    f32Out.fill(0, off, off + N_EVENTS * EVENT_DIM);
    i16Out.fill(0, i16Off + N_ENTITIES, i16Off + N_ENTITIES + N_EVENTS);
  }
  off += N_EVENTS * EVENT_DIM;

  // 6. Action Masks [4 + 32 + 1120]
  f32Out[off + 0] = mDeploySlot.some((v) => v > 0) ? 1 : 0;
  f32Out[off + 1] = mSkillOnSlot.some((v) => v > 0) ? 1 : 0;
  f32Out[off + 2] = mSkillOffSlot.some((v) => v > 0) ? 1 : 0;
  f32Out[off + 3] = mRetreatSlot.some((v) => v > 0) ? 1 : 0;
  off += 4;
  f32Out.set(mDeploySlot, off); off += N_SLOTS;
  f32Out.set(mSkillOnSlot, off); off += N_SLOTS;
  f32Out.set(mSkillOffSlot, off); off += N_SLOTS;
  f32Out.set(mRetreatSlot, off); off += N_SLOTS;
  f32Out.set(mDeployTile, off); off += N_SLOTS * TILES_PAD;

  // 7. 8-dim Range-Aware Dir Geometry quantized into Uint8Array (val * 64)
  const kStart = onlySlot >= 0 ? onlySlot : 0;
  const kEnd = onlySlot >= 0 ? onlySlot + 1 : N_SLOTS;
  const u8Total = onlySlot >= 0 ? DIR_BIAS_ONE_U8 : DIR_BIAS_ALL_U8;
  dirU8Out.fill(0, dirU8Off, dirU8Off + u8Total);

  for (let k = kStart; k < kEnd; k++) {
    if (!deckKeys[k] || (onlySlot < 0 && mDeploySlot[k] === 0)) continue;
    const opM = opMetaList[k];
    const perTile = opReachTables[k];
    if (!perTile) continue;
    const slotBase = onlySlot >= 0 ? dirU8Off : (dirU8Off + k * DIR_BIAS_ONE_U8);

    for (let t = 0; t < TILES_PAD; t++) {
      if (mDeployTile[k * TILES_PAD + t] === 0 || !perTile[t]) continue;
      // ch7: tile_ground_exposure (penalizes placing ranged ops on LOWLAND ground path tiles like CE-6 ALL tiles!)
      let groundExp = 0.0;
      if (opM.isRanged && geom.isHighland[t] < 0.5) {
        groundExp = geom.groundPathMask[t] > 0 ? 1.0 : 0.5;
      }

      const tBase = slotBase + t * 4 * DIR_GEOM_DIMS;
      for (let d = 0; d < 4; d++) {
        const rInfo = perTile[t][d];
        const db = tBase + d * DIR_GEOM_DIMS;

        if (opM.isHeal) {
          // Pure Medic: ZERO out all enemy/path channels so Medics NEVER face away toward empty roads!
          let healVal = 0.0;
          for (let j = 0; j < rInfo.keys.length; j++) {
            const tk = rInfo.keys[j];
            if (allyPresent[tk] > 0.5) {
              const uncoveredBoost = healCov[tk] < 0.1 ? 2.0 : 0.7;
              healVal += allyInjured[tk] * uncoveredBoost;
            }
          }
          healVal = healVal / 2.5 + rInfo.meleeTileCov * 0.18;
          dirU8Out[db + 5] = quantU8(Math.min(3.5, healVal));
          dirU8Out[db + 7] = quantU8(groundExp);
          continue;
        }

        let gF = 0, aF = 0, mDef = 0, mRes = 0, injA = 0, uncovUrg = 0;
        for (let j = 0; j < rInfo.keys.length; j++) {
          const tk = rInfo.keys[j];
          gF += groundTile[tk];
          if (opM.canHitAir) aF += airTile[tk];
          if (maxDefTile[tk] > mDef) mDef = maxDefTile[tk];
          if (maxResTile[tk] > mRes) mRes = maxResTile[tk];
          injA += allyInjured[tk];
          const pVal = opM.canHitAir ? (geom.groundPathMask[tk] + geom.airPathMask[tk]) : geom.groundPathMask[tk];
          if (pVal > 0) {
            // Uncovered urgency: discounts saturated lanes by 1/(1+atkCov) -> drives 2-lane splitting on 7-5!
            uncovUrg += pVal * Math.pow(URGENCY_ETA, geom.distRaw[tk]) / (1.0 + atkCov[tk]);
          }
        }
        if (opM.dropsBlockOnSkill) uncovUrg *= 0.15;

        dirU8Out[db + 0] = quantU8(rInfo.pathCov);
        dirU8Out[db + 1] = quantU8(Math.min(2.5, gF / 3.0));
        dirU8Out[db + 2] = quantU8(Math.min(2.5, aF / 2.0));
        dirU8Out[db + 3] = quantU8(mDef);
        dirU8Out[db + 4] = quantU8(mRes);
        dirU8Out[db + 5] = quantU8(Math.min(2.5, injA / 3.0));
        dirU8Out[db + 6] = quantU8(Math.min(3.5, uncovUrg / 5.0));
        dirU8Out[db + 7] = quantU8(groundExp);
      }
    }
  }

  return { mDeploySlot, mSkillOnSlot, mSkillOffSlot, mRetreatSlot, mDeployTile, activeEnemies };
}

/** Compress a list of raw episode events into fixed [64, 15] Float32 + [64] Int16 arrays + [140] prevFailHeatmap. */
export function buildEventBankAndHeatmap(rawEvents, geom, summary) {
  const evFeats = new Float32Array(N_EVENTS * EVENT_DIM);
  const evTiles = new Int16Array(N_EVENTS);
  const failHeatmap = new Float32Array(TILES_PAD);

  // Build Gaussian failure heatmap around LEAK & OP_DIED coordinates
  for (const ev of rawEvents) {
    if (ev.type === EV_LEAK || ev.type === EV_OP_DIED) {
      const amp = ev.type === EV_LEAK ? 1.0 : 0.65;
      for (let r = 0; r < geom.H; r++) {
        for (let c = 0; c < geom.W; c++) {
          const d2 = (r - ev.r) ** 2 + (c - ev.c) ** 2;
          if (d2 <= 6) {
            const idx = r * W_PAD + c;
            failHeatmap[idx] = Math.min(2.0, failHeatmap[idx] + amp * Math.exp(-d2 / 2.0));
          }
        }
      }
    }
  }

  // Priority-sort events so LEAK > OP_DIED > ELITE > AIR_WAVE > WAVE_SPAWN always survive truncation to 63 (+1 summary)!
  const prio = (t) => (t === EV_LEAK ? 5 : t === EV_OP_DIED ? 4 : t === EV_ELITE_SPAWN ? 3 : t === EV_AIR_WAVE ? 2 : 1);
  const sorted = [...rawEvents].sort((a, b) => prio(b.type) - prio(a.type) || a.tSec - b.tSec);
  const kept = sorted.slice(0, N_EVENTS - 1).sort((a, b) => a.tSec - b.tSec);

  const writeSlot = (slotIdx, ev) => {
    const b = slotIdx * EVENT_DIM;
    evFeats[b + ev.type] = 1.0;
    // ch6 reserved on GPU for dynamic delta_t; store 0 here, ch7 holds t_event / 300!
    evFeats[b + 6] = 0.0;
    evFeats[b + 7] = Math.min(1.5, (ev.tSec ?? 0) / 300.0);
    evFeats[b + 8] = Math.max(0, Math.min(1, (ev.r ?? 0) / Math.max(1, geom.H - 1)));
    evFeats[b + 9] = Math.max(0, Math.min(1, (ev.c ?? 0) / Math.max(1, geom.W - 1)));
    evFeats[b + 10] = ev.isFly ?? 0.0;
    evFeats[b + 11] = Math.min(2.0, ev.defN ?? 0.0);
    evFeats[b + 12] = Math.min(1.0, ev.resN ?? 0.0);
    evFeats[b + 13] = Math.min(3.0, ev.weight ?? 1.0);
    evFeats[b + 14] = 1.0; // valid flag (model derives pad_mask via feats[..., -1] < 0.5!)
    const rr = Math.max(0, Math.min(geom.H - 1, Math.round(ev.r ?? 0)));
    const cc = Math.max(0, Math.min(geom.W - 1, Math.round(ev.c ?? 0)));
    evTiles[slotIdx] = rr * W_PAD + cc;
  };

  for (let i = 0; i < kept.length; i++) writeSlot(i, kept[i]);
  if (summary && kept.length < N_EVENTS) {
    writeSlot(kept.length, {
      type: EV_EP_SUMMARY,
      tSec: summary.tEndSec ?? 0,
      r: 0, c: 0,
      isFly: summary.airRatio ?? 0,
      defN: summary.highDefRatio ?? 0,
      resN: summary.leaksNorm ?? 0,
      weight: summary.killsRatio ?? 0,
    });
  }
  return { evFeats, evTiles, failHeatmap };
}
