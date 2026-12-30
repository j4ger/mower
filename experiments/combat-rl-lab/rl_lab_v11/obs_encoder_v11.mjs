/**
 * V11 Single-Source Observation, Aggro/Range & Geometry Encoder (shared by sim_worker_v11 & bc_replay_worker_v11).
 *
 * Frozen V11 Contract:
 *  - H_PAD=10, W_PAD=14, TILES_PAD=140, N_SLOTS=8, GRID_CH=38
 *    ch0..35: V10.5 channels (under visionCoarse, ALSO masks ch22 isElite/isBoss -> 0.0)
 *    ch36:    ranged_enemy_threat_zone = clamp(rangedThreat / 3.0, 0, 1)
 *    ch37:    ally_aggro_rank = 0.0 if no ally, else clamp(0.5 * deployOrderRank + 0.5 * effTauntNorm, 0.05, 1.0)
 *  - OP_STATIC_DIM = 45 (fixed isForever & skillDpsMult + [43] baseTauntNorm + [44] hasSelfShieldOrInvuln)
 *  - SQUAD_DYN_DIM = 14 -> SQUAD_DIM = 59
 *    dOff+0..10: V10.5 dynamic dims
 *    dOff+11:    deployOrderRank (0 if not deployed, else (rank_by_born + 1) / n_deployed -> 1.0 = LAST deployed)
 *    dOff+12:    effectiveTauntNorm (0 if not deployed, else clamp((effTaunt + 1.0) / 3.0, 0, 1))
 *    dOff+13:    underRangedFire (1.0 if hit by ranged enemy in last 90f OR current aggro target of active ranged enemy in range)
 *  - ENTITY_DIM    = 18 ([0..14] V10.5 w/ visionCoarse zeroing isElite[10]&isBoss[11], [15] isRangedEnemy, [16] enemyRangeNorm, [17] valid=1.0)
 *  - GLOBAL_DIM    = 27 (under visionCoarse, glob[8] replaced with phone-faithful max(0, 1 - (frame/30)/180) while priv_obs[27] keeps exact cleanRemR)
 *  - PRIV_DIM      = 36 (Training-only Asymmetric Privileged Critic vector, ALWAYS clean oracle)
 *  - DIR_GEOM_DIMS = 12 ([0..9] V10.5 + [10] exactAirPathCov + [11] chokeCov)
 *  - I16_OBS_LEN   = 80 (entity_tiles[8] + event_tiles[64] + squad_tiles[8])
 *  - F32_OBS_LEN   = 8,115 floats; ENV_META_FLOATS = 16; DIR_BIAS_ONE_U8 = 6,720 bytes
 */

export const H_PAD = 10;
export const W_PAD = 14;
export const TILES_PAD = H_PAD * W_PAD; // 140
export const N_SLOTS = 8;
export const GRID_CH = 38;
export const OP_STATIC_DIM = 45;
export const SQUAD_DYN_DIM = 14;
export const SQUAD_DIM = OP_STATIC_DIM + SQUAD_DYN_DIM; // 59
export const STAGE_PREVIEW_DIM = 8;
export const GLOBAL_DIM = 19 + STAGE_PREVIEW_DIM; // 27
export const N_ENTITIES = 8;
export const ENTITY_DIM = 18;
export const N_EVENTS = 64;
export const EVENT_DIM = 15;
export const DIR_GEOM_DIMS = 12;
export const PRIV_DIM = 36;
export const MAX_FRAMES = 9000;
export const ETA = 0.92;
export const URGENCY_ETA = 0.97;
export const ALLY_COLLIDER_RADIUS = 0.25;

export const F32_OBS_LEN =
  GRID_CH * TILES_PAD +      // 5320
  N_SLOTS * SQUAD_DIM +      // 472
  GLOBAL_DIM +               // 27
  N_ENTITIES * ENTITY_DIM +  // 144
  N_EVENTS * EVENT_DIM +     // 960
  4 +                        // mask_type
  4 * N_SLOTS +              // mask_slot (32)
  N_SLOTS * TILES_PAD +      // mask_tile (1120)
  PRIV_DIM;                  // priv_obs (36) -> total 8115 floats

export const I16_OBS_LEN = N_ENTITIES + N_EVENTS + N_SLOTS; // 80 int16 = 160 bytes
export const DIR_BIAS_ONE_U8 = TILES_PAD * 4 * DIR_GEOM_DIMS;           // 6720 bytes
export const DIR_BIAS_ALL_U8 = N_SLOTS * DIR_BIAS_ONE_U8;               // 53760 bytes

export const ENV_META_FLOATS = 16;
// [rew, done, win, 3*, kr, leaks, skills, opDied, leaked, doneStageIdx, isTry2, isBalanced, trialRet, hasEv, obsStageIdx, visionCoarse]

// Event types (6-dim one-hot in event[0..5])
export const EV_WAVE_SPAWN = 0;
export const EV_AIR_WAVE = 1;
export const EV_ELITE_SPAWN = 2;
export const EV_LEAK = 3;
export const EV_OP_DIED = 4;
export const EV_EP_SUMMARY = 5;

// Spawn schedule bitflags (Uint8Array)
const SF_AIR = 1 << 0;
const SF_HIGH_DEF = 1 << 1;
const SF_HIGH_RES = 1 << 2;
const SF_ELITE = 1 << 3;
const SF_BOSS = 1 << 4;

const DIR_NAME_TO_IDX = { UP: 0, RIGHT: 1, DOWN: 2, LEFT: 3 };

// Worker-scoped scratch buffers (zero GC allocations in hot step loop)
const _opByKey = new Map();
const _deployedOps = [];
const _slotDeployRank = new Float32Array(N_SLOTS);
const _slotEffTauntNorm = new Float32Array(N_SLOTS);
const _slotUnderRanged = new Float32Array(N_SLOTS);
const _atkCov = new Float32Array(TILES_PAD);
const _healCov = new Float32Array(TILES_PAD);
const _invAtkCov = new Float32Array(TILES_PAD);
const _physDpsCov = new Float32Array(TILES_PAD);
const _artsDpsCov = new Float32Array(TILES_PAD);
const _healDpsCov = new Float32Array(TILES_PAD);
const _antiAirCov = new Float32Array(TILES_PAD);
const _rangedThreatTile = new Float32Array(TILES_PAD);
const _allyAggroTile = new Float32Array(TILES_PAD);
const _allyInjured = new Float32Array(TILES_PAD);
const _allyPresent = new Float32Array(TILES_PAD);
const _slotBlockLoad = new Float32Array(N_SLOTS);
const _groundTile = new Float32Array(TILES_PAD);
const _airTile = new Float32Array(TILES_PAD);
const _maxDefTile = new Float32Array(TILES_PAD);
const _maxResTile = new Float32Array(TILES_PAD);
const _cleanThreatTile = new Float32Array(TILES_PAD);
const _tileThreatExp = new Float32Array(TILES_PAD);
const _tilePicked = new Uint8Array(TILES_PAD);
const _dedupTop8 = new Array(N_ENTITIES);
const _dedupOverflow = [];
const _mDeploySlot = new Float32Array(N_SLOTS);
const _mSkillOnSlot = new Float32Array(N_SLOTS);
const _mSkillOffSlot = new Float32Array(N_SLOTS);
const _mRetreatSlot = new Float32Array(N_SLOTS);
const _mDeployTile = new Float32Array(N_SLOTS * TILES_PAD);
const _enemyPool = [];
const _enemyCands = [];
const _privWaveBuckets = new Float32Array(24);
const _cmdReusable = { type: 'deploy', op: '', row: 0, col: 0, dir: 1 };

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function num(v, def = 0) {
  return Number.isFinite(v) ? v : def;
}

export function isEnemyDefRanged(eDef, uBase = null) {
  const aw = uBase?.applyWay ?? eDef?.applyWay ?? 'MELEE';
  const rr = num(uBase?.rangeRadius ?? eDef?.rangeRadius, 0);
  return aw !== 'MELEE' && rr > 0;
}

export function enemyWeightOf(eDef) {
  if (!eDef) return 1.0;
  if (eDef.levelType === 'BOSS') return 5.0;
  if (eDef.levelType === 'ELITE') return 2.5;
  return 1.0;
}

export function patchBearerBlockZero(content) {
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

/** Patch a single operator definition (used for zero-matchContent operator cache at boot). */
export function patchSingleBearerOp(op) {
  if (!op || op.branch !== 'bearer') return op;
  const prevTrait = op.trait ?? {};
  const prevWhiles = Array.isArray(prevTrait.whiles) ? prevTrait.whiles : [];
  const already = prevWhiles.some((wh) => wh?.when === 'inSkill' && wh?.mods?.blockCntMul === 0);
  if (already) return op;
  return {
    ...op,
    trait: {
      ...prevTrait,
      whiles: [{ when: 'inSkill', mods: { blockCntMul: 0 } }, ...prevWhiles],
    },
  };
}

/**
 * Extract stage-independent rotated relative offsets [dr0, dc0, dr1, dc1, ...] for all 4 directions
 * using @aue/sim's exact placedReach on a virtual 21x21 grid centered at (10, 10) for 100% parity!
 */
export function extractRangeOffsets4(simMod, opDef, rangeOverride = null) {
  const G = 21;
  const C = 10;
  const DIRS = [simMod.DIR.UP, simMod.DIR.RIGHT, simMod.DIR.DOWN, simMod.DIR.LEFT];
  const dummyKey = '__op__';
  const defUse = rangeOverride ? { ...opDef, range: rangeOverride } : opDef;
  const dummyContent = {
    level: { height: G, width: G },
    operators: { [dummyKey]: defUse },
  };
  const out = new Array(4);
  for (let d = 0; d < 4; d++) {
    const res = simMod.placedReach(dummyContent, dummyKey, C, C, DIRS[d]);
    const arr = new Int8Array(res.keys.size * 2);
    let idx = 0;
    for (const rawKey of res.keys) {
      const rr = Math.floor(rawKey / G);
      const cc = rawKey % G;
      arr[idx++] = rr - C;
      arr[idx++] = cc - C;
    }
    out[d] = arr;
  }
  return out;
}

/**
 * Extract unified 45-dim static operator+skill feature vector & runtime metadata.
 * V11 fixes:
 *  - isForever no longer triggers on instant/next-attack skills with duration=-1 (Warfarin S2, Ceobe S1, Ifrit S2 == 0;
 *    Thorns S3, Blaze S2, Mountain S2 == 1).
 *  - skillDpsMult merges simMod.skills.statMods(bb) with exMods so batMul (Ceobe S2), batPct (Dusk S3), batFlat (Exusiai S3)
 *    are 100% faithful to @aue/sim!
 *  - Adds [43] baseTauntNorm and [44] hasSelfShieldOrInvuln.
 */
export function extractOpStaticAndMeta(simMod, op, shortName = '', grp = 0, rawDesc = '', talentDesc = '') {
  const tr = simMod.traits.traitOfDef(op) ?? {};
  const sk = op.skill ?? {};
  const bb = sk.bb ?? {};
  const ex = sk.extra ?? {};
  const exMods = ex.mods ?? {};
  const exAtk = ex.attack ?? {};
  const prof = op.profession ?? '';
  const branch = op.branch ?? '';
  const cleanDesc = String(rawDesc ?? '').replace(/<[^>]*>/g, '');
  const cleanTalDesc = String(talentDesc ?? '').replace(/<[^>]*>/g, '');

  const isHealPure = (prof === 'MEDIC' || !!tr.heal) ? 1 : 0;
  const isNoAttack = tr.noAttack ? 1 : 0;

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
  const spCost = Math.max(0, num(sk.cost, 0));
  const skillCost = Math.max(1, spCost);
  const initSp = Math.max(0, num(sk.init, 0));
  const dur = num(sk.duration, 0);

  // V11 FIX: Never treat dur === -1 on instant / next-attack skills as forever!
  // Check @aue/content's sk.forever, Chinese forever/toggle phrasing, and ramp-to-forever bb keys (e.g. Thorns S3).
  const hasRampForeverBb = Object.keys(bb).some((k) => k.endsWith('.duration') && bb[k] === -1);
  const descForeverOrToggle = /持续时间无限|无限持续|状态和初始状态间切换/.test(cleanDesc);
  const isForever = (
    skType !== 'PASSIVE' &&
    !isAmmo &&
    (!!sk.forever || descForeverOrToggle || hasRampForeverBb)
  ) ? 1 : 0;

  const maxAmmo = Math.max(1, num(bb['attack@trigger_time'] ?? bb.trigger_time ?? bb.cnt ?? bb.ammo ?? bb.times, 1));
  const canHitAir = (!isHealPure && !tr.noAttack && !!tr.antiAir) ? 1 : 0;

  const isBaseArts = (
    op.dmgType === 'arts' ||
    prof === 'CASTER' ||
    prof === 'SUPPORT'
  ) ? 1 : 0;
  const skillMakesArts = (
    !!tr.skillArts ||
    exAtk.type === 'arts' ||
    exAtk.type === 'true' ||
    (ex.bursts?.some((b) => b.type === 'arts' || b.type === 'true') ?? false)
  ) ? 1 : 0;
  const isArts = (isBaseArts || skillMakesArts) ? 1 : 0;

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

  const dropsBlockOnSkill = (
    branch === 'bearer' ||
    exMods.blockCntMul === 0 ||
    num(bb.block_cnt, 0) < 0 ||
    num(exMods.blockCnt, 0) < 0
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

  const hasHealSkillOrTrait = (
    isHealPure ||
    branch === 'guardian' ||
    !!ex.heal ||
    !!ex.allyHeal ||
    !!sk.heal ||
    num(bb.heal_scale, 0) > 0 ||
    num(bb['attack@heal_scale'], 0) > 0 ||
    num(bb.hp_recovery_per_sec, 0) > 0 ||
    num(bb.hp_recovery_per_sec_by_max_hp_ratio, 0) > 0 ||
    num(exAtk.selfHeal, 0) > 0
  ) ? 1 : 0;

  const strictlyUnhealable = (
    !!tr.unhealable ||
    branch === 'musha' ||
    branch === 'unyield' ||
    branch === 'reaper'
  ) ? 1 : 0;

  const isUnhealableOrSelfSustain = (
    strictlyUnhealable ||
    num(bb.hp_recovery_per_sec, 0) > 0 ||
    num(bb.hp_recovery_per_sec_by_max_hp_ratio, 0) > 0 ||
    num(exAtk.selfHeal, 0) > 0
  ) ? 1 : 0;

  const hasCostSpend = num(sk.spend, 0) > 0;
  const isDpGenerator = (
    !hasCostSpend && (
      branch === 'bearer' ||
      branch === 'pioneer' ||
      !!ex.costGain ||
      num(ex.cost, 0) > 0 ||
      num(bb.cost, 0) > 0
    )
  ) ? 1 : 0;

  // V11 FIX: Merge simMod.skills.statMods(bb) with exMods so batMul / batPct / batFlat match @aue/sim!
  const bat = Math.max(0.4, num(op.baseAttackTime ?? op.attackInterval, 1.2));
  const atk = num(op.atk, 400);
  const dpsNorm = Math.min(2.5, (atk / bat) / 1000.0);

  const effMods = {
    ...(simMod.skills?.statMods ? simMod.skills.statMods(bb) : {}),
    ...exMods,
  };
  const rawAtkScale = num(bb.atk_scale ?? bb['attack@atk_scale'], 1.0);
  const rawAtkPct = Math.max(0, num(bb.atk, 0), num(effMods.atkPct, 0));
  const atkScale = Math.max(1.0, rawAtkScale * (1.0 + rawAtkPct));
  const hits = Math.max(
    1.0,
    num(bb.times ?? bb['attack@times'] ?? bb.attack_times ?? exAtk.times ?? exAtk.hits, 1.0),
  );
  const aspdBonus = Math.max(0, num(bb.attack_speed, 0), num(effMods.aspd, 0));
  const aspdMul = 1.0 + aspdBonus / 100.0;
  const batFlat = num(effMods.batFlat, 0);
  const batPct = num(effMods.batPct, 0);
  const batMulVal = num(effMods.batMul, 0) > 0 ? effMods.batMul : 1.0;
  const effBat = Math.max(0.15, (bat + batFlat) * Math.max(0.2, 1.0 + batPct) * batMulVal);
  const batSpeedMul = clamp(bat / effBat, 0.5, 2.5);
  const skillDpsMult = clamp(atkScale * hits * aspdMul * batSpeedMul, 1.0, 5.0);
  const skillDpsMultEst = skillDpsMult / 5.0;

  const skillCycleUptime = isForever
    ? 1.0
    : (dur > 0 ? dur / (dur + skillCost) : (1.0 / (1.0 + skillCost * 0.25)));

  // V11 NEW [43]: baseTauntNorm (matches @aue/sim base.tauntLevel + talent/trait taunt)
  const baseTaunt =
    num(op.tauntLevel ?? op.taunt, 0) +
    num(op.talentMods?.taunt, 0) +
    num(op.talentBb?.taunt_level, 0) +
    num(tr.taunt, 0);
  const baseTauntNorm = clamp((baseTaunt + 1.0) / 3.0, 0.0, 1.0);

  // V11 NEW [44]: hasSelfShieldOrInvuln
  const hasSelfShieldOrInvuln = (
    !!ex.barrier ||
    !!ex.flags?.undying ||
    !!tr.shield ||
    !!op.talentTrait?.shield ||
    /护盾|锁血|不死/.test(`${cleanDesc} ${cleanTalDesc}`)
  ) ? 1 : 0;

  // Base range geometry (facing RIGHT: dx = forward col, dy = lateral row)
  const baseRangeCells = Array.isArray(op.range) && op.range.length > 0 ? op.range.length : 1;
  let maxDepth = 0;
  let minDx = 0;
  let minDy = 0;
  let maxDy = 0;
  if (Array.isArray(op.range) && op.range.length > 0) {
    minDx = Infinity;
    minDy = Infinity;
    maxDy = -Infinity;
    for (const cell of op.range) {
      const dx = Array.isArray(cell) ? cell[0] : (cell.dx ?? cell.col ?? 0);
      const dy = Array.isArray(cell) ? cell[1] : (cell.dy ?? cell.row ?? 0);
      if (dx > maxDepth) maxDepth = dx;
      if (dx < minDx) minDx = dx;
      if (dy < minDy) minDy = dy;
      if (dy > maxDy) maxDy = dy;
    }
    if (!Number.isFinite(minDx)) minDx = 0;
    if (!Number.isFinite(minDy)) { minDy = 0; maxDy = 0; }
  }
  const maxSpanY = Math.max(0, maxDy - minDy);
  const maxBackX = Math.max(0, -minDx);
  const rangeDepthNorm = clamp(maxDepth / 5.0, 0.0, 1.5);
  const rangeWidthNorm = clamp(maxSpanY / 5.0, 0.0, 1.5);
  const rangeBackNorm = clamp(maxBackX / 3.0, 0.0, 1.5);
  const isCorridorBeam = (maxDepth >= 3 && maxSpanY <= 0.5) ? 1 : 0;

  // Skill range delta / expand / shrink
  const rangeAll = !!sk.rangeAll;
  const rangeExtend = Math.max(0, num(bb.ability_range_forward_extend, 0), num(effMods.rangeExtend, 0));
  const hasExplicitRange = Array.isArray(sk.range) && sk.range.length > 0;
  const skillRangeCells = rangeAll
    ? 140
    : hasExplicitRange
      ? sk.range.length
      : (baseRangeCells + rangeExtend);
  const rangeExpand = (rangeAll || skillRangeCells > baseRangeCells || rangeExtend > 0) ? 1 : 0;
  const rangeShrink = (!rangeAll && hasExplicitRange && skillRangeCells < baseRangeCells) ? 1 : 0;
  const rangeDeltaNorm = rangeAll
    ? 2.0
    : clamp((skillRangeCells - baseRangeCells) / 12.0, -1.0, 2.0);

  // Stage-independent rotated relative offsets (100% placedReach parity)
  const baseRelOffsets = extractRangeOffsets4(simMod, op, null);
  const skillRelOffsets = (!rangeAll && hasExplicitRange)
    ? extractRangeOffsets4(simMod, op, sk.range)
    : null;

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
  feats[11] = Math.min(1.5, baseRangeCells / 12.0);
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
  feats[25] = rangeExpand;
  feats[26] = clamp(spCost / 50.0, 0.0, 2.0);
  feats[27] = clamp(initSp / skillCost, 0.0, 1.0);
  feats[28] = isForever ? 1.5 : clamp(Math.max(0, dur) / 40.0, 0.0, 2.0);
  feats[29] = isForever;
  feats[30] = isAuto;
  feats[31] = isPassive;
  feats[32] = spTypeTime;
  feats[33] = spTypeAttack;
  feats[34] = spTypeHurt;
  feats[35] = isAmmo;
  feats[36] = rangeDeltaNorm;
  feats[37] = addsDefOrBlock;
  feats[38] = rangeWidthNorm;
  feats[39] = rangeBackNorm;
  feats[40] = isCorridorBeam;
  feats[41] = rangeShrink;
  feats[42] = strictlyUnhealable;
  feats[43] = baseTauntNorm;
  feats[44] = hasSelfShieldOrInvuln;

  const canDeployMelee = (op.position === 'ALL' || op.position === 'MELEE' || !!tr.meleeTiles) ? 1 : 0;
  const canDeployRanged = (op.position === 'ALL' || op.position === 'RANGED' || !!tr.rangedTiles) ? 1 : 0;

  const meta = {
    key: op.id ?? '',
    short: shortName,
    grp,
    isHeal: isHealPure,
    isNoAttack,
    isRanged: op.position === 'RANGED' ? 1 : 0,
    canDeployMelee,
    canDeployRanged,
    isBaseArts,
    isArts,
    skillMakesArts,
    canHitAir,
    dropsBlockOnSkill,
    strictlyUnhealable,
    isDpGenerator,
    isManual,
    canStop,
    isAmmo,
    isForever,
    hasSelfShieldOrInvuln,
    baseTaunt,
    baseTauntNorm,
    skillCost,
    maxAmmo,
    cost: op.cost ?? 10,
    bat,
    baseDpsNorm: dpsNorm,
    skillDpsMult,
    baseRelOffsets,
    skillRelOffsets,
    skillRangeAll: rangeAll,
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

  const distRaw = new Float32Array(TILES_PAD);
  const distField = new Float32Array(TILES_PAD);
  let maxDist = 1;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      let d = 0;
      if (goalTiles.length) {
        d = 999;
        for (let gi = 0; gi < goalTiles.length; gi++) {
          const md = Math.abs(r - goalTiles[gi][0]) + Math.abs(c - goalTiles[gi][1]);
          if (md < d) d = md;
        }
      }
      distRaw[r * W_PAD + c] = d;
      if (d > maxDist) maxDist = d;
    }
  }
  for (let i = 0; i < TILES_PAD; i++) distField[i] = distRaw[i] / maxDist;

  const groundPathRaw = new Float32Array(TILES_PAD);
  const airPathRaw = new Float32Array(TILES_PAD);
  const routeInitDist = [];

  const routeSpawnCnt = new Float32Array(Math.max(1, level.routes?.length ?? 1));
  let totalEnemies = 0, totalPoolWeight = 0, totalInitPot = 0;
  let airEnemies = 0, highDefEnemies = 0, highResEnemies = 0, eliteBossEnemies = 0, hasBoss = 0;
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
  let totalAirPathMass = 0.0;
  for (let i = 0; i < TILES_PAD; i++) {
    groundPathMask[i] = groundPathRaw[i] > 0 ? Math.min(1.5, Math.log1p(groundPathRaw[i] / maxG * 3.0)) : 0;
    airPathMask[i] = airPathRaw[i] > 0 ? Math.min(1.5, Math.log1p(airPathRaw[i] / maxA * 3.0)) : 0;
    totalAirPathMass += airPathMask[i];
  }

  // V11: Precompute choke/bottleneck tiles (groundPathMask tiles whose 4-neighbor walkable ground count <= 2)
  const chokeMask = new Float32Array(TILES_PAD);
  let totalChokeMass = 0.0;
  const isWalkableGround = (rr, cc) => {
    if (rr < 0 || rr >= H || cc < 0 || cc >= W) return false;
    const t = level.tiles[rr][cc];
    return t.passable === 'ALL' || t.passable === 'GROUND';
  };
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const pIdx = r * W_PAD + c;
      if (groundPathMask[pIdx] <= 0) continue;
      let nWalk = 0;
      if (isWalkableGround(r - 1, c)) nWalk++;
      if (isWalkableGround(r + 1, c)) nWalk++;
      if (isWalkableGround(r, c - 1)) nWalk++;
      if (isWalkableGround(r, c + 1)) nWalk++;
      if (nWalk <= 2) {
        chokeMask[pIdx] = groundPathMask[pIdx];
        totalChokeMass += groundPathMask[pIdx];
      }
    }
  }

  const urgDecayGround = new Float32Array(TILES_PAD);
  const urgDecayBoth = new Float32Array(TILES_PAD);
  for (let i = 0; i < TILES_PAD; i++) {
    const dec = Math.pow(URGENCY_ETA, distRaw[i]);
    urgDecayGround[i] = groundPathMask[i] * dec;
    urgDecayBoth[i] = (groundPathMask[i] + airPathMask[i]) * dec;
  }

  const spawnEntries = [];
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
        const interval = act.interval ?? 0;
        const actEnd = actStart + Math.max(0, cnt - 1) * interval;
        if (actEnd > fragMaxEnd) fragMaxEnd = actEnd;
        if (act.type !== 'SPAWN') continue;

        const eDef = fullContent.enemies[act.key];
        const w = enemyWeightOf(eDef);
        const rIdx = Math.max(0, Math.min(routeInitDist.length - 1, act.route ?? 0));
        const sd = routeInitDist[rIdx] ?? 10;
        const isAir = (eDef?.motion === 'FLY' || level.routes?.[rIdx]?.motion === 'FLY') ? 1 : 0;
        const dVal = eDef?.def ?? 0;
        const rVal = eDef?.res ?? 0;
        const isHighDef = dVal >= 500 ? 1 : 0;
        const isHighRes = rVal >= 30 ? 1 : 0;
        const isElite = eDef?.levelType === 'ELITE' ? 1 : 0;
        const isBoss = eDef?.levelType === 'BOSS' ? 1 : 0;

        totalEnemies += cnt;
        totalPoolWeight += cnt * w;
        totalInitPot += cnt * w * Math.pow(ETA, sd);
        if (isAir) airEnemies += cnt;
        if (isHighDef) highDefEnemies += cnt;
        if (isHighRes) highResEnemies += cnt;
        if (isElite || isBoss) eliteBossEnemies += cnt;
        if (isBoss) hasBoss = 1;
        sumDef += cnt * dVal;
        sumRes += cnt * rVal;

        const flags =
          (isAir ? SF_AIR : 0) |
          (isHighDef ? SF_HIGH_DEF : 0) |
          (isHighRes ? SF_HIGH_RES : 0) |
          (isElite ? SF_ELITE : 0) |
          (isBoss ? SF_BOSS : 0);
        for (let ci = 0; ci < cnt; ci++) {
          spawnEntries.push({ t: actStart + ci * interval, flags });
        }
      }
      fragCursor = fragMaxEnd;
      if (fragMaxEnd > waveMaxEnd) waveMaxEnd = fragMaxEnd;
    }
    waveCursor = waveMaxEnd + (wave.postDelay ?? 0);
  }
  spawnEntries.sort((a, b) => a.t - b.t);
  const spawnTimeSec = new Float32Array(spawnEntries.length);
  const spawnFlags = new Uint8Array(spawnEntries.length);
  for (let i = 0; i < spawnEntries.length; i++) {
    spawnTimeSec[i] = spawnEntries[i].t;
    spawnFlags[i] = spawnEntries[i].flags;
  }

  const staticCh0_6 = new Float32Array(7 * TILES_PAD);
  const isHighland = new Float32Array(TILES_PAD);
  const isStartFly = new Float32Array(TILES_PAD);
  const meleeTilesList = [];
  const rangedTilesList = [];
  const anyBuildableTilesList = [];
  const allValidTilesList = [];

  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const pIdx = r * W_PAD + c;
      const t = level.tiles[r][c];
      const canM = (t.buildable === 'MELEE' || t.buildable === 'ALL') ? 1 : 0;
      const canR = (t.buildable === 'RANGED' || t.buildable === 'ALL') ? 1 : 0;
      allValidTilesList.push(pIdx);
      if (canM) meleeTilesList.push(pIdx);
      if (canR) rangedTilesList.push(pIdx);
      if (canM || canR) anyBuildableTilesList.push(pIdx);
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

  const buildableMeleeTiles = Int16Array.from(meleeTilesList);
  const buildableRangedTiles = Int16Array.from(rangedTilesList);
  const buildableAnyTiles = Int16Array.from(anyBuildableTilesList);
  const validTiles = Int16Array.from(allValidTilesList);

  const opts = level.options ?? {};
  const denomE = Math.max(1, totalEnemies);
  const airRatio = airEnemies / denomE;
  const highDefRatio = highDefEnemies / denomE;
  const highResRatio = highResEnemies / denomE;
  const eliteBossRatio = eliteBossEnemies / denomE;
  const dpRateNorm = 1.0 / Math.max(0.5, opts.costIncreaseTime ?? 1.0);

  const stagePreview = new Float32Array([
    clamp(totalEnemies / 80.0, 0.0, 2.0),
    clamp(airRatio, 0.0, 2.0),
    clamp(highDefRatio, 0.0, 2.0),
    clamp(highResRatio, 0.0, 2.0),
    clamp(eliteBossRatio, 0.0, 2.0),
    clamp((opts.maxLifePoint ?? 3) / 20.0, 0.0, 2.0),
    clamp(dpRateNorm, 0.0, 2.0),
    clamp(validTiles.length / 140.0, 0.0, 2.0),
  ]);

  return {
    H, W, tileGrid, distRaw, distField,
    groundPathMask, airPathMask, totalAirPathMass,
    chokeMask, totalChokeMass,
    urgDecayGround, urgDecayBoth,
    staticCh0_6, isHighland, isStartFly,
    buildableMeleeTiles, buildableRangedTiles, buildableAnyTiles, validTiles,
    nMeleeTiles: buildableMeleeTiles.length,
    nRangedTiles: buildableRangedTiles.length,
    airRatio, highDefRatio, highResRatio, eliteBossRatio, hasBoss,
    avgDefNorm: Math.min(2.0, (sumDef / denomE) / 1000.0),
    avgResNorm: Math.min(1.0, (sumRes / denomE) / 100.0),
    routeInitDist, totalEnemies, totalPoolWeight, totalInitPot,
    spawnTimeSec, spawnFlags,
    stagePreview,
  };
}

/**
 * Precompute stage-specific base reach, skillReach, (base U skill) union keys, exactAirPathCov (dim 10),
 * chokeCov (dim 11), and static validDeployTiles for a given (stage geom, opMeta) pair.
 */
export function getOpSkillReach(geom, opMeta) {
  const { H, W, groundPathMask, airPathMask, totalAirPathMass, chokeMask, totalChokeMass, staticCh0_6 } = geom;
  let validDeployTiles;
  if (opMeta.canDeployMelee !== undefined && opMeta.canDeployRanged !== undefined) {
    if (opMeta.canDeployMelee && opMeta.canDeployRanged) {
      validDeployTiles = geom.buildableAnyTiles;
    } else if (opMeta.canDeployRanged) {
      validDeployTiles = geom.buildableRangedTiles;
    } else {
      validDeployTiles = geom.buildableMeleeTiles;
    }
  } else {
    validDeployTiles = opMeta.isRanged ? geom.buildableRangedTiles : geom.buildableMeleeTiles;
  }

  const perTile = new Array(TILES_PAD).fill(null);
  const skillReach = new Array(TILES_PAD).fill(null);
  const rel4 = opMeta.baseRelOffsets;
  const skRel4 = opMeta.skillRelOffsets;
  const skRangeAll = !!opMeta.skillRangeAll;
  const seenTile = new Uint8Array(TILES_PAD);
  const hasAirPath = totalAirPathMass > 1e-6;
  const hasChoke = totalChokeMass > 1e-6;
  const chokeDenom = Math.max(1.0, Math.min(4.0, totalChokeMass));

  for (let ti = 0; ti < validDeployTiles.length; ti++) {
    const padIdx = validDeployTiles[ti];
    const r = (padIdx / W_PAD) | 0;
    const c = padIdx % W_PAD;
    const perDir = new Array(4);
    const skPerDir = new Array(4);

    for (let d = 0; d < 4; d++) {
      const rel = rel4[d];
      const padKeys = [];
      let pathCov = 0;
      let meleeTileCov = 0;
      for (let j = 0; j < rel.length; j += 2) {
        const rr = r + rel[j];
        const cc = c + rel[j + 1];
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
      const baseKeys = Int16Array.from(padKeys);
      const scaledPathCov = opMeta.isHeal
        ? 0.0
        : Math.min(3.5, opMeta.dropsBlockOnSkill ? (pathCov / 8.0) * 0.15 : (pathCov / 8.0));
      const baseMeleeCov = Math.min(1.0, meleeTileCov / 4.0);

      let skillKeys;
      let unionKeys;
      let skillPathCov;

      if (skRangeAll) {
        skillKeys = null;
        unionKeys = null;
        skillPathCov = 1.0;
      } else if (skRel4) {
        const sRel = skRel4[d];
        const sPadKeys = [];
        let sPathCov = 0;
        let sMeleeCov = 0;
        for (let j = 0; j < sRel.length; j += 2) {
          const rr = r + sRel[j];
          const cc = c + sRel[j + 1];
          if (rr >= 0 && rr < H && cc >= 0 && cc < W) {
            const pk = rr * W_PAD + cc;
            sPadKeys.push(pk);
            if (!opMeta.isHeal) {
              const pVal = opMeta.canHitAir ? (groundPathMask[pk] + airPathMask[pk]) : groundPathMask[pk];
              sPathCov += pVal;
            }
            if (staticCh0_6[1 * TILES_PAD + pk] > 0.5 && groundPathMask[pk] > 0) sMeleeCov += 1;
          }
        }
        skillKeys = Int16Array.from(sPadKeys);
        skillPathCov = opMeta.isHeal
          ? Math.min(1.0, sMeleeCov / 4.0)
          : Math.min(3.5, opMeta.dropsBlockOnSkill ? (sPathCov / 8.0) * 0.15 : (sPathCov / 8.0));

        const uList = [];
        for (let j = 0; j < baseKeys.length; j++) {
          const pk = baseKeys[j];
          if (!seenTile[pk]) { seenTile[pk] = 1; uList.push(pk); }
        }
        for (let j = 0; j < skillKeys.length; j++) {
          const pk = skillKeys[j];
          if (!seenTile[pk]) { seenTile[pk] = 1; uList.push(pk); }
        }
        for (let j = 0; j < uList.length; j++) seenTile[uList[j]] = 0;
        unionKeys = Int16Array.from(uList);
      } else {
        skillKeys = baseKeys;
        unionKeys = baseKeys;
        skillPathCov = scaledPathCov;
      }

      // V11 dim 10: exactAirPathCov over (base U skill) reach (0.0 if !opMeta.canHitAir!)
      let exactAirPathCov = 0.0;
      if (opMeta.canHitAir && hasAirPath) {
        if (skRangeAll) {
          exactAirPathCov = 1.0;
        } else {
          const uKeys = unionKeys ?? baseKeys;
          let airSum = 0.0;
          for (let j = 0; j < uKeys.length; j++) airSum += airPathMask[uKeys[j]];
          exactAirPathCov = clamp(airSum / totalAirPathMass, 0.0, 1.0);
        }
      }

      // V11 dim 11: chokeCov over (base U skill) reach
      let chokeCov = 0.0;
      if (hasChoke) {
        if (skRangeAll) {
          chokeCov = 1.0;
        } else {
          const uKeys = unionKeys ?? baseKeys;
          let cSum = 0.0;
          for (let j = 0; j < uKeys.length; j++) cSum += chokeMask[uKeys[j]];
          chokeCov = clamp(cSum / chokeDenom, 0.0, 1.0);
        }
      }

      perDir[d] = {
        keys: baseKeys,
        skillKeys,
        unionKeys,
        heal: !!opMeta.isHeal,
        pathCov: scaledPathCov,
        skillPathCov,
        meleeTileCov: baseMeleeCov,
        exactAirPathCov,
        chokeCov,
        skillRangeAll: skRangeAll,
      };
      skPerDir[d] = {
        keys: skillKeys,
        pathCov: skillPathCov,
        rangeAll: skRangeAll,
      };
    }
    perTile[padIdx] = perDir;
    skillReach[padIdx] = skPerDir;
  }
  return { perTile, skillReach, validDeployTiles };
}

export const computeOpReachTableFromOffsets = getOpSkillReach;

function quantU8(v) {
  if (v <= 0) return 0;
  const q = (v * 64.0 + 0.5) | 0;
  return q > 255 ? 255 : q;
}

export function encodeObservationV11({
  simMod, w, content, geom,
  deckKeys, opStaticFeatsList, opMetaList, opReachTables,
  kills, leaks, spawned, frame,
  trialInfo,
  visionCoarse,
  rng,
  f32Out, f32Off,
  i16Out, i16Off,
  dirU8Out, dirU8Off,
  onlySlot = -1,
  sparseDirBias = false,
  stateCache = null,
  opLastRangedHitFrame = null,
  recentRangedHitTiles = null,
}) {
  const { KIND, DIR, attrs, blocking, routes, deployProblem, fitsTile, deck, skills, traits } = simMod;
  const DIRS = [DIR.UP, DIR.RIGHT, DIR.DOWN, DIR.LEFT];
  const p = w.players[0];
  const H = geom.H, W = geom.W;
  let off = f32Off;

  // 1. Grid [38, 140]
  f32Out.fill(0, off, off + GRID_CH * TILES_PAD);
  f32Out.set(geom.staticCh0_6, off);
  f32Out.set(geom.isHighland, off + 26 * TILES_PAD);
  f32Out.set(geom.isStartFly, off + 27 * TILES_PAD);
  f32Out.set(geom.airPathMask, off + 28 * TILES_PAD);
  if (trialInfo?.prevFailHeatmap) {
    f32Out.set(trialInfo.prevFailHeatmap, off + 31 * TILES_PAD);
  }

  _opByKey.clear();
  _deployedOps.length = 0;
  _slotDeployRank.fill(0);
  _slotEffTauntNorm.fill(0);
  _slotUnderRanged.fill(0);
  _atkCov.fill(0);
  _healCov.fill(0);
  _physDpsCov.fill(0);
  _artsDpsCov.fill(0);
  _healDpsCov.fill(0);
  _antiAirCov.fill(0);
  _rangedThreatTile.fill(0);
  _allyAggroTile.fill(0);
  _allyInjured.fill(0);
  _allyPresent.fill(0);
  _slotBlockLoad.fill(0);

  let deployedCount = 0;
  let cleanAllyHpSum = 0.0;
  let cleanLowHpAllies = 0;
  let hasDeviceOnBoard = false;

  // Pass 1a: collect deployed operators so we can rank them by (born, bornN, id) for deployOrderRank & aggro
  for (let ui = 0; ui < w.units.length; ui++) {
    const u = w.units[ui];
    if (u.kind === KIND.DEVICE) { hasDeviceOnBoard = true; continue; }
    if (u.kind !== KIND.OPERATOR) continue;
    deployedCount++;
    _opByKey.set(u.key, u);
    const sIdx = deckKeys.indexOf(u.key);
    const opM = sIdx >= 0 ? opMetaList[sIdx] : null;
    const os = attrs.statsOf(u);
    const rawTaunt = num(os?.taunt, opM?.baseTaunt ?? 0);
    // Under visionCoarse, do not leak skill-active taunt buff; use baseTaunt
    const visTaunt = visionCoarse ? (opM?.baseTaunt ?? 0) : rawTaunt;
    const effTauntNorm = clamp((visTaunt + 1.0) / 3.0, 0.0, 1.0);
    const hatredScore = 3e8 * rawTaunt + Math.min(3e8, Math.max(-3e8, (num(u.born, 0) / 30.0) * 1000.0 + num(u.bornN, 0)));
    _deployedOps.push({
      u, sIdx, opM, os, rawTaunt, effTauntNorm, hatredScore,
      born: num(u.born, 0), bornN: num(u.bornN, 0), id: num(u.id, 0),
    });
  }

  // Sort deployed ops ascending by (born, bornN, id): rank = 0..deployedCount-1 -> last deployed = 1.0!
  if (_deployedOps.length > 1) {
    _deployedOps.sort((a, b) => (a.born - b.born) || (a.bornN - b.bornN) || (a.id - b.id));
  }
  const nDep = _deployedOps.length;
  for (let di = 0; di < nDep; di++) {
    const entry = _deployedOps[di];
    const u = entry.u;
    const sIdx = entry.sIdx;
    const opM = entry.opM;
    const os = entry.os;
    const deployOrderRank = (di + 1) / nDep;
    const effTauntNorm = entry.effTauntNorm;
    if (sIdx >= 0) {
      _slotDeployRank[sIdx] = deployOrderRank;
      _slotEffTauntNorm[sIdx] = effTauntNorm;
      if (opLastRangedHitFrame) {
        const lastHit = opLastRangedHitFrame.get(u.id);
        if (lastHit !== undefined && frame - lastHit <= 90) {
          _slotUnderRanged[sIdx] = 1.0;
        }
      }
    }

    const cleanHpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
    cleanAllyHpSum += cleanHpR;
    if (cleanHpR < 0.40) cleanLowHpAllies++;

    const r = Math.round(u.y), c = Math.round(u.x);
    if (r < 0 || r >= H || c < 0 || c >= W) continue;
    const idx = r * W_PAD + c;
    let hpR = cleanHpR;
    if (visionCoarse && rng) hpR = Math.max(0, Math.min(1, hpR + (rng() * 2 - 1) * 0.04));

    _allyPresent[idx] = 1.0;
    _allyAggroTile[idx] = clamp(0.5 * deployOrderRank + 0.5 * effTauntNorm, 0.05, 1.0);
    if (!opM?.strictlyUnhealable) {
      _allyInjured[idx] = 0.35 + (1.0 - hpR);
    }

    const dIdx = typeof u.dir === 'string' ? (DIR_NAME_TO_IDX[u.dir] ?? 1) : DIRS.indexOf(u.dir);
    const dirI = dIdx >= 0 ? dIdx : 1;

    const cap = blocking.canBlock(os) ? Math.max(0, os.blockCnt ?? 0) : 0;
    let load = blocking.blockLoad(w, u);
    if (visionCoarse && rng && rng() < 0.15) load = Math.max(0, load + (rng() < 0.5 ? -1 : 1));
    const remBlk = Math.max(0, cap - load);
    if (sIdx >= 0) _slotBlockLoad[sIdx] = cap > 0 ? Math.min(1.5, load / cap) : 0.0;

    const inSkill = !!(u.skill?.active);
    const visInSkill = visionCoarse ? false : inSkill;
    const visSpReady = !!(opM && (!visionCoarse || opM.isManual) && u.skill && !inSkill && u.skill.sp >= (u.skill.cost ?? opM.skillCost));
    f32Out[off + 7 * TILES_PAD + idx] = 1.0;
    f32Out[off + (8 + dirI) * TILES_PAD + idx] = 1.0;
    f32Out[off + 12 * TILES_PAD + idx] = hpR;
    f32Out[off + 13 * TILES_PAD + idx] = visInSkill ? 1.0 : (visSpReady ? 0.5 : 0.0);
    f32Out[off + 14 * TILES_PAD + idx] = cap > 0 ? Math.min(1.5, load / cap) : 0.0;
    f32Out[off + 29 * TILES_PAD + idx] = Math.min(1.5, remBlk / 3.0);

    if (opM) {
      const baseRel = opM.baseRelOffsets[dirI];
      if (opM.isHeal) {
        for (let j = 0; j < baseRel.length; j += 2) {
          const rr = r + baseRel[j], cc = c + baseRel[j + 1];
          if (rr >= 0 && rr < H && cc >= 0 && cc < W) _healCov[rr * W_PAD + cc] += 0.5;
        }
      } else {
        for (let j = 0; j < baseRel.length; j += 2) {
          const rr = r + baseRel[j], cc = c + baseRel[j + 1];
          if (rr >= 0 && rr < H && cc >= 0 && cc < W) _atkCov[rr * W_PAD + cc] += 0.33;
        }
      }

      const effDps = opM.baseDpsNorm * (visInSkill ? opM.skillDpsMult : 1.0);
      const useRangeAll = visInSkill && opM.skillRangeAll;
      const covRel = (visInSkill && opM.skillRelOffsets) ? opM.skillRelOffsets[dirI] : baseRel;
      if (opM.isHeal) {
        if (useRangeAll) {
          const vt = geom.validTiles;
          for (let j = 0; j < vt.length; j++) _healDpsCov[vt[j]] += effDps;
        } else {
          for (let j = 0; j < covRel.length; j += 2) {
            const rr = r + covRel[j], cc = c + covRel[j + 1];
            if (rr >= 0 && rr < H && cc >= 0 && cc < W) _healDpsCov[rr * W_PAD + cc] += effDps;
          }
        }
      } else if (!opM.isNoAttack) {
        const isArtsNow = opM.isBaseArts || (visInSkill && opM.skillMakesArts);
        const dpsBuf = isArtsNow ? _artsDpsCov : _physDpsCov;
        const canAA = opM.canHitAir;
        if (useRangeAll) {
          const vt = geom.validTiles;
          for (let j = 0; j < vt.length; j++) {
            const tk = vt[j];
            dpsBuf[tk] += effDps;
            if (canAA) _antiAirCov[tk] += effDps;
          }
        } else {
          for (let j = 0; j < covRel.length; j += 2) {
            const rr = r + covRel[j], cc = c + covRel[j + 1];
            if (rr >= 0 && rr < H && cc >= 0 && cc < W) {
              const tk = rr * W_PAD + cc;
              dpsBuf[tk] += effDps;
              if (canAA) _antiAirCov[tk] += effDps;
            }
          }
        }
      }
    }
  }

  // Enemies: skip u.hidden, track ranged threat zone (ch36), ranged aggro target (underRangedFire), and Top-8 entities
  _groundTile.fill(0);
  _airTile.fill(0);
  _maxDefTile.fill(0);
  _maxResTile.fill(0);
  _cleanThreatTile.fill(0);
  _enemyCands.length = 0;
  let activeEnemies = 0;
  let cleanActiveAir = 0;
  let cleanActiveEliteBoss = 0;
  let cleanEnemyHpSum = 0.0;
  let minEnemyRemDist = 999.0;
  const invHW = 1.0 / Math.max(1.0, H + W);

  for (let ui = 0; ui < w.units.length; ui++) {
    const u = w.units[ui];
    if (u.kind !== KIND.ENEMY || u.hidden) continue;
    activeEnemies++;
    const r = Math.max(0, Math.min(H - 1, Math.round(u.y)));
    const c = Math.max(0, Math.min(W - 1, Math.round(u.x)));
    const idx = r * W_PAD + c;
    const cleanHpR = Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp)));
    cleanEnemyHpSum += cleanHpR;
    let hpR = cleanHpR;
    if (visionCoarse && rng) hpR = Math.max(0, Math.min(1, hpR + (rng() * 2 - 1) * 0.04));

    const eDef = content.enemies[u.key];
    const isFly = u.base?.motion === 'FLY' ? 1 : 0;
    if (isFly) { _airTile[idx] += 1; cleanActiveAir++; }
    else _groundTile[idx] += 1;

    if (hpR > f32Out[off + 17 * TILES_PAD + idx]) f32Out[off + 17 * TILES_PAD + idx] = hpR;
    f32Out[off + 18 * TILES_PAD + idx] += hpR;

    let isBlocked = (u.blockedBy >= 0) ? 1 : 0;
    if (visionCoarse && rng && rng() < 0.12) isBlocked = 1 - isBlocked;
    if (isBlocked) f32Out[off + 19 * TILES_PAD + idx] += 1;

    const isElite = (eDef?.levelType === 'ELITE' || u.base?.levelType === 'ELITE') ? 1 : 0;
    const isBoss = (eDef?.levelType === 'BOSS' || u.base?.levelType === 'BOSS') ? 1 : 0;
    if (isElite || isBoss) cleanActiveEliteBoss++;

    // V11 visionCoarse ALSO masks isElite & isBoss on grid ch22 & entities[10..11]
    const visIsElite = visionCoarse ? 0 : isElite;
    const visIsBoss = visionCoarse ? 0 : isBoss;

    const isRangedE = isEnemyDefRanged(eDef, u.base) ? 1 : 0;
    const rawRangeRad = num(u.base?.rangeRadius ?? eDef?.rangeRadius, 0);
    const visRangedKnown = !visionCoarse || (stateCache?.enemyHasFiredRanged?.has(u.id) ?? false);
    const visIsRangedE = (isRangedE && visRangedKnown) ? 1 : 0;
    const enemyRangeNorm = visionCoarse
      ? (visIsRangedE ? 0.5 : 0.0)
      : (isRangedE ? clamp(rawRangeRad / 4.0, 0.0, 1.5) : 0.0);

    if (visIsRangedE) {
      // V11 ch36: ranged_enemy_threat_zone (gated under visionCoarse until enemy has fired!)
      const effReach = visionCoarse ? 2.0 : (rawRangeRad + ALLY_COLLIDER_RADIUS);
      const exPos = visionCoarse ? c : u.x;
      const eyPos = visionCoarse ? r : u.y;
      const rSpan = Math.ceil(effReach);
      const r0 = Math.max(0, Math.floor(eyPos - rSpan));
      const r1 = Math.min(H - 1, Math.ceil(eyPos + rSpan));
      const c0 = Math.max(0, Math.floor(exPos - rSpan));
      const c1 = Math.min(W - 1, Math.ceil(exPos + rSpan));
      const reach2 = effReach * effReach;
      for (let tr = r0; tr <= r1; tr++) {
        const dy = tr - eyPos;
        const dy2 = dy * dy;
        const rowOff = tr * W_PAD;
        for (let tc = c0; tc <= c1; tc++) {
          const dx = tc - exPos;
          if (dx * dx + dy2 <= reach2) {
            _rangedThreatTile[rowOff + tc] += 1.0;
          }
        }
      }

      // V11 underRangedFire: proactive aggro prediction only in clean mode (visionCoarse relies solely on observed opLastRangedHitFrame!)
      if (!visionCoarse && nDep > 0) {
        const targetReach = rawRangeRad + ALLY_COLLIDER_RADIUS;
        const targetReach2 = targetReach * targetReach;
        let bestSlot = -1;
        let bestBlocked = false;
        let bestHatred = -Infinity;
        for (let di = 0; di < nDep; di++) {
          const entry = _deployedOps[di];
          const au = entry.u;
          if (au.hp <= 0) continue;
          const isBlocker = (u.blockedBy >= 0 && au.id === u.blockedBy);
          if (!isBlocker) {
            const ddx = au.x - u.x;
            const ddy = au.y - u.y;
            if (ddx * ddx + ddy * ddy > targetReach2) continue;
            const af = entry.os?.flags;
            if (af && (af.untargetable || (af.stealth && !af.unstealth) || af.sidelined || (af.camou && !af.uncamou))) continue;
          }
          if (isBlocker) {
            bestSlot = entry.sIdx;
            bestBlocked = true;
            break;
          }
          if (!bestBlocked && entry.hatredScore > bestHatred) {
            bestHatred = entry.hatredScore;
            bestSlot = entry.sIdx;
          }
        }
        if (bestSlot >= 0) _slotUnderRanged[bestSlot] = 1.0;
      }
    }

    const defN = visionCoarse ? geom.avgDefNorm : Math.min(2.0, (eDef?.def ?? 0) / 1000.0);
    const resN = visionCoarse ? geom.avgResNorm : Math.min(1.0, (eDef?.res ?? 0) / 100.0);
    const maxHpN = visionCoarse ? 0.0 : Math.min(2.5, (u.maxHp ?? 2000) / 20000.0);
    const atkN = visionCoarse ? 0.0 : Math.min(2.5, (eDef?.atk ?? 300) / 1500.0);
    const spdN = visionCoarse ? 0.0 : Math.min(1.5, ((attrs.statsOf(u)?.moveSpeed ?? eDef?.moveSpeed ?? 0.8) / 2.0));

    if (defN > _maxDefTile[idx]) _maxDefTile[idx] = defN;
    if (resN > _maxResTile[idx]) _maxResTile[idx] = resN;
    if (visIsElite || visIsBoss) f32Out[off + 22 * TILES_PAD + idx] = 1.0;

    const remDist = Math.max(0, routes.pathDistance(content, u) ?? geom.distRaw[idx]);
    if (remDist < minEnemyRemDist) minEnemyRemDist = remDist;
    const distNorm = Math.min(1.0, remDist * invHW);
    const oneMinusD = 1.0 - distNorm;
    const visThreatFactor = (oneMinusD * oneMinusD) * (1.0 + (visIsElite || visIsBoss ? 1.0 : 0.0) + 0.5 * isFly);
    const cleanThreatFactor = (oneMinusD * oneMinusD) * (1.0 + (isElite || isBoss ? 1.0 : 0.0) + 0.5 * isFly);
    const visThreat = visThreatFactor * (0.5 + 0.5 * hpR);
    const cleanThreat = cleanThreatFactor * (0.5 + 0.5 * cleanHpR);
    f32Out[off + 25 * TILES_PAD + idx] += visThreat;
    _cleanThreatTile[idx] += cleanThreat;

    let cand = _enemyPool[activeEnemies - 1];
    if (!cand) {
      cand = {
        visThreat: 0, r: 0, c: 0, idx: 0, distNorm: 0, hpR: 0, maxHpN: 0, atkN: 0,
        defN: 0, resN: 0, isFly: 0, isBlocked: 0, isElite: 0, isBoss: 0, spdN: 0,
        isRanged: 0, rangeNorm: 0,
      };
      _enemyPool.push(cand);
    }
    cand.visThreat = visThreat; cand.r = r; cand.c = c; cand.idx = idx;
    cand.distNorm = distNorm; cand.hpR = hpR; cand.maxHpN = maxHpN;
    cand.atkN = atkN; cand.defN = defN; cand.resN = resN;
    cand.isFly = isFly; cand.isBlocked = isBlocked; cand.isElite = visIsElite;
    cand.isBoss = visIsBoss; cand.spdN = spdN;
    cand.isRanged = visIsRangedE; cand.rangeNorm = enemyRangeNorm;
    _enemyCands.push(cand);
  }

  // Under visionCoarse, also blend recent ranged hit tile locations into ch36
  if (visionCoarse && recentRangedHitTiles && recentRangedHitTiles.length > 0) {
    for (let hi = 0; hi < recentRangedHitTiles.length; hi++) {
      const h = recentRangedHitTiles[hi];
      if (frame - h.frame > 90) continue;
      const hr = (h.tileIdx / W_PAD) | 0;
      const hc = h.tileIdx % W_PAD;
      for (let dr = -1; dr <= 1; dr++) {
        const nr = hr + dr;
        if (nr < 0 || nr >= H) continue;
        for (let dc = -1; dc <= 1; dc++) {
          const nc = hc + dc;
          if (nc < 0 || nc >= W) continue;
          const tIdx = nr * W_PAD + nc;
          if (_rangedThreatTile[tIdx] < 1.0) _rangedThreatTile[tIdx] = 1.0;
        }
      }
    }
  }

  let maxUncovThreat = 0.0;
  for (let i = 0; i < TILES_PAD; i++) {
    const gCnt = visionCoarse ? Math.min(3, _groundTile[i]) : _groundTile[i];
    const aCnt = visionCoarse ? Math.min(3, _airTile[i]) : _airTile[i];
    const totE = _groundTile[i] + _airTile[i];
    f32Out[off + 15 * TILES_PAD + i] = Math.log1p(gCnt) * 0.5;
    f32Out[off + 16 * TILES_PAD + i] = Math.log1p(aCnt) * 0.5;
    if (totE > 0) f32Out[off + 19 * TILES_PAD + i] /= totE;
    f32Out[off + 20 * TILES_PAD + i] = _maxDefTile[i];
    f32Out[off + 21 * TILES_PAD + i] = _maxResTile[i];
    const ac = _atkCov[i];
    const acCap = ac > 2.0 ? 2.0 : ac;
    f32Out[off + 23 * TILES_PAD + i] = acCap;
    f32Out[off + 24 * TILES_PAD + i] = _healCov[i] > 2.0 ? 2.0 : _healCov[i];
    const thr = Math.min(3.0, f32Out[off + 25 * TILES_PAD + i]);
    f32Out[off + 25 * TILES_PAD + i] = thr;
    f32Out[off + 30 * TILES_PAD + i] = Math.max(0.0, thr - 0.5 * acCap);

    const cleanThr = Math.min(3.0, _cleanThreatTile[i]);
    const cleanUncov = cleanThr - 0.5 * acCap;
    if (cleanUncov > maxUncovThreat) maxUncovThreat = cleanUncov;

    f32Out[off + 32 * TILES_PAD + i] = Math.min(4.0, _physDpsCov[i]);
    f32Out[off + 33 * TILES_PAD + i] = Math.min(4.0, _artsDpsCov[i]);
    f32Out[off + 34 * TILES_PAD + i] = Math.min(4.0, _healDpsCov[i]);
    f32Out[off + 35 * TILES_PAD + i] = Math.min(4.0, _antiAirCov[i]);
    // V11 NEW ch36 & ch37
    f32Out[off + 36 * TILES_PAD + i] = clamp(_rangedThreatTile[i] / 3.0, 0.0, 1.0);
    f32Out[off + 37 * TILES_PAD + i] = _allyAggroTile[i];

    _invAtkCov[i] = 1.0 / (1.0 + ac);
  }
  off += GRID_CH * TILES_PAD;

  // 2. Squad [8, 59] (45 static + 14 dynamic) + Action Masks + squad_tiles[8]
  _mDeploySlot.fill(0);
  _mSkillOnSlot.fill(0);
  _mSkillOffSlot.fill(0);
  _mRetreatSlot.fill(0);
  _mDeployTile.fill(0);
  const squadTilesBase = i16Off + N_ENTITIES + N_EVENTS;
  const charLimit = deck?.deployLimit ? deck.deployLimit(content, 0) : (content.level.options.characterLimit ?? 8);
  let freeDeployed = 0;
  if (traits?.traitOfDef) {
    for (let di = 0; di < p.deployed.length; di++) {
      const dDef = content.operators[p.deployed[di]];
      if (dDef && traits.traitOfDef(dDef)?.free) freeDeployed++;
    }
  }
  let readyManualCount = 0;
  let anyDeploySlot = 0, anySkillOnSlot = 0, anySkillOffSlot = 0, anyRetreatSlot = 0;
  let deploySlotMask = 0;
  const worldHasSpecial = hasDeviceOnBoard || !!w.pitch || !!w.fortress;
  _cmdReusable.dir = DIR.RIGHT;

  for (let k = 0; k < N_SLOTS; k++) {
    const sBase = off + k * SQUAD_DIM;
    const key = deckKeys[k];
    if (!key) {
      f32Out.fill(0, sBase, sBase + SQUAD_DIM);
      i16Out[squadTilesBase + k] = 0;
      continue;
    }
    const opM = opMetaList[k];
    const stFeats = opStaticFeatsList[k];
    const u = _opByKey.get(key);
    const card = p.cards[key];
    const readyFrame = card?.ready ?? 0;
    const deployed = u != null;
    const redeploying = !deployed && w.frame < readyFrame;
    const ready = !deployed && !redeploying;
    const opDef = content.operators[key];
    const curCost = (deck?.deployCost && opDef) ? deck.deployCost(content, p, key, w) : opM.cost;
    const tr = (traits?.traitOfDef && opDef) ? (traits.traitOfDef(opDef) ?? {}) : {};

    if (deployed) {
      const ur = Math.max(0, Math.min(H - 1, Math.round(u.y)));
      const uc = Math.max(0, Math.min(W - 1, Math.round(u.x)));
      i16Out[squadTilesBase + k] = ur * W_PAD + uc;
    } else {
      i16Out[squadTilesBase + k] = 0;
    }

    if (ready && p.cost >= curCost && (tr.free || (p.deployed.length - freeDeployed) < charLimit)) {
      let anyTile = false;
      _cmdReusable.op = key;
      const reachObj = opReachTables[k];
      const vTiles = reachObj?.validDeployTiles ?? (opM.isRanged ? geom.buildableRangedTiles : geom.buildableMeleeTiles);
      const mBase = k * TILES_PAD;
      const hasDynamicSpecial = worldHasSpecial || !!opDef?.summon || !!opDef?.ballCard || !!opDef?.builder || !!opDef?.rumble;
      if (!hasDynamicSpecial) {
        let verifiedOk = false;
        for (let ti = 0; ti < vTiles.length; ti++) {
          const idx = vTiles[ti];
          if (_allyPresent[idx] > 0.5) continue;
          if (!verifiedOk) {
            _cmdReusable.row = (idx / W_PAD) | 0;
            _cmdReusable.col = idx % W_PAD;
            if (deployProblem(w, content, 0, _cmdReusable) !== null) break;
            verifiedOk = true;
          }
          _mDeployTile[mBase + idx] = 1.0;
          anyTile = true;
        }
      } else {
        for (let ti = 0; ti < vTiles.length; ti++) {
          const idx = vTiles[ti];
          if (_allyPresent[idx] > 0.5) continue;
          const r = (idx / W_PAD) | 0;
          const c = idx % W_PAD;
          if (fitsTile && !fitsTile(content, key, r, c)) continue;
          _cmdReusable.row = r;
          _cmdReusable.col = c;
          if (deployProblem(w, content, 0, _cmdReusable) === null) {
            _mDeployTile[mBase + idx] = 1.0;
            anyTile = true;
          }
        }
      }
      if (anyTile) {
        _mDeploySlot[k] = 1.0;
        deploySlotMask |= (1 << k);
        anyDeploySlot = 1;
      }
    }
    if (deployed) {
      _mRetreatSlot[k] = 1.0;
      anyRetreatSlot = 1;
      if (skills?.canStart ? skills.canStart(content, u, 'MANUAL') : (opM.isManual && u.skill && !u.skill.active && u.skill.sp >= (u.skill.cost ?? opM.skillCost))) {
        _mSkillOnSlot[k] = 1.0;
        anySkillOnSlot = 1;
        readyManualCount++;
      }
      if (skills?.canClose ? skills.canClose(content, u) : (opM.canStop && u.skill && u.skill.active)) {
        _mSkillOffSlot[k] = 1.0;
        anySkillOffSlot = 1;
      }
    }

    f32Out.set(stFeats, sBase);
    let hpR = deployed ? Math.max(0, Math.min(1, u.hp / Math.max(1, u.maxHp))) : 0;
    const skCostNow = Math.max(1, u?.skill?.cost ?? opM.skillCost);
    let spR = (deployed && u.skill) ? Math.min(1.0, u.skill.sp / skCostNow) : 0;
    let inSkillFlag = (deployed && u.skill?.active) ? 1 : 0;
    let ammoR = (deployed && u.skill?.active && opM.isAmmo) ? Math.min(1.0, (u.skill.ammo ?? 0) / opM.maxAmmo) : 0;
    let canStopActiveFlag = (deployed && u.skill?.active && opM.canStop) ? 1 : 0;

    if (visionCoarse) {
      if (rng) {
        if (deployed) hpR = Math.max(0, Math.min(1, hpR + (rng() * 2 - 1) * 0.04));
        if (deployed) spR = Math.max(0, Math.min(1, spR + (rng() * 2 - 1) * 0.04));
      }
      if (_mSkillOnSlot[k] > 0.5) spR = 1.0;
      inSkillFlag = 0.0;
      ammoR = 0.0;
      canStopActiveFlag = 0.0;
    }

    const dOff = sBase + OP_STATIC_DIM;
    f32Out[dOff + 0] = ready ? 1 : 0;
    f32Out[dOff + 1] = deployed ? 1 : 0;
    f32Out[dOff + 2] = redeploying ? 1 : 0;
    f32Out[dOff + 3] = Math.max(-1.0, Math.min(1.0, (p.cost - curCost) / 30.0));
    f32Out[dOff + 4] = hpR;
    f32Out[dOff + 5] = spR;
    f32Out[dOff + 6] = inSkillFlag;
    f32Out[dOff + 7] = ammoR;
    f32Out[dOff + 8] = redeploying ? Math.min(1.0, (readyFrame - w.frame) / (70 * 30)) : 0;
    f32Out[dOff + 9] = canStopActiveFlag;
    f32Out[dOff + 10] = _slotBlockLoad[k];
    // V11 NEW dynamic dims [11..13]: deployOrderRank, effectiveTauntNorm, underRangedFire
    f32Out[dOff + 11] = deployed ? _slotDeployRank[k] : 0.0;
    f32Out[dOff + 12] = deployed ? _slotEffTauntNorm[k] : 0.0;
    f32Out[dOff + 13] = deployed ? _slotUnderRanged[k] : 0.0;
  }
  off += N_SLOTS * SQUAD_DIM;

  // 3. Global [27] = original [0..18] + stage_preview [19..26]
  const maxLife = content.level.options.maxLifePoint ?? 3;
  const dpRate = 1.0 / Math.max(0.5, content.level.options.costIncreaseTime ?? 1.0);
  const cleanLifeR = p.life / Math.max(1, maxLife);
  const cleanKillsR = kills / Math.max(1, geom.totalEnemies);
  const cleanLeaksR = leaks / Math.max(1, maxLife);
  const cleanRemR = Math.max(0, geom.totalEnemies - spawned) / Math.max(1, geom.totalEnemies);
  const coarseRemR = Math.max(0.0, 1.0 - (frame / 30.0) / 180.0);

  f32Out[off + 0] = p.cost / 99.0;
  f32Out[off + 1] = Math.min(1.0, dpRate);
  f32Out[off + 2] = visionCoarse ? 1.0 : cleanLifeR;
  f32Out[off + 3] = visionCoarse ? 0.0 : cleanKillsR;
  f32Out[off + 4] = visionCoarse ? 0.0 : cleanLeaksR;
  f32Out[off + 5] = Math.min(1.0, frame / MAX_FRAMES);
  f32Out[off + 6] = Math.max(0, charLimit - (p.deployed.length - freeDeployed)) / Math.max(1, charLimit);
  f32Out[off + 7] = Math.min(1.0, activeEnemies / 15.0);
  // V11 visionCoarse ALSO replaces glob[8] with phone-faithful timer while priv_obs[27] keeps exact cleanRemR!
  f32Out[off + 8] = visionCoarse ? coarseRemR : cleanRemR;
  f32Out[off + 9] = p.deployed.length / N_SLOTS;
  f32Out[off + 10] = readyManualCount / N_SLOTS;
  f32Out[off + 11] = (H * W) / TILES_PAD;
  f32Out[off + 12] = (trialInfo?.trialIdx ?? 0) / 3.0;
  f32Out[off + 13] = trialInfo?.prevWin ?? 0.0;
  f32Out[off + 14] = trialInfo?.prevLeaksNorm ?? 0.0;
  f32Out[off + 15] = trialInfo?.prevKillsRatio ?? 0.0;
  f32Out[off + 16] = trialInfo?.prevAirRatio ?? 0.0;
  f32Out[off + 17] = trialInfo?.prevHighDefRatio ?? 0.0;
  f32Out[off + 18] = trialInfo?.tTry1EndNorm ?? 0.0;
  f32Out.set(geom.stagePreview, off + 19);
  off += GLOBAL_DIM;

  // 4. Tile-Deduplicated Top-8 High-Threat Entities [8, 18] + int16 tile_idx[8]
  if (_enemyCands.length > 1) _enemyCands.sort((a, b) => b.visThreat - a.visThreat);
  f32Out.fill(0, off, off + N_ENTITIES * ENTITY_DIM);
  i16Out.fill(0, i16Off, i16Off + N_ENTITIES);
  let topN = 0;
  if (_enemyCands.length > 0) {
    _tilePicked.fill(0);
    _dedupOverflow.length = 0;
    for (let i = 0; i < _enemyCands.length; i++) {
      const e = _enemyCands[i];
      if (_tilePicked[e.idx] === 0) {
        _tilePicked[e.idx] = 1;
        _dedupTop8[topN++] = e;
        if (topN === N_ENTITIES) break;
      } else if (_dedupOverflow.length < N_ENTITIES) {
        _dedupOverflow.push(e);
      }
    }
    for (let i = 0; topN < N_ENTITIES && i < _dedupOverflow.length; i++) {
      _dedupTop8[topN++] = _dedupOverflow[i];
    }
  }
  const invHm1 = 1.0 / Math.max(1, H - 1);
  const invWm1 = 1.0 / Math.max(1, W - 1);
  for (let i = 0; i < topN; i++) {
    const e = _dedupTop8[i];
    const eb = off + i * ENTITY_DIM;
    f32Out[eb + 0] = e.r * invHm1;
    f32Out[eb + 1] = e.c * invWm1;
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
    f32Out[eb + 13] = Math.min(2.0, _atkCov[e.idx]);
    f32Out[eb + 14] = Math.min(2.0, _healCov[e.idx]);
    // V11 NEW: [15] isRangedEnemy, [16] enemyRangeNorm, [17] valid=1.0
    f32Out[eb + 15] = e.isRanged;
    f32Out[eb + 16] = e.rangeNorm;
    f32Out[eb + 17] = 1.0;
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
  f32Out[off + 0] = anyDeploySlot;
  f32Out[off + 1] = anySkillOnSlot;
  f32Out[off + 2] = anySkillOffSlot;
  f32Out[off + 3] = anyRetreatSlot;
  off += 4;
  f32Out.set(_mDeploySlot, off); off += N_SLOTS;
  f32Out.set(_mSkillOnSlot, off); off += N_SLOTS;
  f32Out.set(_mSkillOffSlot, off); off += N_SLOTS;
  f32Out.set(_mRetreatSlot, off); off += N_SLOTS;
  f32Out.set(_mDeployTile, off); off += N_SLOTS * TILES_PAD;

  // 7. Asymmetric Privileged Critic Vector priv_obs[36] (ALWAYS clean oracle, NEVER noised!)
  _privWaveBuckets.fill(0);
  if (spawned < geom.totalEnemies) {
    const tNow = frame / 30.0;
    const sTimes = geom.spawnTimeSec;
    const sFlags = geom.spawnFlags;
    const nSpawns = sTimes.length;
    let startIdx = 0;
    if (stateCache) {
      if (frame === 0 || (stateCache.lastFrame !== undefined && frame < stateCache.lastFrame) || stateCache.spawnCursor > nSpawns) {
        stateCache.spawnCursor = 0;
      }
      let cur = stateCache.spawnCursor;
      while (cur < nSpawns && sTimes[cur] < tNow) cur++;
      stateCache.spawnCursor = cur;
      stateCache.lastFrame = frame;
      startIdx = cur;
    }
    for (let i = startIdx; i < nSpawns; i++) {
      const dt = sTimes[i] - tNow;
      if (dt < 0) continue;
      const b = dt < 30.0 ? 0 : (dt < 60.0 ? 6 : (dt < 120.0 ? 12 : 18));
      const fl = sFlags[i];
      _privWaveBuckets[b + 0] += 1;
      if (fl & SF_AIR) _privWaveBuckets[b + 1] += 1;
      if (fl & SF_HIGH_DEF) _privWaveBuckets[b + 2] += 1;
      if (fl & SF_HIGH_RES) _privWaveBuckets[b + 3] += 1;
      if (fl & SF_ELITE) _privWaveBuckets[b + 4] += 1;
      if (fl & SF_BOSS) _privWaveBuckets[b + 5] += 1;
    }
  } else if (stateCache) {
    stateCache.lastFrame = frame;
  }
  for (let b = 0; b < 4; b++) {
    const bi = b * 6;
    f32Out[off + bi + 0] = Math.min(3.0, _privWaveBuckets[bi + 0] / 20.0);
    f32Out[off + bi + 1] = Math.min(3.0, _privWaveBuckets[bi + 1] / 10.0);
    f32Out[off + bi + 2] = Math.min(3.0, _privWaveBuckets[bi + 2] / 10.0);
    f32Out[off + bi + 3] = Math.min(3.0, _privWaveBuckets[bi + 3] / 10.0);
    f32Out[off + bi + 4] = Math.min(3.0, _privWaveBuckets[bi + 4] / 5.0);
    f32Out[off + bi + 5] = Math.min(3.0, _privWaveBuckets[bi + 5] / 2.0);
  }
  f32Out[off + 24] = cleanLifeR;
  f32Out[off + 25] = cleanKillsR;
  f32Out[off + 26] = cleanLeaksR;
  f32Out[off + 27] = cleanRemR;
  f32Out[off + 28] = Math.min(2.0, activeEnemies / 15.0);
  f32Out[off + 29] = Math.min(2.0, cleanActiveAir / 8.0);
  f32Out[off + 30] = Math.min(2.0, cleanActiveEliteBoss / 4.0);
  f32Out[off + 31] = activeEnemies > 0 ? Math.min(1.0, minEnemyRemDist * invHW) : 1.0;
  f32Out[off + 32] = activeEnemies > 0 ? (cleanEnemyHpSum / activeEnemies) : 0.0;
  f32Out[off + 33] = Math.min(2.0, maxUncovThreat / 2.0);
  f32Out[off + 34] = deployedCount > 0 ? (cleanAllyHpSum / deployedCount) : 0.0;
  f32Out[off + 35] = deployedCount > 0 ? (cleanLowHpAllies / deployedCount) : 0.0;
  off += PRIV_DIM;

  // 8. 12-dim Range-Aware Dir Geometry quantized into Uint8Array (val * 64)
  //    [0..9] V10.5 dims + [10] exactAirPathCov + [11] chokeCov
  const isSparse = sparseDirBias && onlySlot < 0;
  const kStart = onlySlot >= 0 ? onlySlot : 0;
  const kEnd = onlySlot >= 0 ? onlySlot + 1 : N_SLOTS;
  if (!isSparse) {
    const u8Total = onlySlot >= 0 ? DIR_BIAS_ONE_U8 : DIR_BIAS_ALL_U8;
    dirU8Out.fill(0, dirU8Off, dirU8Off + u8Total);
  }

  const gPath = geom.groundPathMask;
  const isHi = geom.isHighland;
  const uDecayG = geom.urgDecayGround;
  const uDecayB = geom.urgDecayBoth;
  const failHm = trialInfo?.prevFailHeatmap ?? null;
  let hasFailHm = false;
  let failHmTotal = 0.0;
  if (failHm) {
    const vt = geom.validTiles;
    for (let j = 0; j < vt.length; j++) failHmTotal += failHm[vt[j]];
    hasFailHm = failHmTotal > 1e-6;
  }
  const qFailHmAll = hasFailHm ? quantU8(Math.min(3.5, failHmTotal * 0.25)) : 0;

  let needTileThreat = false;
  if (activeEnemies > 0) {
    for (let k = kStart; k < kEnd; k++) {
      if (deckKeys[k] && opMetaList[k]?.isHeal && (onlySlot >= 0 || _mDeploySlot[k] > 0.5)) {
        needTileThreat = true;
        break;
      }
    }
  }
  if (needTileThreat) {
    _tileThreatExp.fill(0);
    for (let ei = 0; ei < _enemyCands.length; ei++) {
      const e = _enemyCands[ei];
      const er = e.r, ec = e.c, thr = e.visThreat;
      const r0 = er > 2 ? er - 2 : 0;
      const r1 = er + 2 < H ? er + 2 : H - 1;
      const c0 = ec > 2 ? ec - 2 : 0;
      const c1 = ec + 2 < W ? ec + 2 : W - 1;
      for (let nr = r0; nr <= r1; nr++) {
        const dr = nr - er;
        const dr2 = dr * dr;
        const rowOff = nr * W_PAD;
        for (let nc = c0; nc <= c1; nc++) {
          const dc = nc - ec;
          const d2 = dr2 + dc * dc;
          if (d2 <= 4) {
            const wExp = d2 === 0 ? 1.0 : (d2 <= 2 ? 0.5 : 0.25);
            _tileThreatExp[rowOff + nc] += thr * wExp;
          }
        }
      }
    }
  }

  let packedSlotIdx = 0;
  for (let k = kStart; k < kEnd; k++) {
    if (!deckKeys[k] || (onlySlot < 0 && _mDeploySlot[k] === 0)) continue;
    const opM = opMetaList[k];
    const reachObj = opReachTables[k];
    const perTile = reachObj?.perTile ?? reachObj;
    if (!perTile) continue;

    let slotBase;
    if (onlySlot >= 0) {
      slotBase = dirU8Off;
    } else if (isSparse) {
      slotBase = dirU8Off + packedSlotIdx * DIR_BIAS_ONE_U8;
      dirU8Out.fill(0, slotBase, slotBase + DIR_BIAS_ONE_U8);
      packedSlotIdx++;
    } else {
      slotBase = dirU8Off + k * DIR_BIAS_ONE_U8;
    }

    const vTiles = reachObj?.validDeployTiles ?? (opM.isRanged ? geom.buildableRangedTiles : geom.buildableMeleeTiles);
    const mBase = k * TILES_PAD;
    const urgArr = opM.canHitAir ? uDecayB : uDecayG;
    const isHeal = opM.isHeal;
    const isRanged = opM.isRanged;
    const canAir = opM.canHitAir;
    const dropBlk = opM.dropsBlockOnSkill;
    const skRangeAll = !!opM.skillRangeAll;
    const hasExplicitSkRel = !skRangeAll && opM.skillRelOffsets != null;

    for (let ti = 0; ti < vTiles.length; ti++) {
      const t = vTiles[ti];
      if (_mDeployTile[mBase + t] === 0) continue;
      const pt = perTile[t];
      if (!pt) continue;

      let groundExp = 0.0;
      if (isRanged && isHi[t] < 0.5) {
        groundExp = gPath[t] > 0 ? 1.0 : 0.5;
      }
      const qGroundExp = quantU8(groundExp);
      const tBase = slotBase + t * 4 * DIR_GEOM_DIMS;

      if (isHeal) {
        const qTileThreat = needTileThreat ? quantU8(Math.min(3.5, _tileThreatExp[t])) : 0;
        for (let d = 0; d < 4; d++) {
          const rInfo = pt[d];
          const keys = rInfo.keys;
          let healVal = 0.0;
          if (deployedCount > 0) {
            for (let j = 0; j < keys.length; j++) {
              const tk = keys[j];
              if (_allyPresent[tk] > 0.5 && _allyInjured[tk] > 0.0) {
                healVal += _allyInjured[tk] * (_healCov[tk] < 0.1 ? 2.0 : 0.7);
              }
            }
          }
          healVal = healVal * 0.4 + rInfo.meleeTileCov * 0.18;
          let qFailCov = 0;
          if (hasFailHm) {
            if (skRangeAll) {
              qFailCov = qFailHmAll;
            } else {
              const uKeys = rInfo.unionKeys ?? keys;
              let fSum = 0.0;
              for (let j = 0; j < uKeys.length; j++) fSum += failHm[uKeys[j]];
              qFailCov = quantU8(Math.min(3.5, fSum * 0.25));
            }
          }
          const db = tBase + d * DIR_GEOM_DIMS;
          dirU8Out[db + 4] = qTileThreat;
          dirU8Out[db + 5] = quantU8(healVal > 3.5 ? 3.5 : healVal);
          dirU8Out[db + 7] = qGroundExp;
          dirU8Out[db + 8] = quantU8(rInfo.skillPathCov ?? 0.0);
          dirU8Out[db + 9] = qFailCov;
          dirU8Out[db + 10] = 0; // Medic cannot hit air
          dirU8Out[db + 11] = quantU8(rInfo.chokeCov ?? 0.0);
        }
      } else if (activeEnemies === 0) {
        for (let d = 0; d < 4; d++) {
          const rInfo = pt[d];
          const keys = rInfo.keys;
          let injA = 0, uncovUrg = 0;
          if (deployedCount > 0) {
            for (let j = 0; j < keys.length; j++) {
              const tk = keys[j];
              injA += _allyInjured[tk];
              uncovUrg += urgArr[tk] * _invAtkCov[tk];
            }
          } else {
            for (let j = 0; j < keys.length; j++) {
              const tk = keys[j];
              uncovUrg += urgArr[tk];
            }
          }
          if (dropBlk) uncovUrg *= 0.15;
          let qFailCov = 0;
          if (hasFailHm) {
            if (skRangeAll) {
              qFailCov = qFailHmAll;
            } else {
              const uKeys = rInfo.unionKeys ?? keys;
              let fSum = 0.0;
              for (let j = 0; j < uKeys.length; j++) fSum += failHm[uKeys[j]];
              qFailCov = quantU8(Math.min(3.5, fSum * 0.25));
            }
          }
          const db = tBase + d * DIR_GEOM_DIMS;
          dirU8Out[db + 0] = quantU8(rInfo.pathCov);
          dirU8Out[db + 5] = deployedCount > 0 ? quantU8(injA > 7.5 ? 2.5 : injA * (1.0 / 3.0)) : 0;
          dirU8Out[db + 6] = quantU8(uncovUrg > 17.5 ? 3.5 : uncovUrg * 0.2);
          dirU8Out[db + 7] = qGroundExp;
          dirU8Out[db + 8] = quantU8(rInfo.skillPathCov ?? rInfo.pathCov);
          dirU8Out[db + 9] = qFailCov;
          dirU8Out[db + 10] = quantU8(rInfo.exactAirPathCov ?? 0.0);
          dirU8Out[db + 11] = quantU8(rInfo.chokeCov ?? 0.0);
        }
      } else {
        for (let d = 0; d < 4; d++) {
          const rInfo = pt[d];
          const keys = rInfo.keys;
          let gF = 0, aF = 0, mDef = 0, mRes = 0, injA = 0, uncovUrg = 0;
          for (let j = 0; j < keys.length; j++) {
            const tk = keys[j];
            gF += _groundTile[tk];
            if (canAir) aF += _airTile[tk];
            if (_maxDefTile[tk] > mDef) mDef = _maxDefTile[tk];
            if (_maxResTile[tk] > mRes) mRes = _maxResTile[tk];
            injA += _allyInjured[tk];
            uncovUrg += urgArr[tk] * _invAtkCov[tk];
          }
          if (dropBlk) uncovUrg *= 0.15;

          let skillCov = rInfo.skillPathCov ?? rInfo.pathCov;
          if (hasExplicitSkRel) {
            const skKeys = rInfo.skillKeys;
            let sEF = 0;
            for (let j = 0; j < skKeys.length; j++) {
              const tk = skKeys[j];
              sEF += _groundTile[tk];
              if (canAir) sEF += _airTile[tk];
            }
            if (sEF > 0) {
              const bonus = Math.min(0.5, sEF * (0.25 / 3.0));
              skillCov = Math.min(3.5, skillCov + bonus);
            }
          }

          let qFailCov = 0;
          if (hasFailHm) {
            if (skRangeAll) {
              qFailCov = qFailHmAll;
            } else {
              const uKeys = rInfo.unionKeys ?? keys;
              let fSum = 0.0;
              for (let j = 0; j < uKeys.length; j++) fSum += failHm[uKeys[j]];
              qFailCov = quantU8(Math.min(3.5, fSum * 0.25));
            }
          }

          const db = tBase + d * DIR_GEOM_DIMS;
          dirU8Out[db + 0] = quantU8(rInfo.pathCov);
          dirU8Out[db + 1] = quantU8(gF > 7.5 ? 2.5 : gF * (1.0 / 3.0));
          dirU8Out[db + 2] = quantU8(aF > 5.0 ? 2.5 : aF * 0.5);
          dirU8Out[db + 3] = quantU8(mDef);
          dirU8Out[db + 4] = quantU8(mRes);
          dirU8Out[db + 5] = quantU8(injA > 7.5 ? 2.5 : injA * (1.0 / 3.0));
          dirU8Out[db + 6] = quantU8(uncovUrg > 17.5 ? 3.5 : uncovUrg * 0.2);
          dirU8Out[db + 7] = qGroundExp;
          dirU8Out[db + 8] = quantU8(skillCov);
          dirU8Out[db + 9] = qFailCov;
          dirU8Out[db + 10] = quantU8(rInfo.exactAirPathCov ?? 0.0);
          dirU8Out[db + 11] = quantU8(rInfo.chokeCov ?? 0.0);
        }
      }
    }
  }

  const dirBytesWritten = isSparse
    ? (packedSlotIdx * DIR_BIAS_ONE_U8)
    : (onlySlot >= 0 ? DIR_BIAS_ONE_U8 : DIR_BIAS_ALL_U8);
  return { activeEnemies, deployedCount, anyDeploySlot: anyDeploySlot > 0, minEnemyRemDist, deploySlotMask, dirBytesWritten };
}

export const encodeObsV11 = encodeObservationV11;

/** Compress a list of raw episode events into fixed [64, 15] Float32 + [64] Int16 arrays + [140] prevFailHeatmap. */
export function buildEventBankAndHeatmap(rawEvents, geom, summary) {
  const evFeats = new Float32Array(N_EVENTS * EVENT_DIM);
  const evTiles = new Int16Array(N_EVENTS);
  const failHeatmap = new Float32Array(TILES_PAD);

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

  const prio = (t) => (t === EV_LEAK ? 5 : t === EV_OP_DIED ? 4 : t === EV_ELITE_SPAWN ? 3 : t === EV_AIR_WAVE ? 2 : 1);
  const sorted = [...rawEvents].sort((a, b) => prio(b.type) - prio(a.type) || a.tSec - b.tSec);
  const kept = sorted.slice(0, N_EVENTS - 1).sort((a, b) => a.tSec - b.tSec);

  const writeSlot = (slotIdx, ev) => {
    const b = slotIdx * EVENT_DIM;
    evFeats[b + ev.type] = 1.0;
    evFeats[b + 6] = 0.0;
    evFeats[b + 7] = Math.min(1.5, (ev.tSec ?? 0) / 300.0);
    evFeats[b + 8] = Math.max(0, Math.min(1, (ev.r ?? 0) / Math.max(1, geom.H - 1)));
    evFeats[b + 9] = Math.max(0, Math.min(1, (ev.c ?? 0) / Math.max(1, geom.W - 1)));
    evFeats[b + 10] = ev.isFly ?? 0.0;
    evFeats[b + 11] = Math.min(2.0, ev.defN ?? 0.0);
    evFeats[b + 12] = Math.min(1.0, ev.resN ?? 0.0);
    evFeats[b + 13] = Math.min(3.0, ev.weight ?? 1.0);
    evFeats[b + 14] = 1.0;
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
