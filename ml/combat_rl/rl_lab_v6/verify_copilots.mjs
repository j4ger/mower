// MAA Copilot JSON -> @aue/sim 3-Star Verifier & Quality Classifier
// Replays real human MAA Copilot operations inside @aue/sim at 100% official stats,
// verifies true 3-star no-leak victories, and classifies into Tier A (保下限) vs Tier B (提上限).
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

function arg(name, dflt) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : dflt;
}

const AUE_DIR = path.resolve(arg('--aue', '../aue'));
const STAGES_FILE = path.resolve(arg('--stages', '../extracted_stages_v5.json'));
const CACHE_DIR = path.resolve(arg('--cache-dir', './copilot_cache'));
const OUT_FILE = path.resolve(arg('--out', './copilot_cache/verified_manifest.json'));
const MAX_FRAMES = 12000;

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const { createWorld, step, deployProblem, DIR, KIND } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;

// 1. Load all 462 @aue operators indexed by Chinese name
const opDir = path.join(AUE_DIR, 'packages/content/data/operators');
const cnToOp = new Map();
for (const fname of fs.readdirSync(opDir)) {
  if (!fname.endsWith('.json')) continue;
  const id = fname.replace(/\.json$/, '');
  const d = JSON.parse(fs.readFileSync(path.join(opDir, fname), 'utf8'));
  if (!d.name) continue;
  const maxElite = (d.phases?.length ?? 1) - 1;
  const maxLevels = (d.phases ?? []).map((ph) => ph.maxLevel ?? 50);
  // Prefer playable base/alter; note Amiya has multiple classes (caster/guard/medic) - keep first or map aliases
  if (!cnToOp.has(d.name)) {
    cnToOp.set(d.name, {
      id, name: d.name, rarity: d.rarity ?? 4, profession: d.profession,
      maxElite, maxLevels, nSkills: (d.skills ?? []).length,
    });
  }
}
console.log(`Loaded ${cnToOp.size} @aue operators by Chinese name.`);

const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const customSource = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, ...allStages } };
const stageIndex = JSON.parse(fs.readFileSync(path.join(CACHE_DIR, 'stage_index.json'), 'utf8'));

const DIR_MAP = {
  Up: DIR.UP, up: DIR.UP, UP: DIR.UP,
  Down: DIR.DOWN, down: DIR.DOWN, DOWN: DIR.DOWN,
  Left: DIR.LEFT, left: DIR.LEFT, LEFT: DIR.LEFT,
  Right: DIR.RIGHT, right: DIR.RIGHT, RIGHT: DIR.RIGHT,
  None: DIR.RIGHT, none: DIR.RIGHT,
};

function makeBuild(opInfo, skill1Based, tier = 'balanced', req = null) {
  let elite = opInfo.maxElite;
  if (tier === 'balanced') {
    if (opInfo.rarity <= 3) {
      elite = Math.min(1, opInfo.maxElite);
    } else {
      elite = Math.min(opInfo.maxElite, 2);
    }
  }
  if (req?.elite != null) elite = Math.max(elite, Math.min(opInfo.maxElite, req.elite));
  const capLv = opInfo.maxLevels[elite] ?? 30;
  let level = tier === 'max' ? capLv : (elite === 2 ? Math.min(capLv, 60) : Math.min(capLv, 55));
  if (req?.level != null) level = Math.max(level, Math.min(capLv, req.level));
  const build = { elite, level, potential: 1, trust: 100 };
  if (opInfo.nSkills > 0) {
    const skillIdx = Math.max(0, Math.min(opInfo.nSkills - 1, (skill1Based ?? 1) - 1));
    // Ensure elite unlocks the requested skill (skill 2 requires E1, skill 3 requires E2)
    if (skillIdx >= 1 && build.elite < 1 && opInfo.maxElite >= 1) build.elite = 1;
    if (skillIdx >= 2 && build.elite < 2 && opInfo.maxElite >= 2) build.elite = 2;
    build.level = Math.min(opInfo.maxLevels[build.elite] ?? 50, build.level);
    build.skill = skillIdx;
    build.skillLevel = tier === 'max' ? (opInfo.rarity >= 4 && build.elite === 2 ? 10 : 7) : 7;
  }
  return build;
}

function resolveDeckAndMap(parsed, tier) {
  const nameToDeckIdx = new Map();
  const deckSpecs = [];
  const opInfos = [];
  const skillPolicies = []; // { usage: 0|1|2, times: number }

  for (const op of parsed.opers ?? []) {
    const info = cnToOp.get(op.name);
    if (!info) return { err: `unknown_op:${op.name}` };
    if (nameToDeckIdx.has(op.name)) continue;
    const idx = deckSpecs.length;
    nameToDeckIdx.set(op.name, idx);
    deckSpecs.push({ id: info.id, build: makeBuild(info, op.skill ?? 1, tier, op.requirements) });
    opInfos.push(info);
    skillPolicies.push({ usage: op.skill_usage ?? 0, times: op.skill_times ?? 1 });
  }
  for (const grp of parsed.groups ?? []) {
    const grpName = grp.name;
    let picked = null;
    for (const cand of grp.opers ?? []) {
      const info = cnToOp.get(cand.name);
      if (info && !nameToDeckIdx.has(cand.name)) {
        picked = { cand, info };
        break;
      }
    }
    if (!picked) return { err: `unresolved_group:${grpName}` };
    const idx = deckSpecs.length;
    nameToDeckIdx.set(picked.cand.name, idx);
    if (grpName) nameToDeckIdx.set(grpName, idx);
    deckSpecs.push({ id: picked.info.id, build: makeBuild(picked.info, picked.cand.skill ?? 1, tier, picked.cand.requirements) });
    opInfos.push(picked.info);
    skillPolicies.push({ usage: picked.cand.skill_usage ?? 0, times: picked.cand.skill_times ?? 1 });
  }
  if (deckSpecs.length === 0 || deckSpecs.length > 8) return { err: `bad_deck_size:${deckSpecs.length}` };
  return { deckSpecs, opInfos, nameToDeckIdx, skillPolicies };
}

async function replayCopilot(stageId, parsed, tier = 'balanced') {
  const resolved = resolveDeckAndMap(parsed, tier);
  if (resolved.err) return { ok: false, reason: resolved.err };
  const { deckSpecs, opInfos, nameToDeckIdx, skillPolicies } = resolved;

  let fc;
  try {
    fc = await matchContent({
      level: stageId, difficulty: 'NORMAL', seed: 42, decks: [deckSpecs],
    }, { source: customSource });
  } catch (e) {
    return { ok: false, reason: `matchContent_err:${String(e.message).slice(0, 60)}` };
  }

  const H = fc.level.height, W = fc.level.width;
  const deckKeys = fc.decks[0];
  const w = createWorld(fc, { seed: 42, players: 1 });

  // Filter executable actions
  const rawActions = (parsed.actions ?? []).filter((a) =>
    ['Deploy', 'Skill', 'Retreat', 'SkillDaemon', 'SkillUsage', 'SpeedUp'].includes(a.type)
  );
  if (rawActions.length === 0) return { ok: false, reason: 'no_actions' };

  let aIdx = 0;
  let waitUntilFrame = 0;
  let speedMult = 1;
  let dpAtPrevAction = w.players[0].cost;
  let skillDaemon = false;
  let kills = 0;
  const autoCastCount = new Array(deckKeys.length).fill(0);
  const executedTrace = []; // compact trace of verified actions!
  let manualSkills = 0, skillOffs = 0, retreats = 0, deploys = 0;
  let stuckFrames = 0;

  const findUnit = (act) => {
    if (act.name && nameToDeckIdx.has(act.name)) {
      const k = deckKeys[nameToDeckIdx.get(act.name)];
      return w.units.find((u) => u.kind === KIND.OPERATOR && u.key === k) ?? null;
    }
    if (Array.isArray(act.location) && act.location.length === 2) {
      const col = act.location[0], row = H - 1 - act.location[1];
      return w.units.find((u) => u.kind === KIND.OPERATOR && Math.round(u.y) === row && Math.round(u.x) === col) ?? null;
    }
    return null;
  };

  for (let f = 0; f < MAX_FRAMES && w.result < 0; f++) {
    const cmds = [];

    // 1. Auto-cast skills for ops with skill_usage=1/2 or SkillDaemon
    for (let si = 0; si < deckKeys.length; si++) {
      const key = deckKeys[si];
      const opDef = fc.operators[key];
      if (opDef?.skill?.type !== 'MANUAL') continue;
      const u = w.units.find((x) => x.kind === KIND.OPERATOR && x.key === key);
      if (!u || !u.skill || u.skill.active) continue;
      const cost = Math.max(1, opDef.skill.cost ?? 1);
      if (u.skill.sp < cost) continue;
      const pol = skillPolicies[si];
      const wantAuto = skillDaemon || pol.usage === 1 || pol.usage === 3 || (pol.usage === 2 && autoCastCount[si] < pol.times);
      if (wantAuto) {
        cmds.push([0, { type: 'skill', unit: u.id }]);
        autoCastCount[si]++;
        manualSkills++;
        executedTrace.push({ f, type: 'Skill', slot: si });
      }
    }

    // 2. Process next scripted MAA action if conditions met
    if (aIdx < rawActions.length && f >= waitUntilFrame) {
      const act = rawActions[aIdx];
      let condOk = true;
      if (act.kills != null && kills < act.kills) condOk = false;
      if (act.costs != null && w.players[0].cost < act.costs) condOk = false;
      if (act.cost_changes != null && (w.players[0].cost - dpAtPrevAction) < act.cost_changes) condOk = false;
      if (act.cooling != null) {
        const coolingCnt = w.players[0].cooldowns ? Object.values(w.players[0].cooldowns).filter((v) => v > 0).length : 0;
        if (coolingCnt > act.cooling) condOk = false;
      }

      if (condOk) {
        // Apply pre_delay once when condition first turns true (account for 2x SpeedUp in real-time ms!)
        if (act.pre_delay && !act._preApplied) {
          act._preApplied = true;
          waitUntilFrame = f + Math.round((act.pre_delay * 30 * speedMult) / 1000);
          condOk = false;
        }
      }

      if (condOk) {
        let doneAct = false;
        if (act.type === 'SpeedUp') {
          speedMult = speedMult === 1 ? 2 : 1;
          doneAct = true;
        } else if (act.type === 'SkillDaemon') {
          skillDaemon = true;
          doneAct = true;
        } else if (act.type === 'SkillUsage') {
          const si = nameToDeckIdx.get(act.name);
          if (si !== undefined) {
            skillPolicies[si] = { usage: act.skill_usage ?? 1, times: act.skill_times ?? 1 };
          }
          doneAct = true;
        } else if (act.type === 'Deploy') {
          const si = nameToDeckIdx.get(act.name);
          if (si !== undefined && Array.isArray(act.location) && act.location.length === 2) {
            const col = act.location[0], row = H - 1 - act.location[1];
            const dir = DIR_MAP[act.direction ?? 'Right'] ?? DIR.RIGHT;
            const cmd = { type: 'deploy', op: deckKeys[si], row, col, dir };
            if (deployProblem(w, fc, 0, cmd) === null) {
              cmds.push([0, cmd]);
              deploys++;
              executedTrace.push({ f, type: 'Deploy', slot: si, row, col, dir });
              doneAct = true;
            }
          } else {
            return { ok: false, reason: `bad_deploy:${act.name}` };
          }
        } else if (act.type === 'Skill') {
          const u = findUnit(act);
          if (u && u.skill) {
            const opDef = fc.operators[u.key];
            const cost = Math.max(1, opDef?.skill?.cost ?? 1);
            if (!u.skill.active && u.skill.sp >= cost && opDef?.skill?.type === 'MANUAL') {
              cmds.push([0, { type: 'skill', unit: u.id }]);
              manualSkills++;
              executedTrace.push({ f, type: 'SkillOn', slot: deckKeys.indexOf(u.key) });
              doneAct = true;
            } else if (u.skill.active && opDef?.skill?.stoppable) {
              // MAA uses type='Skill' to manually CLOSE stoppable skills (e.g. Wis'adel S3, SilverAsh S3)!
              cmds.push([0, { type: 'skill', unit: u.id }]);
              skillOffs++;
              executedTrace.push({ f, type: 'SkillOff', slot: deckKeys.indexOf(u.key) });
              doneAct = true;
            } else if (opDef?.skill?.type !== 'MANUAL') {
              doneAct = true; // passive / auto-trigger skill
            }
          } else if (stuckFrames > 300) {
            doneAct = true; // unit already died/retreated
          }
        } else if (act.type === 'Retreat') {
          const u = findUnit(act);
          if (u) {
            cmds.push([0, { type: 'retreat', unit: u.id }]);
            retreats++;
            executedTrace.push({ f, type: 'Retreat', slot: deckKeys.indexOf(u.key) });
            doneAct = true;
          } else if (stuckFrames > 150) {
            doneAct = true;
          }
        }

        if (doneAct) {
          aIdx++;
          stuckFrames = 0;
          dpAtPrevAction = w.players[0].cost;
          if (act.rear_delay) waitUntilFrame = f + Math.round((act.rear_delay * 30 * speedMult) / 1000);
        } else {
          stuckFrames++;
        }
      }
    }

    const opIdsBefore = new Set();
    for (const u of w.units) if (u.kind === KIND.OPERATOR) opIdsBefore.add(u.id);
    const evs = step(w, fc, cmds);
    for (const ev of evs) {
      if (ev.type === 'death' && !opIdsBefore.has(ev.id)) kills++;
    }
  }

  // Clear temporary _preApplied marks on parsed actions for clean retries
  for (const a of rawActions) delete a._preApplied;

  const maxLife = fc.level.options.maxLifePoint ?? 3;
  const win = w.result === 1;
  const threeStar = win && w.players[0].life >= maxLife;
  const avgRarity = opInfos.reduce((s, o) => s + o.rarity, 0) / opInfos.length;

  let qualityTier = 'FAIL';
  let weight = 0.0;
  if (threeStar) {
    const hasMicro = manualSkills >= 1 || retreats >= 1;
    const isLowSpec = opInfos.length <= 4 || avgRarity <= 4.5;
    if ((manualSkills >= 2 || retreats >= 1) && isLowSpec) {
      qualityTier = 'TIER_ELITE_MICRO'; weight = 3.5;
    } else if (hasMicro || avgRarity <= 4.5) {
      qualityTier = 'TIER_TACTICAL'; weight = 2.0;
    } else {
      qualityTier = 'TIER_AFK_STABLE'; weight = 1.0;
    }
  }

  return {
    ok: threeStar,
    win,
    threeStar,
    life: w.players[0].life,
    maxLife,
    frames: w.frame,
    kills,
    tierUsed: tier,
    nOps: opInfos.length,
    avgRarity: +avgRarity.toFixed(2),
    deploys,
    manualSkills,
    retreats,
    actionsProgress: `${aIdx}/${rawActions.length}`,
    qualityTier,
    weight,
    reason: threeStar ? '3STAR_OK' : (win ? `WIN_LEAK(${w.players[0].life}/${maxLife})` : `LOSE(act=${aIdx}/${rawActions.length})`),
    deckSpecs,
    trace: threeStar ? executedTrace : null,
  };
}

// Run verification across all cached copilots!
const stats = { total: 0, threeStar: 0, winLeak: 0, lose: 0, err: 0, tiers: {}, reasons: {} };
const verified = [];

for (const [stageId, ids] of Object.entries(stageIndex)) {
  if (!allStages[stageId]) continue;
  let stagePass = 0;
  for (const cid of ids) {
    const fp = path.join(CACHE_DIR, 'raw', `${cid}.json`);
    if (!fs.existsSync(fp)) continue;
    stats.total++;
    const raw = JSON.parse(fs.readFileSync(fp, 'utf8'));
    const parsed = raw.parsed_content ?? JSON.parse(raw.content);

    let r = await replayCopilot(stageId, parsed, 'balanced');
    if (!r.ok && !r.reason.startsWith('unknown_op') && !r.reason.startsWith('unresolved_group') && !r.reason.startsWith('bad_')) {
      const rMax = await replayCopilot(stageId, parsed, 'max');
      if (rMax.ok) r = rMax;
    }

    if (r.ok) {
      stats.threeStar++;
      stagePass++;
      stats.tiers[r.qualityTier] = (stats.tiers[r.qualityTier] ?? 0) + 1;
      verified.push({
        id: cid,
        stageId,
        title: parsed.doc?.title ?? '',
        views: raw.views ?? 0,
        rating: raw.rating_level ?? 0,
        nOps: r.nOps,
        avgRarity: r.avgRarity,
        deploys: r.deploys,
        manualSkills: r.manualSkills,
        retreats: r.retreats,
        frames: r.frames,
        tierUsed: r.tierUsed,
        qualityTier: r.qualityTier,
        weight: r.weight,
        deckSpecs: r.deckSpecs,
        trace: r.trace,
      });
    } else if (r.win) {
      stats.winLeak++;
      stats.reasons['WIN_LEAK'] = (stats.reasons['WIN_LEAK'] ?? 0) + 1;
    } else if (r.reason.startsWith('LOSE')) {
      stats.lose++;
      stats.reasons['LOSE'] = (stats.reasons['LOSE'] ?? 0) + 1;
    } else {
      stats.err++;
      const k = r.reason.split(':')[0];
      stats.reasons[k] = (stats.reasons[k] ?? 0) + 1;
    }
  }
  console.log(`  [${stageId.padEnd(12)}] verified 3*: ${stagePass}/${ids.length}`);
}

fs.writeFileSync(OUT_FILE, JSON.stringify({ stats, verified }, null, 2));
console.log('\n=== VERIFICATION SUMMARY ===');
console.log(JSON.stringify(stats, null, 2));
console.log(`Saved ${verified.length} 3-star verified replays to ${OUT_FILE}`);
