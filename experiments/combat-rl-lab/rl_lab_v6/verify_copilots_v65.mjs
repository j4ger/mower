// V6.5 Fixed MAA Copilot JSON -> @aue/sim 3-Star Verifier & Clean Deduplicated Dataset Builder
// Fixes ALL 6 P0/P1 bugs found in audit:
// 1. SkillDaemon no longer overrides skill_usage=0 or usage=2 limits; only logs Skill when step() confirms actual skill trigger!
// 2. dpAtPrevAction updated AFTER step() so cost_changes triggers accurately.
// 3. BulletTime retained as pure condition-wait barrier; Chinese action/direction aliases mapped.
// 4. makeBuild honors req.skill_level, potential=6 for <=4* (and max tier), module support, and multi-candidate group fallback.
// 5. Skips pure Challenge Mode (difficulty === 2) and summons; removes mascot ops (deploys === 0) & deduplicates identical traces!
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
const OUT_FILE = path.resolve(arg('--out', './copilot_cache/verified_v65.json'));
const MAX_FRAMES = 12000;

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const { createWorld, step, deployProblem, DIR, KIND } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;

// Load all 462 @aue operators (handle Amiya class variants too!)
const opDir = path.join(AUE_DIR, 'packages/content/data/operators');
const cnToOp = new Map();
for (const fname of fs.readdirSync(opDir)) {
  if (!fname.endsWith('.json')) continue;
  const id = fname.replace(/\.json$/, '');
  const d = JSON.parse(fs.readFileSync(path.join(opDir, fname), 'utf8'));
  if (!d.name) continue;
  const maxElite = (d.phases?.length ?? 1) - 1;
  const maxLevels = (d.phases ?? []).map((ph) => ph.maxLevel ?? 50);
  const nModules = (d.modules ?? []).length;
  const rec = {
    id, name: d.name, rarity: d.rarity ?? 4, profession: d.profession,
    maxElite, maxLevels, nSkills: (d.skills ?? []).length, nModules,
  };
  if (!cnToOp.has(d.name)) cnToOp.set(d.name, rec);
  if (id === 'char_1001_amiya2') cnToOp.set('阿米娅(近卫)', rec);
  if (id === 'char_1037_amiya3') cnToOp.set('阿米娅(医疗)', rec);
}
console.log(`Loaded ${cnToOp.size} @aue operators (including Amiya alters).`);

const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const customSource = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, ...allStages } };
const stageIndex = JSON.parse(fs.readFileSync(path.join(CACHE_DIR, 'stage_index.json'), 'utf8'));

const TYPE_ALIAS = {
  Deploy: 'Deploy', '部署': 'Deploy',
  Skill: 'Skill', '技能': 'Skill',
  Retreat: 'Retreat', '撤退': 'Retreat',
  SkillDaemon: 'SkillDaemon', '挂机': 'SkillDaemon',
  SkillUsage: 'SkillUsage', '技能用法': 'SkillUsage',
  SpeedUp: 'SpeedUp', '二倍速': 'SpeedUp', '加速': 'SpeedUp',
  BulletTime: 'BulletTime', '子弹时间': 'BulletTime',
};
const DIR_MAP = {
  Up: DIR.UP, up: DIR.UP, UP: DIR.UP, '上': DIR.UP,
  Down: DIR.DOWN, down: DIR.DOWN, DOWN: DIR.DOWN, '下': DIR.DOWN,
  Left: DIR.LEFT, left: DIR.LEFT, LEFT: DIR.LEFT, '左': DIR.LEFT,
  Right: DIR.RIGHT, right: DIR.RIGHT, RIGHT: DIR.RIGHT, '右': DIR.RIGHT,
  None: DIR.RIGHT, none: DIR.RIGHT, '无': DIR.RIGHT,
};

function makeBuild(opInfo, skill1Based, tier = 'balanced', req = null) {
  let elite = opInfo.maxElite;
  if (tier === 'balanced') {
    elite = opInfo.rarity <= 3 ? Math.min(1, opInfo.maxElite) : Math.min(opInfo.maxElite, 2);
  }
  if (req?.elite != null) elite = Math.max(elite, Math.min(opInfo.maxElite, req.elite));
  const capLv = opInfo.maxLevels[elite] ?? 30;
  let level = tier === 'max' ? capLv : (elite === 2 ? Math.min(capLv, 60) : Math.min(capLv, 55));
  if (req?.level != null) level = Math.max(level, Math.min(capLv, req.level));
  const potential = (opInfo.rarity <= 4 || tier === 'max') ? 6 : 1;
  const build = { elite, level, potential, trust: 100 };
  if (opInfo.nSkills > 0) {
    const skillIdx = Math.max(0, Math.min(opInfo.nSkills - 1, (skill1Based ?? 1) - 1));
    if (skillIdx >= 1 && build.elite < 1 && opInfo.maxElite >= 1) build.elite = 1;
    if (skillIdx >= 2 && build.elite < 2 && opInfo.maxElite >= 2) build.elite = 2;
    build.level = Math.min(opInfo.maxLevels[build.elite] ?? 50, build.level);
    build.skill = skillIdx;
    const maxSl = (opInfo.rarity >= 4 && build.elite === 2) ? 10 : 7;
    let sl = tier === 'max' ? maxSl : 7;
    if (req?.skill_level != null) sl = Math.max(sl, Math.min(maxSl, req.skill_level));
    build.skillLevel = sl;
  }
  if (opInfo.nModules > 0 && build.elite === 2 && (tier === 'max' || req?.module != null)) {
    const mIdx = Math.max(0, Math.min(opInfo.nModules - 1, (req?.module ?? 1) - 1));
    build.module = mIdx;
    build.moduleLevel = 3;
  }
  return build;
}

function resolveDeckAndMap(parsed, tier, groupPickOffset = 0) {
  const nameToDeckIdx = new Map();
  const deckSpecs = [];
  const opInfos = [];
  const skillPolicies = [];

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
    // Sort group candidates by rarity descending when retrying (picks Saria over Nearl etc.)
    const cands = (grp.opers ?? [])
      .map((cand) => ({ cand, info: cnToOp.get(cand.name) }))
      .filter((x) => x.info && !nameToDeckIdx.has(x.cand.name));
    if (cands.length === 0) return { err: `unresolved_group:${grpName}` };
    if (groupPickOffset > 0) cands.sort((a, b) => b.info.rarity - a.info.rarity);
    const picked = cands[Math.min(groupPickOffset, cands.length - 1)];
    const idx = deckSpecs.length;
    nameToDeckIdx.set(picked.cand.name, idx);
    if (grpName) nameToDeckIdx.set(grpName, idx);
    deckSpecs.push({ id: picked.info.id, build: makeBuild(picked.info, picked.cand.skill ?? 1, tier, picked.cand.requirements) });
    opInfos.push(picked.info);
    skillPolicies.push({ usage: picked.cand.skill_usage ?? 0, times: picked.cand.skill_times ?? 1 });
  }
  if (deckSpecs.length === 0 || deckSpecs.length > 12) return { err: `bad_deck_size:${deckSpecs.length}` };
  return { deckSpecs, opInfos, nameToDeckIdx, skillPolicies };
}

async function replayCopilot(stageId, parsed, tier = 'balanced', groupPickOffset = 0) {
  if (parsed.difficulty === 2) return { ok: false, reason: 'challenge_mode_only' };
  const resolved = resolveDeckAndMap(parsed, tier, groupPickOffset);
  if (resolved.err) return { ok: false, reason: resolved.err };
  const { deckSpecs, opInfos, nameToDeckIdx, skillPolicies } = resolved;

  // Normalize action types (including Chinese aliases & BulletTime!)
  const rawActions = [];
  for (const a of parsed.actions ?? []) {
    const t = TYPE_ALIAS[a.type];
    if (t) rawActions.push({ ...a, type: t });
  }
  if (rawActions.length === 0) return { ok: false, reason: 'no_actions' };

  // Reject summon deploys cleanly up front
  for (const a of rawActions) {
    if (a.type === 'Deploy' && !nameToDeckIdx.has(a.name)) {
      return { ok: false, reason: `bad_deploy:${a.name}` };
    }
  }

  let fc;
  try {
    fc = await matchContent({ level: stageId, difficulty: 'NORMAL', seed: 42, decks: [deckSpecs] }, { source: customSource });
  } catch (e) {
    return { ok: false, reason: `matchContent_err:${String(e.message).slice(0, 60)}` };
  }

  const H = fc.level.height;
  const deckKeys = fc.decks[0];
  const w = createWorld(fc, { seed: 42, players: 1 });

  let aIdx = 0;
  let waitUntilFrame = 0;
  let speedMult = 1;
  let dpAtPrevAction = w.players[0].cost;
  let kills = 0;
  const autoCastCount = new Array(deckKeys.length).fill(0);
  const executedTrace = [];
  const deployedSlots = new Set();
  let explicitSkills = 0, autoSkills = 0, skillOffs = 0, retreats = 0, deploys = 0;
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
    const pendingAutoSlots = []; // track which slots we attempted auto-skill on this frame
    let actionCompletedThisFrame = false;
    let rearDelayFrames = 0;

    // 1. Auto-cast skills ONLY according to each op's explicit skill_usage (NEVER overridden by SkillDaemon!)
    for (let si = 0; si < deckKeys.length; si++) {
      const pol = skillPolicies[si];
      if (!pol) continue;
      const wantAuto = pol.usage === 1 || pol.usage === 3 || (pol.usage === 2 && autoCastCount[si] < pol.times);
      if (!wantAuto) continue;
      const key = deckKeys[si];
      const opDef = fc.operators[key];
      if (opDef?.skill?.type !== 'MANUAL') continue;
      const u = w.units.find((x) => x.kind === KIND.OPERATOR && x.key === key);
      if (!u || !u.skill || u.skill.active) continue;
      const cost = Math.max(1, opDef.skill.cost ?? 1);
      if (u.skill.sp < cost) continue;
      cmds.push([0, { type: 'skill', unit: u.id }]);
      pendingAutoSlots.push({ slot: si, unitId: u.id });
    }

    // 2. Process next scripted MAA action
    let pendingExplicitTrace = null;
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

      if (condOk && act.pre_delay && !act._preApplied) {
        act._preApplied = true;
        waitUntilFrame = f + Math.round((act.pre_delay * 30 * speedMult) / 1000);
        condOk = false;
      }

      if (condOk) {
        let doneAct = false;
        if (act.type === 'SpeedUp') {
          speedMult = speedMult === 1 ? 2 : 1;
          doneAct = true;
        } else if (act.type === 'SkillDaemon' || act.type === 'BulletTime') {
          // SkillDaemon = continue auto-casting per skill_usage; BulletTime = condition wait barrier!
          doneAct = true;
        } else if (act.type === 'SkillUsage') {
          const si = nameToDeckIdx.get(act.name);
          if (si !== undefined) skillPolicies[si] = { usage: act.skill_usage ?? 1, times: act.skill_times ?? 1 };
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
              deployedSlots.add(si);
              executedTrace.push({ f, type: 'Deploy', slot: si, row, col, dir });
              doneAct = true;
            }
          }
        } else if (act.type === 'Skill') {
          const u = findUnit(act);
          if (u && u.skill) {
            const opDef = fc.operators[u.key];
            const cost = Math.max(1, opDef?.skill?.cost ?? 1);
            const si = deckKeys.indexOf(u.key);
            if (!u.skill.active && u.skill.sp >= cost && opDef?.skill?.type === 'MANUAL') {
              cmds.push([0, { type: 'skill', unit: u.id }]);
              pendingExplicitTrace = { f, type: 'SkillOn', slot: si, unitId: u.id };
              doneAct = true;
            } else if (u.skill.active && opDef?.skill?.stoppable) {
              cmds.push([0, { type: 'skill', unit: u.id }]);
              pendingExplicitTrace = { f, type: 'SkillOff', slot: si, unitId: u.id };
              doneAct = true;
            } else if (opDef?.skill?.type !== 'MANUAL') {
              doneAct = true;
            }
          } else if (stuckFrames > 300) {
            doneAct = true;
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
          actionCompletedThisFrame = true;
          if (act.rear_delay) rearDelayFrames = Math.round((act.rear_delay * 30 * speedMult) / 1000);
        } else {
          stuckFrames++;
        }
      }
    }

    const opIdsBefore = new Set();
    const skillActiveBefore = new Map();
    for (const u of w.units) {
      if (u.kind === KIND.OPERATOR) {
        opIdsBefore.add(u.id);
        skillActiveBefore.set(u.id, !!u.skill?.active);
      }
    }

    let evs;
    try {
      evs = step(w, fc, cmds);
    } catch (err) {
      return { ok: false, reason: 'sim_step_err', err: String(err?.message || err).slice(0, 120) };
    }
    for (const ev of evs) {
      if (ev.type === 'death' && !opIdsBefore.has(ev.id)) kills++;
    }

    // Confirm skills ACTUALLY triggered (prevents 1,591-frame phantom skill spam!)
    const unitById = new Map();
    for (const u of w.units) if (u.kind === KIND.OPERATOR) unitById.set(u.id, u);
    const skillChanged = (uid) => {
      const u = unitById.get(uid);
      if (!u || !u.skill) return false;
      return (!!u.skill.active !== !!skillActiveBefore.get(uid)) || evs.some((e) => (e.type === 'skill' || e.type === 'skillStart') && e.id === uid);
    };
    for (const pa of pendingAutoSlots) {
      if (skillChanged(pa.unitId)) {
        autoCastCount[pa.slot]++;
        autoSkills++;
        executedTrace.push({ f, type: 'SkillOn', slot: pa.slot });
      }
    }
    if (pendingExplicitTrace && skillChanged(pendingExplicitTrace.unitId)) {
      if (pendingExplicitTrace.type === 'SkillOn') explicitSkills++;
      else skillOffs++;
      executedTrace.push({ f, type: pendingExplicitTrace.type, slot: pendingExplicitTrace.slot });
    }

    // Update dpAtPrevAction AFTER step() deducts deploy DP!
    if (actionCompletedThisFrame) {
      dpAtPrevAction = w.players[0].cost;
      if (rearDelayFrames > 0) waitUntilFrame = f + rearDelayFrames;
    }
  }

  const maxLife = fc.level.options.maxLifePoint ?? 3;
  const win = w.result === 1;
  const threeStar = win && w.players[0].life >= maxLife;
  if (!threeStar) {
    return { ok: false, win, reason: win ? `WIN_LEAK(${w.players[0].life}/${maxLife})` : `LOSE(act=${aIdx}/${rawActions.length})` };
  }

  // Strip unused mascot operators (never deployed!) and require actual deployed count <= 8!
  const usedSlots = [...deployedSlots].sort((a, b) => a - b);
  if (usedSlots.length === 0 || usedSlots.length > 8) {
    return { ok: false, win: true, reason: `bad_used_ops:${usedSlots.length}` };
  }
  const oldToCompact = new Map(usedSlots.map((oldIdx, newIdx) => [oldIdx, newIdx]));
  const compactDeck = usedSlots.map((i) => deckSpecs[i]);
  const compactInfos = usedSlots.map((i) => opInfos[i]);
  const compactTrace = executedTrace
    .filter((t) => oldToCompact.has(t.slot))
    .map((t) => ({ ...t, slot: oldToCompact.get(t.slot) }));

  // Sanity guard against any residual skill spam (>60 skills in one stage)
  if ((explicitSkills + autoSkills) > 60) {
    return { ok: false, win: true, reason: `skill_spam_guard:${explicitSkills + autoSkills}` };
  }

  const avgRarity = compactInfos.reduce((s, o) => s + o.rarity, 0) / compactInfos.length;
  let qualityTier = 'TIER_AFK_STABLE';
  let weight = 1.0;
  if (retreats >= 1) {
    qualityTier = 'TIER_RETREAT_MICRO'; weight = 4.0;
  } else if ((explicitSkills + skillOffs >= 2 || autoSkills >= 3) && (compactInfos.length <= 4 || avgRarity <= 4.5)) {
    qualityTier = 'TIER_ELITE_MICRO'; weight = 3.0;
  } else if (explicitSkills + autoSkills + skillOffs >= 1 || avgRarity <= 4.5) {
    qualityTier = 'TIER_TACTICAL'; weight = 2.0;
  }

  const sig = stageId + '|' + compactTrace
    .filter((t) => t.type === 'Deploy')
    .map((t) => `${compactDeck[t.slot].id}@${t.row},${t.col},${t.dir}`)
    .sort()
    .join(';');

  return {
    ok: true, win: true, threeStar: true, sig,
    frames: w.frame, kills, tierUsed: tier,
    nOps: compactInfos.length, avgRarity: +avgRarity.toFixed(2),
    deploys, manualSkills: explicitSkills + autoSkills, explicitSkills, skillOffs, retreats,
    qualityTier, weight, deckSpecs: compactDeck, trace: compactTrace,
  };
}

const stats = { total: 0, threeStar: 0, dedupSkipped: 0, winLeak: 0, lose: 0, err: 0, tiers: {}, reasons: {} };
const verified = [];
const seenSigs = new Set();

for (const [stageId, ids] of Object.entries(stageIndex)) {
  if (!allStages[stageId]) continue;
  let stagePass = 0;
  for (const cid of ids) {
    const fp = path.join(CACHE_DIR, 'raw', `${cid}.json`);
    if (!fs.existsSync(fp)) continue;
    stats.total++;
    const raw = JSON.parse(fs.readFileSync(fp, 'utf8'));
    const parsed = raw.parsed_content ?? JSON.parse(raw.content);

    let r = await replayCopilot(stageId, parsed, 'balanced', 0);
    if (!r.ok && !r.reason.startsWith('unknown_op') && !r.reason.startsWith('bad_deploy') && !r.reason.startsWith('challenge_mode')) {
      const rMax = await replayCopilot(stageId, parsed, 'max', 0);
      if (rMax.ok) r = rMax;
      else if ((parsed.groups ?? []).length > 0) {
        const rGrp = await replayCopilot(stageId, parsed, 'max', 1);
        if (rGrp.ok) r = rGrp;
      }
    }

    if (r.ok) {
      if (seenSigs.has(r.sig)) {
        stats.dedupSkipped++;
        continue;
      }
      seenSigs.add(r.sig);
      stats.threeStar++;
      stagePass++;
      stats.tiers[r.qualityTier] = (stats.tiers[r.qualityTier] ?? 0) + 1;
      verified.push({
        id: cid, stageId, title: parsed.doc?.title ?? '',
        views: raw.views ?? 0, rating: raw.rating_level ?? 0,
        nOps: r.nOps, avgRarity: r.avgRarity,
        deploys: r.deploys, manualSkills: r.manualSkills, explicitSkills: r.explicitSkills,
        skillOffs: r.skillOffs, retreats: r.retreats, frames: r.frames,
        tierUsed: r.tierUsed, qualityTier: r.qualityTier, weight: r.weight,
        deckSpecs: r.deckSpecs, trace: r.trace,
      });
    } else if (r.win) {
      stats.winLeak++;
      const k = r.reason.split(':')[0].split('(')[0];
      stats.reasons[k] = (stats.reasons[k] ?? 0) + 1;
    } else if (r.reason.startsWith('LOSE')) {
      stats.lose++;
      stats.reasons['LOSE'] = (stats.reasons['LOSE'] ?? 0) + 1;
    } else {
      stats.err++;
      const k = r.reason.split(':')[0];
      stats.reasons[k] = (stats.reasons[k] ?? 0) + 1;
    }
  }
  if (ids.length > 0) console.log(`  [${stageId.padEnd(12)}] verified 3*: ${stagePass}/${ids.length}`);
}

fs.writeFileSync(OUT_FILE, JSON.stringify({ stats, verified }, null, 2));
console.log('\n=== V6.5 CLEAN VERIFICATION SUMMARY ===');
console.log(JSON.stringify(stats, null, 2));
console.log(`Saved ${verified.length} clean deduplicated 3-star replays to ${OUT_FILE}`);
