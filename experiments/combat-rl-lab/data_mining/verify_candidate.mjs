/**
 * Universal @aue/sim 3-Star Verifier for Video-Extracted Candidate Trajectories (Tracks 2, 3, 4).
 * Accepts a JSON file with:
 *   {
 *     "stage_id": "wk_fly_4",
 *     "opers": [{ "name": "克洛丝" | "Kroos" | "char_124_kroos", "skill": 1, "elite": 1, "level": 55 }],
 *     "actions": [
 *       { "t_sec": 12.0, "type": "Deploy", "op": "克洛丝", "row": 2, "col": 5, "dir": "RIGHT" },
 *       { "t_sec": 45.0, "type": "Skill", "op": "克洛丝" },
 *       { "t_sec": 80.0, "type": "Retreat", "op": "克洛丝" }
 *     ],
 *     "auto_skill": true // optional: trigger ready manual skills automatically if not explicitly listed
 *   }
 * Supports English names, Chinese names, AND char_* IDs!
 * Performs time-aligned replay with ±DP-wait tolerance (waits until DP/SP is ready within a flexible window),
 * applies the REAL patchBearerBlockZero, and prints a structured JSON verdict + rich failure diagnostics!
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const SCRATCH = '/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch';
const AUE_DIR = path.join(SCRATCH, 'aue');
const STAGES_FILE = path.join(SCRATCH, 'extracted_stages_v5.json');

const simMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(AUE_DIR, 'packages/content/src/index.js')).href);
const encMod = await import(pathToFileURL(path.join(SCRATCH, 'rl_lab_v7/obs_encoder_v7.mjs')).href);
const { createWorld, step, deployProblem, DIR, KIND, skills } = simMod;
const { matchContent, OFFICIAL_SOURCE } = contentMod;

const allStages = JSON.parse(fs.readFileSync(STAGES_FILE, 'utf8'));
const customSource = { ...OFFICIAL_SOURCE, levels: { ...OFFICIAL_SOURCE.levels, ...allStages } };

// Build lookup map: char_id, Chinese name, AND English appellation (case-insensitive)
const opDir = path.join(AUE_DIR, 'packages/content/data/operators');
const nameMap = new Map();
for (const fname of fs.readdirSync(opDir)) {
  if (!fname.endsWith('.json')) continue;
  const id = fname.replace(/\.json$/, '');
  const d = JSON.parse(fs.readFileSync(path.join(opDir, fname), 'utf8'));
  const maxElite = (d.phases?.length ?? 1) - 1;
  const maxLevels = (d.phases ?? []).map((ph) => ph.maxLevel ?? 50);
  const rec = { id, name: d.name, app: d.appellation ?? '', rarity: d.rarity ?? 4, maxElite, maxLevels, nSkills: (d.skills ?? []).length };
  nameMap.set(id.toLowerCase(), rec);
  if (d.name) nameMap.set(d.name.toLowerCase(), rec);
  if (d.appellation) nameMap.set(d.appellation.toLowerCase(), rec);
}
// Common aliases in EN/CN YouTube/Bilibili guides
const ALIASES = {
  'fang': 'char_123_fang', 'plume': 'char_192_falco', 'vanilla': 'char_240_wyvern', 'myrtle': 'char_151_myrtle',
  'kroos': 'char_124_kroos', 'jessica': 'char_235_jesica', 'adnachiel': 'char_211_adnach', 'kokodayo': 'char_124_kroos',
  'melantha': 'char_208_melan', 'midnight': 'char_283_midn', 'popukar': 'char_281_popka', 'beagle': 'char_122_beagle',
  'noir corne': 'char_500_noirc', 'cardigan': 'char_209_ardign', 'spot': 'char_284_spot', 'cuora': 'char_150_snakek',
  'ansel': 'char_212_ansel', 'hibiscus': 'char_120_hibisc', 'gavial': 'char_187_ccheal', 'perfumer': 'char_181_flower',
  'lava': 'char_121_lava', 'steward': 'char_210_stward', 'amiya': 'char_002_amiya', 'orchid': 'char_278_orchid',
  'shaw': 'char_277_sqrrel', 'rope': 'char_236_rope', 'gravel': 'char_237_gravel', 'meteor': 'char_126_shotst',
  'shirayuki': 'char_118_yuki', 'catapult': 'char_282_catap', 'courier': 'char_198_blackd', 'scavenger': 'char_149_scave',
  'silverash': 'char_172_svrash', 'eyjafjalla': 'char_180_amgoat', 'eyja': 'char_180_amgoat', 'exusiai': 'char_103_angel',
  'saria': 'char_202_demkni', 'thorns': 'char_293_thorns', 'mountain': 'char_264_f12yin', 'surtr': 'char_350_surtr',
  'blaze': 'char_017_huang', 'lappland': 'char_140_whitew', 'ptilopsis': 'char_128_plosis', 'texas': 'char_102_texas',
  'vigna': 'char_290_vigna', 'mousse': 'char_185_frncat', 'gitano': 'char_109_fmout', 'click': 'char_328_cammou',
  'may': 'char_133_mm', 'pinecone': 'char_440_pinecn', 'gummy': 'char_196_sunbr', 'matterhorn': 'char_199_yak',
  'myrrh': 'char_117_myrrh', 'sussurro': 'char_298_susuro', 'haze': 'char_141_nights', 'podenco': 'char_258_podego',
  'rangers': 'char_503_rang', '12f': 'char_009_12fce', 'durin': 'char_501_durin', 'yato': 'char_502_nblade',
};
for (const [k, cid] of Object.entries(ALIASES)) {
  if (nameMap.has(cid)) nameMap.set(k, nameMap.get(cid));
}

const DIR_MAP = {
  UP: DIR.UP, up: DIR.UP, Up: DIR.UP, '上': DIR.UP,
  RIGHT: DIR.RIGHT, right: DIR.RIGHT, Right: DIR.RIGHT, '右': DIR.RIGHT,
  DOWN: DIR.DOWN, down: DIR.DOWN, Down: DIR.DOWN, '下': DIR.DOWN,
  LEFT: DIR.LEFT, left: DIR.LEFT, Left: DIR.LEFT, '左': DIR.LEFT,
};

function resolveOp(name) {
  if (!name) return null;
  const k = String(name).trim().toLowerCase();
  if (nameMap.has(k)) return nameMap.get(k);
  for (const [mk, rec] of nameMap.entries()) {
    if (mk.includes(k) || k.includes(mk)) return rec;
  }
  return null;
}

const inFile = process.argv[2];
if (!inFile) { console.error('Usage: node verify_candidate.mjs <candidate.json>'); process.exit(1); }
const spec = JSON.parse(fs.readFileSync(inFile, 'utf8'));
const stageId = spec.stage_id;
if (!allStages[stageId]) {
  console.log(JSON.stringify({ ok: false, error: `Unknown stage_id: ${stageId}` }));
  process.exit(0);
}

// Resolve deck
const opMap = new Map();
const deckSpecs = [];
const unresolved = [];
for (const o of spec.opers ?? []) {
  const rec = resolveOp(o.name ?? o.id ?? o);
  if (!rec) { unresolved.push(o.name ?? o); continue; }
  const keyName = String(o.name ?? o.id ?? o).trim().toLowerCase();
  const elite = Math.min(rec.maxElite, o.elite ?? (rec.rarity <= 3 ? 1 : 2));
  const maxLv = rec.maxLevels[elite] ?? 50;
  const level = Math.min(maxLv, o.level ?? (rec.rarity <= 3 ? maxLv : Math.min(maxLv, 60)));
  const skill = Math.max(0, Math.min(Math.max(0, rec.nSkills - 1), (o.skill ?? 1) - 1));
  const build = {
    elite, level, potential: rec.rarity <= 4 ? 6 : 1, trust: 100,
    ...(rec.nSkills > 0 ? { skill, skillLevel: elite >= 2 ? 7 : 7 } : {}),
  };
  if (!opMap.has(rec.id)) {
    opMap.set(rec.id, { idx: deckSpecs.length, rec });
    deckSpecs.push({ id: rec.id, build });
  }
  opMap.set(keyName, opMap.get(rec.id));
  opMap.set(rec.name.toLowerCase(), opMap.get(rec.id));
  if (rec.app) opMap.set(rec.app.toLowerCase(), opMap.get(rec.id));
}

if (deckSpecs.length === 0) {
  console.log(JSON.stringify({ ok: false, error: 'Empty resolved deck', unresolved }));
  process.exit(0);
}

let content = await matchContent({
  level: stageId, difficulty: 'NORMAL', seed: 42, decks: [deckSpecs],
}, { source: customSource });
content = encMod.patchBearerBlockZero(content);

const deckKeys = content.decks[0];
const H = content.level.height, W = content.level.width;
const geom = encMod.buildStaticStageGeometry(simMod, content);

// Normalize & sort actions
const actions = (spec.actions ?? []).map((a, idx) => {
  const opRec = opMap.get(String(a.op ?? a.name ?? '').trim().toLowerCase()) ?? (() => {
    const r = resolveOp(a.op ?? a.name);
    return r ? opMap.get(r.id) : null;
  })();
  return {
    idx,
    tSec: Number(a.t_sec ?? a.t ?? 0),
    minKills: a.kills != null ? Number(a.kills) : null,
    type: String(a.type ?? 'Deploy'),
    opName: a.op ?? a.name ?? '',
    slot: opRec ? opRec.idx : -1,
    key: opRec ? deckKeys[opRec.idx] : null,
    row: a.row != null ? Math.round(Number(a.row)) : -1,
    col: a.col != null ? Math.round(Number(a.col)) : -1,
    dir: DIR_MAP[a.dir] ?? DIR.RIGHT,
  };
}).sort((a, b) => (a.minKills != null && b.minKills != null && a.minKills !== b.minKills) ? (a.minKills - b.minKills) : (a.tSec - b.tSec || a.idx - b.idx));

// Replay with flexible timing: execute each action as soon as frame >= targetFrame (or immediately in sequence if sequential_mode)
const w = createWorld(content, { seed: 42, players: 1 });
const p = w.players[0];
const maxLife = content.level.options.maxLifePoint ?? 3;
const sequential = spec.sequential !== false; // default true: video timestamps can be shifted (e.g. intro/2x speed)!
const timeScale = Number(spec.time_scale ?? 1.0);
// Auto-deduct video intro offset when t_offset isn't explicitly set and first action starts after 5s!
const autoOffset = (spec.t_offset == null && actions.length > 0 && actions[0].tSec > 5.0 && actions[0].minKills == null)
  ? Math.max(0.0, actions[0].tSec - 2.0)
  : 0.0;
const tOffset = Number(spec.t_offset ?? autoOffset);

let qIdx = 0;
let kills = 0, leaks = 0;
const executed = [];
const failedActions = [];
const leakEvents = [];
const opDeathEvents = [];

for (let frame = 0; frame < 12000 && w.result < 0; frame++) {
  const cmds = [];
  if (qIdx < actions.length) {
    const a = actions[qIdx];
    const targetF = sequential ? 0 : Math.max(0, Math.round((a.tSec - tOffset) * timeScale * 30));
    const minWaitF = (a.minKills != null)
      ? 0
      : (sequential ? Math.max(0, Math.round((a.tSec - tOffset) * timeScale * 30) - 90) : targetF);
    const killsReady = (a.minKills == null) || (kills >= a.minKills);
    if (killsReady && frame >= (sequential ? 0 : targetF)) {
      if (!a.key) {
        failedActions.push({ idx: a.idx, op: a.opName, type: a.type, reason: 'unresolved_op' });
        qIdx++;
      } else if (a.type === 'Deploy') {
        // Respect relative order & wait for DP + redeploy cooldown; reject permanently if tile itself is unbuildable!
        if (a.row < 0 || a.row >= H || a.col < 0 || a.col >= W) {
          failedActions.push({ idx: a.idx, op: a.opName, type: a.type, row: a.row, col: a.col, reason: `out_of_bounds(${H}x${W})` });
          qIdx++;
        } else if (!simMod.fitsTile(content, a.key, a.row, a.col)) {
          const tile = content.level.tiles[a.row][a.col];
          failedActions.push({ idx: a.idx, op: a.opName, type: a.type, row: a.row, col: a.col, reason: `tile_mismatch(tile=${tile.buildable}/${tile.height},op=${content.operators[a.key].position})` });
          qIdx++;
        } else if (frame >= minWaitF) {
          const cmd = { type: 'deploy', op: a.key, row: a.row, col: a.col, dir: a.dir };
          const prob = deployProblem(w, content, 0, cmd);
          if (prob === null) {
            cmds.push([0, cmd]);
            executed.push({ idx: a.idx, f: frame, t: +(frame / 30).toFixed(1), type: 'Deploy', op: a.opName, row: a.row, col: a.col, dir: a.dir });
            qIdx++;
          }
        }
      } else if (a.type === 'Skill' || a.type === 'SkillOn') {
        const u = w.units.find((x) => x.kind === KIND.OPERATOR && x.key === a.key);
        if (u && skills.canStart(content, u, 'MANUAL') && frame >= minWaitF) {
          cmds.push([0, { type: 'skill', unit: u.id }]);
          executed.push({ idx: a.idx, f: frame, t: +(frame / 30).toFixed(1), type: 'Skill', op: a.opName });
          qIdx++;
        } else if (!u && frame > Math.max(300, minWaitF + 300)) {
          failedActions.push({ idx: a.idx, op: a.opName, type: a.type, reason: 'op_not_deployed' });
          qIdx++;
        }
      } else if (a.type === 'Retreat') {
        const u = w.units.find((x) => x.kind === KIND.OPERATOR && x.key === a.key);
        const retreatReady = (a.minKills != null) ? (kills >= a.minKills) : (frame >= Math.max(0, Math.round((a.tSec - tOffset) * timeScale * 30)));
        if (u && retreatReady) {
          cmds.push([0, { type: 'retreat', unit: u.id }]);
          executed.push({ idx: a.idx, f: frame, t: +(frame / 30).toFixed(1), type: 'Retreat', op: a.opName });
          qIdx++;
        }
      } else {
        qIdx++;
      }
    }
  }
  // Optional auto-skill daemon after all deploys or when requested
  if (spec.auto_skill && cmds.length === 0 && (frame % 15 === 0)) {
    for (const u of w.units) {
      if (u.kind === KIND.OPERATOR && skills.canStart(content, u, 'MANUAL')) {
        cmds.push([0, { type: 'skill', unit: u.id }]);
      }
    }
  }

  const opIdsBefore = new Map();
  for (const u of w.units) if (u.kind === KIND.OPERATOR) opIdsBefore.set(u.id, { key: u.key, r: Math.round(u.y), c: Math.round(u.x) });
  const lifeBefore = p.life;
  const evs = step(w, content, cmds);
  for (const ev of evs) {
    if (ev.type === 'death') {
      if (opIdsBefore.has(ev.id)) opDeathEvents.push({ t: +(frame / 30).toFixed(1), ...opIdsBefore.get(ev.id) });
      else kills++;
    }
  }
  if (p.life < lifeBefore) {
    leaks += (lifeBefore - p.life);
    leakEvents.push({ t: +(frame / 30).toFixed(1), life: p.life });
  }
}

const win = w.result === 1;
const threeStar = win && p.life >= maxLife && leaks === 0;
// Optional --export-trace <out.json> writes a bc_replay_worker_v7.mjs-compatible verified record when 3*!
const exportIdx = process.argv.indexOf('--export-trace');
if (threeStar && exportIdx >= 0 && process.argv[exportIdx + 1]) {
  const trace = executed.map((e) => ({
    f: e.f,
    type: e.type,
    slot: actions[e.idx]?.slot ?? 0,
    ...(e.row != null ? { row: e.row, col: e.col, dir: e.dir } : {}),
  }));
  const rec = {
    stageId,
    source: spec.video_source ?? 'video_track3',
    deckSpecs,
    trace,
    frames: w.frame,
    weight: 1.5,
  };
  fs.writeFileSync(process.argv[exportIdx + 1], JSON.stringify(rec, null, 2));
}
console.log(JSON.stringify({
  stage_id: stageId,
  map_size: `${H}x${W}`,
  t_offset_used: +tOffset.toFixed(1),
  ok: threeStar,
  win,
  three_star: threeStar,
  life: `${p.life}/${maxLife}`,
  kills: `${kills}/${geom.totalEnemies}`,
  kills_ratio: +(kills / Math.max(1, geom.totalEnemies)).toFixed(3),
  leaks,
  executed_cnt: executed.length,
  total_actions: actions.length,
  unresolved_ops: unresolved,
  failed_actions: failedActions,
  unexecuted_actions: actions.slice(qIdx).map((a) => ({ idx: a.idx, type: a.type, op: a.opName, row: a.row, col: a.col, t: a.tSec })),
  op_deaths: opDeathEvents.slice(0, 6),
  leak_events: leakEvents.slice(0, 6),
}, null, 2));
