/**
 * Production Prong A (Step 1): Expand stage pool beyond the 148 early stages!
 * Reads local gamedata_min/stage_table.json + enemy_database.json + enemy_handbook_table.json + character_table.json,
 * downloads raw level JSONs from Kengxxiao/ArknightsGameData for Main Story Ch 8-13 & classic SideStory normal stages,
 * converts via @aue/data extractLevel(), verifies H<=10, W<=14 and clean @aue/sim boot,
 * and saves extracted_stages_v8_new.json (strictly excluding UNSEEN_16 and existing 148 stages!).
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const SCRATCH = '/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch';
const PROD = path.join(SCRATCH, 'data_mining_prod');
const LV_CACHE = path.join(PROD, 'raw_levels_v8');
fs.mkdirSync(LV_CACHE, { recursive: true });

const { extractLevel } = await import(pathToFileURL(path.join(SCRATCH, 'aue/packages/data/src/level.js')).href);
const simMod = await import(pathToFileURL(path.join(SCRATCH, 'aue/packages/sim/src/index.js')).href);
const contentMod = await import(pathToFileURL(path.join(SCRATCH, 'aue/packages/content/src/index.js')).href);

const existing = JSON.parse(fs.readFileSync(path.join(SCRATCH, 'extracted_stages_v5.json'), 'utf8'));
const existingKeys = new Set(Object.keys(existing));
const UNSEEN_16 = new Set([
  'main_03-08', 'main_04-04', 'main_05-06', 'main_06-05',
  'wk_melee_6', 'wk_toxic_5', 'wk_armor_5', 'wk_fly_5',
  'main_07-04', 'main_07-11', 'sub_04-2-3', 'sub_05-4-2',
  'sub_06-1-2', 'pro_a_2', 'pro_b_2', 'pro_c_2',
]);

const stageTableRaw = JSON.parse(fs.readFileSync(path.join(SCRATCH, 'gamedata_min/stage_table.json'), 'utf8'));
const stagesMap = stageTableRaw.stages ?? stageTableRaw;
const enemyDb = JSON.parse(fs.readFileSync(path.join(SCRATCH, 'gamedata_min/enemy_database.json'), 'utf8'));
const handbook = JSON.parse(fs.readFileSync(path.join(SCRATCH, 'gamedata_min/enemy_handbook_table.json'), 'utf8'));
const charTable = JSON.parse(fs.readFileSync(path.join(SCRATCH, 'gamedata_min/character_table.json'), 'utf8'));

// Select candidate stages:
// 1. All MAIN / SUB stages from Ch 8..13 not already in existingKeys
// 2. Classic ACTIVITY (SideStory normal stages, not _ex / _s / _tr / _f# challenge) up to 140
const mainCands = [];
const actCands = [];
for (const [sid, st] of Object.entries(stagesMap)) {
  if (!st || typeof st !== 'object' || !st.levelId) continue;
  if (st.difficulty !== 'NORMAL' || st.isStoryOnly || st.isPredefined) continue;
  if (existingKeys.has(sid) || UNSEEN_16.has(sid)) continue;
  if (sid.startsWith('tr_') || sid.includes('#f#') || sid.includes('_tr')) continue;
  if (st.stageType === 'MAIN' || st.stageType === 'SUB') {
    if (/^(main|sub|hard)_(08|09|10|11|12|13)-/.test(sid)) mainCands.push([sid, st]);
  } else if (st.stageType === 'ACTIVITY') {
    // Normal SideStory battle stages (e.g. act15side_01 .. act15side_08, act12d0_01 ..)
    if (/^act\d+(d\d+|side)_\d{2}$/.test(sid)) actCands.push([sid, st]);
  }
}
mainCands.sort((a, b) => a[0].localeCompare(b[0]));
actCands.sort((a, b) => a[0].localeCompare(b[0]));
const candidates = [...mainCands.slice(0, 110), ...actCands.slice(0, 140)];
console.log(`Selected ${candidates.length} new candidate stages (${Math.min(110, mainCands.length)} MAIN/SUB Ch8-13 + ${Math.min(140, actCands.length)} SideStory normal)...`);

const extracted = {};
let dlOk = 0, skipDim = 0, skipErr = 0;

for (let i = 0; i < candidates.length; i++) {
  const [sid, st] = candidates[i];
  const lvRel = st.levelId.toLowerCase(); // e.g. obtained/main/level_main_08-01
  const cacheFile = path.join(LV_CACHE, `${sid}.json`);
  let rawLv = null;
  if (fs.existsSync(cacheFile)) {
    try { rawLv = JSON.parse(fs.readFileSync(cacheFile, 'utf8')); } catch {}
  } else {
    const url = `https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/master/zh_CN/gamedata/levels/${lvRel}.json`;
    try {
      const txt = execFileSync('curl', ['-sSfL', '--http1.1', '--max-time', '10', url], { encoding: 'utf8', maxBuffer: 10 * 1024 * 1024 });
      rawLv = JSON.parse(txt);
      fs.writeFileSync(cacheFile, txt);
      dlOk++;
    } catch {
      skipErr++;
      continue;
    }
  }
  if (!rawLv) continue;
  try {
    const ext = extractLevel({ id: sid, level: rawLv, enemyDb, handbook, commit: 'master', stage: st, charTable });
    const H = ext.level.height, W = ext.level.width;
    if (H > 10 || W > 14 || H < 4 || W < 6) { skipDim++; continue; }
    // Verify clean @aue/sim matchContent + createWorld boot with 1 op!
    const src = { ...contentMod.OFFICIAL_SOURCE, levels: { ...contentMod.OFFICIAL_SOURCE.levels, [sid]: ext } };
    const mc = await contentMod.matchContent({
      level: sid, difficulty: 'NORMAL', seed: 42,
      decks: [[{ id: 'char_123_fang', build: { elite: 1, level: 55, potential: 6, trust: 100, skill: 0, skillLevel: 7 } }]],
    }, { source: src });
    const w = simMod.createWorld(mc, { seed: 42, players: 1 });
    simMod.step(w, mc, []);
    extracted[sid] = ext;
  } catch {
    skipErr++;
  }
  if ((i + 1) % 25 === 0 || i + 1 === candidates.length) {
    console.log(`  [${i + 1}/${candidates.length}] valid_new=${Object.keys(extracted).length} (dl=${dlOk}, dim_skip=${skipDim}, err=${skipErr})`);
  }
}

const outNew = path.join(PROD, 'extracted_stages_v8_new.json');
fs.writeFileSync(outNew, JSON.stringify(extracted));
// Also write merged stages file (existing 148 + new) for seamless verifier & training compatibility!
const outMerged = path.join(PROD, 'extracted_stages_v8_merged.json');
fs.writeFileSync(outMerged, JSON.stringify({ ...existing, ...extracted }));
console.log(`STAGE EXPANSION COMPLETE: +${Object.keys(extracted).length} new @aue/sim-verified stages -> total ${Object.keys(existing).length + Object.keys(extracted).length}!`);
