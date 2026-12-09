// Your own recordings, kept in this browser (IndexedDB) - what data/asl_game.db held on the desktop:
//   samples: letter -> [63-float feature rows]    (dev mode, for retraining the letter model)
//   clips:   word sign -> [recordings]             (each a list of frames, see WordSignRecognizer.measure)
//   refs:    sign -> 63 floats                     (your reference hand, set with F in dev mode)
import { DATA } from "./data.js";
import { cfg } from "./settings.js";

const DB_NAME = "signoff", STORE = "kv";
let dbp = null;

function db() {
  if (!dbp) {
    dbp = new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => req.result.createObjectStore(STORE);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  return dbp;
}

async function get(key, fallback) {
  try {
    const d = await db();
    return await new Promise((res, rej) => {
      const r = d.transaction(STORE).objectStore(STORE).get(key);
      r.onsuccess = () => res(r.result ?? fallback);
      r.onerror = () => rej(r.error);
    });
  } catch { return fallback; }
}

async function put(key, value) {
  const d = await db();
  await new Promise((res, rej) => {
    const tx = d.transaction(STORE, "readwrite");
    tx.objectStore(STORE).put(value, key);
    tx.oncomplete = res;
    tx.onerror = () => rej(tx.error);
  });
}

export const loadSamples = () => get("samples", {});
// Outside developer mode your own clips and reference hands are not used: everyone gets the built-in signs.
export const loadClips = () => (cfg.DEV_TOOLS_AVAILABLE ? get("clips", {}) : Promise.resolve({}));
export const loadRefs = () => (cfg.DEV_TOOLS_AVAILABLE ? get("refs", {}) : Promise.resolve({}));

export async function addSamples(label, rows) {
  const s = await loadSamples();
  s[label] = (s[label] || []).concat(rows);
  await put("samples", s);
  return s[label].length;
}
export async function deleteSamples(label) {
  const s = await loadSamples();
  const n = (s[label] || []).length;
  delete s[label];
  await put("samples", s);
  return n;
}
export async function addClip(label, frames) {
  const c = await loadClips();
  (c[label] = c[label] || []).push(frames);
  await put("clips", c);
  return c[label].length;
}
export async function deleteClips(label) {
  const c = await loadClips();
  const n = (c[label] || []).length;
  delete c[label];
  await put("clips", c);
  return n;
}
export async function counts() {
  const [s, c] = await Promise.all([loadSamples(), loadClips()]);
  const out = {};
  for (const [k, v] of Object.entries(s)) out[k] = v.length;
  for (const [k, v] of Object.entries(c)) out[k] = v.length;
  return out;
}

/** Your reference hand for a sign (null = back to the built-in one). Also updates DATA.signs. */
export async function setRef(id, features) {
  const r = await loadRefs();
  if (features) r[id] = Array.from(features); else delete r[id];
  await put("refs", r);
  applyRefs(r);
}

/** Put your reference hands into DATA.signs (the built-in one stays in .ref0). */
export function applyRefs(refs) {
  for (const s of Object.values(DATA.signs)) {
    if (s.ref0 === undefined) s.ref0 = s.ref;
    s.ref = refs[s.id] || s.ref0;
  }
}

/** Word sign -> your reference start hand (only the ones you set). */
export async function wordRefs() {
  const r = await loadRefs();
  return Object.fromEntries(Object.entries(r).filter(([k]) => k.length > 1 && k !== "NONE"));
}
