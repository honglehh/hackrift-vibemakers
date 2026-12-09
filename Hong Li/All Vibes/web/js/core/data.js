// Loads the game data exported from Python (web/data/*.json) once, for every screen.
import { cfg, loadConfig, loadPrefs } from "./settings.js";
import { setWordSignData, WS } from "./wordsigns.js";

export const DATA = { signs: {}, prompts: [], classifier: null, baseClassifier: null, ready: null };
const MODEL_KEY = "signoff.model.v1";

export function loadData() {
  if (DATA.ready) return DATA.ready;
  DATA.ready = (async () => {
    loadPrefs();
    const get = (f) => fetch(`/data/${f}`).then((r) => {
      if (!r.ok) throw new Error(`${f}: ${r.status}`);
      return r.json();
    });
    const [, signs, prompts, ws, clf] = await Promise.all([loadConfig("/data/"), get("signs.json"), get("prompts.json"),
      get("wordsigns.json"), get("classifier.json")]);
    DATA.signs = Object.fromEntries(signs.map((s) => [s.id, s]));
    DATA.prompts = prompts;
    setWordSignData(ws);
    DATA.baseClassifier = clf;
    DATA.classifier = ownModel() || clf;
    return DATA;
  })();
  return DATA.ready;
}

/** Your retrained letter model (dev mode), kept in this browser. Ignored outside developer mode, so every
 *  player uses the built-in model. */
export function ownModel() {
  if (!cfg.DEV_TOOLS_AVAILABLE) return null;
  try { return JSON.parse(localStorage.getItem(MODEL_KEY) || "null"); } catch { return null; }
}
export function saveOwnModel(model) {
  try { localStorage.setItem(MODEL_KEY, JSON.stringify(model)); } catch { /* too big for storage: session only */ }
  DATA.classifier = model;
}
/** The built-in model again, fresh from the server (after the developer published a new one). */
export async function reloadBaseModel() {
  const r = await fetch(`/data/classifier.json?t=${Date.now()}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`classifier.json: ${r.status}`);
  DATA.baseClassifier = await r.json();
  forgetOwnModel();
  return DATA.baseClassifier;
}
export function forgetOwnModel() {
  localStorage.removeItem(MODEL_KEY);
  DATA.classifier = DATA.baseClassifier;
}

export const wordSigns = () => WS.signs;
export const minConfidence = () => Object.fromEntries(Object.values(DATA.signs).map((s) => [s.id, s.min_conf]));
