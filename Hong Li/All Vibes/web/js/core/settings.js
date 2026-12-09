// Settings shared by every screen: the recognition constants exported from config.py
// (data/config.json) plus the player's own choices, saved in this browser (localStorage).

export const cfg = {
  // recognition (overwritten by data/config.json at start-up)
  CONFIDENCE_THRESHOLD: 0.7, MARGIN_THRESHOLD: 0.15, SMOOTHING_FRAMES: 5, NONE_LABEL: "NONE",
  DYNAMIC_ARM_SECONDS: 0.35, DYNAMIC_ARM_STILLNESS: 0.35, DYNAMIC_GRACE_SECONDS: 0.4,
  DYNAMIC_MAX_STROKE_SECONDS: 6.0, DYNAMIC_MIN_FRAMES: 8, DYNAMIC_MIN_PATH: 0.7, DYNAMIC_MATCH_THRESHOLD: 0.5,
  HOLD_SECONDS: 0.5, COOLDOWN_SECONDS: 0.35, STRUGGLE_SECONDS: 5.0, POINTS_PER_LETTER: 10,
  WORD_BONUS_PER_LETTER: 5, DEV_SAMPLES_PER_LETTER: 60, DEV_SAMPLES_NONE: 240,
  // camera
  FLIP_CAMERA: false, TWO_HANDS: true, SIGNING_HAND: "auto",
  REVERSE_STROKES: true,          // J / Z are read in the signer's own view; fixed, players can't flip it
  // Developer mode (recording your own signs, retraining) only on the developer's own computer:
  // the site served from localhost. Visitors of the hosted site never see it and all get the built-in model.
  DEV_TOOLS_AVAILABLE: typeof location !== "undefined"
    && (["localhost", "127.0.0.1", "[::1]"].includes(location.hostname) || location.hostname.endsWith(".localhost")),
};

const KEY = "signoff.settings.v1";
export const WORD_STYLES = ["spell", "sign", "both"];
export const THEME_CHOICES = ["FESTIVAL", "WINTER", "AUTUMN"];

// The player's choices (what user_settings.json held on the desktop).
export const prefs = {
  player_name: "Player", word_style: "spell", friend_voice: true,
  friend_brain: "scripted", friend_free: true, word_trained: true, learn_words: [], theme: "FESTIVAL",
  gemini_key: "",
};

export function loadPrefs() {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || "{}");
    for (const k of Object.keys(prefs)) if (k in saved) prefs[k] = saved[k];
  } catch { /* first visit or private mode: defaults */ }
  if (!WORD_STYLES.includes(prefs.word_style)) prefs.word_style = "spell";
  if (!THEME_CHOICES.includes(prefs.theme)) prefs.theme = "FESTIVAL";
  if (!["scripted", "gemini"].includes(prefs.friend_brain)) prefs.friend_brain = "scripted";   // old "auto" too
  prefs.player_name = String(prefs.player_name || "Player").slice(0, 16) || "Player";
  prefs.learn_words = Array.isArray(prefs.learn_words) ? prefs.learn_words.map(String).slice(0, 200) : [];
  return prefs;
}

export function savePrefs() {
  try { localStorage.setItem(KEY, JSON.stringify(prefs)); } catch { /* storage full / disabled */ }
}

export async function loadConfig(base = "data/") {
  const res = await fetch(base + "config.json");
  Object.assign(cfg, await res.json());
  return cfg;
}
