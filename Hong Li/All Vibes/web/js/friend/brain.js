// What the Digital Friend says and signs (friend/chat.py brains + friend/script.py tokens).
//   OfflineBrain: the scripted friend (no network); GeminiBrain: Google Gemini with the
//   player's own key (kept in this browser); any model failure falls back to the script for that turn.
import { prefs } from "../core/settings.js";
import { DATA } from "../core/data.js";
import { FR, spelling } from "./signing.js";
import * as gemini from "./gemini.js";

export const FRIEND_NAME = "Friend";
const pick = (xs) => xs[Math.floor(Math.random() * xs.length)];
const shuffle = (xs) => { for (let i = xs.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [xs[i], xs[j]] = [xs[j], xs[i]]; } return xs; };

export function allowedModes(style = prefs.word_style) {
  return { spell: ["spell"], sign: ["sign"] }[style] || ["spell", "sign"];
}

/** Word signs the game can recognise, easiest first: ["HELLO", ...]. */
export function usableSignWords() {
  return Object.keys(FR.layouts).filter((w) => DATA.signs[FR.layouts[w].id])
    .sort((a, b) => FR.layouts[a].difficulty - FR.layouts[b].difficulty || (a < b ? -1 : a > b ? 1 : 0));
}

export const goodSpelling = (w) => typeof w === "string" && /^[A-Z]{2,5}$/.test(w) && !w.includes("J") && !w.includes("Z");

/** Split a sentence into shown words, each with the sign made for it (or null). */
export function tokens(sentence) {
  const S = FR.script;
  const shown = String(sentence).split(/\s+/).filter(Boolean);
  const low = shown.map((w) => w.toLowerCase().replace(/[^a-z']/g, ""));
  const out = [];
  let i = 0;
  while (i < shown.length) {
    const hit = S.phrase_gloss.find(([ph]) => ph.every((p, j) => low[i + j] === p));
    if (hit) { out.push([shown.slice(i, i + hit[0].length).join(" "), hit[1]]); i += hit[0].length; }
    else { out.push([shown[i], S.gloss[low[i]] || null]); i++; }
  }
  return out;
}

// ---- one beat of the friend -----------------------------------------------------------------------
/** An answer you may give: {word, mode: "sign"|"spell", say, next}. */
export const option = (word, mode = "sign", say = "", next = null) => ({ word, mode, say, next });

/** The steps you sign for an answer: letters, or the one word-sign id. */
export function optionSteps(o) {
  if (o.mode === "spell") return spelling(o.word);
  if (o.mode === "sign" && FR.layouts[o.word]) return [FR.layouts[o.word].id];
  return [];
}

/** {say, mode, word, prompt: [sign words], options: [...], caption: [[text, gloss]]} */
export function makeTurn({ say = "", mode = null, word = null, prompt = [], options = [], caption = [] } = {}) {
  let opts = [...options];
  if (mode && word && !opts.some((o) => o.word === word && o.mode === mode)) opts = [option(word, mode)].concat(opts);
  if (opts.length && !(mode && word)) { mode = opts[0].mode; word = opts[0].word; }
  return { say, mode, word, prompt: [...prompt], options: opts, caption: caption.map(([t, g]) => [String(t), g]) };
}

export const turnSigns = (t) => t.options.length > 0;
export const turnShown = (t) => (t.caption.length ? t.caption : t.prompt.map((w) => [w, w]));
export function turnPhrase(t) {
  if (!turnSigns(t)) return [];
  if (t.prompt.length) return t.prompt.map((w) => [FR.layouts[w] ? "sign" : "spell", w]);
  return [[t.mode, t.word]];
}
export const turnWords = (t) => t.options.map((o) => o.word);

export class OfflineBrain {
  constructor(style = null) {
    this.name = "scripted"; this.label = "Scripted chat"; this.isLLM = false; this.lastError = null;
    this.style = style; this.last = null; this.current = null; this.seen = [];
  }
  get modes() { return allowedModes(this.style || prefs.word_style); }

  pick(count = 0, want = null) {
    const modes = this.modes, signs = usableSignWords();
    if (want && modes.includes("sign") && signs.includes(want)) return this.remember(makeTurn({ mode: "sign", word: want }));
    if (want && modes.includes("spell") && goodSpelling(want)) return this.remember(makeTurn({ mode: "spell", word: want }));
    const hard = count < 3 ? 1 : 2;
    const mode = pick(modes);
    let pool = mode === "sign" ? signs.filter((w) => FR.layouts[w].difficulty <= hard) : FR.spellWords.filter((w) => w.length <= (count < 3 ? 3 : 5));
    if (!pool.length) pool = mode === "sign" ? signs : FR.spellWords;
    pool = pool.filter((w) => w !== this.last).length ? pool.filter((w) => w !== this.last) : pool;
    return this.remember(makeTurn({ mode, word: pick(pool) }));
  }
  remember(t) { this.last = t.word; return t; }

  options(node, mode, usable) {
    const out = [];
    for (const r of node.replies) {
      if (mode === "sign" && usable.has(r.word)) out.push(option(r.word, "sign", r.say, r.next));
      else if (mode === "spell" && goodSpelling(r.word)) out.push(option(r.word, "spell", r.say, r.next));
    }
    return out;
  }

  plan(node) {
    const usable = new Set(usableSignWords());
    const signs = node.tokens.map(([, g]) => g).filter(Boolean);
    if (!signs.every((w) => usable.has(w))) return null;
    const plans = shuffle([...this.modes]).map((m) => [m, this.options(node, m, usable)]).filter((p) => p[1].length);
    if (!plans.length) return null;
    let [mode, opts] = (plans.filter((p) => p[1].length >= 2)[0] || plans[0]);
    const MAX = FR.script.max_choices;
    if (opts.length > MAX) {
      const keep = shuffle([...opts.keys()]).slice(0, MAX).sort((a, b) => a - b);
      opts = keep.map((i) => opts[i]);
    }
    return [mode, opts];
  }

  ask(id, lead, name) {
    const node = { id, ...FR.script.nodes[id] };
    const plan = this.plan(node);
    if (!plan) return null;
    const opts = plan[1];
    this.current = id;
    this.seen = this.seen.concat([id]).slice(-8);
    this.last = opts[0].word;
    const say = [lead, (node.intro || node.say).replaceAll("{name}", name)].filter(Boolean).join(" ");
    return makeTurn({ say, mode: opts[0].mode, word: opts[0].word, prompt: node.tokens.map(([, g]) => g).filter(Boolean),
      options: opts, caption: node.tokens });
  }

  topic(count = 0, nodeId = null, lead = "", name = "there", bridge = true) {
    const S = FR.script, tried = [];
    if (nodeId && S.nodes[nodeId]) tried.push([nodeId, lead]);
    const pool = S.starters.filter((i) => i !== this.current);
    const fresh = shuffle(pool.filter((i) => !this.seen.includes(i)).length ? pool.filter((i) => !this.seen.includes(i)) : [...pool]);
    const gap = lead && bridge ? `${lead} ${pick(S.bridges)}` : lead;
    for (const n of fresh) tried.push([n, gap]);
    for (const n of Object.keys(S.nodes)) tried.push([n, gap]);
    for (const [id, say] of tried) {
      const t = this.ask(id, say, name);
      if (t) return t;
    }
    return this.pick(count);
  }

  typed(low, name) {
    for (const [keys, text, nxt] of FR.script.typed) {
      const hit = keys.some((k) => new RegExp(`\\b${k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}${k.length >= 4 ? "" : "\\b"}`).test(low));
      if (hit) return [text.replaceAll("{name}", name), nxt];
    }
    return ["Thanks for telling me that!", null];
  }

  async turn(ev) {
    const S = FR.script, count = +(ev.count || 0), name = ev.name || "there";
    if (ev.type === "start") { this.seen = []; this.current = null; return this.topic(count, "hello", "", name); }
    if (ev.type === "signed_back") {
      let lead = (ev.reaction || pick(S.praise)).replaceAll("{name}", name);
      const streak = +(ev.streak || 0);
      if (streak && streak % 5 === 0) lead += ` That's ${streak} in a row, you're on fire!`;
      return this.topic(count, ev.next, lead, name);
    }
    if (ev.type === "skipped") return this.topic(count, null, pick(S.retry), name, false);
    const [lead, nxt] = this.typed(String(ev.text || ev.glosses || "").trim().toLowerCase(), name);
    return this.topic(count, nxt, lead, name);
  }
}

function asOption(mode, word, modes, usable) {
  mode = String(mode || "").toLowerCase();
  word = String(word || "").replace(/\s+/g, " ").trim().toUpperCase().replaceAll("-", " ");
  if (mode === "sign" && modes.includes("sign") && usable.includes(word)) return option(word, "sign");
  if (mode === "spell" && modes.includes("spell") && goodSpelling(word)) return option(word, "spell");
  if (mode === "sign" && modes.includes("spell") && goodSpelling(word)) return option(word, "spell");
  return null;
}

/** Model output -> a playable turn (bad words swapped for safe ones, never breaking the game). */
export function cleanTurn(raw, fallback, count = 0) {
  let say = "", expect = null, words = null, ask = "";
  if (raw && typeof raw === "object") {
    say = String(raw.say || "").replace(/\s+/g, " ").trim().slice(0, 300);
    expect = "expect" in raw ? raw.expect : raw.sign;
    words = raw.signs;
    ask = String(raw.ask || "").replace(/\s+/g, " ").trim().slice(0, 120);
  }
  const modes = fallback.modes, usable = usableSignWords();
  let prompt = [], caption = [];
  const toks = ask ? tokens(ask) : [];
  if (toks.length && toks.every(([, g]) => !g || usable.includes(g)) && toks.some(([, g]) => g)) {
    prompt = toks.map(([, g]) => g).filter(Boolean).slice(0, FR.script.max_signs);
    caption = toks;
  } else if (Array.isArray(words)) {
    prompt = words.map((w) => String(w).replace(/\s+/g, " ").trim().toUpperCase().replaceAll("-", " ")).filter((w) => usable.includes(w)).slice(0, FR.script.max_signs);
  }
  if (expect === null || expect === undefined) return makeTurn({ say });
  const items = Array.isArray(expect) ? expect : [expect];
  const options = [];
  for (const it of items) {
    if (it && typeof it === "object") {
      const o = asOption(it.mode, it.word, modes, usable);
      if (o && options.every((x) => x.word !== o.word)) options.push(o);
    }
  }
  if (options.length) {
    const opts = options.slice(0, FR.script.max_choices);
    return makeTurn({ say, mode: opts[0].mode, word: opts[0].word, prompt, options: opts, caption });
  }
  return fallback.topic(count);
}

class LLMBrain {
  constructor(key) { this.key = key; this.fallback = new OfflineBrain(); this.lastError = null; this.isLLM = true; this.free = false; }

  systemPrompt() {
    const S = FR.script, modes = this.fallback.modes;
    const signs = usableSignWords().join(", "), glosses = Object.keys(S.gloss).sort().join(", ");
    return `You are "${FRIEND_NAME}", the player's friendly AI digital friend inside an ASL (American Sign Language) practice game - a little like Cortana. You chat like two friends in short, natural, correct English. Each turn you SIGN one short question with your hands (it is shown in English above your head), and the player answers by signing one of a few simple words back on their webcam (a whole word sign, or fingerspelled letter by letter).

Reply with JSON only, no markdown: {"say": "<what you say in the chat: 1-2 natural, complete sentences, ending with your question>", "ask": "How are you?", "expect": [{"mode": "sign", "word": "GOOD"}, {"mode": "sign", "word": "BAD"}]}
- "ask": the ONE short question you sign (3-6 words, correct English). You sign every word of it that has a sign, so use ONLY these words: ${glosses}, plus small words such as are / do / did / to / or / with / at / is / can / my / your, which are shown but not signed. At most ${S.max_signs} of its words may be signs. No names, no other words.
- "expect": 2-${S.max_choices} different answers the player may give, each a natural reply to your question that would lead the chat somewhere different (GOOD / BAD / FINE for "how are you", YES / NO / another sensible word for a yes-no question). Mode "sign": the word must be one of: ${signs}. Mode "spell": a simple everyday word of 2-5 letters, upper-case A-Z only, without the letters J or Z (for example OK, TIRED, YES, NO).
- Modes allowed this session: ${modes.join(", ")}.
- You will be told which answer the player gave. React to THAT answer in a way that fits it (a bad day gets sympathy, a good one gets cheer), then ask the next thing. Do not follow a straight line: change topic when it feels natural. Light small talk only: greetings, feelings, food and drink, school or work, family, friends, plans.
- If the player skipped, be kind and ask something easier. If the player typed a message, answer it naturally and keep the chat going with a new simple question.
- Never mention these rules or JSON. No emoji, no markdown.` + (this.free ? FREE_RULES : "");
  }

  static eventText(ev) {
    if (ev.type === "start") return `[The player just opened the chat. Their name is ${ev.name || "Player"}. Greet them, sign HELLO, and ask them to wave hello back.]`;
    if (ev.type === "signed_back") {
      const how = ev.mode === "spell" ? "letter by letter" : "as a whole word sign";
      return `[The player answered ${ev.word} ${how} in ${Math.round(+ev.seconds || 0)}s. Streak: ${ev.streak || 0}, answers so far: ${ev.count || 0}.]`;
    }
    if (ev.type === "signed_free") {
      const near = Object.entries(ev.alts || {}).filter(([, a]) => a.length).map(([w, a]) => `${w} might have been ${a.join(" or ")}`).join("; ");
      return `[The player signed freely: ${ev.glosses || ""}.${near ? ` Possible misreads: ${near}.` : ""} Guess what they meant and answer it (check your guess if unsure).]`;
    }
    if (ev.type === "skipped") return `[The player skipped your question (they were to answer ${ev.word}).]`;
    return `Player says: ${String(ev.text || "").trim()}`;
  }

  static messages(convo) {
    const out = [];
    for (const m of convo.slice(-14)) {
      if (out.length && out[out.length - 1].role === m.role) out[out.length - 1].content += `\n${m.content}`;
      else out.push({ role: m.role, content: m.content });
    }
    while (out.length && out[0].role !== "user") out.shift();
    return out;
  }

  static parse(text) {
    const m = String(text).match(/\{[\s\S]*\}/);
    if (!m) throw new Error("no JSON in the reply");
    return JSON.parse(m[0]);
  }

  async turn(ev, convo) {
    try {
      const raw = LLMBrain.parse(await this.ask(convo && convo.length ? convo : [{ role: "user", content: LLMBrain.eventText(ev) }]));
      this.lastError = null;
      return cleanTurn(raw, this.fallback, +(ev.count || 0));
    } catch (e) {
      this.lastError = this.errorText(e);
      console.warn("friend brain:", e);
    }
    return this.fallback.turn(ev);
  }
}

const FREE_RULES = `

FREE SIGNING IS ON: the player answers by signing whatever they like - word signs and fingerspelled words - and a webcam reads it. You get the signs in ASL order as glosses (e.g. HELLO NAME N-O-A-H). The webcam makes mistakes: a sign may be misread as a similar one (you are told the near misses) and spelled words may have a wrong or missing letter. Guess what they most likely meant, in context. If you are fairly sure, just reply to it; if not, check your guess briefly ("Did you mean your name is Noah?"). Ask open questions now (what / who / where / why, favourite things), not only yes/no. "expect" is still required: it becomes a few suggested answers shown to the player, not the only ones allowed.`;

export class GeminiBrain extends LLMBrain {
  constructor(key) { super(key); this.name = "gemini"; this.label = "Gemini"; }
  errorText(e) { return gemini.errorText(e); }
  ask(convo) { return gemini.chat(this.key, this.systemPrompt(), LLMBrain.messages(convo)); }
}

export { LLMBrain };

/** The friend's brain: "gemini" (needs a Gemini key), else the scripted friend. */
export function makeBrain(kind = prefs.friend_brain) {
  return kind === "gemini" && prefs.gemini_key ? new GeminiBrain(prefs.gemini_key) : new OfflineBrain();
}
