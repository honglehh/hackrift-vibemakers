// The friend's voice (friend/voice.py): a natural Gemini voice when a key is set, else the browser's own
// speech (a male voice when there is one). A new line cuts off the one before it.
// Every Gemini line is kept in the browser (Cache Storage, newest KEEP lines, like data/voice_cache/ on the
// desktop), so a line heard before plays at once on later visits, costs no free quota and keeps the natural
// voice while Gemini is resting.
import * as gemini from "./gemini.js";

const MALE = ["Natural", "Mark", "David", "Guy", "Andrew", "James", "George", "Daniel", "Alex", "Male"];
const CLOUD_RETRY = 45;
const CACHE = new Map();             // text -> object URL (this page load)
const STORE = "signoff-voice-v1", KEEP = 200;

const cacheKey = (text) => `/voice-cache/${gemini.TTS_VOICE}/${encodeURIComponent(text.trim().toLowerCase())}`;

/** A saved line (Blob) or null. Cache Storage exists only on https / localhost pages; elsewhere: none. */
async function savedLine(text) {
  try {
    if (typeof caches === "undefined") return null;
    const hit = await (await caches.open(STORE)).match(cacheKey(text));
    return hit ? await hit.blob() : null;
  } catch { return null; }
}

async function saveLine(text, blob) {
  try {
    if (typeof caches === "undefined") return;
    const c = await caches.open(STORE);
    await c.put(cacheKey(text), new Response(blob, { headers: { "Content-Type": blob.type || "audio/wav" } }));
    const keys = await c.keys();                       // insertion order: oldest first
    for (const k of keys.slice(0, Math.max(0, keys.length - KEEP))) await c.delete(k);
  } catch { /* storage full or blocked: this page load only */ }
}

/** Clear the saved voice lines (Settings). */
export async function clearVoiceCache() {
  CACHE.clear();
  try { if (typeof caches !== "undefined") await caches.delete(STORE); } catch { /* nothing saved */ }
}

export class Voice {
  constructor() {
    this.enabled = true; this.key = null; this.cloudOffUntil = 0; this.audio = null; this.seq = 0;
    this.synth = typeof speechSynthesis !== "undefined" ? speechSynthesis : null;
  }
  useCloud(key) { this.key = key || null; this.cloudOffUntil = 0; }
  get engine() {
    if (this.key && performance.now() / 1000 >= this.cloudOffUntil) return "Gemini";
    return this.synth ? "Browser" : "off";
  }
  pickVoice() {
    const vs = (this.synth && this.synth.getVoices()) || [];
    const en = vs.filter((v) => /^en/i.test(v.lang));
    for (const name of MALE) { const v = en.find((x) => x.name.includes(name)); if (v) return v; }
    return en[0] || null;
  }
  stop() {
    this.seq++;
    if (this.audio) { this.audio.pause(); this.audio = null; }
    if (this.synth) this.synth.cancel();
  }
  async say(text) {
    if (!this.enabled || !text) return;
    this.stop();
    const my = this.seq;
    if (this.key) {                                    // a line said before plays from the cache, even while resting
      let url = CACHE.get(text);
      if (!url) {
        const blob = await savedLine(text);
        if (blob) { url = URL.createObjectURL(blob); CACHE.set(text, url); }
      }
      if (url) {
        if (my !== this.seq) return;
        try { this.audio = new Audio(url); await this.audio.play(); return; } catch { /* fall through */ }
      }
    }
    if (this.key && performance.now() / 1000 >= this.cloudOffUntil) {
      try {
        let url = CACHE.get(text);
        if (!url) {
          const blob = await gemini.speech(this.key, text);
          saveLine(text, blob);
          url = URL.createObjectURL(blob); CACHE.set(text, url);
        }
        if (my !== this.seq) return;
        this.audio = new Audio(url);
        await this.audio.play();
        return;
      } catch (e) {
        console.warn("Gemini voice:", gemini.errorText(e));
        this.cloudOffUntil = performance.now() / 1000 + CLOUD_RETRY;
        if (my !== this.seq) return;
      }
    }
    if (!this.synth) return;
    const u = new SpeechSynthesisUtterance(text);
    const v = this.pickVoice();
    if (v) u.voice = v;
    u.rate = 1.0;
    this.synth.speak(u);
  }
}
