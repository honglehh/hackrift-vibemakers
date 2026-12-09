// Google Gemini from the browser (friend/gemini.py): chat turns and a natural voice.
// The key is the player's own, kept in this browser (localStorage) and sent only to Google.
export const KEY_PAGE = "https://aistudio.google.com/apikey";
const API = "https://generativelanguage.googleapis.com/v1beta";
const CHAT_MODEL = "gemini-flash-latest";
const BACKUP_MODELS = ["gemini-3.6-flash", "gemini-flash-lite-latest"];
const TTS_MODEL = "gemini-3.8-flash-tts";
const TTS_BACKUPS = ["gemini-3.8-flash-lite-tts", "gemini-3.1-flash-tts-preview", "gemini-2.5-flash-preview-tts"];
export const TTS_VOICE = "Achird";
const TTS_STYLE = "warm, friendly and relaxed, like chatting with a good friend";
const TTS_REST = { 429: 300, 503: 30, 404: 86400, 500: 30 };
const resting = {};

export class HttpError extends Error {
  constructor(code, msg) { super(msg || `HTTP ${code}`); this.code = code; }
}

export const cleanKey = (t) => String(t || "").trim().replace(/^["']|["']$/g, "").replace(/\s+/g, "");
// Google AI Studio keys: the classic "AIza..." (39 chars) or the newer "AQ.Ab8..." with dots; Google itself checks it.
export const looksLikeKey = (t) => /^[A-Za-z0-9._-]{30,200}$/.test(cleanKey(t));
export const masked = (k) => (k ? `${k.slice(0, 4)}...${k.slice(-4)}` : "");

async function request(path, key, body = null, timeout = 15000) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeout);
  try {
    const res = await fetch(`${API}/${path}`, {
      method: body ? "POST" : "GET", signal: ctl.signal,
      headers: { "x-goog-api-key": key, "content-type": "application/json" },
      body: body ? JSON.stringify(body) : undefined,
    });
    if (!res.ok) throw new HttpError(res.status);
    return await res.json();
  } finally { clearTimeout(timer); }
}

export function errorText(e) {
  if (e instanceof HttpError) {
    const hint = { 400: "check your key", 401: "check your key", 403: "key not allowed", 429: "rate limit reached, try again in a minute",
      503: "Google is busy, try again soon" }[e.code];
    return `Gemini error ${e.code}${hint ? ` (${hint})` : ""}`;
  }
  if (e.name === "AbortError") return "Gemini took too long";
  if (e instanceof TypeError) return "no internet connection";
  return String(e.message || e).slice(0, 80);
}

export async function checkKey(key) {
  try { await request("models?pageSize=1", cleanKey(key), null, 10000); return [true, "Key works"]; }
  catch (e) { return [false, errorText(e)]; }
}

/** One chat turn: messages use roles user / assistant; returns the model's text. */
export async function chat(key, system, messages) {
  const contents = messages.map((m) => ({ role: m.role === "assistant" ? "model" : "user", parts: [{ text: m.content }] }));
  const models = [CHAT_MODEL, ...BACKUP_MODELS];
  let last = null;
  for (let i = 0; i < models.length; i++) {
    const wait = i === models.length - 1 ? 25000 : 12000;
    for (const think of [{ thinkingBudget: 0 }, null]) {
      const generationConfig = { responseMimeType: "application/json", temperature: 0.9, maxOutputTokens: 2048 };
      if (think) generationConfig.thinkingConfig = think;
      try {
        const data = await request(`models/${models[i]}:generateContent`, key,
          { systemInstruction: { parts: [{ text: system }] }, contents, generationConfig }, wait);
        const parts = ((data.candidates || [{}])[0].content || {}).parts || [];
        return parts.filter((p) => !p.thought).map((p) => p.text || "").join("");
      } catch (e) {
        last = e;
        if (e instanceof HttpError) {
          if (e.code === 400 && think) continue;
          if ([404, 429, 500, 503].includes(e.code)) break;
          throw e;
        }
        if (e.name === "AbortError") break;
        throw e;
      }
    }
  }
  throw last || new Error("no model answered");
}

function wav(pcm, rate = 24000) {
  const head = new DataView(new ArrayBuffer(44));
  const w = (o, s) => [...s].forEach((c, i) => head.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); head.setUint32(4, 36 + pcm.length, true); w(8, "WAVEfmt ");
  head.setUint32(16, 16, true); head.setUint16(20, 1, true); head.setUint16(22, 1, true);
  head.setUint32(24, rate, true); head.setUint32(28, rate * 2, true); head.setUint16(32, 2, true); head.setUint16(34, 16, true);
  w(36, "data"); head.setUint32(40, pcm.length, true);
  return new Blob([head, pcm], { type: "audio/wav" });
}

async function speechOnce(key, text, model) {
  const body = { contents: [{ role: "user", parts: [{ text, speech_metadata: { style: TTS_STYLE } }] }],
    generationConfig: { responseModalities: ["AUDIO"], speechConfig: { voiceConfig: { voice: TTS_VOICE } } } };
  let data;
  try {
    data = await request(`models/${model}:generateContent`, key, body, 12000);
  } catch (e) {
    if (!(e instanceof HttpError) || e.code !== 400) throw e;
    body.contents[0].parts = [{ text: `Say in a ${TTS_STYLE} way: ${text}` }];
    body.generationConfig.speechConfig = { voiceConfig: { prebuiltVoiceConfig: { voiceName: TTS_VOICE } } };
    data = await request(`models/${model}:generateContent`, key, body, 12000);
  }
  for (const p of ((data.candidates || [{}])[0].content || {}).parts || []) {
    const inline = p.inlineData || p.inline_data;
    if (inline && inline.data) {
      const raw = Uint8Array.from(atob(inline.data), (c) => c.charCodeAt(0));
      if (String.fromCharCode(...raw.slice(0, 4)) === "RIFF") return new Blob([raw], { type: "audio/wav" });
      const mime = String(inline.mimeType || inline.mime_type || "").toLowerCase();
      const m = mime.match(/rate=(\d+)/);
      return wav(raw, m ? +m[1] : 24000);
    }
  }
  throw new Error("no audio in the reply");
}

/** text spoken by a natural Gemini voice -> a WAV Blob. Busy / out-of-quota models rest a while. */
export async function speech(key, text) {
  const now = performance.now() / 1000;
  const all = [TTS_MODEL, ...TTS_BACKUPS];
  const models = all.filter((m) => (resting[m] || 0) <= now);
  let last = null;
  for (const m of models.length ? models : all.slice(0, 1)) {
    try { const b = await speechOnce(key, text, m); delete resting[m]; return b; }
    catch (e) {
      if (e instanceof HttpError && [401, 403].includes(e.code)) throw e;
      if (e instanceof TypeError) throw e;
      last = e;
      resting[m] = now + (e instanceof HttpError ? TTS_REST[e.code] || 60 : 30);
    }
  }
  throw last || new Error("no voice model answered");
}
