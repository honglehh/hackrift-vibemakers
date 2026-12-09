// Sign Off - the site: menu screens + a hash router that opens Learn, the Digital Friend and Battle Royale.
import { cfg, prefs, savePrefs, loadPrefs, WORD_STYLES, THEME_CHOICES } from "./core/settings.js";
import { DATA, loadData } from "./core/data.js";
import { applyTheme, THEMES } from "./ui/themes.js";
import { startScene, setSceneTheme, setSceneDecor } from "./ui/scene.js";
import { drawHand, points, palmLength } from "./ui/handart.js";
import { el, toast } from "./ui/dom.js";

export const STARTASL_URL = "https://www.startasl.com/asl-dictionary/";
export const CREDITS = [
  ["ASL sign videos", "Start ASL - the free ASL dictionary at startasl.com and the Start ASL YouTube channel. Every word-sign video in the game is theirs, played from YouTube."],
  ["Hand + face tracking", "Google MediaPipe: Hand Landmarker and BlazeFace"],
  ["Digital Friend", "Google Gemini (chat + natural voice); your browser's built-in voices"],
  ["Font", "Boogaloo by John Vargas Beltran, SIL Open Font License"],
  ["Built with", "MediaPipe Tasks for Web, scikit-learn, websockets, Python"],
];
const WORD_LABELS = { spell: "Spell A-Z", sign: "ASL signs", both: "Spell or sign" };
const WORD_HELP = { spell: "Words are fingerspelled letter by letter", sign: "Make each word's own ASL sign (50 signs)",
  both: "Fingerspell each word - or just make its sign to finish it" };
const DIFFICULTY = [["Easy", "easy"], ["Medium", "medium"], ["Hard", "hard"]];

const app = document.getElementById("app");
let current = null;               // the open screen's {stop()} (camera screens clean up here)
Object.defineProperty(window, "signoffScreen", { get: () => current });   // for testing in the console
const setup = { offline: false, bots: { host: 0, solo: 3 }, minutes: 2, mode: "survival", difficulty: 1 };

export function go(hash) { location.hash = hash; }

function setTheme(name) {
  prefs.theme = name;
  savePrefs();
  applyTheme(name);
  setSceneTheme(name);
}

async function route() {
  const [path, query] = (location.hash.slice(1) || "/").split("?");
  const params = new URLSearchParams(query || "");
  if (current?.stop) { try { await current.stop(); } catch (e) { console.error(e); } }
  current = null;
  app.replaceChildren();
  const screens = { "/": mainScreen, "/multi": multiScreen, "/host": hostScreen, "/join": joinScreen,
    "/settings": settingsScreen, "/credits": creditsScreen };
  setSceneDecor(!!screens[path]);
  if (screens[path]) { current = screens[path](params) || null; return; }
  const lazy = { "/learn": "./screens/learn.js", "/friend": "./screens/friend.js", "/play": "./screens/play.js",
    "/layout": "./screens/layout.js" }[path];
  if (!lazy) { go("/"); return; }
  const wait = el("div", { class: "screen" }, el("div", { class: "title" }, "Loading..."));
  app.append(wait);
  try {
    await loadData();
    const mod = await import(lazy);
    wait.remove();
    current = await mod.open(app, params);
  } catch (e) {
    console.error(e);
    wait.replaceChildren(el("div", { class: "title" }, "Something went wrong"), el("div", { class: "sub" }, String(e.message || e)),
      el("button", { class: "btn", onclick: () => go("/") }, "Back to the menu"));
  }
}

function backButton(to) {
  return el("button", { class: "btn small back", onclick: () => go(to) }, "Back");
}

// ---- MAIN ---------------------------------------------------------------------------------------
function mainScreen() {
  const name = el("input", { type: "text", maxlength: 16, value: prefs.player_name, placeholder: "your name",
    onchange: () => saveName(name.value), oninput: () => saveName(name.value, false) });
  const canvas = el("canvas", { width: 460, height: 460, style: "width:100%;max-width:460px;aspect-ratio:1" });
  const scr = el("div", { class: "screen" },
    el("div", { class: "main-grid" },
      el("div", { class: "main-col" },
        el("div", { class: "logo" }, "Sign Off", el("small", {}, "learn & play American Sign Language")),
        el("button", { class: "btn big primary", title: "Practise letters, words and word signs with hints", onclick: () => go("/learn") }, "Learn"),
        el("button", { class: "btn big pink", title: "Host or join a game with friends", onclick: () => go("/multi") }, "Play Multiplayer"),
        el("button", { class: "btn big green", title: "One-on-one: your friend signs words to you, you sign them back", onclick: () => go("/friend") }, "Chat with your Digital Friend"),
        el("div", { class: "keybox" }, el("span", { class: "label" }, "Your name"), name),
        el("button", { class: "btn", title: "Screen layout, word style, theme, your own signs, credits", onclick: () => go("/settings") }, "Settings")),
      el("div", {}, canvas)));
  app.append(scr);
  const stop = spellAnimation(canvas, "SIGNOFF");
  return { stop };
}

function saveName(v, persist = true) {
  prefs.player_name = (v || "").trim().slice(0, 16) || "Player";
  if (persist) savePrefs();
}

/** Wrist position and palm size that keep the whole hand (fingers included) inside the main-screen circle,
 *  above the spelled word: some letters (G, H, P, Q) point sideways and would otherwise stick out. */
function fitInCircle(f, box = [230, 210, 230, 220], maxPalm = 120) {
  const p = points(f), L0 = palmLength(p) || 1;
  const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  // the finger tubes and outline reach about 0.25 palm lengths past the joints
  const k = Math.min(box[2] / (x1 - x0 + 0.5 * L0), box[3] / (y1 - y0 + 0.5 * L0), maxPalm / L0);
  return { at: [box[0] + (p[0][0] - (x0 + x1) / 2) * k, box[1] + (p[0][1] - (y0 + y1) / 2) * k], palm: k * L0 };
}

/** The cartoon hand on the main screen, spelling a word one letter at a time. */
function spellAnimation(canvas, word) {
  const ctx = canvas.getContext("2d");
  let raf = 0, alive = true;
  loadData().then(() => {
    const t0 = performance.now();
    const draw = (now) => {
      if (!alive) return;
      const t = (now - t0) / 1000, per = 1.3;
      const i = Math.floor(t / per) % word.length;
      const letter = word[i], k = (t % per) / per;
      const sign = DATA.signs[letter];
      const th = THEMES[prefs.theme] || THEMES.FESTIVAL;
      ctx.clearRect(0, 0, 460, 460);
      ctx.fillStyle = th.panel; ctx.strokeStyle = th.ink; ctx.lineWidth = 4;
      ctx.beginPath(); ctx.arc(230, 230, 200, 0, 6.29); ctx.fill(); ctx.stroke();
      if (sign) {
        const pop = k < 0.15 ? 0.85 + k : 1;
        const { at, palm } = fitInCircle(sign.ref);
        drawHand(ctx, sign.ref, at, palm * pop, { ink: th.ink, fill: "#FFE3C8" });
      }
      ctx.fillStyle = th.accent2; ctx.strokeStyle = th.ink; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(375, 95, 46, 0, 6.29); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#fff"; ctx.font = "56px Boogaloo, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(letter, 375, 99);
      ctx.fillStyle = th.ink; ctx.font = "30px Boogaloo, sans-serif";
      ctx.fillText(word.split("").map((c, j) => (j <= i ? c : "_")).join(" "), 230, 392);
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
  });
  return () => { alive = false; cancelAnimationFrame(raf); };
}

// ---- MULTIPLAYER ----------------------------------------------------------------------------------
function multiScreen() {
  app.append(el("div", { class: "screen" },
    el("div", { class: "title" }, "Play Multiplayer"),
    el("div", { class: "sub" }, "Battle Royale: everyone races through the same words"),
    el("div", { class: "row", style: "gap:28px;flex-wrap:wrap;justify-content:center" },
      el("button", { class: "btn big primary", onclick: () => { setup.offline = false; go("/host"); } }, "Host a game"),
      el("button", { class: "btn big pink", onclick: () => go("/join") }, "Join a game")),
    el("button", { class: "btn big green", title: "Practise against 1-9 bots - nobody else can join",
      onclick: () => { setup.offline = true; go("/host"); } }, "Just me + bots"),
    backButton("/")));
}

function hostScreen() {
  const offline = setup.offline;
  const key = offline ? "solo" : "host";
  const roomName = el("input", { type: "text", maxlength: 28, value: `${prefs.player_name}'s room` });
  const body = el("div", { class: "settings-col", style: "width:min(620px,94vw)" });
  const render = () => {
    const lo = offline ? 1 : 0;
    setup.bots[key] = Math.max(lo, setup.bots[key]);
    const desc = setup.mode === "sprint" ? `Most words in ${setup.minutes} min wins - nobody gets knocked out`
      : "Last one standing - word timer shrinks 10s > 7s > 5s, last place takes damage";
    const stepper = (label, get, set, a, b) => el("div", { style: "text-align:center" }, el("div", { class: "label" }, label),
      el("div", { class: "stepper" },
        el("button", { class: "btn round", onclick: () => { set(Math.max(a, get() - 1)); render(); } }, "-"),
        el("span", { class: "num" }, String(get())),
        el("button", { class: "btn round", onclick: () => { set(Math.min(b, get() + 1)); render(); } }, "+")));
    body.replaceChildren(
      offline ? "" : el("div", { class: "keybox" }, el("span", { class: "label" }, "Room name (shown to friends)"), roomName),
      el("div", { class: "label", style: "text-align:center" }, "Match type"),
      el("div", { class: "toggle-row" }, ...[["survival", "Survival"], ["sprint", "Sprint"]].map(([m, l]) =>
        el("button", { class: `btn square ${setup.mode === m ? "on" : ""}`, onclick: () => { setup.mode = m; render(); } }, l))),
      el("div", { style: "text-align:center;font:20px var(--head)" }, desc),
      el("div", { class: "row", style: "justify-content:center" },
        stepper(offline ? "Bots" : "Bots (0 = humans only)", () => setup.bots[key], (v) => { setup.bots[key] = v; }, lo, 9),
        setup.mode === "sprint" ? stepper("Minutes", () => setup.minutes, (v) => { setup.minutes = v; }, 1, 10) : ""),
      el("div", { class: "label", style: "text-align:center" }, "Bot skill"),
      el("div", { class: "toggle-row" }, ...DIFFICULTY.map(([l], i) =>
        el("button", { class: `btn square small ${setup.difficulty === i ? "on" : ""}`, onclick: () => { setup.difficulty = i; render(); } }, l))),
      el("div", { class: "row" },
        el("button", { class: "btn primary big", onclick: start }, offline ? "Start match ›" : "Start hosting ›"),
        wordsButton(render)));
  };
  const start = () => {
    const q = new URLSearchParams({ create: "1", bots: setup.bots[key], difficulty: DIFFICULTY[setup.difficulty][1],
      mode: setup.mode, minutes: setup.minutes, words: prefs.word_style, solo: offline ? "1" : "",
      room: offline ? `${prefs.player_name} vs bots` : roomName.value.trim() || `${prefs.player_name}'s room` });
    go(`/play?${q}`);
  };
  render();
  app.append(el("div", { class: "screen" }, el("div", { class: "title" }, offline ? "Just me + bots" : "Host a game"), body, backButton("/multi")));
}

function wordsButton(after) {
  return el("button", { class: "btn square pink", title: "Click to switch: Spell A-Z / ASL signs / Spell or sign\n" + WORD_HELP[prefs.word_style],
    onclick: () => {
      prefs.word_style = WORD_STYLES[(WORD_STYLES.indexOf(prefs.word_style) + 1) % WORD_STYLES.length];
      savePrefs();
      toast(WORD_HELP[prefs.word_style]);
      after();
    } }, `Words: ${WORD_LABELS[prefs.word_style]}`);
}

function joinScreen() {
  const code = el("input", { type: "text", maxlength: 9, placeholder: "ABCD", autocomplete: "off",
    style: "font:44px var(--head);text-align:center;letter-spacing:8px;text-transform:uppercase",
    onkeydown: (e) => { if (e.key === "Enter") join(); } });
  const join = () => {
    const c = code.value.toUpperCase().replace(/[^A-Z0-9]/g, "");
    if (c.length < 4) { toast("Type the 4-letter room code your host sees"); return; }
    go(`/play?code=${c}`);
  };
  app.append(el("div", { class: "screen" }, el("div", { class: "title" }, "Join a game"),
    el("div", { class: "sub" }, "Type the room code from your host's screen"),
    el("div", { style: "width:min(400px,90vw)" }, code),
    el("button", { class: "btn big primary", onclick: join }, "Join ›"), backButton("/multi")));
  setTimeout(() => code.focus(), 50);
}

// ---- SETTINGS / CREDITS ------------------------------------------------------------------------
function settingsScreen() {
  const col = el("div", { class: "settings-col" });
  const render = () => {
    const th = THEMES[prefs.theme];
    col.replaceChildren(
      el("button", { class: "btn big primary", onclick: () => go("/layout") }, "Edit Layout"),
      el("div", { class: "row" }, wordsButton(render),
        el("button", { class: "btn square", title: "Switch the look: Festival / Winter Blue / Autumn (saved)",
          onclick: () => { setTheme(THEME_CHOICES[(THEME_CHOICES.indexOf(prefs.theme) + 1) % THEME_CHOICES.length]); render(); } },
        `Theme: ${th.label}`)),
      cfg.DEV_TOOLS_AVAILABLE ? el("button", { class: "btn green square", title: "Developer mode (this computer only): record letters and word signs",
        onclick: () => go("/learn?dev=1") }, "Record my own signs") : "",
      el("button", { class: "btn pink square", title: "Who made Sign Off, and the videos and tools it uses", onclick: () => go("/credits") }, "Credits"),
      prefs.gemini_key
        ? el("button", { class: "btn square", title: "Forget the Gemini key saved in this browser (the Digital Friend goes back to its scripted chat)",
          onclick: () => { prefs.gemini_key = ""; if (prefs.friend_brain === "gemini") prefs.friend_brain = "scripted"; savePrefs(); toast("Gemini key removed"); render(); } },
        `Remove Gemini key (${prefs.gemini_key.slice(0, 4)}...${prefs.gemini_key.slice(-4)})`)
        : el("div", { class: "note", style: "text-align:center" }, "Gemini: no key saved (connect it from the Digital Friend's Brain button)"));
  };
  render();
  app.append(el("div", { class: "screen" }, el("div", { class: "title" }, "Settings"), col, backButton("/")));
}

function creditsScreen() {
  app.append(el("div", { class: "screen" }, el("div", { class: "title" }, "Credits"),
    el("div", { class: "credits" }, ...CREDITS.map(([h, line]) => el("div", { class: "card" }, el("h3", {}, h), el("div", {}, line)))),
    el("a", { class: "btn primary big", href: STARTASL_URL, target: "_blank", rel: "noopener" }, "Visit Start ASL ›"),
    backButton("/settings")));
}

// ---- start --------------------------------------------------------------------------------------
loadPrefs();
applyTheme(prefs.theme);
startScene(document.getElementById("scene"));
setSceneTheme(prefs.theme);
addEventListener("hashchange", route);
route();
loadData().catch((e) => toast(`Could not load the game data: ${e.message}`));
