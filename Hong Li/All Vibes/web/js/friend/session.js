// The conversation with the Digital Friend (friend/chat.py FriendSession): no drawing, no camera.
// Phases: idle (waiting for the friend) -> watch (the friend signs) -> turn (you answer) -> idle.
import { Speller } from "../core/speller.js";
import { DATA } from "../core/data.js";
import { UNDO } from "../core/signguide.js";
import { display as signDisplay, WS } from "../core/wordsigns.js";
import { FR, animate, animationLength } from "./signing.js";
import { OfflineBrain, LLMBrain, optionSteps, turnSigns, turnPhrase, turnWords } from "./brain.js";

export const HINT_AFTER = 22, FREE_LETTER_HOLD = 0.7, FREE_SEND_AFTER = 2.0, FREE_MAX = 24;
export const FREE_SPELLING = 1.5, FREE_WORD_GAP = 2.5, THINK_MIN = 0.7;

export const howFor = (word) => { const l = FR.layouts[word]; const s = l && WS.byId[l.id]; return (s && s.how) || ""; };

export class FriendSession {
  constructor(brain, name = "Player") {
    this.brain = brain; this.name = name; this.picker = new OfflineBrain();
    this.log = []; this.convo = []; this.turn = null; this.phase = "idle";
    this.phaseAt = this.turnAt = this.animAt = 0; this.turnNo = 0;
    this.spellers = []; this.idle = new Speller();
    this.signed = 0; this.streak = 0; this.best = 0; this.hinted = false; this.thinking = false; this.happyUntil = 0;
    this.result = null; this.queued = null; this.readyAt = 0;
    this.voice = null; this.free = false; this.transcript = [];
    this.letter = null; this.letterDone = null; this.handGone = null; this.letterAt = -1e9;
    this.onChange = null;            // called when the chat log changes
  }

  say(who, text, sign = false) {
    this.log.push({ who, text, sign });
    this.log.splice(0, Math.max(0, this.log.length - 80));
    if (who === "friend" && !sign && this.voice) this.voice.say(text);
    if (this.onChange) this.onChange();
  }

  get brainLabel() {
    if (!this.brain.isLLM) return "Scripted chat";
    return this.brain.label + (this.brain.lastError ? " (offline right now)" : "");
  }
  get error() { return this.brain.lastError; }

  mood(now) {
    if (now < this.happyUntil) return "happy";
    if (this.thinking || !this.turn) return "think";
    return { watch: "talk", turn: "listen" }[this.phase] || "idle";
  }

  start(now) { this.request({ type: "start" }, now); }

  request(event, now) {
    event = { ...event, name: this.name, count: this.signed, streak: this.streak };
    if (this.thinking) { this.queued = event; return; }
    this.thinking = true;
    this.readyAt = now + THINK_MIN;
    if (this.brain.isLLM) this.brain.free = this.free;
    this.convo.push({ role: "user", content: LLMBrain.eventText(event) });
    const convo = this.convo.map((m) => ({ ...m }));
    if (this.onChange) this.onChange();
    const brain = this.brain;
    Promise.resolve().then(() => brain.turn(event, convo)).catch((e) => {
      brain.lastError = String(e.message || e).slice(0, 80);
      console.error("friend brain", e);
      return this.picker.turn(event);
    }).then((t) => { this.result = t; });
  }

  submitText(text, now) {
    text = String(text || "").trim().slice(0, 200);
    if (text) { this.say("you", text); this.request({ type: "chat", text }, now); }
  }

  skip(now) {
    if (!this.turn || this.phase === "idle") return;
    this.transcript = [];
    const { word, mode } = this.turn;
    this.say("you", `*skipped (${turnWords(this.turn).join(" / ")})*`, true);
    this.streak = 0;
    this.endTurn();
    this.request({ type: "skipped", word, mode }, now);
  }

  replay(now) { if (this.turn && turnSigns(this.turn)) { this.phase = "watch"; this.phaseAt = this.animAt = now; } }
  endTurn() { this.turn = null; this.phase = "idle"; this.spellers = []; }

  lead() {
    let best = null;
    for (const [opt, sp] of this.spellers) {
      if (!best || sp.step > best[1].step || (sp.step === best[1].step && sp.hold > best[1].hold)) best = [opt, sp];
    }
    return best;
  }
  get speller() { const l = this.lead(); return l ? l[1] : this.idle; }
  target() { return this.phase === "turn" ? this.speller.target : null; }

  /** [primary, extras]: the word-sign ids the camera should watch for right now. */
  visionTargets() {
    if (this.phase !== "turn" || this.listeningFree()) return [null, []];
    const ids = [];
    for (const [, sp] of this.spellers) { const t = sp.target; if (t && t.length > 1 && !ids.includes(t)) ids.push(t); }
    const lead = this.target();
    const primary = ids.includes(lead) ? lead : ids[0] || null;
    return [primary, ids.filter((i) => i !== primary)];
  }

  begin(turn, now) {
    this.turn = turn; this.turnNo += 1;
    this.phase = "watch"; this.phaseAt = this.animAt = now; this.hinted = false;
    if (!turn.say) this.say("friend", `*signs ${turnPhrase(turn).map(([, w]) => w).join(" ")}*`, true);
  }

  apply(turn, now) {
    this.thinking = false;
    this.convo.push({ role: "assistant", content: JSON.stringify({ say: turn.say, signs: turn.prompt,
      expect: turn.options.map((o) => ({ mode: o.mode, word: o.word })) }) });
    if (turn.say) this.say("friend", turn.say);
    if (turnSigns(turn)) this.begin(turn, now);
    else if (!this.turn) this.begin(this.picker.pick(this.signed), now);
    const q = this.queued; this.queued = null;
    if (q) this.request(q, now);
    if (this.onChange) this.onChange();
  }

  update(snap, events, now) {
    if (this.result && now >= this.readyAt) { const r = this.result; this.result = null; this.apply(r, now); }
    if (!this.turn) return;
    if (this.phase === "watch") {
      if (now - this.phaseAt >= animationLength(turnPhrase(this.turn))) {
        this.phase = "turn"; this.turnAt = now; this.spellers = [];
        for (const o of this.turn.options) { const sp = new Speller(); sp.setWord(this.turnNo, optionSteps(o), 0, now); this.spellers.push([o, sp]); }
      }
      return;
    }
    if (this.phase !== "turn") return;
    if (this.listeningFree()) { this.updateFree(snap, events, now); return; }
    for (const [opt, sp] of [...this.spellers]) {
      if (sp.update(snap, events, now)) {
        sp.advance(now);
        if (sp.step >= sp.seq.length) { this.succeed(now, opt); return; }
      }
    }
    if (!this.hinted && now - this.turnAt > HINT_AFTER) { this.hinted = true; this.say("note", this.hint()); }
  }

  // ---- free signing ----
  listeningFree() { return this.free && this.phase === "turn" && !!this.turn && this.brain.isLLM; }
  freeText() { return this.transcript.map((t) => (t.kind === "spell" ? [...t.text].join("-") : t.text)).join(" "); }
  addSign(word, alts = []) { if (this.transcript.length < FREE_MAX) this.transcript.push({ kind: "sign", text: word, alts: [...alts] }); }
  spelling(now) {
    return this.listeningFree() && this.transcript.length > 0 && this.transcript[this.transcript.length - 1].kind === "spell"
      && now - this.letterAt < FREE_SPELLING;
  }
  addLetter(letter, now = null) {
    const last = this.transcript[this.transcript.length - 1];
    const gap = now !== null && now - this.letterAt > FREE_WORD_GAP;
    if (now !== null) this.letterAt = now;
    if (last && last.kind === "spell" && !gap) last.text += letter;
    else if (this.transcript.length < FREE_MAX) this.transcript.push({ kind: "spell", text: letter, alts: [] });
  }
  undo() {
    if (!this.transcript.length) return;
    const last = this.transcript[this.transcript.length - 1];
    if (last.kind === "spell" && last.text.length > 1) last.text = last.text.slice(0, -1);
    else this.transcript.pop();
    this.letterDone = null;
  }

  updateFree(snap, events, now) {
    const free = (snap && snap.free) || {};
    for (const ev of events) {
      if ("alts" in ev) {
        if (ev.letter === UNDO) this.undo();
        else this.addSign(signDisplay(ev.letter), ev.alts.map(signDisplay));
        this.letter = null;
      } else if (ev.letter === "J" || ev.letter === "Z") { this.addLetter(ev.letter, now); this.letter = null; }
    }
    const hand = snap ? snap.hand : null;
    const label = hand && snap.pred ? snap.pred.label : null;
    const busy = (free.undo || 0) > 0 || ((free.moving || free.pending) && !this.spelling(now));
    if (!label || busy || label === "J" || label === "Z" || !/^[A-Z]$/.test(label)) {
      this.letter = null;
      if (!label) this.letterDone = null;
    } else if (label !== this.letterDone) {
      if (!this.letter || this.letter[0] !== label) this.letter = [label, now];
      else if (now - this.letter[1] >= FREE_LETTER_HOLD) { this.addLetter(label, now); this.letterDone = label; this.letter = null; }
    }
    if (!hand) {
      if (this.handGone === null) this.handGone = now;
      if (this.transcript.length && !free.pending && now - this.handGone >= FREE_SEND_AFTER) this.sendFree(now);
    } else this.handGone = null;
  }

  freeProgress(now) {
    if (this.letter) return [`letter ${this.letter[0]}`, Math.min(1, (now - this.letter[1]) / FREE_LETTER_HOLD)];
    if (this.transcript.length && this.handGone !== null) return ["sending", Math.min(1, (now - this.handGone) / FREE_SEND_AFTER)];
    return ["", 0];
  }

  sendFree(now) {
    if (!this.transcript.length || !this.listeningFree()) return;
    const items = this.transcript.map((t) => ({ ...t }));
    const glosses = this.freeText();
    this.say("you", `*signed ${glosses}*`, true);
    this.signed += 1; this.streak += 1; this.best = Math.max(this.best, this.streak); this.happyUntil = now + 1.2;
    const alts = {};
    for (const t of items) if (t.alts.length) alts[t.text] = t.alts;
    const event = { type: "signed_free", glosses, text: items.map((t) => t.text).join(" ").toLowerCase(), alts, seconds: now - this.turnAt };
    this.transcript = []; this.letter = null; this.letterDone = null; this.handGone = null;
    this.endTurn();
    this.request(event, now);
  }

  hint() {
    const t = this.turn, words = turnWords(t).join(" or "), first = t.options[0];
    if (first.mode === "sign") return `Stuck? Answer with ${words}. For ${first.word}: ${howFor(first.word) || "press Replay to see me sign again."}`;
    return `Stuck? Spell ${words} letter by letter. Press Replay and I'll show you each letter.`;
  }

  succeed(now, opt = null) {
    if (!opt) { const l = this.lead(); opt = l ? l[0] : this.turn.options[0]; }
    this.signed += 1; this.streak += 1; this.best = Math.max(this.best, this.streak);
    this.say("you", `*signed ${opt.word}*`, true);
    this.happyUntil = now + 1.8;
    const event = { type: "signed_back", word: opt.word, mode: opt.mode, reaction: opt.say, next: opt.next, seconds: now - this.turnAt };
    this.endTurn();
    this.request(event, now);
  }

  handFrame(now) { return this.turn ? animate(turnPhrase(this.turn), now - this.animAt) : null; }

  /** 0..1 on the current step (hold bar / word-sign ring / J-Z arming). */
  progress(snap) {
    const tgt = this.target();
    if (!tgt || !snap) return 0;
    const sign = DATA.signs[tgt];
    if (sign && sign.motion === "sign") return Math.min(1, snap.sign_score || 0);
    if (sign && sign.motion === "dynamic") {
      const st = (snap.dyn_state || {})[tgt] || ["idle", 0];
      return st[0] === "drawing" ? 1 : +st[1] || 0;
    }
    return this.speller.progress;
  }
}
