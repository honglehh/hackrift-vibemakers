// The game server connection (network/client.py): one WebSocket to /ws on the same host.
// room() is the newest snapshot (opponent thumbnails decoded to Images); popEvents() the new room events.
export const wsUrl = () => `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;

export class NetClient {
  constructor() {
    this.ws = null; this.status = "connecting"; this.playerId = null; this.code = null; this.isHost = false;
    this.snapshot = null; this.seq = null; this.thumbs = {}; this.error = null;
    this.onMessage = null;            // (msg) => void for created / welcome / error / info
  }

  connect() {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(wsUrl());
      this.ws = ws;
      ws.onopen = () => { this.status = "connected"; resolve(this); };
      ws.onerror = () => { this.status = "error"; reject(new Error("Could not reach the game server")); };
      ws.onclose = () => { if (this.status !== "error") this.status = "disconnected"; };
      ws.onmessage = (e) => {
        let msg;
        try { msg = JSON.parse(e.data); } catch { return; }
        if (msg.type === "room") this.take(msg);
        else {
          if (msg.type === "welcome") { this.playerId = msg.player_id; this.code = msg.code; this.isHost = !!msg.host; }
          if (msg.type === "created") this.code = msg.code;
          if (msg.type === "error") this.error = msg.message;
          if (this.onMessage) this.onMessage(msg);
        }
      };
    });
  }

  get connected() { return this.ws && this.ws.readyState === 1; }
  send(msg) { if (this.connected) this.ws.send(JSON.stringify(msg)); }

  take(snap) {
    for (const p of snap.players) {
      const t = this.thumbs[p.player_id] ||= { b64: null, img: null };
      if (p.thumb && p.thumb !== t.b64) {               // decode the new picture; keep showing the last one meanwhile
        t.b64 = p.thumb;
        const img = new Image();
        img.onload = () => { t.img = img; };
        img.src = `data:image/jpeg;base64,${p.thumb}`;
      }
      p.thumb_img = t.img;
      delete p.thumb;
    }
    if (this.seq === null) this.seq = snap.events.length ? snap.events[snap.events.length - 1].seq : 0;   // no replay on join
    this.isHost = snap.host === this.playerId;
    this.snapshot = snap;
  }

  room() { return this.snapshot; }
  popEvents() {
    if (!this.snapshot) return [];
    const fresh = this.snapshot.events.filter((e) => e.seq > this.seq);
    if (fresh.length) this.seq = fresh[fresh.length - 1].seq;
    return fresh;
  }

  create(opts) { this.send({ type: "create", ...opts }); }
  join(code, name) { this.send({ type: "join", code, name }); }
  sendLetter(wordIndex, stepIndex, signed = null) { this.send({ type: "letter", word_index: wordIndex, step_index: stepIndex, signed }); }
  requestStart() { this.send({ type: "start" }); }
  setTarget(mode = null, targetId = null) { this.send({ type: "target", mode, target_id: targetId }); }
  telemetry(fields) { this.send({ type: "telemetry", ...fields }); }
  close() { try { this.ws?.close(); } catch { /* already closed */ } }
}
