# Porting Sign Off to the web

Goal (from the user): the whole game runs as a website, desktop exe versions dropped, **every current feature kept**.
Hosting: one Python server (`app.py`), deployable (Render / Railway / Fly.io give HTTPS, which other players'
cameras need) and runnable locally with `python app.py` → http://localhost:8000.

## Architecture
- **Browser** (web/): camera + MediaPipe Tasks for Web (HandLandmarker, FaceDetector), all recognition in JS
  (web/js/core/*), all screens drawn with HTML/CSS + canvas.
- **Server** (app.py): static files (web/ + /models/), `/ws` for multiplayer rooms (room codes, bots, rules
  reused from network/server.py `Room`), and `{"type":"train"}` over /ws to retrain the letter model from
  dev-mode recordings (returns classifier JSON; the browser keeps it in localStorage).
- **Data**: `python tools/export_web_data.py --golden` writes web/data/*.json (classifier weights, signs,
  prompts, word signs + templates, config) and web/tests/golden.json (Python reference outputs).
  web/tests/index.html checks the JS port against it: open http://localhost:8000/tests/ → title "PASS".

## Status
- [x] export script, golden tests
- [x] core JS: settings, vec, features, classifier, dynamic (J/Z), wordsigns, signguide (+ FreeListener,
      UndoGesture), coach, twohands — all match Python (tests page passes)
- [x] app.py: static + multi-room /ws + train
- [x] tracker.js (MediaPipe Tasks for Web 1.3.0 from jsDelivr; hands + face), vision.js (= learn.py VisionWorker, shared)
- [x] app shell (js/app.js, css/app.css, ui/themes.js, ui/scene.js, ui/handart.js): menu, themes (FESTIVAL / WINTER / AUTUMN), settings (name, words style, theme,
      calibrate, credits incl. Start ASL), Record Own Signs third from top, Settings at the bottom
- [x] Learn (js/screens/learn.js; store.js = IndexedDB for samples/clips/refs; prompts.js; startasl.js): letters / words / both, word picker, guide overlay, Start ASL video links, coach, J/Z trail,
      hand diagram, struggling hints, dev mode (record letters → retrain), record own word-sign clips (IndexedDB)
- [x] Digital Friend (js/screens/friend.js; js/friend/: signing.js animation, avatar.js face/body, brain.js scripted +
      Gemini/Claude brains, gemini.js chat + TTS, voice.js, session.js; core/speller.js): avatar + arms, signing with
      trail and caption, scripted chat / Gemini (key kept in localStorage, sent only to Google; Settings removes it),
      voice (Gemini TTS or speechSynthesis), free signing + undo, dictionary with Start ASL videos, replay/skip/hints.
      Hand poses come precomputed from Python (data/friend.json); tests/friend.html checks the animation
      against tests/friend_golden.json
- [x] Multiplayer (js/screens/play.js; core/net.js WebSocket client, core/layout.js, ui/draw.js; screens/layout.js
      editor): create/join with code, bots, survival/sprint, targets (click/Tab/1-9/R/L/A/M), HUD, coach tips,
      Start ASL video tile, camera thumbnails, podium; layout editor (drag/resize/snap, detach opponent slots)
- [ ] deploy files (render.yaml, Procfile, requirements-web.txt), README, remove desktop-only code

## Testing without a camera
The Browser pane blocks cameras. In the page console: patch `navigator.mediaDevices.getUserMedia` to return a
canvas `captureStream(30)`, and patch `Tracker.prototype.processHands / processFace` (import /js/core/tracker.js)
to replay `tests/golden.json` frames (see the HELLO sign: Learn shows "Word complete!").
`tests/sim.js` does this: `const sim = await import("/tests/sim.js"); await sim.install(); location.hash = "#/friend";`
then `sim.playSign("HELLO", 20)` once the friend waits for your answer.
Reload the page after editing JS (modules are cached per page load).

## Friend port notes
friend/chat.py (OfflineBrain/LLMBrain/FriendSession/FriendScreen), friend/script.py (scripted topics),
friend/signing.py (animate: friend hand poses), friend/avatar.py (face/body), friend/gemini.py (Gemini chat +
TTS), friend/voice.py (voices). Speller + draw_word come from game/multiplayer.py.
