# Sign Off - ASL Fingerspelling

A real-time game for practising ASL with your webcam: the alphabet (A–Z) and
50 everyday word signs. It uses MediaPipe hand tracking, a scikit-learn
classifier that rejects sloppy signs, a motion detector for J and Z, a
template matcher for word signs, SQLite for every prompt, and a Pygame HUD.

## Sign Off is a website now

Everything runs in the browser: Learn, the Digital Friend, multiplayer (rooms with codes, bots,
survival and sprint), Settings, the layout editor and recording your own signs. Hand tracking (MediaPipe for
the web) and all recognition run on the player's own computer; the camera picture never leaves it, except the
small thumbnail opponents see in multiplayer. One small Python server, `app.py`, serves the site, runs the
multiplayer rooms and retrains the letter model when you record your own letters.

### Run it on your computer

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-web.txt
.\.venv\Scripts\python app.py
```

Then open <http://localhost:8000> in Chrome, Edge or Firefox and allow the camera. The first start downloads
the two MediaPipe model files (about 8 MB) into `models/`. Friends on the same network can join at
`http://<your-ip>:8000`, but browsers only allow the camera on `https://` addresses or on `localhost`, so for
playing with friends, deploy it (below).

### Put it online (HTTPS)

The server is one process with no database to set up, so any host that runs Python works.

- **Render:** New > Blueprint, pick this repository; `render.yaml` sets it up (root folder `Hong Li/All Vibes`,
  `pip install -r requirements-web.txt`, `python app.py`, health check `/healthz`). Or create a Web Service by
  hand with those settings.
- **Railway / Heroku-style hosts:** the `Procfile` (`web: python app.py`) is all they need; set the root
  directory to this folder.
- **Fly.io:** `fly launch` from this folder, with the start command `python app.py`.

The server reads `PORT` (and `HOST`) from the environment. Keep it to one instance: the multiplayer rooms live in
the server's memory.

### Where things are saved

Everything a player chooses stays in their own browser: settings, theme, word style and the screen layout
(localStorage); letters and word-sign clips they record (IndexedDB); a model retrained from their letters
(localStorage); and their Gemini key (localStorage, sent only to Google; Settings removes it).

### For developers

- `web/` is the website (plain JavaScript modules, no build step). `web/PORTING.md` maps every desktop module to
  its web version and explains how to test without a camera.
- The game data the site loads (`web/data/*.json`) is exported from the Python code and database:
  `python tools/export_web_data.py --golden`. Run it after changing signs, prompts, the classifier or the
  friend's script, then open `/tests/index.html` and `/tests/friend.html` on the running server: both must say
  PASS (they compare the JavaScript with the Python reference outputs).
- The Python modules below (asl/, friend/, game/, ui/) are the original desktop app. They still produce that
  data, train the models and hold the room rules the server uses (`network/server.py`).

## The original desktop app

## Quick start (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python main.py
```

`requirements.txt` gives version ranges. If a newer release of a library breaks something (or for a demo machine), install the exact versions last tested instead: `pip install -r requirements-lock.txt`.

Errors the game recovers from are still printed once to the terminal, e.g. `[Learn mode] ValueError: ...` with the full traceback for crashes the menu catches. Check the terminal if something on screen looks wrong.

`main.py` opens the **Sign Off** main menu:

- **Learn** runs the trainer with hints in the same window. Press ESC to return to the menu.
- **Play Multiplayer**:
  - **Host a game** runs the server on your computer. Name the room, pick the match type, and choose how many bots fill empty seats and how good they are. You get a **room code**.
  - **Join a game:** type the host's room code (for example `R2M0-256A`).
  - **Just me + bots (offline):** the same setup screen as Host, but nothing goes on the network. Pick the match type, 1–9 bots and their difficulty, then **Start match**.
- **Chat with your Digital Friend** is a short, friendly chat in sign language. A line-art friend (curly hair, glasses) asks you a short question in plain English. The question is shown above its head and it signs every word that has a sign with its own arms and hands, lighting up each word as it signs it (for example "How are you?"). Small words that ASL leaves out ("are", "do", "to") are shown but not signed, and long sentences scroll sideways. You then sign back **any one** of the answers shown (for example GOOD, BAD or FINE) on your camera. You can also type to it.
  - **It branches.** Every answer gets its own reaction and leads somewhere different: GOOD gets cheer and a question about your day, BAD gets sympathy and an offer to help, and so on. Each time you get a few different answers to choose from, and a fresh topic comes up when a thread ends, so no two chats go the same way.
  - Answers are a whole word sign or fingerspelled letter by letter, depending on Settings > **Words**. Some answers (TIRED, OK, MOM) have no sign, so they only show up when fingerspelling is allowed.
  - **It talks.** The friend reads its lines aloud in a male voice, and the **Voice: on/off** button at the top right mutes it (the choice is saved). With a Gemini key (see below), it uses Gemini's natural-sounding voice. If that hits Google's free daily limit, or there's no key, it uses Windows' built-in *Microsoft Mark*, which needs nothing installed. The header shows which voice is speaking. The code is in `asl/voice.py`; replayed lines are cached, so Replay doesn't use up the free limit.
  - **Brain: Scripted / Gemini.** The **Brain** button at the top switches between the built-in scripted chat (fixed questions, fixed answers) and Google Gemini, which chats freely but still offers 2-4 answers you can sign. If Gemini fails, that turn falls back to the script, and your choice is saved.
    - **Give it your Gemini key (free):** click **Brain: Scripted**. A *Connect Gemini* panel opens.
      1. Click **1. Get a free key**: <https://aistudio.google.com/apikey> opens in your browser. Sign in with a Google account, click **Create API key**, then copy the key (it starts with `AIza`).
      2. Back in the game, click **2. Paste key** or press **Ctrl+V**. The game checks the key with Google, saves it and switches to Gemini.
    - The key is saved only on your PC, in `.gemini_api_key` next to `main.py`. It's git-ignored, so it never gets committed.
    - You can also set the `GEMINI_API_KEY` environment variable, or put the key on one line in that file yourself.
    - To remove it, delete the file.
    - Optional overrides: `GEMINI_MODEL` (default `gemini-flash-latest`), `GEMINI_TTS_MODEL` (default `gemini-3.8-flash-tts`) and `GEMINI_VOICE` (default `Achird`; others include `Charon`, `Puck` and `Orus`).
    - What you type and the answers you sign are sent to Google while Gemini is on.
    - **Natural voice limits.** Each Gemini voice model has a small free quota (a few lines a minute, a few dozen a day). When one is used up, the next voice model speaks (`gemini-3.8-flash-lite-tts`, then older ones). If they're all busy, the Windows voice fills in for about 45 seconds, then Gemini is tried again. Only a bad key turns the natural voice off for good. Every line Gemini speaks is saved in `data/voice_cache/` (git-ignored, newest 200 kept), so a line the friend has said before plays straight from disk on later runs, costs no quota, and stays in the natural voice even while Gemini is resting. Delete the folder to clear it.
  - **Free signing (with Gemini).** The **Signing: Free / Pick** button at the top left chooses how you answer. In **Free** mode you don't have to pick one of the offered words: sign whatever you like and Gemini works out what you meant.
    - The camera listens for all 50 word signs at once, plus fingerspelled letters (hold a letter about 0.7 s to add it; letters in a row make one spelled word).
    - While you're spelling (within 1.5 s of your last letter), only word signs that clearly move your hand count, so changing from one letter to the next isn't read as NO, YES or FRIEND. Finish the spelled word, pause a moment, then sign. A pause of about 3 s between letters starts a new spelled word.
    - What it has read so far is shown above the chat, e.g. `You: HELLO NAME N-O-A-H`, with a live guess (`WANT?`) while you sign.
    - **Thumbs down** (a fist, thumb pointing at the floor) held for about half a second erases the last sign, or the last letter of a spelled word. Keep holding it to erase more. **Backspace** does the same.
    - **Put your hands down for 2 seconds** (or click **Send** with the text box empty) to send it. Gemini is told which signs were close calls, guesses what you meant and checks with you if it isn't sure.
    - The offered words become "Ideas". **Pick** mode is the original answer-one-of-these game, and it's always used with the scripted brain.
  - **Signs you can copy.** The hands are drawn in the same style as the face, on arms from the friend's shoulders, and touch the right spot on its body with the right part of the hand. MOTHER puts the thumb on the chin, FATHER the thumb on the forehead, EAT the fingertips on the lips, THANK YOU the fingertips on the chin, HELLO the index at the temple and DEAF the ear. In signs like SCHOOL, HELP, STOP, WORK, NAME, AGAIN and WHEN, the other hand is a still base (palm up, a fist or an index finger) and the signing hand lands on it. Symmetric signs (MORE, WANT, PLAY...) use two mirrored hands. A hand that isn't needed rests out of sight by the friend's side (no arm is drawn for it), and signs made in front of the body are kept wholly inside the picture. It signs like a mirror, so copy it with the same side as on screen. The spots, contact points and base hands are tables at the top of the hands section of `friend.py` (`SPOT`, `CONTACT`, `BASE`).
  - **Lifelike hands, so you can learn from them.** The friend's hands show which way they face: palm lines when you see the palm, fingernails when you see the back of the hand (or the tips of folded fingers), and knuckles along the top of a fist seen from behind. Fingers and folds farther away are a shade darker. The thumb grows out of the palm, and a flat hand holds its thumb alongside the index as signers do. A hand that turns during a sign (FINISH, GOOD, BAD, BOOK, GO, COME) rotates at the wrist and bends its fingers smoothly, instead of squashing flat halfway. These display shapes live in `friend.py` (`FRIEND_SHAPES`, `TURNS`) and the drawing in `asl/handart.py` (`detail=True`). The recognizer's templates are unchanged.
  - **Dictionary.** The **Dictionary** button next to **Send** opens all 50 word signs. Click a word and the friend signs it. Hover the **Start ASL video** tile to play its clip from Start ASL (ME and I LOVE YOU have no clip). **Esc** or **Back to chat** closes it.
  - The friend is framed from the top of his head to the waist, so the whole signing space is in the picture. His body is just a torso in a tee; both arms are drawn as real arms from the shoulder joints: an upper arm (with the tee's short sleeve) and a forearm, each of fixed length, posed in 3D (`arm_pose` in `friend_signing.py`). The upper arm hangs relaxed and turns just enough to keep the wrist straight. A raised hand (HELLO, FATHER) lifts the elbow out to the side. The forearm then reaches the hand, coming toward you as far as its length needs, so a hand held out palm-up in front (GOOD, WHAT) has a forearm pointing at you, rising from an elbow at his side instead of swinging out sideways. At rest both arms hang by his sides. When a hand changes direction or shape, it turns smoothly instead of squashing flat halfway. HELLO is a salute beside his head (his face stays visible). A front view can't show depth, so a hand that comes toward you is drawn bigger as it does: YOU points and pushes toward you, ME points across at his own chest.
  - Works out of the box with the built-in script (`friend/script.py`: hello, how are you, hungry, school, family, friends...). Add your own topics there: each one is a few lines.
  - Claude also still works: with an Anthropic key (`ANTHROPIC_API_KEY`, or a git-ignored `.friend_api_key` file) and the Brain setting left at its default, the friend uses Claude.
  - **Your own look:** drop a transparent PNG called `friend_avatar.png` next to `main.py` and it replaces the drawn character (it just bobs gently). A prompt for an image AI: *"Simple flat line-art character, front view, head and shoulders, curly dark hair, round glasses, light stubble, grey t-shirt, thick navy outline, white fill, plain transparent background, hands NOT visible, PNG."*
- **Settings** has these options:
  - **Edit Layout** for the in-game screen;
  - **Words**: how words are played (see below);
  - **Record my own signs** opens Learn in developer mode;
  - **Credits**: who made the game and whose work it uses. Every word-sign video comes from **Start ASL** (startasl.com's free ASL dictionary and their YouTube channel), and the Credits screen links to their site.
  - The J / Z drawing direction is fixed (players cannot flip it); developers can change `REVERSE_STROKES` in `web/js/core/settings.js`.
- The **Words** button on the Host screen (and **T** in Learn) picks how words are played:
  - **Spell A-Z**: fingerspell each word letter by letter;
  - **ASL signs**: make the word's own ASL sign;
  - **Spell or sign**: fingerspell it letter by letter, or make its ASL sign to finish the whole word at once.
    - The sign counts if the guided tracker follows it (shape, then place, then movement) **or** if the whole movement matches the sign's template closely (your own recordings first, if you made any). So a slightly-off start or a missed face doesn't make you spell.
    - Once your hand takes the sign's starting shape or starts moving, the middle card switches from the letter to the sign, and a pink bar under the "or sign X" pill shows how far along it is.
- **Your name** and the settings are saved to `data/user_settings.json`.

Every mode runs in the one "Sign Off" window, with no extra windows opening or closing. You can still run `game/learn.py` on its own for the trainer alone.

On the first run, the game:

1. creates and seeds `data/asl_game.db` if it is missing (`asl/init_db.py`);
2. trains a bootstrap model from synthetic hands if `models/asl_classifier.joblib` is missing (~15 s);
3. downloads MediaPipe's `hand_landmarker.task` (~7.5 MB) into `models/`. MediaPipe 0.10.30+ only ships the Tasks API, and that needs this file.

### Record your own letters: developer mode

The synthetic model lets you start playing straight away, but real hands don't
look exactly like a geometric model. Developer mode lets you record and fix
any letter from inside the game:

```powershell
.\.venv\Scripts\python game/learn.py --dev
```

You can also press **F12** while playing. The game then switches to a test loop for one letter, with scoring paused.

| Key | Action |
|---|---|
| ← / → | pick the letter (A–Z and `--` for NONE) |
| R | record 60 frames (~2 s) of the sign. Shift your hand slightly while recording. Press R again to add more. |
| DEL twice | delete all your samples for that letter |
| F / Shift+F | set the reference hand to the average of your samples / restore the built-in reference |
| ENTER | retrain in the background (~20 s); the new model loads automatically, so you can test straight away |
| ESC | cancel a recording in progress |

A strip across the top of the camera shows how many samples each letter has.
Red means none, yellow means fewer than 60, green means 60 or more, and grey marks
J and Z, which are recognised by motion and can't be recorded.

**Your recordings define the letter.** Once a letter has 30 or more recordings
(`tools/train_model.py --override-min`), the trainer drops that letter's synthetic
samples and also any synthetic NONE samples that overlap your recordings. Only
your version of the letter is learned. Letters you haven't recorded keep the
synthetic data. Recording some NONE (`--`) samples, such as half-open hands and
transitions, makes rejection stricter for your hand.

Recordings are stored in `data/asl_game.db` (table `calibration_samples`).
`init_db.py --reset` keeps them. `calibrate.py` is a guided walk-through of all
letters that saves to the same table.

### Release builds

Set `DEV_TOOLS_AVAILABLE = False` in `config.py`. F12 then does nothing,
`--dev` is not accepted, the dev panel can't be opened, and `calibrate.py`
refuses to run. Ship `data/asl_game.db` and `models/asl_classifier.joblib` trained
with your recordings, so players get your calibrated model and reference hands.

### Using a standard landmark dataset

Put CSVs in `data/external/`, or pass them with `train_model.py --csv file.csv`.
The loader accepts:

- a label column (`label`, `letter`, `class`, `sign` or `target`, otherwise the first column);
- 63 numbers, either interleaved (`x0,y0,z0,…`) or planar (`x0..x20,y0..,z0..`), or 42 numbers (x and y only, z is set to 0);
- an optional `handedness` column.

Rows are normalised the same way as live frames. Labels such as `nothing`, `del` and `space` count as `NONE`. Rows labelled J or Z are skipped because those letters need motion.

## How it works

| Stage | File | Details |
|---|---|---|
| Tracking | `asl/tracker.py` | MediaPipe HandLandmarker in VIDEO mode, up to two hands (`TWO_HANDS`); 21 × (x, y, z) per hand, handedness corrected for `FLIP_CAMERA` |
| Signing hand | `asl/twohands.py` | With two hands in view, picks the one that signs: it sticks with the hand you were signing with, then prefers your signing hand (`SIGNING_HAND`, learned when `"auto"`), then the raised hand, then the bigger one. Letters and J/Z are read only from this hand; the other is drawn grey. While the hands overlap, no letter is accepted. |
| Normalisation | `asl/features.py` | Subtracts the wrist, mirrors x for left hands and divides by the largest wrist distance, giving 63 features. x and z are aspect-corrected first. |
| Static letters (24) | `asl/classifier.py` | MLP (256-128) over 24 letters + `NONE`. Probabilities are smoothed over 5 frames. A sign is accepted only if **confidence ≥ 0.85** (0.90 for E M N S T A P Q, set by `signs.min_confidence`) **and the top-1 vs top-2 margin is ≥ 0.25**. |
| Dynamic letters J, Z | `asl/dynamic.py` | A 30-frame rolling buffer tracks the pinky tip (J) and index tip (Z). Each stroke is resampled and matched against a template. The handshape must also be right (pinky-only or index-only) and the stroke long enough. |
| Bootstrap data | `asl/handmodel.py` | A kinematic hand model with joint angles, finger spread, a thumb IK target and wrist rotation for each letter. It is augmented with noise. `NONE` samples are random poses, halfway blends between letters, and letters with one finger wrong; any of these that looks too much like a real letter is thrown out. |
| Sign coach | `asl/coach.py` | Compares your hand with the letter's reference shape and says what to fix. It checks, in this order: which way the hand points, which fingers are too straight or too curled, where the thumb is, and the gap between index and middle. When the classifier recognises another letter it also says "That looks like K". A hint has to stay the same for 0.35 s before it appears, and stays at least 1.2 s, so it doesn't flicker. Runs offline, every frame. |
| Outline overlay | `asl/handart.py` | Draws each letter's reference shape as original line art: a palm, tapered fingers and knuckle creases, with dashed arrows for J and Z. In Learn mode it lies translucently on the camera, sits on your wrist and is scaled to your palm, so you can fit your hand into it. With no hand in view it waits at the bottom of the camera. All letters are pre-drawn on a background thread when Learn starts. |
| Database | `init_db.py`, `asl/db.py` | Tables `signs`, `prompts` (26 letters + 24 words) and `prompt_sequence`. Prompts are drawn with `ORDER BY RANDOM()`. `calibration_samples` holds your dev-mode recordings. |
| Game | `game/learn.py` | A vision thread feeds a 60 fps Pygame UI. Hold the target sign for 0.7 s; the ring resets as soon as the sign breaks. After 1.5 s on a letter the **Coach** tells you what to fix, above the written steps from the DB. The reference panel fits the letter's `canonical_landmarks` into its card, with a palm and one colour per finger. Your live hand is drawn on top at the same position and scale. |

### Word signs

The 50 word signs come from common "first signs" beginner lists: greetings
(HELLO, THANK YOU, PLEASE, SORRY), answers (YES, NO), family (MOTHER, FATHER,
FAMILY, FRIEND), questions (WHAT, WHERE, WHO, WHY, HOW, WHEN), feelings (HAPPY,
SAD, LOVE, LIKE, WANT, NEED), daily life (EAT, DRINK, WATER, MILK, HOME, SCHOOL,
WORK, BATHROOM, BOOK, PLAY, SLEEP) and more. They are listed, with how to make
each one, in `asl/wordsigns.py`. Each sign is described by the dominant hand's
starting (and ending) handshape and orientation, how the hand moves, and where
it is made (forehead, face, chin, chest).

Signing a word is guided in two steps, like drawing J and Z (`asl/signguide.py`):

1. **Shape + place.** Make the sign's starting handshape (shown in the
   "it starts like this" picture) at the right place. The camera finds your
   face (MediaPipe's BlazeFace, ~230 KB, downloaded to `models/` the first
   time), so "forehead", "chin" and "chest" are measured from your face. A
   dashed ring on the camera shows where to put your hand: yellow until you're
   there, green when you are. Hold it for a moment and the ring fills to 30 %.
2. **Movement.** The hint says what to do next: "now move it right", "now tap /
   nod it up and down", "now move it in a circle", "hold it still", or "change
   the hand shape". A pink trail follows your hand and the ring fills as you do
   it. At 100 % the sign counts.

The handshape check is deliberately loose. It compares how curled each finger
is and where the thumb is, plus roughly which way the palm faces and the fingers
point (within about 70°: enough to tell palm-in THANK YOU from palm-out HELLO,
with no need to hold your wrist exactly). The place and the movement carry most
of a sign, so FATHER (thumb at the forehead) and MOTHER (thumb at the chin) are
told apart by where your hand is. If no face is found, the place isn't checked
and the panel says so. If the hand disappears for over 0.6 s, or the movement
stalls for 3 s, it starts again from step 1.

- **What's followed.** Each sign is measured at the part of the hand that makes
  it: the thumb tip for MOTHER / FATHER / FINE, the fingertips for THANK YOU,
  the **index fingertip for pointing signs** (YOU, ME, WHERE, WHEN, GO, COME,
  WHO...), and the middle knuckle for the rest. The pink trail is drawn there.
- **Forgiving timing.** A shape that slips for a moment (tracker noise) still
  counts for 0.25 s, and movement you start while the guide is still checking
  your shape isn't lost. A sign that changes shape (MILK, NO, GOOD) only finishes
  once your hand is closer to the end shape than to the start one.

**Trained on simulated signers.** `python tools/train_word_signs.py` (about a minute)
makes six varied performances of every sign with `asl/signsim.py`: wrist turned
up to 25°, the tracker's depth flattened, a personal finger-shape bias, jitter,
different speeds, sizes and timing. It keeps them as extra templates, like your
own recordings, then plays a fresh set of every sign against every sign and
gives each one the score it needs (`asl/word_templates.npz`): high enough that
other signs rarely reach it, so look-alikes (THANK YOU / GOOD, MILK / a held
fist) need a clearer match. The whole-movement match also lines the handshapes
up in time (DTW), so a hand that turns a little earlier or later than the
template still matches. On unseen simulated signers this cut wrong-sign matches
from about 1.2 to 0.3 per attempt at the same catch rate, and the guided
tracker finishes the right sign 99-100 % of the time while finishing a wrong
target 3.5 % of the time (it was 8.8 %). Set `WORD_TRAINED = False` in
`config.py` to use only the built-in templates. These numbers come from
simulated hands, not real cameras, so recording your own version (below) is
still the most reliable fix for a sign that won't go in for you.

**Two hands.** Both hands are tracked. The step-by-step guide follows your
signing hand, and the whole-movement match tries **both** hands and keeps the
better fit. So a sign still counts if the base hand (the flat palm in SCHOOL or
HELP) was taken for the signing hand. A two-handed sign also scores a little
higher when both hands are in the picture while you make it. A
left hand is mirrored, so left-handed signers are matched the same way.

**Fingerspelling with two hands in view.** Letters are read only from the
signing hand. In `config.py`, `SIGNING_HAND` can be `"Right"`, `"Left"` or
`"auto"`; with `"auto"` the game learns it from the hand you hold up on its
own. The other hand is drawn grey and ignored for letters. If one hand moves in
front of the other, no letter is accepted until they separate, and the Detected
panel says "hands overlap". Tracking two hands costs a little speed; set
`TWO_HANDS = False` in `config.py` to go back to one hand.

**Recording your own version** gives a second way to pass a sign: it also counts when your movement matches your own recording. In developer mode, press ↑/↓
to switch from the letters to the word signs, pick one with ←/→, and press
**R**. After a 1.5 s countdown it records 2.5 s; make the sign once during
that time. From then on the sign is matched against your recordings as well as
the built-in version. Record each sign 2–3 times. **DEL** twice deletes your
recordings of that sign. **F** sets the reference hand (the outline and the
"starts like this" picture) from how your recordings begin. Recordings are
stored in `data/asl_game.db`, table `sign_clips`. The strip across the camera turns
yellow after one recording and green after two.

**Start ASL videos.** Whenever the current word has a sign, a small
**▶ Start ASL video** tile appears. It's there in Learn mode and in matches, and
in every word style: spelling, signing, or spell or sign. In Learn mode, when
the step is a **word sign**, there's no tile: the video plays in the panel where
the hand diagram would be, on its own and looping, for as long as that sign is
the target. It hides while another app is in front. While you **spell** a word
that has a sign, the tile sits at the bottom of the **Tip** card, and the video
opens over the panels above it (sized to fit them), so it never covers your
camera. If a clip ever stalls (YouTube buffering, a hiccup), the page notices
and restarts it. In matches the
tile is at the bottom right of the camera view and the video pops up just above it. The
window plays that sign's clip from [Start ASL](https://www.startasl.com/asl-dictionary/)'s
free dictionary on their YouTube channel, muted and looping. Move the mouse
away (off the tile and the pop-up) and it hides. The clip ids are in
`asl/startasl.py`. 48 of the 50 signs have one; Start ASL's dictionary has no
stand-alone clip for I LOVE YOU or ME, so those two show no tile.

How it plays: the pop-up is Microsoft Edge in app mode with its own throw-away
profile, so nothing extra needs installing on Windows 10/11. It isn't in the
taskbar and it never takes the keyboard from the game. On other systems, or
without Edge, the tile isn't shown.
- **The clip is served by a small local page.** YouTube's embedded player won't
  play without a referring page, so a player page is served on `127.0.0.1`.
- **No YouTube overlay covers the sign.** For about 4 s after any start, seek
  or loop, YouTube puts its title, a big pause button and "More videos" over
  the video. To avoid this, the page runs two players as a relay. While one is
  on screen, the other pre-rolls hidden from the start at 0.25× speed until
  YouTube's overlay is gone. The clip only advances about 1 s during this, the
  signer's rest pose. The two swap at the end of the clip, so the loop is
  seamless.
- **The pop-up is kept warm off-screen.** It loads a word's clip as soon as
  the word comes up, so hovering shows video that's already playing.
  - One Edge window serves the whole session; a new word just swaps the clip.
  - The first clip takes a few seconds and shows a "Loading…" card meanwhile.
  - Edge is closed after a minute with no word signs.

Why 25 classes and not 27: J and Z are recognised by **motion**, not by a static pose.
J's handshape is the same as I, so a static "J" class would only blur the I/J boundary.
The 24 static letters plus `NONE` go to the classifier; J and Z go to the trajectory matcher.

## Controls

| Key | Action |
|---|---|
| SPACE | skip prompt (resets streak) |
| 1 / 2 / 3 / 0 | easy / medium / hard / any difficulty |
| M / L / W | mixed / letters only / words only |
| T | words as: spell A-Z / ASL sign / spell or sign (saved) |
| P | pick which words to practise: click words (or arrows + SPACE), A all, N none, 1-3 a whole level, ENTER when done. Nothing picked = every word. Saved; words with no sign are greyed out while words are signed |
| O | show / hide the hand outline on the camera |
| F11 / ESC | fullscreen / quit |

The level, mode, words and pick settings under the how-to card are chips you can click. The tip card always shows how to make the current letter or sign as numbered steps; when the Coach spots something to fix ("Curl your ring finger") it appears as a pink line above the steps, and the card turns warm if you've been on one letter a while. Under the camera, **Detected** shows the letter it reads, a plain verdict ("Looks like B", "Not sure yet") and one **match** bar with a mark for how much is needed. The raw numbers (top-3, margin, word-sign scores) are shown only in developer mode (F12). For word signs, the dashed ring on the camera shows where to start: forehead and face signs accept your hand anywhere around your head, including beside it (a salute at your temple for HELLO).

Doubled letters (the OO in BOOK): after each letter there is a short "get ready" pause, then hold the sign again.
Draw J and Z from your own point of view, as if writing in the air in front of you. This works whether or not `FLIP_CAMERA` mirrors the picture, and left-handers draw them mirrored. For J, draw the pinky down and then hook it toward your body. For Z, go right, then diagonally down-left, then right.

Drawing doesn't start the moment your hand appears. First make the letter's handshape and hold it still for about 0.35 s: index finger pointing for Z, pinky up for J. The ring fills in blue while you hold, then the panel says "now draw" and a yellow trail follows your fingertip. A fist, or the motion of raising your hand, never starts a stroke. There's no rush: a stroke can take up to `DYNAMIC_MAX_STROKE_SECONDS` (6 s), and tracking dropouts up to `DYNAMIC_GRACE_SECONDS` long are ignored. The arming timings are in `config.py` (`DYNAMIC_ARM_*`).

## Tuning

Everything is in `config.py`: thresholds, hold time, buffer length, camera size, and the camera orientation.

- `FLIP_CAMERA` (default `False`) mirrors the picture. The game and `calibrate.py` both use it, so they always agree.
- The left/right hand label is corrected automatically to match `FLIP_CAMERA`. MediaPipe only labels hands correctly on a mirrored image.

## Battle Royale (multiplayer)

Up to 10 players spell the same words against each other. When you host a game (online or offline), you choose one of two match types.

### Survival: last one standing

- **Health and word timer.** You have **100 health** and a **word timer**.
  - Each letter you sign adds **1.5 s** to the timer.
  - Finishing a word **refills** it.
- **The refill shrinks** as the match goes on. You get a warning 10 s before each drop:

  | Match time | Refill |
  | --- | --- |
  | 0:00–2:00 | 10 s |
  | 2:00–4:00 | 7 s |
  | 4:00–6:00 | 5 s |
  | after 6:00 | 4 s |

- **Nobody dies suddenly.** When your timer hits 0 you go into **overtime**.
  - You lose 8 health per second until you sign your next letter.
  - The screen pulses red and says so.
- **Words are attacks.** Each finished word hits your target for **8** and heals you **5**.
- **Pressure.** Every 20 s, starting at 0:30, whoever is in **last place** takes **15** damage. Last place means the fewest words, then the fewest letters.
  - A chip at the top shows who is last and when the next hit lands.
  - Opponent tiles are tagged **LAST**.
- At **0 health** you are K.O. and get your final placing. The last player standing wins.

A 7-player match with Hard bots lasts about 3–4 minutes.

**Bot difficulty** sets how fast bots sign. Each letter takes a bot (1.0–1.8 s) ÷ speed, plus the odd fumble:

| Difficulty | Speed | Roughly |
| --- | --- | --- |
| Easy | 0.45 | 2.2–4 s per letter |
| Medium (default) | 0.7 | 1.4–2.6 s per letter |
| Hard | 1.0 | 1.0–1.8 s per letter |

### Sprint: most words in N minutes

- Pick 1–10 minutes. Nobody is knocked out.
- The leaderboard is live. Overtakes are announced ("UP TO #2!", "Ana passed you").
- At the buzzer, the most words wins. Ties go to more letters, then to whoever got there first.

### End of the match: the podium

When a match ends, both match types show a **podium** over your camera:
- gold, silver and bronze blocks for the top 3;
- each player's camera picture (yours included), or a coloured initial for bots;
- each player's word count, and a crown on the winner;
- falling confetti.

If you finish outside the top 3, a chip says where you placed. Press **Restart** (or **S**) to play again.

While you play, the coach's advice appears in a pink pill above your word strip, for example "Curl your ring finger".

The easiest way to play is through the menu (**Play Multiplayer**, then **Host** or **Join**).

### Room codes: joining without scanning the network

There is no network scanning. The host's **room code** *is* its address.

- A code is 8 characters, like `R2M0-256A`. It holds the host's IPv4 address and a CRC-8 check (see `room_code` / `parse_code` in `network/client.py`).
- Any single mistyped character is rejected before connecting.
- Typing is forgiving: case, the dash, and O/0 and I/L/1 look-alikes don't matter.
- After you type a code, the game asks that one address for the room's name and state (`{"type": "info"}`) and then joins.
- Players connect over WebSocket on TCP **8765**.
- The host sees the code on the Host screen, in the lobby, and in the in-game header.
- The first time you host, Windows asks whether Python may use the network. Allow it for **Private networks**, or friends can't connect.
- Everyone must be on the same network: the same Wi-Fi, a phone hotspot, or Tailscale. Some guest or school networks block devices from talking to each other.
- The Join box also accepts a plain IP address or `ws://` URL.

You can also run everything from the command line:

```powershell
# terminal 1 - the server (0-9 animated bots fill empty seats)
.\.venv\Scripts\python network/server.py --bots 5
# terminal 2..n - one per player (same PC or another PC on the LAN)
.\.venv\Scripts\python main.py --mode battle --name Ana
.\.venv\Scripts\python main.py --mode battle --name Ben --server R2M0-256A   # the room code
# a 3-minute sprint server
.\.venv\Scripts\python network/server.py --mode sprint --minutes 3
# offline practice against local bots, no server needed
.\.venv\Scripts\python main.py --mode solo --bots 3 --difficulty hard
.\.venv\Scripts\python main.py --mode solo --match sprint --minutes 2
# chat with your Digital Friend
.\.venv\Scripts\python main.py --mode friend --name Ana
```

- The server listens on `ws://0.0.0.0:8765` and prints its room code. Press **Start Match** (or **S**) in any client to begin. A 3 s countdown follows.
- Before the match starts, every player sees a card explaining the rules of the chosen mode.
- Words come from the `prompts` / `prompt_sequence` tables. The server queries them once per match with `ORDER BY RANDOM()`.

| Input | Action |
| --- | --- |
| click an opponent tile, **1–9**, **TAB** | target that opponent (manual, Survival only) |
| **R** / **L** / **A**, or the target buttons | target mode: Random / Lowest HP / Attackers (last player who hit you) |
| **M** / *Target:* button | cycle target modes |
| **ESC** | leave the match |

What the tiles show:
- **Red glow:** the opponent you are attacking.
- **Yellow border** and **> YOU:** that opponent is targeting you.
- **K.O. #N:** eliminated.

Humans appear as live 256×192 camera thumbnails. Bots appear as animated hand skeletons that sign their current letter.

### Layout editor (Settings > Edit Layout)

The editor opens from the menu, not during a match. It shows the game screen with 9 sample opponents.

Every region is a named `UIArea` stored in `data/layout_config.json`. The regions are `local_player_area`, `opponent_matrix_area`, `toolbar_area`, `target_controls_area` and `opponent_slot_1..9`.

- Drag an area's centre handle to move it. Drag the corner handle to resize it.
- **G** toggles 10 px snapping.
- Right-click an opponent tile to detach it into its own slot, which you can then move freely. Right-click it again to put it back in the grid.
- Use **Save Layout** / **Reset Default** / **Exit Edit Mode** in the floating toolbar. ESC also exits.

### Look and feel

Pick the look in **Settings > Theme** (saved; every screen follows it, Learn included):
- **Festival** (default): sunflower yellow, bunting and confetti;
- **Winter Blue**: icy blue sky, snowy hills, snowflakes and a string of fairy lights, frosty white cards and navy ink;
- **Autumn**: a warm peach sky with leaves drifting down, cream cards, rust / berry / olive accents and brown ink.

`python main.py --theme WINTER` (or `AUTUMN`) picks one for that run only. The theme colours are in `ui/toolkit.py` (`FESTIVAL`, `WINTER`, `AUTUMN`) and the background art in `festival_background()`.

The default theme, **FESTIVAL**, has a bright, hand-illustrated look:
- a warm sunflower-yellow background with bunting flags and confetti;
- royal-blue headings and accents, with pink, green, red and orange for the rest;
- flat "sticker" buttons and cards with navy outlines and hard drop shadows. Buttons lift on hover and squash when pressed.

All text uses **Boogaloo**, a playful rounded font. It is bundled in `assets/fonts/` under the SIL Open Font License (`fonts/Boogaloo-OFL.txt`), so it works on every computer without installing anything. If the file is missing, the game uses Arial Rounded MT Bold and Segoe UI instead.

Learn mode uses the same colours and fonts. The old dark neon look is still there: run `python main.py --theme CYBER_DARK`.

### UI toolkit

`ui/toolkit.py` is a standalone OpenCV UI library. The Battle HUD is built entirely with it. It covers:
- themes and gradients;
- shapes: rounded rect, pill, polygon, diamond and circle;
- shadow, glow, frosted glass, pulse and flash effects;
- buttons, labels, badges, bars and rings, with mouse handling;
- the layout editor.

Run it on its own for a sandbox, and to print the cookbook of copy-paste recipes:

```powershell
.\.venv\Scripts\python ui/toolkit.py
```

### How the networking stays smooth

`network/client.py` runs its own asyncio loop in a daemon thread. The render loop only writes to lock-protected **overwrite slots**: the latest telemetry and camera frame. The network thread reads those slots about 12 times a second and sends:
- a 160×120 JPEG thumbnail (quality 45, base64);
- `player_id`, `name`, `hp`, `score`, `current_word`, `step_index`, `detected_sign`, `alive`, `target_id`.

Incoming room snapshots also overwrite the previous one, and the network thread decodes the thumbnails. Commands and events use small bounded deques. A slow network therefore drops stale frames instead of building a backlog. Disconnected clients reconnect automatically.

The server is the authority on letters: it accepts a `letter` only if its `word_index` / `step_index` is the one it expects. It also checks the letter was plausibly signed (`LetterCheck` in `server.py`):
- a still letter counts only if the player's own camera reported seeing it (telemetry `detected_sign`) in the last 2.5 s;
- letters can't come faster than 0.3 s apart;
- a word finished with its sign may send all its remaining letters at once, but the client must name the sign, and it must be that word's sign.

This stops a script from scoring without signing. A rewritten client that fakes its camera reports could still cheat, so treat it as a fair-play check for friendly games, not anti-cheat. Offline play against bots doesn't use it, and `GameServer(..., check_letters=False)` turns it off. Labels a client reports are capped at 24 characters.

### Sharp rendering on high-DPI screens

On a laptop with 125–200 % Windows scaling, both the menu and Learn mode tell Windows they are DPI-aware and draw at the screen's real resolution. For example, a 1280×720 layout is drawn into 1920×1080 at 150 %.

- Text uses TrueType fonts through Pillow instead of OpenCV's built-in stroke font.
- Layout code keeps using 1280×720 logical coordinates.
- See `ui_toolkit.enable_hidpi()` and `game.S`.

### Tests

```powershell
.\.venv\Scripts\python -m unittest discover -s tests
```

The suite needs no camera. It covers:
- colour parsing, shape masks, ROI alpha blending, glow and shadow;
- button hit-testing;
- layout save, load and the editor;
- grid maths for 1–9 opponents;
- match rules: drain, bonuses, attacks, KO ranks, target modes and bots;
- a real WebSocket match between two clients;
- the HUD's spelling and targeting logic;
- the menu screens, room codes, settings, text input and HiDPI scaling;
- free signing: fingerspelled words not read as word signs, most of the 50 signs read right with every sign listened for at once, thumbs down erasing (and never mistaken for a sign), the transcript, letters, undo and hands-down send;
- the Digital Friend: the Gemini brain, key check, natural voice and Connect Gemini panel (all with fake HTTP), hands touching the right body spots, base hands for SCHOOL / HELP / STOP..., hands resting out of view, the dictionary, and the voice (what is read aloud, the on/off button, lines saved to disk and reused) with a fake speech process;
- word-sign stress tests (`tests/test_sign_stress.py`): every sign made by varied simulated signers (turned wrists, flattened depth, odd speeds and sizes) must be finished by the guide and caught by the trained recogniser, and rarely mistaken for another; pointing signs follow the index fingertip; palm direction tells HELLO from KNOW and THANK YOU from GOOD;
- word signs: all 50 completed by the guided tracker from synthetic signing, place checks (FATHER only at the forehead), wrong movements rejected, the camera worker end to end with fake hand and face trackers, your recordings, the database upgrade, and spell / sign / both in Learn and in matches, the whole-movement match and the panel switching to the sign;
- the Start ASL pop-up: every word sign's clip id, the local player page and its state, the warm off-screen window, hover / park / new-word / idle-close logic, the pinned Learn video (with Edge and the cursor faked), and the tiles in Learn and the HUD.

## Project layout

```
main.py                 launcher: Sign Off menu (default) | --mode solo | friend | battle | classic
config.py               settings and every file path (data/, models/, assets/)

game/                   the game screens
  menu.py               main menu: Learn, Multiplayer (Host/Join/offline bots), Digital Friend, Settings
  learn.py              Learn mode: the single-player trainer (Pygame); also main.py --mode classic
  multiplayer.py        Battle HUD, spelling logic, offline LocalClient
friend/                 the Digital Friend
  chat.py               chat mode: brains (scripted / Gemini / Claude), chat session, screen
  script.py             the branching conversation (topics, answers, reactions)
  signing.py            handshapes, where each sign is made, the animation, arm joints
  avatar.py             the moving line-art face and body
  gemini.py             Gemini key check + natural voice (TTS)
  voice.py              speaking aloud (Windows speech)
network/                online play
  server.py             WebSocket Battle Royale server (rules in the Room class, bots)
  client.py             threaded WebSocket client (overwrite buffers, JPEG thumbnails)
ui/                     drawing toolkit
  toolkit.py            standalone OpenCV UI toolkit: colours, shapes, effects, widgets
  layout.py             movable screen areas, Layout + layout editor, sandbox (python ui/layout.py)
tools/                  developer scripts (run from anywhere)
  train_model.py        train classifier (synthetic + calibration + CSVs)
  train_word_signs.py   train the word-sign templates + thresholds from simulated signers
  calibrate.py          guided recording of all letters
data/                   asl_game.db, layout_config.json (saved HUD layout), user_settings.json
assets/fonts/           Boogaloo (game font, SIL Open Font License)
models/                 trained classifier (+ downloaded MediaPipe models)
tests/                  unittest suite
asl/                    sign recognition
  init_db.py            create + seed asl_game.db (upgrades an older letters-only database)
  features.py           normalisation, finger-extension helper
  handmodel.py          synthetic hand model + NONE generator
  datasets.py           synthetic dataset, CSV loader/writer
  classifier.py         strict-rejection wrapper
  coach.py              "what to fix" advice: your hand vs the reference
  handart.py            line-art reference hands for the Learn outline overlay
  dynamic.py            J / Z trajectory recogniser
  wordsigns.py          the 50 word signs + matching against your recordings
  signguide.py          guided word-sign tracking: shape + place, then the movement
  signsim.py            simulated signers (turned wrists, rough depth, odd timing) for training + stress tests
  word_templates.npz    trained word-sign templates + per-sign thresholds (tools/train_word_signs.py)
  face.py               face position (BlazeFace) for where a sign is made
  startasl.py           Start ASL video clips + the hover pop-up that plays them
  tracker.py            MediaPipe wrapper, camera, skeleton drawing
  twohands.py           which of two hands is signing (letters ignore the other one)
  db.py                 SQLite queries
```
