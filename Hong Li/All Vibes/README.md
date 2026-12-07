# ASL Fingerspelling Trainer

A real-time game for practising the ASL alphabet (A–Z) with your webcam.
It uses MediaPipe hand tracking, a scikit-learn classifier that rejects
sloppy signs, a motion detector for J and Z, SQLite for every prompt, and a
Pygame HUD.

## Quick start (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python game.py
```

On the first run, `game.py`:

1. creates and seeds `asl_game.db` if it is missing (`init_db.py`);
2. trains a bootstrap model from synthetic hands if `models/asl_classifier.joblib` is missing (~15 s);
3. downloads MediaPipe's `hand_landmarker.task` (~7.5 MB) into `models/`. MediaPipe 0.10.30+ only ships the Tasks API, and that needs this file.

### Record your own letters: developer mode

The synthetic model lets you start playing straight away, but real hands don't
look exactly like a geometric model. Developer mode lets you record and fix
any letter from inside the game:

```powershell
.\.venv\Scripts\python game.py --dev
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
(`train_model.py --override-min`), the trainer drops that letter's synthetic
samples and also any synthetic NONE samples that overlap your recordings. Only
your version of the letter is learned. Letters you haven't recorded keep the
synthetic data. Recording some NONE (`--`) samples, such as half-open hands and
transitions, makes rejection stricter for your hand.

Recordings are stored in `asl_game.db` (table `calibration_samples`).
`init_db.py --reset` keeps them. `calibrate.py` is a guided walk-through of all
letters that saves to the same table.

### Release builds

Set `DEV_TOOLS_AVAILABLE = False` in `config.py`. F12 then does nothing,
`--dev` is not accepted, the dev panel can't be opened, and `calibrate.py`
refuses to run. Ship `asl_game.db` and `models/asl_classifier.joblib` trained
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
| Tracking | `asl/tracker.py` | MediaPipe HandLandmarker in VIDEO mode; 21 × (x, y, z) per hand, handedness corrected for `FLIP_CAMERA` |
| Normalisation | `asl/features.py` | Subtracts the wrist, mirrors x for left hands and divides by the largest wrist distance, giving 63 features. x and z are aspect-corrected first. |
| Static letters (24) | `asl/classifier.py` | MLP (256-128) over 24 letters + `NONE`. Probabilities are smoothed over 5 frames. A sign is accepted only if **confidence ≥ 0.85** (0.90 for E M N S T A P Q, set by `signs.min_confidence`) **and the top-1 vs top-2 margin is ≥ 0.25**. |
| Dynamic letters J, Z | `asl/dynamic.py` | A 30-frame rolling buffer tracks the pinky tip (J) and index tip (Z). Each stroke is resampled and matched against a template. The handshape must also be right (pinky-only or index-only) and the stroke long enough. |
| Bootstrap data | `asl/handmodel.py` | A kinematic hand model with joint angles, finger spread, a thumb IK target and wrist rotation for each letter. It is augmented with noise. `NONE` samples are random poses, halfway blends between letters, and letters with one finger wrong; any of these that looks too much like a real letter is thrown out. |
| Database | `init_db.py`, `asl/db.py` | Tables `signs`, `prompts` (26 letters + 24 words) and `prompt_sequence`. Prompts are drawn with `ORDER BY RANDOM()`. `calibration_samples` holds your dev-mode recordings. |
| Game | `game.py` | A vision thread feeds a 60 fps Pygame UI. Hold the target sign for 0.7 s; the ring resets as soon as the sign breaks. Coaching tips come from the DB after 5 s. The reference panel draws the DB `canonical_landmarks` with your live hand on top. |

Why 25 classes and not 27: J and Z are recognised by **motion**, not by a static pose.
J's handshape is the same as I, so a static "J" class would only blur the I/J boundary.
The 24 static letters plus `NONE` go to the classifier; J and Z go to the trajectory matcher.

## Controls

| Key | Action |
|---|---|
| SPACE | skip prompt (resets streak) |
| 1 / 2 / 3 / 0 | easy / medium / hard / any difficulty |
| M / L / W | mixed / letters only / words only |
| H | always show the coaching tip |
| D | debug: top-3 probabilities and J/Z match scores |
| I | swap the left/right hand label (the camera view shows which hand is detected; it should match the hand you're using) |
| F11 / ESC | fullscreen / quit |

Doubled letters (the OO in BOOK): after each letter there is a short "get ready" pause, then hold the sign again.
J/Z are drawn as you see them on screen. For J, draw the pinky down and then hook it toward your body. For Z, go right, then diagonally down-left, then right.

## Tuning

Everything is in `config.py`: thresholds, hold time, buffer length, camera size, and the camera orientation.

- `FLIP_CAMERA` (default `False`) mirrors the picture. The game and `calibrate.py` both use it, so they always agree.
- The left/right hand label is corrected automatically to match `FLIP_CAMERA`. MediaPipe only labels hands correctly on a mirrored image.
- If the label shown on the camera view doesn't match the hand you're using, press **I**. This flips `SWAP_HANDEDNESS` and saves it to `user_settings.json`. A wrong label makes the game expect the back of your hand, and it would also store mirrored recordings.

## Project layout

```
config.py          settings
init_db.py         create + seed asl_game.db
train_model.py     train classifier (synthetic + calibration + CSVs)
calibrate.py       guided recording of all letters (dev tool)
game.py            the game
asl/
  features.py      normalisation, finger-extension helper
  handmodel.py     synthetic hand model + NONE generator
  datasets.py      synthetic dataset, CSV loader/writer
  classifier.py    strict-rejection wrapper
  dynamic.py       J / Z trajectory recogniser
  tracker.py       MediaPipe wrapper, camera, skeleton drawing
  db.py            SQLite queries
```
