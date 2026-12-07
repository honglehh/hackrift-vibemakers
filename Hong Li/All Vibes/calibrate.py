"""Record your own hand to calibrate the classifier (strongly recommended).

Walks through each static letter: read the tip, press SPACE, hold the sign
while it records (~2 s, move it slightly for variety). The last step records
NONE: wiggle your hand through random, non-letter shapes and transitions.
Samples are stored in asl_game.db; then run `python train_model.py`.
(The in-game developer mode, F12 in game.py, does the same thing per letter.)

Usage:
    python calibrate.py                     # all 24 static letters + NONE
    python calibrate.py --letters MNSTE     # just the ones you struggle with
    python calibrate.py --samples 80 --train   # more samples, retrain at the end

Keys: SPACE record | S skip | B back | I swap left/right hand label | ESC save & quit
Check the on-screen hand label matches the hand you are using before recording.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

import cv2

import config
from asl import db
from asl.handmodel import STATIC_LETTERS
from asl.tracker import HandTracker, draw_skeleton, open_camera, prepare_frame


def put(frame, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def wrap(text, width=60):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + [cur] if cur else lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--letters", default="".join(STATIC_LETTERS) + "_",
                    help="letters to record; '_' means NONE (default: all + NONE)")
    ap.add_argument("--samples", type=int, default=60, help="frames per letter")
    ap.add_argument("--none-samples", type=int, default=240)
    ap.add_argument("--train", action="store_true", help="retrain the model when done")
    args = ap.parse_args()

    if not config.DEV_TOOLS_AVAILABLE:
        raise SystemExit("Developer tools are disabled in this build (config.DEV_TOOLS_AVAILABLE).")
    conn = db.connect()
    tips = {k: s.coaching_tip for k, s in db.load_signs(conn).items()}
    tips[config.NONE_LABEL] = ("Move your hand through random shapes that are NOT letters: "
                               "half-open hands, wiggles, transitions between letters.")
    queue = [config.NONE_LABEL if c == "_" else c for c in args.letters.upper()
             if c == "_" or c in STATIC_LETTERS]

    tracker = HandTracker()
    cap = open_camera()
    t0 = time.time()
    idx, recording, buffer, saved = 0, False, [], 0
    win = "ASL calibration"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    while idx < len(queue):
        ok, frame = cap.read()
        if not ok:
            continue
        frame = prepare_frame(frame)            # same flip setting as game.py
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands = tracker.process(rgb, int((time.time() - t0) * 1000))
        label = queue[idx]
        target = args.none_samples if label == config.NONE_LABEL else args.samples

        if hands:
            draw_skeleton(frame, hands[0].pixels, color=(255, 200, 0))
            if recording:
                buffer.append((label, hands[0].features))
        if recording and len(buffer) >= target:
            saved += db.add_samples(conn, label, [f for _, f in buffer])
            buffer, recording = [], False
            idx += 1
            continue

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 175), (25, 25, 25), -1)
        put(frame, f"[{idx + 1}/{len(queue)}]  Sign: {label}", (20, 50), 1.4, (0, 220, 255), 3)
        for i, line in enumerate(wrap(tips.get(label, ""), 80)[:3]):
            put(frame, line, (20, 90 + i * 30), 0.7)
        if recording:
            frac = len(buffer) / target
            cv2.rectangle(frame, (0, h - 30), (int(w * frac), h), (0, 200, 0), -1)
            put(frame, f"RECORDING {len(buffer)}/{target}", (20, h - 45), 1.0, (0, 255, 0))
        else:
            put(frame, "SPACE record   S skip   B back   ESC save & quit", (20, h - 20), 0.8)
        if not hands:
            put(frame, "No hand detected", (w - 330, 50), 1.0, (0, 0, 255))
        else:
            put(frame, f"{hands[0].handedness} hand (I = swap)", (w - 330, 50), 0.8, (0, 255, 255))
        cv2.imshow(win, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord(" ") and not recording:
            recording, buffer = True, []
        elif key in (ord("s"), ord("S")) and not recording:
            idx += 1
        elif key in (ord("b"), ord("B")) and not recording:
            idx = max(0, idx - 1)
        elif key in (ord("i"), ord("I")) and not recording:
            config.SWAP_HANDEDNESS = not config.SWAP_HANDEDNESS
            config.save_user_settings()

    if buffer and recording:
        saved += db.add_samples(conn, buffer[0][0], [f for _, f in buffer])
    conn.close()
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    print(f"Saved {saved} samples to {config.DB_PATH} (table calibration_samples)")
    if args.train and saved:
        subprocess.run([sys.executable, str(config.ROOT / "train_model.py")], check=False)
    elif saved:
        print("Now run: python train_model.py")


if __name__ == "__main__":
    main()
