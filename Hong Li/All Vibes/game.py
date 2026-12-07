"""ASL Fingerspelling Trainer - main game.

    python game.py [--camera 0] [--difficulty 1|2|3] [--mode mixed|alphabet|word]

Keys: SPACE skip prompt | 1/2/3 difficulty, 0 any | M mixed, L letters, W words
      H always show tip | D debug (top-3 probabilities) | I swap left/right hand label
      F11 fullscreen | ESC exit (back to the menu when started from main.py)

Developer mode (F12 or --dev; removed when config.DEV_TOOLS_AVAILABLE = False):
      LEFT/RIGHT pick letter (incl. NONE) | R record samples | DEL twice: clear
      F set reference hand from your samples | Shift+F restore default reference
      ENTER retrain in the background, then hot-load the new model
"""
from __future__ import annotations

import argparse
import math
import queue
import subprocess
import sys
import threading
import time
import traceback

import cv2
import numpy as np
import pygame

import config
from asl import db
from asl.classifier import SignClassifier
from asl.dynamic import DynamicRecognizer
from asl.features import HAND_CONNECTIONS
from asl.features import normalize_landmarks
from asl.handmodel import canonical_features
from asl.tracker import HandTracker, draw_skeleton, open_camera, prepare_frame

DEV_LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + [config.NONE_LABEL]
MIN_SAMPLES_FOR_REFERENCE = 10

W, H = 1280, 720
CAM_RECT = pygame.Rect(20, 96, 854, 480)
PANEL_X = 896

# Render scale: all layout below is in logical 1280x720 units; drawing happens on a
# canvas S times larger so HiDPI screens get sharp text instead of a stretched bitmap.
S = 1.0


def sc(v) -> int:
    return int(round(v * S))


def srect(r) -> pygame.Rect:
    r = pygame.Rect(r)
    x0, y0 = sc(r.x), sc(r.y)
    return pygame.Rect(x0, y0, sc(r.right) - x0, sc(r.bottom) - y0)


def spt(p):
    return (p[0] * S, p[1] * S)


class gd:
    """pygame.draw with logical coordinates (scaled by S)."""

    @staticmethod
    def rect(surf, color, rect, width=0, border_radius=-1):
        pygame.draw.rect(surf, color, srect(rect), max(1, sc(width)) if width else 0,
                         border_radius=sc(border_radius) if border_radius > 0 else -1)

    @staticmethod
    def circle(surf, color, center, radius, width=0):
        pygame.draw.circle(surf, color, spt(center), radius * S, max(1, sc(width)) if width else 0)

    @staticmethod
    def line(surf, color, p, q, width=1):
        pygame.draw.line(surf, color, spt(p), spt(q), max(1, sc(width)))


def init_render_scale() -> float:
    """Make the process DPI-aware (Windows) and pick the render scale. Call before
    pygame.init / creating the window."""
    global S
    try:
        import ui_toolkit
        S = ui_toolkit.enable_hidpi((W, H))
    except Exception:  # noqa: BLE001 - fall back to 1:1
        S = 1.0
    return S


BG = (14, 17, 26)
CARD = (26, 31, 46)
CARD_HI = (36, 43, 64)
TEXT = (232, 236, 245)
MUTED = (140, 150, 172)
ACCENT = (0, 200, 255)
GOOD = (60, 220, 130)
BAD = (255, 90, 100)
WARN = (255, 196, 60)


# --------------------------------------------------------------------------- vision thread
class VisionWorker(threading.Thread):
    """Camera -> MediaPipe -> classifier/dynamic detector, off the UI thread."""

    def __init__(self, camera_index, classifier, min_conf):
        super().__init__(daemon=True)
        self.camera_index = camera_index
        self.classifier = classifier
        self.min_conf = min_conf
        self.dynamic = DynamicRecognizer()
        self.trail_letter = None   # set by the game when the target is J or Z
        self.events: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.snapshot = None
        self.error = None
        self.running = True
        self.ready = threading.Event()
        # Dev-mode recorder: features of consecutive hand frames for one label.
        self.dev_events: queue.Queue = queue.Queue()
        self._rec_label = None
        self._rec_target = 0
        self._rec_buf: list = []

    def start_recording(self, label: str, count: int) -> None:
        self._rec_buf = []
        self._rec_target = count
        self._rec_label = label

    def cancel_recording(self) -> None:
        self._rec_label = None

    def run(self):
        try:
            tracker = HandTracker()
            cap = open_camera(self.camera_index)
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI
            self.error = str(exc)
            self.ready.set()
            return
        self.ready.set()
        t0, fps, last = time.perf_counter(), 0.0, time.perf_counter()
        last_error = None
        while self.running:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            now = time.perf_counter()
            try:
                self._process(tracker, frame, now, t0, fps)
            except Exception:  # noqa: BLE001 - one bad frame must not kill the camera
                msg = traceback.format_exc()
                if msg != last_error:          # print each distinct error once
                    print("Vision error (frame skipped):", msg, file=sys.stderr)
                    last_error = msg
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
            last = now
        cap.release()
        tracker.close()

    def _process(self, tracker, frame, now, t0, fps):
        frame = prepare_frame(frame)                # config.FLIP_CAMERA
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands = tracker.process(rgb, int((now - t0) * 1000))
        pred, hand, dyn_scores = None, None, {}
        if hands:
            hand = hands[0]
            pred = self.classifier.predict(hand.features, self.min_conf)
            self.dynamic.update(hand.raw, hand.features, hand.handedness, t=now,
                                pixels=hand.pixels)
            dyn_scores = self.dynamic.scores()
            event = self.dynamic.detect()
            if event:
                self.events.put(event)
            label = self._rec_label
            if label is not None:
                self._rec_buf.append(hand.features.copy())
                if len(self._rec_buf) >= self._rec_target:
                    self.dev_events.put((label, self._rec_buf))
                    self._rec_label = None
            color = (60, 220, 130) if pred.label else (0, 200, 255)
            if self._rec_label is not None:
                color = (255, 70, 70)
            draw_skeleton(rgb, hand.pixels, color=color)
            trail_letter = self.trail_letter
            if trail_letter:   # show the stroke being traced for J / Z
                pts = np.array(self.dynamic.trail(trail_letter), dtype=np.int32)
                if len(pts) > 1:
                    cv2.polylines(rgb, [pts.reshape(-1, 1, 2)], False, (255, 196, 60), 6, cv2.LINE_AA)
                    cv2.circle(rgb, tuple(int(v) for v in pts[-1]), 10, (255, 196, 60), -1, cv2.LINE_AA)
        else:
            self.classifier.reset()
            self.dynamic.mark_gap(now)       # brief drop-outs don't cancel a stroke
        dyn_state = {k: self.dynamic.state(k) for k in ("J", "Z")}
        view = cv2.resize(rgb, srect(CAM_RECT).size, interpolation=cv2.INTER_AREA)
        with self.lock:
            rec = None
            if self._rec_label is not None:
                rec = (self._rec_label, len(self._rec_buf), self._rec_target)
            self.snapshot = {"t": now, "frame": view, "hand": hand, "pred": pred,
                             "dyn": dyn_scores, "dyn_state": dyn_state, "fps": fps, "rec": rec}

    def latest(self):
        with self.lock:
            return self.snapshot

    def stop(self):
        self.running = False


# --------------------------------------------------------------------------- drawing helpers
class SFont:
    """A font rendered at S x its logical size; size() reports logical units."""

    def __init__(self, name, size, bold=False):
        self.f = pygame.font.SysFont(name, max(1, round(size * S)), bold=bold)

    def render(self, s, aa, color):
        return self.f.render(s, aa, color)

    def size(self, s):
        w, h = self.f.size(s)
        return w / S, h / S


class Fonts:
    def __init__(self):
        name = "segoeui,helveticaneue,arial"
        self.s = SFont(name, 18)
        self.m = SFont(name, 24)
        self.mb = SFont(name, 24, bold=True)
        self.l = SFont(name, 34, bold=True)
        self.xl = SFont(name, 56, bold=True)
        self.huge = SFont(name, 110, bold=True)


def text(surf, font, s, pos, color=TEXT, anchor="topleft"):
    """Draw text anchored at a logical position; returns its logical rect."""
    img = font.render(str(s), True, color)
    prect = img.get_rect(**{anchor: (round(pos[0] * S), round(pos[1] * S))})
    surf.blit(img, prect)
    return pygame.Rect(round(prect.x / S), round(prect.y / S),
                       round(prect.w / S), round(prect.h / S))


def card(surf, rect, color=CARD, radius=14):
    gd.rect(surf, color, rect, border_radius=radius)


def ring(surf, center, radius, frac, color, width=12, bg=(50, 58, 80)):
    gd.circle(surf, bg, center, radius, width)
    if frac <= 0:
        return
    steps = max(2, int(80 * frac))
    pts = []
    for i in range(steps + 1):
        a = -math.pi / 2 + 2 * math.pi * frac * i / steps
        pts.append((center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)))
    for p, q in zip(pts, pts[1:]):
        gd.line(surf, color, p, q, width)
    for p in pts:  # round joints so the thick polyline has no gaps
        gd.circle(surf, color, p, width / 2)


def wrap_lines(font, s, width):
    words, lines, cur = s.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if font.size(trial)[0] > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def draw_hand_diagram(surf, rect, feats, color, width=3, dot=4):
    if feats is None:
        return
    pts = np.asarray(feats, dtype=float).reshape(21, 3)[:, :2]
    cx, cy = rect.centerx, rect.centery + rect.height * 0.32
    s = rect.height * 0.5
    xy = [(cx + x * s, cy + y * s) for x, y in pts]
    for a, b in HAND_CONNECTIONS:
        gd.line(surf, color, xy[a], xy[b], width)
    for p in xy:
        gd.circle(surf, color, p, dot)


# --------------------------------------------------------------------------- game
class Game:
    def __init__(self, args):
        self.args = args
        self.conn = db.connect()
        self.signs = db.load_signs(self.conn)
        self.difficulty = args.difficulty
        self.mode = None if args.mode == "mixed" else args.mode
        self.score = 0
        self.streak = 0
        self.best_streak = 0
        self.letters_done = 0
        self.show_tip_always = False
        self.debug = False
        self.flash = None          # (text, color, until)
        self.prompt = None
        # developer mode
        self.dev = False
        self.dev_letter = "A"
        self.dev_counts: dict[str, int] = {}
        self.dev_status = ("", MUTED)
        self.clear_armed_until = 0.0
        self.training = False
        self.train_result = None   # (ok, summary) set by the training thread
        self.worker = None         # VisionWorker, attached in main()
        self.next_prompt()

    # ---- developer mode -----------------------------------------------------
    def toggle_dev(self):
        if not config.DEV_TOOLS_AVAILABLE:
            return
        self.dev = not self.dev
        if self.dev:
            self.dev_letter = self.target or self.dev_letter
            self.dev_counts = db.sample_counts(self.conn)
            self.dev_status = ("Dev mode: record your own samples for each letter", ACCENT)
        else:
            if self.worker:
                self.worker.cancel_recording()
        self.prompt = None
        self.next_prompt()

    def dev_select(self, step):
        i = (DEV_LETTERS.index(self.dev_letter) + step) % len(DEV_LETTERS)
        self.dev_letter = DEV_LETTERS[i]
        self.clear_armed_until = 0.0
        self.next_prompt()

    def dev_record(self):
        L = self.dev_letter
        if L != config.NONE_LABEL and self.signs[L].motion_type == "dynamic":
            self.dev_status = (f"{L} is a motion letter: it's matched by its path, not recorded", WARN)
            return
        n = config.DEV_SAMPLES_NONE if L == config.NONE_LABEL else config.DEV_SAMPLES_PER_LETTER
        self.worker.start_recording(L, n)
        tip = "move through random NON-letter shapes" if L == config.NONE_LABEL else \
            "hold the sign; shift it slightly for variety"
        self.dev_status = (f"Recording {L}: {tip}", BAD)

    def dev_save_recording(self, label, feats):
        db.add_samples(self.conn, label, feats)
        self.dev_counts = db.sample_counts(self.conn)
        self.dev_status = (f"Saved {len(feats)} samples for {label} "
                           f"({self.dev_counts.get(label, 0)} total). ENTER to retrain.", GOOD)

    def dev_clear(self, now):
        L = self.dev_letter
        if now > self.clear_armed_until:
            self.clear_armed_until = now + 3.0
            self.dev_status = (f"Press DEL again within 3 s to delete ALL your {L} samples", WARN)
            return
        n = db.delete_samples(self.conn, L)
        self.clear_armed_until = 0.0
        self.dev_counts = db.sample_counts(self.conn)
        self.dev_status = (f"Deleted {n} samples for {L}. ENTER to retrain.", WARN)

    def dev_set_reference(self, restore_default=False):
        L = self.dev_letter
        if L == config.NONE_LABEL:
            self.dev_status = ("NONE has no reference hand", MUTED)
            return
        if restore_default:
            feats = canonical_features(L)
            msg = f"{L} reference restored to the built-in shape"
        else:
            samples, _ = db.load_samples(self.conn, L)
            if len(samples) < MIN_SAMPLES_FOR_REFERENCE:
                self.dev_status = (f"Record {L} first (need {MIN_SAMPLES_FOR_REFERENCE}+ samples)", WARN)
                return
            mean = np.mean(np.asarray(samples, dtype=np.float32), axis=0)
            feats = normalize_landmarks(mean.reshape(21, 3), "Right")
            msg = f"{L} reference set to the average of your {len(samples)} samples"
        db.set_reference(self.conn, L, feats)
        self.signs = db.load_signs(self.conn)
        self.dev_status = (msg, GOOD)

    def dev_retrain(self):
        if self.training:
            return
        self.training = True
        self.train_result = None
        self.dev_status = ("Retraining in the background (~20 s); keep playing...", ACCENT)

        def work():
            proc = subprocess.run([sys.executable, str(config.ROOT / "train_model.py")],
                                  capture_output=True, text=True)
            lines = [ln.strip() for ln in proc.stdout.splitlines()]
            keep = [ln for ln in lines if "held-out accuracy" in ln or "accepted correctly" in ln]
            summary = " | ".join(keep) or (proc.stderr.strip().splitlines() or ["failed"])[-1]
            self.train_result = (proc.returncode == 0, summary)

        threading.Thread(target=work, daemon=True).start()

    def dev_poll(self):
        """Called every frame: pick up finished recordings and trainings."""
        if self.worker:
            while not self.worker.dev_events.empty():
                label, feats = self.worker.dev_events.get_nowait()
                self.dev_save_recording(label, feats)
        if self.training and self.train_result is not None:
            ok, summary = self.train_result
            self.training = False
            if ok:
                self.worker.classifier = SignClassifier()    # hot-swap the new model
                self.dev_status = (f"New model loaded. {summary}", GOOD)
            else:
                self.dev_status = (f"Training failed: {summary}", BAD)

    # ---- prompt flow
    def next_prompt(self):
        if self.dev:
            L = self.dev_letter
            seq = [] if L == config.NONE_LABEL else [L]
            self.prompt = db.Prompt(-1, L, "alphabet", 0, seq)
            self.step, self.hold, self.cooldown_until = 0, 0.0, 0.0
            self.letter_started = time.perf_counter()
            self.word_done_at, self.last_t = None, None
            return
        exclude = self.prompt.prompt_id if self.prompt else None
        self.prompt = db.random_prompt(self.conn, self.difficulty, self.mode, exclude)
        self.step = 0
        self.hold = 0.0
        self.cooldown_until = 0.0
        self.letter_started = time.perf_counter()
        self.word_done_at = None
        self.last_t = None

    @property
    def target(self):
        if self.prompt and self.step < len(self.prompt.sequence):
            return self.prompt.sequence[self.step]
        return None

    def complete_letter(self, now):
        if self.dev:   # test loop: no scoring, same letter comes back
            self.step += 1
            self.hold = 0.0
            self.word_done_at = now
            self.flash = (f"{self.dev_letter} recognised", GOOD, now + 1.0)
            return
        elapsed = now - self.letter_started
        self.score += config.POINTS_PER_LETTER + max(0, int(5 - elapsed))
        self.letters_done += 1
        self.step += 1
        self.hold = 0.0
        self.cooldown_until = now + config.COOLDOWN_SECONDS
        self.letter_started = now
        if self.step >= len(self.prompt.sequence):
            if self.prompt.prompt_type == "word":
                self.score += config.WORD_BONUS_PER_LETTER * len(self.prompt.sequence)
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            self.word_done_at = now
            self.flash = ("Nice!" if self.prompt.prompt_type == "alphabet" else "Word complete!",
                          GOOD, now + 1.2)

    def skip(self):
        if self.dev:
            return
        self.streak = 0
        self.flash = ("Skipped", WARN, time.perf_counter() + 0.8)
        self.next_prompt()

    # ---- per-frame update from the latest vision snapshot
    def update(self, snap, events, now):
        if self.word_done_at is not None:
            if now - self.word_done_at > 1.2:
                self.next_prompt()
            return
        target = self.target
        if target is None or snap is None:
            return
        sign = self.signs.get(target)
        if sign and sign.motion_type == "dynamic":
            for ev in events:
                if ev.letter == target and now >= self.cooldown_until:
                    self.flash = (f"{ev.letter} motion recognised ({ev.score:.2f})", GOOD, now + 0.9)
                    self.complete_letter(now)
                    return
            return
        if self.last_t == snap["t"]:
            return                              # no new camera frame yet
        dt = 0.0 if self.last_t is None else min(snap["t"] - self.last_t, 0.1)
        self.last_t = snap["t"]
        pred = snap["pred"]
        valid = pred is not None and pred.label == target and now >= self.cooldown_until
        self.hold = self.hold + dt if valid else 0.0   # break or wrong sign -> reset
        if self.hold >= config.HOLD_SECONDS:
            self.complete_letter(now)

    # ---- rendering
    def draw(self, surf, fonts, snap, now):
        surf.fill(BG)
        self.draw_top(surf, fonts)
        self.draw_camera(surf, fonts, snap)
        self.draw_status(surf, fonts, snap)
        self.draw_panel(surf, fonts, snap, now)
        if self.dev:
            self.draw_dev_overlay(surf, fonts, snap)
        if self.flash and now < self.flash[2]:
            msg, color, _ = self.flash
            tw, th = fonts.l.size(msg)
            box = pygame.Rect(0, 0, int(tw) + 36, int(th) + 16)
            box.center = (CAM_RECT.centerx, CAM_RECT.top + 44)
            card(surf, box, (10, 12, 20), 12)
            text(surf, fonts.l, msg, box.center, color, "center")

    def draw_dev_overlay(self, surf, fonts, snap):
        # Sample coverage strip across the top of the camera view.
        n = len(DEV_LETTERS)
        cw = CAM_RECT.width / n
        need = config.DEV_SAMPLES_PER_LETTER
        for i, L in enumerate(DEV_LETTERS):
            r = pygame.Rect(int(CAM_RECT.x + i * cw), CAM_RECT.y, int(cw) - 1, 34)
            c = self.dev_counts.get(L, 0)
            dynamic = L != config.NONE_LABEL and self.signs[L].motion_type == "dynamic"
            color = (45, 50, 66) if dynamic else BAD if c == 0 else WARN if c < need else GOOD
            if L == self.dev_letter:
                gd.rect(surf, TEXT, r.inflate(2, 2), 2)
            gd.rect(surf, color, r.inflate(-4, -4), border_radius=4)
            text(surf, fonts.s, "--" if L == config.NONE_LABEL else L, r.center, (10, 12, 20), "center")
        # Recording progress.
        rec = snap.get("rec") if snap else None
        if rec:
            label, got, target = rec
            bar = pygame.Rect(CAM_RECT.x, CAM_RECT.bottom - 34, CAM_RECT.width, 34)
            gd.rect(surf, (40, 10, 14), bar)
            fill = bar.copy()
            fill.width = int(bar.width * got / max(target, 1))
            gd.rect(surf, BAD, fill)
            msg = f"REC {label}  {got}/{target}" + ("" if snap["hand"] is not None else "  (no hand - paused)")
            text(surf, fonts.mb, msg, bar.center, TEXT, "center")

    def draw_dev_panel(self, surf, fonts, rect, now):
        card(surf, rect, (22, 34, 48))
        gd.rect(surf, ACCENT, rect, 2, border_radius=14)
        L = self.dev_letter
        x, y = rect.x + 14, rect.y + 10
        text(surf, fonts.mb, f"DEV  <  {L}  >", (x, y), ACCENT)
        text(surf, fonts.s, f"your samples: {self.dev_counts.get(L, 0)}", (rect.right - 14, y + 4),
             TEXT, "topright")
        keys = ["R record   DEL clear   arrows: letter",
                "F set reference   Shift+F default ref",
                "ENTER retrain" + ("  (training...)" if self.training else "") + "   F12 exit"]
        for i, k in enumerate(keys):
            text(surf, fonts.s, k, (x, y + 34 + i * 21), MUTED)
        msg, color = self.dev_status
        for i, line in enumerate(wrap_lines(fonts.s, msg, rect.width - 28)[:2]):
            text(surf, fonts.s, line, (x, y + 102 + i * 20), color)

    def draw_top(self, surf, fonts):
        text(surf, fonts.l, "ASL Fingerspelling", (22, 22), TEXT)
        text(surf, fonts.s, "hold each sign steadily to fill the ring", (24, 64), MUTED)
        stats = [("SCORE", self.score, ACCENT), ("STREAK", self.streak, WARN),
                 ("BEST", self.best_streak, GOOD), ("LETTERS", self.letters_done, TEXT)]
        x = 470
        for label, val, color in stats:
            r = pygame.Rect(x, 16, 190 if label == "SCORE" else 130, 66)
            card(surf, r)
            text(surf, fonts.s, label, (r.x + 14, r.y + 8), MUTED)
            text(surf, fonts.l, val, (r.x + 14, r.y + 26), color)
            x = r.right + 10

    def draw_camera(self, surf, fonts, snap):
        card(surf, CAM_RECT.inflate(8, 8), CARD, 10)
        if snap is None:
            text(surf, fonts.m, "Starting camera...", CAM_RECT.center, MUTED, "center")
            return
        frame = snap["frame"]
        img = pygame.image.frombuffer(frame.tobytes(), (frame.shape[1], frame.shape[0]), "RGB")
        surf.blit(img, srect(CAM_RECT).topleft)
        text(surf, fonts.s, f"{snap['fps']:.0f} fps", (CAM_RECT.right - 12, CAM_RECT.bottom - 10),
             MUTED, "bottomright")
        hand = snap["hand"]
        if hand is None:
            if not snap.get("rec"):   # the recording bar already says "no hand"
                text(surf, fonts.m, "Show one hand to the camera",
                     (CAM_RECT.centerx, CAM_RECT.bottom - 40), WARN, "center")
        else:
            text(surf, fonts.s, f"{hand.handedness} hand  (I = swap if wrong)",
                 (CAM_RECT.left + 12, CAM_RECT.bottom - 10), TEXT, "bottomleft")

    def draw_status(self, surf, fonts, snap):
        r = pygame.Rect(20, 592, CAM_RECT.width, 108)
        card(surf, r)
        pred = snap["pred"] if snap else None
        if pred is None:
            label, color, reason = "No hand", MUTED, "waiting for a hand"
        elif pred.label:
            label, color, reason = pred.label, GOOD, "accepted"
        else:
            label, color, reason = "Invalid / Unrecognized Sign", BAD, pred.reason
        text(surf, fonts.s, "DETECTED", (r.x + 18, r.y + 12), MUTED)
        text(surf, fonts.l if pred and pred.label else fonts.mb, label, (r.x + 18, r.y + 34), color)
        text(surf, fonts.s, reason, (r.x + 18, r.y + 78), MUTED)

        bx = r.x + 470
        conf = pred.confidence if pred else 0.0
        margin = pred.margin if pred else 0.0
        need = config.CONFIDENCE_THRESHOLD
        if pred and pred.top_label in self.signs:
            need = max(need, self.signs[pred.top_label].min_confidence)
        for i, (name, val, thr) in enumerate([("confidence", conf, need),
                                              ("margin", margin, config.MARGIN_THRESHOLD)]):
            y = r.y + 18 + i * 44
            guess = f" ({pred.top_label})" if (pred and i == 0) else ""
            text(surf, fonts.s, f"{name}{guess}  {val:.2f}", (bx, y), MUTED)
            bar = pygame.Rect(bx, y + 27, 350, 10)
            gd.rect(surf, (50, 58, 80), bar, border_radius=5)
            fill = bar.copy()
            fill.width = int(bar.width * max(0.0, min(1.0, val)))
            gd.rect(surf, GOOD if val >= thr else BAD, fill, border_radius=5)
            tx = bar.x + int(bar.width * thr)
            gd.line(surf, TEXT, (tx, bar.y - 3), (tx, bar.bottom + 3), 2)
        if (self.debug or self.dev) and pred:
            dbg = "  ".join(f"{k}:{v:.2f}" for k, v in pred.top3)
            dyn = "  ".join(f"{k}~{v:.2f}" for k, v in (snap.get("dyn") or {}).items())
            text(surf, fonts.s, f"{dbg}   {dyn}", (r.right - 12, r.y - 6), WARN, "bottomright")

    def draw_panel(self, surf, fonts, snap, now):
        px, pw = PANEL_X, W - PANEL_X - 20
        # Prompt word
        top = pygame.Rect(px, 96, pw, 120)
        card(surf, top)
        kind = "LETTER" if self.prompt.prompt_type == "alphabet" else "WORD"
        header = f"{kind}  -  difficulty {self.prompt.difficulty}"
        if self.dev:
            header = "DEV TEST  -  hold it to check the model"
        text(surf, fonts.s, header, (top.x + 16, top.y + 10), ACCENT if self.dev else MUTED)
        seq = self.prompt.sequence or [self.prompt.prompt_text]
        size = fonts.xl if len(seq) <= 6 else fonts.l
        widths = [size.size(c)[0] + 10 for c in seq]
        x = top.centerx - sum(widths) // 2
        for i, (c, w_) in enumerate(zip(seq, widths)):
            if i < self.step:
                color = GOOD
            elif i == self.step:
                color = ACCENT
                hi = pygame.Rect(x - 2, top.y + 40, w_ - 6, 70)
                card(surf, hi, CARD_HI, 10)
                gd.line(surf, ACCENT, (hi.x + 6, hi.bottom - 6), (hi.right - 6, hi.bottom - 6), 3)
            else:
                color = MUTED
            text(surf, size, c, (x + w_ // 2 - 5, top.y + 75), color, "center")
            x += w_

        # Target + progress ring
        mid = pygame.Rect(px, 228, pw, 230)
        card(surf, mid)
        target = self.target
        cx, cy = mid.x + 110, mid.centery
        if target:
            sign = self.signs[target]
            if sign.motion_type == "dynamic":
                state, arm = (snap or {}).get("dyn_state", {}).get(target, ("idle", 0.0))
                shape = "point your index finger" if target == "Z" else "raise your pinky"
                if state == "drawing":
                    # ring = how close the stroke is to the template
                    score = (snap or {}).get("dyn", {}).get(target, 0.0)
                    ring(surf, (cx, cy), 85, min(score / config.DYNAMIC_MATCH_THRESHOLD, 1.0), WARN)
                    msg, color = f"now draw the {target}!", WARN
                elif state == "arming":
                    ring(surf, (cx, cy), 85, arm, ACCENT)          # ring = hold-still progress
                    msg, color = "hold still...", ACCENT
                else:
                    ring(surf, (cx, cy), 85, 0.0, ACCENT)
                    msg, color = f"{shape} & hold still", MUTED
                text(surf, fonts.s, msg, (cx, mid.bottom - 14), color, "midbottom")
                text(surf, fonts.s, "backwards? press V", (cx, mid.y + 6), MUTED, "midtop")
            else:
                frac = self.hold / config.HOLD_SECONDS
                ring(surf, (cx, cy), 85, frac, GOOD if frac > 0 else ACCENT)
                if now < self.cooldown_until:
                    text(surf, fonts.s, "get ready...", (cx, mid.bottom - 14), MUTED, "midbottom")
            text(surf, fonts.huge, target, (cx, cy + 4), TEXT, "center")
            # Reference hand from DB canonical landmarks + live hand overlay
            ref = pygame.Rect(mid.x + 220, mid.y + 12, mid.width - 232, mid.height - 24)
            gd.rect(surf, (20, 24, 36), ref, border_radius=10)
            text(surf, fonts.s, "reference", (ref.x + 8, ref.y + 4), MUTED)
            text(surf, fonts.s, "you", (ref.right - 8, ref.y + 4), ACCENT, "topright")
            draw_hand_diagram(surf, ref, sign.canonical_landmarks, (110, 120, 145), 4, 5)
            if snap and snap["hand"] is not None:
                draw_hand_diagram(surf, ref, snap["hand"].features, ACCENT, 2, 3)
        elif self.dev and self.dev_letter == config.NONE_LABEL:
            text(surf, fonts.mb, "NONE (invalid) class", (mid.centerx, mid.y + 60), WARN, "center")
            for i, line in enumerate(wrap_lines(fonts.s, "Record half-open hands, wiggles and "
                                                "transitions between letters so they get rejected.",
                                                mid.width - 40)):
                text(surf, fonts.s, line, (mid.centerx, mid.y + 100 + i * 22), TEXT, "center")
        else:
            text(surf, fonts.xl, "OK!", (mid.centerx, mid.centery), GOOD, "center")

        # Coaching tip (or the developer panel)
        tip_r = pygame.Rect(px, 470, pw, 160)
        if self.dev:
            self.draw_dev_panel(surf, fonts, tip_r, now)
            text(surf, fonts.s, "DEVELOPER MODE  (scores paused)", (px, 638), ACCENT)
            text(surf, fonts.s, "Recordings are saved in asl_game.db", (px, 662), MUTED)
            text(surf, fonts.s, "H hints  D debug  I swap hand  ESC exit", (px, 686), MUTED)
            return
        struggling = target and (now - self.letter_started) > config.STRUGGLE_SECONDS
        card(surf, tip_r, (44, 38, 20) if struggling else CARD)
        if target and (struggling or self.show_tip_always):
            text(surf, fonts.mb, f"Tip for {target}", (tip_r.x + 16, tip_r.y + 12), WARN)
            for i, line in enumerate(wrap_lines(fonts.s, self.signs[target].coaching_tip, pw - 32)[:5]):
                text(surf, fonts.s, line, (tip_r.x + 16, tip_r.y + 46 + i * 22), TEXT)
        elif target:
            left = max(0.0, config.STRUGGLE_SECONDS - (now - self.letter_started))
            text(surf, fonts.mb, "Coaching", (tip_r.x + 16, tip_r.y + 12), MUTED)
            text(surf, fonts.s, f"A hint appears if you're stuck ({left:.0f}s)", (tip_r.x + 16, tip_r.y + 46), MUTED)
            text(surf, fonts.s, "Press H to always show hints", (tip_r.x + 16, tip_r.y + 70), MUTED)

        diff = {None: "any", 1: "easy", 2: "medium", 3: "hard"}[self.difficulty]
        mode = self.mode or "mixed"
        text(surf, fonts.s, f"level: {diff}  |  mode: {mode}", (px, 638), TEXT)
        text(surf, fonts.s, "SPACE skip   1-3/0 level   M/L/W mode", (px, 662), MUTED)
        text(surf, fonts.s, "H hints  D debug  I swap hand  F11  ESC exit", (px, 686), MUTED)


# --------------------------------------------------------------------------- main
def handle_dev_key(game: Game, k: int, shift: bool, now) -> bool:
    """Developer-mode keys (pygame key codes). Returns True if the key was consumed."""
    recording = bool(game.worker and game.worker._rec_label is not None)
    if k == pygame.K_ESCAPE and recording:
        game.worker.cancel_recording()
        game.dev_status = ("Recording cancelled (nothing saved)", WARN)
        return True
    if recording:
        return True                                  # ignore other keys mid-recording
    if k in (pygame.K_LEFT, pygame.K_RIGHT):
        game.dev_select(-1 if k == pygame.K_LEFT else 1)
    elif k == pygame.K_r:
        game.dev_record()
    elif k in (pygame.K_DELETE, pygame.K_BACKSPACE):
        game.dev_clear(now)
    elif k == pygame.K_f:
        game.dev_set_reference(restore_default=shift)
    elif k in (pygame.K_RETURN, pygame.K_KP_ENTER):
        game.dev_retrain()
    elif k == pygame.K_SPACE:
        pass
    else:
        return False
    return True


def ensure_assets():
    if not config.DB_PATH.exists():
        import init_db
        init_db.create()
    if not config.CLASSIFIER_PATH.exists():
        print("No trained model yet - training the synthetic bootstrap model (~15 s)...")
        subprocess.run([sys.executable, str(config.ROOT / "train_model.py")], check=True)


class LearnSession:
    """Learn mode as an embeddable screen: it owns the Game and the camera thread and
    draws each frame into an offscreen pygame Surface, so any window can host it
    (the pygame window below, or the Sign Off menu's OpenCV window).

        sess = LearnSession(camera_index=0)
        while sess.running:
            surf = sess.frame(time.perf_counter())      # canvas, sc(W) x sc(H)
            ...show it...; sess.key(pygame_key, shift)  # on key presses
        sess.close()
    """

    def __init__(self, camera_index=config.CAMERA_INDEX, difficulty=None, mode="mixed", dev=False):
        if not pygame.font.get_init():
            pygame.font.init()
        args = argparse.Namespace(camera=camera_index, difficulty=difficulty, mode=mode)
        self.game = Game(args)
        self.classifier = SignClassifier()
        min_conf = {k: s.min_confidence for k, s in self.game.signs.items()}
        self.fonts = Fonts()
        self.canvas = pygame.Surface((sc(W), sc(H)))
        self.worker = VisionWorker(camera_index, self.classifier, min_conf)
        self.worker.start()
        self.game.worker = self.worker
        self.running = True
        self._dev_pending = bool(dev)

    def frame(self, now) -> "pygame.Surface":
        g, worker, surf, fonts = self.game, self.worker, self.canvas, self.fonts
        if not worker.ready.is_set():
            surf.fill(BG)
            text(surf, fonts.l, "Starting camera + hand tracker...", (W // 2, H // 2), TEXT, "center")
            text(surf, fonts.s, "ESC to go back", (W // 2, H // 2 + 46), MUTED, "center")
            return surf
        if self._dev_pending:
            self._dev_pending = False
            g.toggle_dev()
        if worker.error:
            surf.fill(BG)
            text(surf, fonts.l, "Camera / tracker error", (W // 2, H // 2 - 40), BAD, "center")
            text(surf, fonts.m, worker.error, (W // 2, H // 2 + 10), TEXT, "center")
            text(surf, fonts.s, "Press ESC to go back. Try --camera 1 if you have several cameras.",
                 (W // 2, H // 2 + 50), MUTED, "center")
            return surf
        events = []
        while not worker.events.empty():
            events.append(worker.events.get_nowait())
        snap = worker.latest()
        g.dev_poll()
        g.update(snap, events, now)
        tgt = g.target
        worker.trail_letter = tgt if tgt in ("J", "Z") else None
        g.draw(surf, fonts, snap, now)
        return surf

    def key(self, k: int, shift: bool = False, now=None) -> None:
        """Handle a key press (pygame key code). ESC sets running = False."""
        g, worker = self.game, self.worker
        now = time.perf_counter() if now is None else now
        if k == pygame.K_F12 and config.DEV_TOOLS_AVAILABLE:
            if worker.ready.is_set():
                g.toggle_dev()
            return
        if g.dev and worker.ready.is_set() and handle_dev_key(g, k, shift, now):
            return
        if k == pygame.K_ESCAPE:
            self.running = False
        elif not worker.ready.is_set():
            return
        elif k == pygame.K_SPACE:
            g.skip()
        elif k in (pygame.K_0, pygame.K_1, pygame.K_2, pygame.K_3):
            g.difficulty = None if k == pygame.K_0 else int(chr(k))
            g.next_prompt()
        elif k in (pygame.K_m, pygame.K_l, pygame.K_w):
            g.mode = {pygame.K_m: None, pygame.K_l: "alphabet", pygame.K_w: "word"}[k]
            g.next_prompt()
        elif k == pygame.K_h:
            g.show_tip_always = not g.show_tip_always
        elif k == pygame.K_d:
            g.debug = not g.debug
        elif k == pygame.K_i:
            # Read per frame by the tracker; takes effect immediately.
            config.SWAP_HANDEDNESS = not config.SWAP_HANDEDNESS
            config.save_user_settings()
            g.flash = ("Left/right hand labels swapped (saved)", WARN, now + 1.2)
        elif k == pygame.K_v:
            # Read every frame by the J/Z recogniser; takes effect immediately.
            config.REVERSE_STROKES = not config.REVERSE_STROKES
            config.save_user_settings()
            worker.dynamic.reset()
            g.flash = ("J/Z drawing direction flipped (saved)", WARN, now + 1.2)

    def close(self) -> None:
        self.running = False
        self.worker.stop()
        self.worker.join(timeout=2)


# cv2.waitKeyEx codes (Windows, then GTK/X11) -> pygame keys, for hosting in OpenCV
_CV_SPECIAL = {
    27: pygame.K_ESCAPE, 13: pygame.K_RETURN, 10: pygame.K_RETURN, 32: pygame.K_SPACE,
    8: pygame.K_BACKSPACE, 9: pygame.K_TAB,
    0x250000: pygame.K_LEFT, 0x260000: pygame.K_UP, 0x270000: pygame.K_RIGHT,
    0x280000: pygame.K_DOWN, 0x2E0000: pygame.K_DELETE, 0x7A0000: pygame.K_F11,
    0x7B0000: pygame.K_F12,
    65361: pygame.K_LEFT, 65362: pygame.K_UP, 65363: pygame.K_RIGHT, 65364: pygame.K_DOWN,
    65535: pygame.K_DELETE, 65480: pygame.K_F11, 65481: pygame.K_F12, 65293: pygame.K_RETURN,
    65307: pygame.K_ESCAPE, 65288: pygame.K_BACKSPACE,
}


def cv_key_to_pygame(key: int):
    """Translate a cv2.waitKeyEx code into (pygame_key, shift), or None if unknown.
    OpenCV reports no modifiers, so an upper-case letter means Shift was held."""
    if key is None or key < 0:
        return None
    if key in _CV_SPECIAL:
        return _CV_SPECIAL[key], False
    if key <= 0xFF:
        ch = chr(key)
        if ch.isalpha():
            return ord(ch.lower()), ch.isupper()
        if 33 <= key < 127:
            return key, False
    return None


def surface_to_bgr(surf) -> np.ndarray:
    """pygame Surface -> contiguous OpenCV BGR image."""
    rgb = pygame.surfarray.pixels3d(surf)            # (w, h, 3) view
    return cv2.cvtColor(np.ascontiguousarray(rgb.transpose(1, 0, 2)), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--difficulty", type=int, choices=[1, 2, 3], default=None)
    ap.add_argument("--mode", choices=["mixed", "alphabet", "word"], default="mixed")
    if config.DEV_TOOLS_AVAILABLE:
        ap.add_argument("--dev", action="store_true", help="start in developer mode (F12 toggles)")
    args = ap.parse_args()

    ensure_assets()
    init_render_scale()                      # before pygame.init: DPI awareness
    pygame.init()
    pygame.display.set_caption("Sign Off - Learn")
    display = pygame.display.set_mode((sc(W), sc(H)), pygame.RESIZABLE)
    fullscreen = False
    session = LearnSession(args.camera, args.difficulty, args.mode, getattr(args, "dev", False))
    clock = pygame.time.Clock()

    while session.running:
        now = time.perf_counter()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                session.running = False
            elif event.type == pygame.VIDEORESIZE and not fullscreen:
                display = pygame.display.set_mode(event.size, pygame.RESIZABLE)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_F11:
                    fullscreen = not fullscreen
                    display = (pygame.display.set_mode((0, 0), pygame.FULLSCREEN) if fullscreen
                               else pygame.display.set_mode((sc(W), sc(H)), pygame.RESIZABLE))
                else:
                    session.key(event.key, bool(event.mod & pygame.KMOD_SHIFT), now)
        screen = session.frame(now)
        dw, dh = display.get_size()
        if (dw, dh) == screen.get_size():
            display.blit(screen, (0, 0))
        else:                                # resized / fullscreen: letterbox-fit
            k = min(dw / screen.get_width(), dh / screen.get_height())
            size = (max(1, int(screen.get_width() * k)), max(1, int(screen.get_height() * k)))
            display.fill(BG)
            display.blit(pygame.transform.smoothscale(screen, size),
                         ((dw - size[0]) // 2, (dh - size[1]) // 2))
        pygame.display.flip()
        clock.tick(60)

    session.close()
    pygame.quit()


if __name__ == "__main__":
    main()
