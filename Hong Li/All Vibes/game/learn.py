"""ASL Fingerspelling Trainer - main game.

    python game/learn.py [--camera 0] [--difficulty 1|2|3] [--mode mixed|alphabet|word]

Keys: SPACE skip prompt | 1/2/3 difficulty, 0 any | M mixed, L letters, W words
      T words as: spell A-Z / make the ASL sign / both
      H always show tip | O hand outline overlay | D debug (top-3 probabilities)
      F11 fullscreen | ESC exit (back to the menu when started from main.py)

Developer mode (F12 or --dev; removed when config.DEV_TOOLS_AVAILABLE = False):
      LEFT/RIGHT pick letter (incl. NONE) or word sign | UP/DOWN letters <-> word signs
      R record samples (a word sign: a 2.5 s clip after a countdown) | DEL twice: clear
      F set reference hand from your samples | Shift+F restore default reference
      ENTER retrain in the background, then hot-load the new model
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # lets `python path/to/file.py` find the project packages

import argparse
import dataclasses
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
from asl.coach import Coach
from asl.handart import render_hand
from asl.dynamic import DynamicRecognizer
from asl.features import HAND_CONNECTIONS
from asl.features import normalize_landmarks
from asl.handmodel import canonical_features
from asl import startasl
from asl.signguide import FreeListener, SignGuide
from asl.twohands import HandPicker
from asl.wordsigns import WORD_SIGNS, PairedWordSigns, WordSignResult, handshape_features, is_word_sign
from asl.tracker import HandTracker, draw_skeleton, open_camera, prepare_frame

COACH_AFTER = 1.5          # seconds into a letter before the coach starts correcting
DEV_LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + [config.NONE_LABEL]
DEV_ITEMS = DEV_LETTERS + [ws.sign_id for ws in WORD_SIGNS]   # letters, NONE, word signs
CLIP_SECONDS = 2.5         # length of one word-sign recording
CLIP_LEAD = 1.5            # countdown before it starts
MIN_SAMPLES_FOR_REFERENCE = 10

W, H = 1280, 720
CAM_RECT = pygame.Rect(20, 96, 854, 480)
PANEL_X = 896
TIP_RECT = pygame.Rect(PANEL_X, 470, W - PANEL_X - 20, 160)
# The Start ASL video opens over the panels above the Tip card (never over the camera): its tile is
# at the bottom of the Tip card, so the video stays clear of the tile you are hovering.
VIDEO_AREA = pygame.Rect(PANEL_X, 96, TIP_RECT.w, TIP_RECT.y - 96 - 8)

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

    @staticmethod
    def polygon(surf, color, points, width=0):
        pygame.draw.polygon(surf, color, [spt(p) for p in points], max(1, sc(width)) if width else 0)


def init_render_scale() -> float:
    """Make the process DPI-aware (Windows) and pick the render scale. Call before
    pygame.init / creating the window."""
    global S
    try:
        from ui import toolkit as ui_toolkit
        S = ui_toolkit.enable_hidpi((W, H))
    except Exception as exc:  # noqa: BLE001 - fall back to 1:1
        config.log_error("display scale", exc)
        S = 1.0
    return S


# Colours follow a ui_toolkit theme (RGB here, for pygame); set_theme() swaps them all.
# These are the FESTIVAL values, used until set_theme runs.
BG = (246, 203, 63)
CARD = (255, 248, 231)
CARD_HI = (255, 237, 184)
TEXT = (30, 42, 90)
MUTED = (94, 100, 137)
ACCENT = (45, 78, 181)
PINK = (230, 77, 141)
SKY = (127, 167, 238)
GOOD = (46, 159, 94)
BAD = (226, 69, 59)
WARN = (238, 131, 32)
INK = (30, 42, 90)
ON_INK = (255, 248, 231)
TRACK = (222, 210, 176)
PAPER = (255, 255, 255)    # the white "how it looks" card
STUCK = (255, 226, 170)    # the tip card when you've been on one letter a while
THEME = "FESTIVAL"
_BG_CACHE: dict = {}


def set_theme(name=None) -> str:
    """Use ui_toolkit theme ``name`` (default: the one saved in Settings) for everything Learn draws."""
    global THEME
    from ui import toolkit as ui
    th = ui.get_theme(name or config.THEME)
    if not th.light:                     # Learn is drawn in the light "sticker" style only
        th = ui.get_theme("FESTIVAL")
    rgb = lambda c: tuple(int(v) for v in ui.parse_color(c)[::-1])   # noqa: E731
    globals().update(
        BG=rgb(th.bg), CARD=rgb(th.panel), CARD_HI=rgb(th.panel_hi), TEXT=rgb(th.text), MUTED=rgb(th.muted),
        ACCENT=rgb(th.accent), PINK=rgb(th.accent2), SKY=rgb(th.soft_color), GOOD=rgb(th.good),
        BAD=rgb(th.bad), WARN=rgb(th.warn), INK=rgb(th.ink), ON_INK=rgb(th.on_ink),
        TRACK=rgb(th.track_color), STUCK=rgb(ui.mix(th.panel, th.warn, 0.3)),
        PAPER=rgb(ui.mix(th.panel, "#FFFFFF", 0.7)))
    THEME = th.name
    return THEME


def fill_bg(surf):
    """Paint the festival background (cached per size)."""
    size = (*surf.get_size(), THEME)
    img = _BG_CACHE.get(size)
    if img is None:
        try:
            from ui import toolkit as ui_toolkit
            bgr = ui_toolkit.festival_background(size[0], size[1], THEME, bunting=False, confetti=0.7)
            rgb = np.ascontiguousarray(bgr[:, :, ::-1])
            img = pygame.image.frombuffer(rgb.tobytes(), size[:2], "RGB").copy()
        except Exception as exc:  # noqa: BLE001 - plain colour if the toolkit is unavailable
            config.log_error("background", exc)
            img = pygame.Surface(size[:2])
            img.fill(BG)
        _BG_CACHE[size] = img
    surf.blit(img, (0, 0))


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
        try:
            conn = db.connect()
            clips = db.load_clips(conn)
            conn.close()
        except Exception as exc:  # noqa: BLE001 - the built-in templates still work
            config.log_error("your sign recordings", exc)
            clips = {}
        self.words = PairedWordSigns(clips)   # word signs from both hands
        self.picker = HandPicker()          # which hand is signing (asl/twohands.py)
        self.sign_target = None    # set by the game when the target is a word sign
        self.sign_extra = ()       # more word signs to listen for at the same time (any one finishes the
                                   # turn, e.g. the Digital Friend asking "GOOD or BAD?"); no guide is drawn
        self._extra_guides: dict = {}
        self.sign_quiet = False    # True: the sign is only a shortcut (spell or sign) -
                                   # watch for it but don't draw the "put your hand here" ring
        self.sign_refs: dict = {}  # sign_id -> reference start hand (from the DB)
        self.sign_all = False      # debug: score every word sign each frame
        self.sign_free = False     # free signing (Digital Friend): listen for every word sign + the erase sign
        self.free_signs: tuple = ()  # the sign ids free signing listens for
        self.free_spelling = False  # free signing: you're mid-way through a spelled word (small signs ignored)
        self._free = None          # asl.signguide.FreeListener while free signing
        self.guide = None          # asl.signguide.SignGuide for the current word sign
        self.face_tracker = None   # started the first time a word sign is the target
        self.face_error = None
        self.face = None
        self._face_tick = 0
        self._clip = None          # word-sign recording in progress (dev mode)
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
        self._clip = None

    def start_clip(self, label: str, seconds=CLIP_SECONDS, lead=CLIP_LEAD) -> None:
        """Record a word sign: a countdown, then ``seconds`` of hand frames."""
        t = time.perf_counter()
        self._clip = {"label": label, "start": t + lead, "end": t + lead + seconds, "frames": []}

    def reload_clips(self, clips: dict) -> None:
        self.words.set_clips(clips)

    @property
    def recording(self) -> bool:
        return self._rec_label is not None or self._clip is not None

    def run(self):
        try:
            tracker = HandTracker(num_hands=2 if config.TWO_HANDS else 1)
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
        if self.face_tracker is not None:
            self.face_tracker.close()

    def _process(self, tracker, frame, now, t0, fps):
        frame = prepare_frame(frame)                # config.FLIP_CAMERA
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands = tracker.process(rgb, int((now - t0) * 1000))
        picked = self.picker.pick(hands, now)
        pred, hand, other, dyn_scores = None, picked.hand, picked.other, {}
        if picked.switched:                 # you swapped hands: the old other hand now signs
            self.classifier.reset()
            self.dynamic.reset()
            self.words.swap()
        if hand is not None:
            pred = self.classifier.predict(hand.features, self.min_conf)
            if picked.overlap:              # one hand in front of the other: no letters from this frame
                self.classifier.reset()
                pred = dataclasses.replace(pred, label=None,
                                           reason="hands overlap - keep your other hand away")
            self.dynamic.update(hand.raw, hand.features, hand.handedness, t=now,
                                pixels=hand.pixels)
            dyn_scores = self.dynamic.scores()
            event = self.dynamic.detect()
            if event:
                self.events.put(event)
            frame_rec = self.words.update(hand.raw, hand.features, hand.handedness, t=now,
                                          frame_h=rgb.shape[0], pixels=hand.pixels, other_hand=other)
            tgt = self.sign_target
            if tgt and self._clip is None:
                ev = self._match_whole(tgt)
                if ev:
                    self.events.put(ev)
                    if self.guide is not None:
                        self.guide.reset()
            for extra in self.sign_extra:
                if self._clip is None:
                    ev = self._match_whole(extra)
                    if ev:
                        self.events.put(ev)
            clip = self._clip
            if clip is not None and clip["start"] <= now <= clip["end"]:
                clip["frames"].append(frame_rec)
            label = self._rec_label
            if label is not None:
                self._rec_buf.append(hand.features.copy())
                if len(self._rec_buf) >= self._rec_target:
                    self.dev_events.put(("samples", label, self._rec_buf))
                    self._rec_label = None
            color = (60, 220, 130) if pred.label else (0, 200, 255)
            if self.recording:
                color = (255, 70, 70)
            if other is not None:           # the other hand: drawn grey, not read for letters
                draw_skeleton(rgb, other.pixels, color=(150, 150, 160), joint_color=(200, 200, 205))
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
            self.words.mark_gap(now)
        if not self.sign_free:
            self._free = None
        free_state = self._free_step(rgb, hand, now, t0, pred) if self.sign_free else None
        guide_state = None if self.sign_free else self._guide_step(rgb, hand, now, t0)
        clip = self._clip
        if clip is not None and now > clip["end"]:
            self.dev_events.put(("clip", clip["label"], clip["frames"]))
            self._clip = None
        dyn_state = {k: self.dynamic.state(k) for k in ("J", "Z")}
        tgt = self.sign_target
        sign_score = self.words.last_score[1] if self.words.last_score[0] == tgt else 0.0
        if not self.words.frames:
            sign_score = 0.0
        if guide_state is not None:      # ring: the guided progress (or the whole-movement match)
            from asl.wordsigns import MATCH_THRESHOLD
            need = MATCH_THRESHOLD if self.words.has_yours(tgt) else self.whole_need(tgt)
            sign_score = max(guide_state["progress"], min(1.0, sign_score / need) if sign_score > 0.45 else 0.0)
        sign_all = self.words.scores() if self.sign_all and hands else {}
        view = cv2.resize(rgb, srect(CAM_RECT).size, interpolation=cv2.INTER_AREA)
        with self.lock:
            rec = None
            if self._rec_label is not None:
                rec = (self._rec_label, len(self._rec_buf), self._rec_target)
            clip = self._clip
            if clip is not None:      # (label, done, total, seconds until it starts)
                total = clip["end"] - clip["start"]
                rec = (clip["label"], max(0.0, min(total, now - clip["start"])), total,
                       max(0.0, clip["start"] - now))
            self.snapshot = {"t": now, "frame": view, "frame_size": (rgb.shape[1], rgb.shape[0]),
                             "hand": hand, "other": other, "overlap": picked.overlap, "pred": pred,
                             "dyn": dyn_scores, "dyn_state": dyn_state, "fps": fps, "rec": rec,
                             "sign_score": sign_score, "sign_all": sign_all, "guide": guide_state,
                             "free": free_state}

    WHOLE_MATCH = 0.62         # at least this whole-movement score counts a sign (see _match_whole)

    @classmethod
    def whole_need(cls, sign_id) -> float:
        """Score the whole movement needs: the sign's trained threshold (asl/word_templates.npz), and
        never below WHOLE_MATCH - the training never saw everyday movements like scratching your head."""
        from asl.wordsigns import threshold_for
        return max(cls.WHOLE_MATCH, threshold_for(sign_id))

    def _match_whole(self, sign_id):
        """The whole movement matched against the sign: your recordings if you made any, else the
        built-in and trained templates (strictly: whole_need). A second way to finish a sign besides the guided
        tracker, which wants shape, then place, then movement in order - forgiving when, say, the
        start was a little off or the face wasn't found."""
        if self.words.has_yours(sign_id):
            ev = self.words.detect(sign_id, source="yours")
            if ev:
                return ev
        return self.words.detect(sign_id, self.whole_need(sign_id))

    def _free_step(self, rgb, hand, now, t0, pred=None):
        """Free signing: every word sign at once (asl.signguide.FreeListener) + the erase sign."""
        ids = tuple(self.free_signs)
        if self._free is None or self._free.ids != ids:
            self._free = FreeListener(ids, self.sign_refs, scorer=self.words.scores)
        self._free.spelling = self.free_spelling
        self._track_face(rgb, now, t0)
        mirror = DynamicRecognizer._signer_mirror(hand.handedness) if hand is not None else False
        for ev in self._free.update(hand, self.face, now, mirror, letter=pred.label if pred else None):
            self.events.put(ev)
            self.words.reset()
        best, p = self._free.best
        return {"best": best, "progress": p, "moving": self._free.moving, "pending": self._free.pending,
                "undo": self._free.undo.progress if self._free.undo.active else 0.0}

    def _track_face(self, rgb, now, t0):
        if self.face_tracker is None and self.face_error is None:
            try:
                from asl.face import FaceTracker
                self.face_tracker = FaceTracker()
            except Exception as exc:  # noqa: BLE001 - no face model: places aren't checked
                self.face_error = str(exc)
                print("Face tracking unavailable (sign places won't be checked):", exc,
                      file=sys.stderr)
        if self.face_tracker is not None:
            self._face_tick += 1
            if self._face_tick % 2 == 0 or self.face is None:   # faces move slowly
                self.face = self.face_tracker.process(rgb, int((now - t0) * 1000), now)

    def _guide_step(self, rgb, hand, now, t0):
        """Word signs: face + guided shape/place/movement tracking, drawn on the frame."""
        tgt = self.sign_target
        if not tgt or self._clip is not None:
            self.guide = None
            return None
        if self.guide is None or self.guide.sign_id != tgt:
            self.guide = SignGuide(tgt, self.sign_refs.get(tgt))
        self._track_face(rgb, now, t0)
        mirror = DynamicRecognizer._signer_mirror(hand.handedness) if hand is not None else False
        st = self.guide.update(hand, self.face, now, mirror)
        for extra in self.sign_extra:             # the other answers on offer: tracked, never drawn
            g = self._extra_guides.get(extra)
            if g is None:
                g = self._extra_guides[extra] = SignGuide(extra, self.sign_refs.get(extra))
            if g.update(hand, self.face, now, mirror).stage == "done":
                self.events.put(WordSignResult(extra, 1.0))
                g.reset()
                self.words.reset()
        for gone in [k for k in self._extra_guides if k not in self.sign_extra]:
            del self._extra_guides[gone]
        if st.stage == "done":
            self.events.put(WordSignResult(tgt, 1.0))
            self.guide.reset()
            self.words.reset()
        if not (self.sign_quiet and st.stage == "shape" and not st.shape_ok):
            self._draw_guide(rgb, st)          # a shortcut sign: the ring shows once your hand is in shape
        return {"stage": st.stage, "progress": st.progress, "hint": st.hint,
                "shape_ok": st.shape_ok, "place_ok": st.place_ok,
                "face": self.face is not None, "needs_face": self.guide.place is not None}

    @staticmethod
    def _draw_guide(rgb, st):
        if st.stage == "shape" and st.aim is not None:
            c = (60, 220, 130) if st.place_ok else (255, 196, 60)
            cx, cy = int(st.aim[0]), int(st.aim[1])
            r = max(12, int(st.aim_radius))
            for a in range(0, 360, 30):               # dashed ring: "put your hand here"
                cv2.ellipse(rgb, (cx, cy), (r, r), 0, a, a + 18, c, 4, cv2.LINE_AA)
        if st.stage == "move" and len(st.trail) > 1:
            pts = np.array(st.trail, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(rgb, [pts], False, (230, 77, 141), 6, cv2.LINE_AA)
            cv2.circle(rgb, tuple(int(v) for v in st.trail[-1]), 10, (230, 77, 141), -1, cv2.LINE_AA)

    def latest(self):
        with self.lock:
            return self.snapshot

    def stop(self):
        self.running = False


# --------------------------------------------------------------------------- drawing helpers
class SFont:
    """A font rendered at S x its logical size; size() reports logical units.
    ``weight`` picks the same TrueType file as ui_toolkit (regular / semibold /
    bold / display); falls back to a system font."""

    def __init__(self, name, size, bold=False, weight=None):
        path, k = None, 1.0
        try:
            from ui import toolkit as ui_toolkit
            path = ui_toolkit.font_path(weight or ("bold" if bold else "regular"))
            k = ui_toolkit.font_scale(weight or ("bold" if bold else "regular"))
        except Exception as exc:  # noqa: BLE001 - the font's size tweak is optional
            config.log_error("font", exc)
        px = max(1, round(size * S * k))
        self.f = pygame.font.Font(path, px) if path else pygame.font.SysFont(name, px, bold=bold)

    def render(self, s, aa, color):
        return self.f.render(s, aa, color)

    def size(self, s):
        w, h = self.f.size(s)
        return w / S, h / S


class Fonts:
    def __init__(self):
        name = "segoeui,helveticaneue,arial"
        self.xs = SFont(name, 15)
        self.xsb = SFont(name, 15, weight="semibold")
        self.s = SFont(name, 18)
        self.sb = SFont(name, 18, weight="semibold")
        self.m = SFont(name, 24)
        self.mb = SFont(name, 24, bold=True, weight="semibold")
        self.l = SFont(name, 34, bold=True, weight="display")
        self.xl = SFont(name, 56, bold=True, weight="display")
        self.huge = SFont(name, 96, bold=True, weight="display")


def text(surf, font, s, pos, color=None, anchor="topleft"):
    """Draw text anchored at a logical position; returns its logical rect."""
    color = TEXT if color is None else color
    img = font.render(str(s), True, color)
    prect = img.get_rect(**{anchor: (round(pos[0] * S), round(pos[1] * S))})
    surf.blit(img, prect)
    return pygame.Rect(round(prect.x / S), round(prect.y / S),
                       round(prect.w / S), round(prect.h / S))


def card(surf, rect, color=None, radius=14, depth=4, outline=2):
    """Sticker card: hard ink shadow, flat fill, ink outline."""
    color = CARD if color is None else color
    rect = pygame.Rect(rect)
    if depth:
        gd.rect(surf, INK, rect.move(0, depth), border_radius=radius)
    gd.rect(surf, color, rect, border_radius=radius)
    if outline:
        gd.rect(surf, INK, rect, outline, border_radius=radius)


def pill_text(surf, font, s, pos, color=None, anchor="topleft", bg=None):
    """Text on a small ink pill - readable on top of the camera image."""
    color, bg = (ON_INK if color is None else color), (INK if bg is None else bg)
    w, h = font.size(str(s))
    box = pygame.Rect(0, 0, int(w) + 20, int(h) + 6)
    setattr(box, anchor, pos)
    gd.rect(surf, bg, box, border_radius=box.height // 2)
    text(surf, font, s, box.center, color, "center")
    return box


def ring(surf, center, radius, frac, color, width=12, bg=None):
    bg = TRACK if bg is None else bg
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


def chip(surf, font, s, pos, bg, fg, pad=10):
    """A small rounded label (pos = top-left); returns its rect."""
    w, h = font.size(str(s))
    box = pygame.Rect(pos[0], pos[1], int(w) + 2 * pad, int(h) + 6)
    gd.rect(surf, bg, box, border_radius=box.height // 2)
    text(surf, font, s, box.center, fg, "center")
    return box


def keycap(surf, font, key, pos, bg=None, fg=None):
    """A keyboard key drawn as a small raised cap; returns its rect (pos = top-left)."""
    bg, fg = (CARD if bg is None else bg), (TEXT if fg is None else fg)
    w, h = font.size(key)
    box = pygame.Rect(pos[0], pos[1], max(int(w) + 12, int(h) + 4), int(h) + 4)
    gd.rect(surf, INK, box.move(0, 2), border_radius=6)
    gd.rect(surf, bg, box, border_radius=6)
    gd.rect(surf, INK, box, 2, border_radius=6)
    text(surf, font, key, box.center, fg, "center")
    return box


def tip_steps(tip: str, most=3) -> list:
    """A sign's description split into short steps ("C hand, then squeeze..." -> two steps)."""
    import re
    parts = [p.strip(" .;,") for p in re.split(r"(?<=[.;!])\s+|,?\s+(?:and\s+)?then\s+", tip or "")]
    parts = [p[0].upper() + p[1:] for p in parts if p]
    if len(parts) > most:
        parts = parts[:most - 1] + ["; ".join(parts[most - 1:])]
    return parts


PLACE_WORDS = {"forehead": "at your forehead", "face": "in front of your face",
               "chin": "at your chin / mouth", "chest": "on your chest"}
LEVEL_COLORS = {1: GOOD, 2: ACCENT, 3: PINK}
LEVEL_NAMES = {1: "easy", 2: "medium", 3: "hard"}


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


FINGER_COLORS = ((230, 77, 141), (45, 78, 181), (46, 159, 94), (238, 131, 32), (123, 82, 193))
_FINGER_IDX = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
_PALM = (0, 1, 5, 9, 13, 17)


def hand_fit(feats, rect, pad=0.14):
    """Transform (feature xy -> logical px) that centres and fits a hand in rect.
    Apply the same transform to another hand to overlay it on this one."""
    pts = np.asarray(feats, dtype=float).reshape(21, 3)[:, :2]
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 0.6)               # don't over-zoom very flat hands
    s = min(rect.width * (1 - 2 * pad) / span[0], rect.height * (1 - 2 * pad) / span[1])
    mid = (lo + hi) / 2
    cx, cy = rect.center
    return lambda p: (cx + (p[0] - mid[0]) * s, cy + (p[1] - mid[1]) * s), s


def draw_hand_diagram(surf, rect, feats, fit=None, live=False):
    """Reference hand (palm shape + one colour per finger, nearer fingers on top),
    or with live=True a thin overlay of the player's hand. ``fit`` comes from
    hand_fit() so both hands share one placement."""
    if feats is None:
        return
    pts3 = np.asarray(feats, dtype=float).reshape(21, 3)
    f = fit or hand_fit(feats, rect)[0]
    xy = [f(p) for p in pts3[:, :2]]
    old_clip = surf.get_clip()
    surf.set_clip(srect(rect.inflate(-4, -4)))
    if live:
        for a, b in HAND_CONNECTIONS:
            gd.line(surf, INK, xy[a], xy[b], 3)
        for i, p in enumerate(xy):
            gd.circle(surf, INK, p, 5 if i in (4, 8, 12, 16, 20) else 3.5)
            gd.circle(surf, (255, 255, 255), p, 3 if i in (4, 8, 12, 16, 20) else 2)
        surf.set_clip(old_clip)
        return
    # palm
    palm = [spt(xy[i]) for i in _PALM]
    pygame.draw.polygon(surf, CARD_HI, palm)
    pygame.draw.polygon(surf, INK, palm, max(1, sc(2)))
    # fingers, farthest first (MediaPipe z: smaller = nearer the camera)
    order = sorted(range(5), key=lambda k: -float(np.mean(pts3[list(_FINGER_IDX[k]), 2])))
    for k in order:
        chain = _FINGER_IDX[k]
        col = FINGER_COLORS[k]
        for a, b in zip(chain, chain[1:]):
            gd.line(surf, INK, xy[a], xy[b], 11)
        for a in chain:
            gd.circle(surf, INK, xy[a], 5.5)
        for a, b in zip(chain, chain[1:]):
            gd.line(surf, col, xy[a], xy[b], 7)
        for a in chain[:-1]:
            gd.circle(surf, col, xy[a], 3.5)
        gd.circle(surf, INK, xy[chain[-1]], 7)          # fingertip
        gd.circle(surf, col, xy[chain[-1]], 5)
    surf.set_clip(old_clip)


def sign_refs(signs) -> dict:
    """Word sign -> its reference start hand (yours, if you set one with F in dev mode)."""
    return {k: s.canonical_landmarks for k, s in signs.items() if s.motion_type == "sign"}


# --------------------------------------------------------------------------- word picker
class WordPicker:
    """Choose which words Learn asks for (P). Drawn over the camera; click a word or use the
    arrows + SPACE. Nothing picked = every word. Words with no sign are greyed out while words
    are signed (T), since they can only be fingerspelled."""
    COLS = 7

    def __init__(self, rows, picked, style):
        self.items = [(r["prompt_text"], int(r["difficulty"]), bool(r["sign_id"])) for r in rows]
        names = {w for w, _, _ in self.items}
        self.style = style
        self.sel = {w for w in picked if w in names}
        self.cur = 0
        self.hit: list = []                      # (rect, action), filled while drawing

    def usable(self, i) -> bool:
        return self.style == "spell" or self.items[i][2]

    def toggle(self, i):
        if 0 <= i < len(self.items) and self.usable(i):
            self.sel ^= {self.items[i][0]}

    def level(self, d):
        """Pick every word of a level, or unpick them if they're all picked already."""
        words = {w for i, (w, lv, _) in enumerate(self.items) if lv == d and self.usable(i)}
        self.sel = self.sel - words if words <= self.sel else self.sel | words

    def every(self):
        self.sel = {w for i, (w, _, _) in enumerate(self.items) if self.usable(i)}

    def key(self, k):
        """A key press; returns "close" when the picker should close."""
        n = len(self.items)
        moves = {pygame.K_LEFT: -1, pygame.K_RIGHT: 1, pygame.K_UP: -self.COLS, pygame.K_DOWN: self.COLS}
        if k in moves:
            self.cur = min(max(0, self.cur + moves[k]), n - 1)
        elif k == pygame.K_SPACE:
            self.toggle(self.cur)
        elif k == pygame.K_a:
            self.every()
        elif k == pygame.K_n:
            self.sel = set()
        elif k in (pygame.K_1, pygame.K_2, pygame.K_3):
            self.level(int(chr(k)))
        elif k in (pygame.K_p, pygame.K_RETURN, pygame.K_ESCAPE):
            return "close"
        return None

    def _at(self, x, y):
        return next((act for r, act in self.hit if r.collidepoint(x, y)), None)

    def hover(self, x, y):
        act = self._at(x, y)
        if isinstance(act, int):
            self.cur = act

    def click(self, x, y):
        act = self._at(x, y)
        if isinstance(act, int):
            self.cur = act
            self.toggle(act)
        elif act == "all":
            self.every()
        elif act == "none":
            self.sel = set()
        elif isinstance(act, tuple):
            self.level(act[1])
        elif act == "done":
            return "close"
        return None

    def draw(self, surf, fonts):
        area = CAM_RECT
        self.hit = []
        card(surf, area.inflate(8, 8), CARD, 12, depth=6, outline=3)
        x0, y0 = area.x + 18, area.y + 14
        text(surf, fonts.l, "Pick your words", (x0, y0 - 2), ACCENT)
        n = len(self.sel)
        sub = (f"{n} picked - Learn only asks these" if n else
               "Nothing picked - Learn asks every word")
        text(surf, fonts.s, sub, (x0 + 2, y0 + 40), TEXT if n else MUTED)
        # buttons, right-aligned on the title row
        btns = [("easy", ("level", 1), LEVEL_COLORS[1]), ("medium", ("level", 2), LEVEL_COLORS[2]),
                ("hard", ("level", 3), LEVEL_COLORS[3]), ("all", "all", INK), ("none", "none", INK),
                ("Done", "done", PINK)]
        x = area.right - 18
        for label, act, color in reversed(btns):
            w, h = fonts.sb.size(label)
            box = pygame.Rect(0, 0, int(w) + 24, 32)
            box.topright = (x, y0 + 2)
            gd.rect(surf, INK, box.move(0, 3), border_radius=16)
            gd.rect(surf, color, box, border_radius=16)
            text(surf, fonts.sb, label, box.center, ON_INK, "center")
            self.hit.append((box, act))
            x = box.x - (16 if act == "all" else 8)
        # the words
        gap, ch = 7, 28
        cw = (area.width - 36 - gap * (self.COLS - 1)) / self.COLS
        top = area.y + 80
        for i, (word, lv, _) in enumerate(self.items):
            r = pygame.Rect(int(area.x + 18 + (i % self.COLS) * (cw + gap)),
                            int(top + (i // self.COLS) * (ch + gap)), int(cw), ch)
            ok, on = self.usable(i), word in self.sel
            fill = LEVEL_COLORS[lv] if on else (CARD_HI if ok else TRACK)
            fg = ON_INK if on else (TEXT if ok else MUTED)
            gd.rect(surf, fill, r, border_radius=9)
            gd.rect(surf, WARN if i == self.cur else INK, r, 3 if i == self.cur else 1, border_radius=9)
            if on:                                                  # tick
                cx, cy = r.x + 13, r.centery
                gd.line(surf, ON_INK, (cx - 5, cy), (cx - 1, cy + 4), 3)
                gd.line(surf, ON_INK, (cx - 1, cy + 4), (cx + 6, cy - 5), 3)
            else:
                gd.circle(surf, LEVEL_COLORS[lv] if ok else MUTED, (r.x + 13, r.centery), 4)
            font = fonts.xsb if fonts.xsb.size(word)[0] <= r.width - 30 else fonts.xs
            text(surf, font, word, (r.x + 24 + (r.width - 24) // 2, r.centery), fg, "center")
            self.hit.append((r, i))
        tip = "Click words, or arrows + SPACE.  A all, N none, 1-3 a level.  ENTER or P when done."
        if self.style != "spell":
            tip += "  Grey = no sign yet (T to spell)."
        text(surf, fonts.xs, tip, (area.x + 18, area.bottom - 10), MUTED, "bottomleft")


# --------------------------------------------------------------------------- game
class Game:
    def __init__(self, args):
        self.args = args
        self.conn = db.connect()
        self.signs = db.load_signs(self.conn)
        self.difficulty = args.difficulty
        self.mode = None if args.mode == "mixed" else args.mode
        self.style = getattr(args, "style", None) or config.WORD_STYLE   # spell | sign | both
        self.score = 0
        self.streak = 0
        self.best_streak = 0
        self.letters_done = 0
        self.video_ok = startasl.available()   # Start ASL hover pop-up (Windows + Edge)
        self.video_tile = None                 # its tile, layout px (set while drawing)
        self.video_state = "idle"              # idle | loading | playing
        self.video_box = None                  # word sign: where its video plays, layout px (set while drawing)
        self.coach = Coach()
        self.show_overlay = True   # translucent outline of the target hand on the camera
        self._ov = None            # smoothed (wrist x, wrist y, palm length) in logical px
        self._ov_hand = False      # was a hand in view last frame
        self._ov_cache: dict = {}
        self._ov_imgs: dict = {}   # (letter, mirror) -> (RGBA array, wrist), filled in the background
        threading.Thread(target=self._prerender_outlines, daemon=True).start()
        self.coach_hint = None     # live correction from asl.coach ("Curl your ring finger")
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
        self.picked = set(config.LEARN_WORDS)   # words you chose to practise (P); empty = all
        self.picker = None         # WordPicker while it's open
        self.click_zones: list = []   # (rect, pygame key) for the clickable panel footer
        self.next_prompt()

    # ---- word picker
    def open_picker(self):
        self.picker = WordPicker(db.all_words(self.conn), self.picked, self.style)

    def close_picker(self, now=None):
        if self.picker is None:
            return
        new, self.picker = set(self.picker.sel), None
        if new != self.picked:
            self.picked = new
            config.LEARN_WORDS = sorted(new)
            config.save_user_settings()
            now = time.perf_counter() if now is None else now
            self.flash = ((f"Practising {len(new)} word{'s' * (len(new) != 1)}" if new else
                           "Practising every word"), ACCENT, now + 1.4)
            if new and self.mode == "alphabet":
                self.mode = "word"
            self.prompt = None
            self.next_prompt()

    def picked_playable(self) -> int:
        """How many of your picked words can be played in the current style."""
        return len(db.playable_words(self.conn, self.style, self.picked)) if self.picked else 0

    # ---- developer mode -----------------------------------------------------
    def toggle_dev(self):
        if not config.DEV_TOOLS_AVAILABLE:
            return
        self.dev = not self.dev
        if self.dev:
            self.dev_letter = self.target or self.dev_letter
            self.dev_counts = self._dev_counts()
            self.dev_status = ("Dev mode: record your own letters and word signs", ACCENT)
            if self.worker:
                self.worker.sign_all = True          # dev readout: the best word-sign scores
        else:
            if self.worker:
                self.worker.cancel_recording()
                self.worker.sign_all = False
        self.prompt = None
        self.next_prompt()

    def _dev_counts(self):
        return {**db.sample_counts(self.conn), **db.clip_counts(self.conn)}

    def dev_select(self, step):
        i = (DEV_ITEMS.index(self.dev_letter) + step) % len(DEV_ITEMS)
        self.dev_letter = DEV_ITEMS[i]
        self.clear_armed_until = 0.0
        self.next_prompt()

    def dev_jump(self):
        """UP / DOWN: between the letters and the word signs."""
        words = is_word_sign(self.dev_letter)
        self.dev_letter = DEV_LETTERS[0] if words else WORD_SIGNS[0].sign_id
        self.clear_armed_until = 0.0
        self.next_prompt()

    def dev_record(self):
        L = self.dev_letter
        if is_word_sign(L):
            self.worker.start_clip(L)
            self.dev_status = (f"Get ready to sign {self.signs[L].label}: recording starts after "
                               f"the countdown and lasts {CLIP_SECONDS:.1f} s", BAD)
            return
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
        self.dev_counts = self._dev_counts()
        self.dev_status = (f"Saved {len(feats)} samples for {label} "
                           f"({self.dev_counts.get(label, 0)} total). ENTER to retrain.", GOOD)

    def dev_save_clip(self, label, frames):
        name = self.signs[label].label if label in self.signs else label
        if len(frames) < 10:
            self.dev_status = (f"Too little hand in view for {name} ({len(frames)} frames) - "
                               "not saved. Press R to try again.", WARN)
            return
        db.add_clip(self.conn, label, frames)
        if self.worker:
            self.worker.reload_clips(db.load_clips(self.conn))
        self.dev_counts = self._dev_counts()
        self.dev_status = (f"Saved your {name} ({self.dev_counts.get(label, 0)} recordings). "
                           "It is matched against them from now on - try it!", GOOD)

    def dev_clear(self, now):
        L = self.dev_letter
        if now > self.clear_armed_until:
            self.clear_armed_until = now + 3.0
            self.dev_status = (f"Press DEL again within 3 s to delete ALL your {L} samples", WARN)
            return
        self.clear_armed_until = 0.0
        if is_word_sign(L):
            n = db.delete_clips(self.conn, L)
            if self.worker:
                self.worker.reload_clips(db.load_clips(self.conn))
            self.dev_counts = self._dev_counts()
            self.dev_status = (f"Deleted {n} recordings of {self.signs[L].label}; "
                               "back to the built-in version", WARN)
            return
        n = db.delete_samples(self.conn, L)
        self.dev_counts = self._dev_counts()
        self.dev_status = (f"Deleted {n} samples for {L}. ENTER to retrain.", WARN)

    def dev_set_reference(self, restore_default=False):
        L = self.dev_letter
        if L == config.NONE_LABEL:
            self.dev_status = ("NONE has no reference hand", MUTED)
            return
        if is_word_sign(L):
            name = self.signs[L].label
            ws = next(w for w in WORD_SIGNS if w.sign_id == L)
            if restore_default:
                feats = handshape_features(*ws.start)
                msg = f"{name} reference restored to the built-in hand"
            else:
                clips = db.load_clips(self.conn).get(L, [])
                firsts = [np.asarray(fr["f"]) for c in clips for fr in c[: max(1, len(c) // 3)]]
                if not firsts:
                    self.dev_status = (f"Record {name} first (R)", WARN)
                    return
                feats = normalize_landmarks(np.mean(firsts, axis=0).reshape(21, 3), "Right")
                msg = f"{name} reference hand set from how your recordings start"
        elif restore_default:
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
        if self.worker:
            self.worker.sign_refs = sign_refs(self.signs)
            self.worker.guide = None
        self._ov_imgs, self._ov_cache = {}, {}   # reference hands may have changed
        self.dev_status = (msg, GOOD)

    def dev_retrain(self):
        if self.training:
            return
        self.training = True
        self.train_result = None
        self.dev_status = ("Retraining in the background (~20 s); keep playing...", ACCENT)

        def work():
            proc = subprocess.run([sys.executable, "-m", "tools.train_model"], cwd=str(config.ROOT),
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
                kind, label, data = self.worker.dev_events.get_nowait()
                if kind == "clip":
                    self.dev_save_clip(label, data)
                else:
                    self.dev_save_recording(label, data)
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
            self.prompt = db.Prompt(-1, L, "word" if is_word_sign(L) else "alphabet", 0, seq, "sign")
            self.step, self.hold, self.cooldown_until = 0, 0.0, 0.0
            self.letter_started = time.perf_counter()
            self.word_done_at, self.last_t = None, None
            return
        exclude = self.prompt.prompt_id if self.prompt else None
        only = self.picked if self.mode != "alphabet" else None
        self.prompt = db.random_prompt(self.conn, self.difficulty, self.mode, exclude, self.style, only)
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
            self.flash = (f"{self.signs[self.dev_letter].label if self.dev_letter in self.signs else self.dev_letter} recognised",
                          GOOD, now + 1.0)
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

    def complete_word_by_sign(self, sign_id, now):
        """Spell-or-sign: the word's sign finishes the whole word (letters left count too)."""
        left = len(self.prompt.sequence) - self.step
        elapsed = now - self.letter_started
        self.score += left * config.POINTS_PER_LETTER + max(0, int(5 - elapsed))
        self.score += config.WORD_BONUS_PER_LETTER * len(self.prompt.sequence)
        self.letters_done += left
        self.step = len(self.prompt.sequence)
        self.hold = 0.0
        self.streak += 1
        self.best_streak = max(self.best_streak, self.streak)
        self.word_done_at = now
        name = self.signs[sign_id].label if sign_id in self.signs else sign_id
        self.flash = (f"Signed it: {name}!", GOOD, now + 1.2)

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
        alt = self.prompt.alt_sign
        if alt and not self.dev and now >= self.cooldown_until:
            for ev in events:
                if ev.letter == alt:               # signed the word instead of spelling it
                    self.complete_word_by_sign(alt, now)
                    return
        self.update_coach(snap, sign, target, now)
        if sign and sign.motion_type in ("dynamic", "sign"):
            for ev in events:
                if ev.letter == target and now >= self.cooldown_until:
                    what = "sign" if sign.motion_type == "sign" else "motion"
                    self.flash = (f"{sign.label} {what} recognised ({ev.score:.2f})", GOOD, now + 0.9)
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

    def signing_alt(self, snap) -> bool:
        """Spell-or-sign: you've started making the word's sign (hand in its starting shape, or
        moving, or the movement half matches) - the panel then coaches the sign, not the letter."""
        if not (self.prompt is not None and self.prompt.alt_sign and not self.dev):
            return False
        guide = (snap or {}).get("guide") or {}
        return bool(guide.get("shape_ok") or guide.get("stage") == "move"
                    or float((snap or {}).get("sign_score", 0.0)) > 0.25)

    def _draw_alt_progress(self, surf, fonts, snap, top):
        """Spell-or-sign: once you start making the sign, show how far along it is and what's next
        (the guided tracker's hint), under the "or sign X" pill."""
        if not self.signing_alt(snap):
            return
        score = float((snap or {}).get("sign_score", 0.0))
        bar = pygame.Rect(top.right - 150, top.y + 38, 136, 6)
        gd.rect(surf, TRACK, bar, border_radius=3)
        if score > 0.02:
            gd.rect(surf, PINK, pygame.Rect(bar.x, bar.y, max(8, int(bar.w * min(1.0, score))), bar.h),
                    border_radius=4)

    def update_coach(self, snap, sign, target, now):
        """Compare the live hand with the reference once the player has had a go."""
        hand, pred = snap.get("hand"), snap.get("pred")
        trying = now - self.letter_started > COACH_AFTER and now >= self.cooldown_until
        right = pred is not None and pred.label == target
        if (sign is None or hand is None or not trying or right or self.dev
                or sign.motion_type == "sign"):           # word signs: the description guides
            self.coach.reset()
            self.coach_hint = None
            return
        self.coach_hint = self.coach.update(hand.features, sign.canonical_landmarks, target, pred, now)

    # ---- rendering
    def draw(self, surf, fonts, snap, now):
        fill_bg(surf)
        self.draw_top(surf, fonts)
        self.draw_camera(surf, fonts, snap)
        self.draw_status(surf, fonts, snap)
        self.draw_panel(surf, fonts, snap, now)
        if self.dev:
            self.draw_dev_overlay(surf, fonts, snap)
        if self.picker is not None:
            self.picker.draw(surf, fonts)
        if self.flash and now < self.flash[2]:
            msg, color, _ = self.flash
            tw, th = fonts.l.size(msg)
            box = pygame.Rect(0, 0, int(tw) + 36, int(th) + 16)
            box.center = (CAM_RECT.centerx, CAM_RECT.top + 44)
            card(surf, box, CARD, 14, depth=5)
            text(surf, fonts.l, msg, box.center, color, "center")

    def draw_dev_overlay(self, surf, fonts, snap):
        # Sample coverage strip across the top of the camera view.
        words = is_word_sign(self.dev_letter)
        items = [w.sign_id for w in WORD_SIGNS] if words else DEV_LETTERS
        if words:                                  # 9 at a time around the selection
            i0 = max(0, min(items.index(self.dev_letter) - 4, len(items) - 9))
            items = items[i0:i0 + 9]
        cw = CAM_RECT.width / len(items)
        need = config.DEV_SAMPLES_PER_LETTER
        for i, L in enumerate(items):
            r = pygame.Rect(int(CAM_RECT.x + i * cw), CAM_RECT.y, int(cw) - 1, 34)
            c = self.dev_counts.get(L, 0)
            if words:                              # green once you have a recording
                color = GOOD if c >= 2 else WARN if c else CARD_HI
            else:
                dynamic = L != config.NONE_LABEL and self.signs[L].motion_type == "dynamic"
                color = TRACK if dynamic else BAD if c == 0 else WARN if c < need else GOOD
            if L == self.dev_letter:
                gd.rect(surf, TEXT, r.inflate(2, 2), 2)
            gd.rect(surf, color, r.inflate(-4, -4), border_radius=4)
            lab = "--" if L == config.NONE_LABEL else self.signs[L].label if words else L
            if words and fonts.s.size(lab)[0] > cw - 10:
                lab = lab[: max(3, int((cw - 10) / 10))] + "."
            text(surf, fonts.s, lab, r.center, INK, "center")
        # Recording progress.
        rec = snap.get("rec") if snap else None
        if rec:
            label, got, target = rec[:3]
            lead = rec[3] if len(rec) > 3 else 0.0
            name = self.signs[label].label if label in self.signs else label
            bar = pygame.Rect(CAM_RECT.x, CAM_RECT.bottom - 34, CAM_RECT.width, 34)
            gd.rect(surf, INK, bar)
            if lead > 0:                           # word-sign clip: countdown first
                msg = f"Get ready to sign {name} ...  {math.ceil(lead)}"
                box = pygame.Rect(0, 0, 220, 150)
                box.center = CAM_RECT.center
                card(surf, box, CARD, 18, depth=6)
                text(surf, fonts.huge, str(math.ceil(lead)), box.center, BAD, "center")
            else:
                fill = bar.copy()
                fill.width = int(bar.width * got / max(target, 1e-6))
                gd.rect(surf, BAD, fill)
                if len(rec) > 3:
                    msg = f"REC {name}  - sign it now!  {target - got:.1f}s"
                else:
                    msg = f"REC {label}  {got}/{target}"
                if snap["hand"] is None:
                    msg += "  (no hand)"
            text(surf, fonts.mb, msg, bar.center, ON_INK, "center")

    def draw_dev_panel(self, surf, fonts, rect, now):
        card(surf, rect, CARD)
        gd.rect(surf, ACCENT, rect.inflate(-6, -6), 2, border_radius=11)
        L = self.dev_letter
        x, y = rect.x + 14, rect.y + 10
        words = is_word_sign(L)
        name = self.signs[L].label if words else L
        what = "recordings" if words else "samples"
        count = f"your {what}: {self.dev_counts.get(L, 0)}"
        room = rect.width - 40 - fonts.s.size(count)[0]
        head = fonts.mb if fonts.mb.size(f"DEV  <  {name}  >")[0] <= room else fonts.sb
        text(surf, head, f"DEV  <  {name}  >", (x, y + (0 if head is fonts.mb else 3)), ACCENT)
        text(surf, fonts.s, count, (rect.right - 14, y + 4), TEXT, "topright")
        keys = ["R record   DEL clear   <> item  ^v " + ("letters" if words else "word signs"),
                "F set reference   Shift+F default ref",
                "ENTER retrain" + ("  (training...)" if self.training else "") + "   F12 exit"]
        for i, k in enumerate(keys):
            text(surf, fonts.s, k, (x, y + 34 + i * 21), MUTED)
        msg, color = self.dev_status
        for i, line in enumerate(wrap_lines(fonts.s, msg, rect.width - 28)[:2]):
            text(surf, fonts.s, line, (x, y + 102 + i * 20), color)

    def draw_top(self, surf, fonts):
        text(surf, fonts.l, "Learn", (24, 22), PINK)
        text(surf, fonts.l, "Learn", (22, 20), ACCENT)
        text(surf, fonts.sb, "hold each sign steadily to fill the ring", (24, 64), TEXT)
        stats = [("SCORE", self.score, ACCENT), ("STREAK", self.streak, WARN),
                 ("BEST", self.best_streak, GOOD), ("LETTERS", self.letters_done, TEXT)]
        bar = pygame.Rect(0, 16, 4 * 116, 66)            # one card, four columns
        bar.right = W - 20
        card(surf, bar)
        for k, (label, val, color) in enumerate(stats):
            x = bar.x + k * 116
            if k:
                gd.line(surf, TRACK, (x, bar.y + 12), (x, bar.bottom - 12), 2)
            text(surf, fonts.xsb, label, (x + 58, bar.y + 8), MUTED, "midtop")
            text(surf, fonts.l, val, (x + 58, bar.y + 44), color, "center")

    def draw_camera(self, surf, fonts, snap):
        card(surf, CAM_RECT.inflate(8, 8), SKY, 12, depth=6, outline=3)
        if snap is None:
            text(surf, fonts.m, "Starting camera...", CAM_RECT.center, MUTED, "center")
            return
        frame = snap["frame"]
        img = pygame.image.frombuffer(frame.tobytes(), (frame.shape[1], frame.shape[0]), "RGB")
        surf.blit(img, srect(CAM_RECT).topleft)
        if self.show_overlay and not self.dev and not self.signing_alt(snap):   # signing: the camera shows the sign guide
            self.draw_overlay(surf, fonts, snap)
        pill_text(surf, fonts.s, f"{snap['fps']:.0f} fps",
                  (CAM_RECT.right - 10, CAM_RECT.bottom - 10), anchor="bottomright")
        hand = snap["hand"]
        if hand is None:
            if not snap.get("rec"):   # the recording bar already says "no hand"
                pill_text(surf, fonts.mb, "Show one hand to the camera",
                          (CAM_RECT.centerx, CAM_RECT.bottom - 40), ON_INK, "center", bg=WARN)

    def pinned_sign(self):
        """Word sign being made right now whose Start ASL clip plays in the panel, in place of the
        hand diagram (no hovering). None while spelling: then the hover tile offers the clip."""
        if self.dev or self.prompt is None or not self.video_ok:
            return None
        t = self.target
        return t if is_word_sign(t) and startasl.video_id(t) else None

    def video_sign(self):
        """Word sign whose Start ASL clip the hover tile plays (None: no tile)."""
        if self.dev or self.prompt is None or not self.video_ok or self.pinned_sign():
            return None
        return startasl.video_sign(self.target, self.prompt.alt_sign,
                                   self.prompt.prompt_text if self.prompt.prompt_type == "word" else None)

    def draw_video_tile(self, surf, fonts, bottomright):
        """Small "Start ASL video" tile: hover it to play the sign's clip in a pop-up."""
        sign = self.video_sign()
        self.video_tile = None
        if sign is None:
            return
        label = startasl.tile_label(self.signs[sign].label if sign in self.signs else sign, self.video_state)
        w, h = fonts.s.size(label)
        box = pygame.Rect(0, 0, int(w) + 44, int(h) + 12)
        box.bottomright = bottomright
        hot = self.video_state != "idle"
        gd.rect(surf, PINK if hot else INK, box, border_radius=box.height // 2)
        gd.rect(surf, ON_INK, box, 2, border_radius=box.height // 2)
        cx, cy, r = box.x + 17, box.centery, 7                    # play triangle
        gd.polygon(surf, ON_INK, [(cx - r * 0.6, cy - r), (cx - r * 0.6, cy + r), (cx + r, cy)])
        text(surf, fonts.s, label, (box.x + 30, box.centery), ON_INK, "midleft")
        self.video_tile = box

    OV_BASE = 220   # palm length the outlines are rendered at, then rescaled

    def _outline_image(self, letter, mirror):
        key = (letter, mirror)
        hit = self._ov_imgs.get(key)
        if hit is None:
            hit = render_hand(self.signs[letter].canonical_landmarks, self.OV_BASE, mirror, letter,
                              fill_alpha=0.22, line_alpha=0.95, ink=INK, halo=(255, 255, 255))
            self._ov_imgs[key] = hit
        return hit

    def _prerender_outlines(self):
        """Render every letter's outline (~70 ms each) off the main thread, so
        changing letter never stalls a frame."""
        try:
            for mirror in (False, True):
                for letter in list(self.signs):
                    self._outline_image(letter, mirror)
        except Exception as exc:  # noqa: BLE001 - drawn on demand instead
            config.log_error("outline sprites", exc)

    def _overlay_sprite(self, letter, mirror, palm):
        """Line-art hand for ``letter`` as a pygame surface with the palm ``palm``
        canvas px long, plus the wrist position inside it. One high-res render per
        letter / hand side, rescaled (and cached) per size."""
        base_key = (letter, mirror)
        base = self._ov_cache.get(base_key)
        if base is None:
            BASE = self.OV_BASE
            img, wrist = self._outline_image(letter, mirror)
            surf = pygame.image.frombuffer(img.tobytes(), (img.shape[1], img.shape[0]), "RGBA").copy()
            base = (surf, wrist, BASE)
            self._ov_cache = {k: v for k, v in self._ov_cache.items() if len(k) == 2}
            self._ov_cache[base_key] = base
        surf, wrist, BASE = base
        size = max(8, int(round(palm / 4)) * 4)               # 4 px steps -> few rescales
        key = (letter, mirror, size)
        hit = self._ov_cache.get(key)
        if hit is None:
            k = size / BASE
            w, h = surf.get_size()
            scaled = pygame.transform.smoothscale(surf, (max(1, int(w * k)), max(1, int(h * k))))
            hit = (scaled, (wrist[0] * k, wrist[1] * k))
            for old in [k_ for k_ in self._ov_cache if len(k_) == 3 and k_[:2] == base_key]:
                del self._ov_cache[old]
            self._ov_cache[key] = hit
        return hit

    def draw_overlay(self, surf, fonts, snap):
        """Translucent outline of the target letter's hand on the camera: sat on
        your wrist and sized to your palm, so you can fit your hand into it.
        With no hand in view it waits, fainter, in the lower right."""
        target = self.target
        if not target or target not in self.signs:
            return
        if ((snap.get("guide") or {}).get("stage")) == "move":
            return                     # word sign in motion: the trail shows the way
        hand = snap.get("hand")
        fw, fh = snap.get("frame_size") or (CAM_RECT.width, CAM_RECT.height)
        k = CAM_RECT.width / max(fw, 1)
        if hand is not None:
            px_ = np.asarray(hand.pixels, dtype=float)
            goal = (CAM_RECT.x + px_[0, 0] * k, CAM_RECT.y + px_[0, 1] * k,
                    max(30.0, float(np.linalg.norm(px_[9] - px_[0])) * k))
            mirror = str(hand.handedness).lower().startswith("l")
            self._ov_mirror = mirror
            alpha = 255
        else:
            goal = (CAM_RECT.centerx, CAM_RECT.bottom - CAM_RECT.height * 0.2,
                    CAM_RECT.height * 0.19)
            mirror = getattr(self, "_ov_mirror", False)
            alpha = 150
        if self._ov is None or (hand is not None) != self._ov_hand:
            self._ov = goal                                    # jump, don't glide across
        else:
            a = 0.35
            self._ov = tuple(o + (g - o) * a for o, g in zip(self._ov, goal))
        self._ov_hand = hand is not None
        wx, wy, palm = self._ov
        sprite, (ox, oy) = self._overlay_sprite(target, mirror, palm * S)
        sprite.set_alpha(alpha)
        old = surf.get_clip()
        surf.set_clip(srect(CAM_RECT))
        surf.blit(sprite, (round(wx * S - ox), round(wy * S - oy)))
        surf.set_clip(old)
        name = self.signs[target].label
        pill_text(surf, fonts.s, f"fit your hand into the {name} outline  (O hides it)",
                  (CAM_RECT.left + 10, CAM_RECT.top + 10))

    def draw_status(self, surf, fonts, snap):
        """What the camera reads right now: the letter in a tile, a plain-words verdict, one match bar."""
        r = pygame.Rect(20, 592, CAM_RECT.width, 108)
        card(surf, r)
        pred = snap["pred"] if snap else None
        tile = pygame.Rect(r.x + 14, r.y + 14, 80, 80)
        if pred is None:
            sym, fill, ink = "-", TRACK, MUTED
            head, sub, color = "No hand in view", "show one hand to the camera", MUTED
        elif pred.label:
            sym, fill, ink = pred.label, GOOD, ON_INK
            head, sub, color = f"Looks like {pred.label}", "hold it steady to fill the ring", GOOD
        else:
            sym, fill, ink = "?", TRACK, TEXT
            head, sub, color = "Not sure yet", pred.reason or "adjust your hand a little", TEXT
        card(surf, tile, fill, 14, depth=3)
        font = fonts.xl if len(str(sym)) <= 2 else fonts.mb
        text(surf, font, sym, tile.center, ink, "center")
        text(surf, fonts.xsb, "DETECTED", (tile.right + 18, r.y + 16), MUTED)
        text(surf, fonts.l, head, (tile.right + 18, r.y + 34), color)
        text(surf, fonts.s, sub, (tile.right + 18, r.y + 76), MUTED)

        conf = pred.confidence if pred else 0.0
        need = config.CONFIDENCE_THRESHOLD
        if pred and pred.top_label in self.signs:
            need = max(need, self.signs[pred.top_label].min_confidence)
        bx, bw = r.right - 300, 276
        text(surf, fonts.xsb, "MATCH", (bx, r.y + 30), MUTED)
        text(surf, fonts.mb, f"{conf * 100:.0f}%", (bx + bw, r.y + 22), GOOD if conf >= need else TEXT, "topright")
        bar = pygame.Rect(bx, r.y + 58, bw, 14)
        gd.rect(surf, TRACK, bar, border_radius=7)
        if conf > 0.01:
            gd.rect(surf, GOOD if conf >= need else ACCENT,
                    pygame.Rect(bar.x, bar.y, max(14, int(bw * min(1.0, conf))), bar.h), border_radius=7)
        tx = bar.x + int(bw * need)
        gd.line(surf, INK, (tx, bar.y - 4), (tx, bar.bottom + 4), 2)
        text(surf, fonts.xs, "needed", (tx, bar.bottom + 4), MUTED, "midtop")
        if self.dev and pred:                         # developer mode keeps the raw numbers
            dbg = "  ".join(f"{k}:{v:.2f}" for k, v in pred.top3) + f"   margin {pred.margin:.2f}"
            dyn = "  ".join(f"{k}~{v:.2f}" for k, v in (snap.get("dyn") or {}).items())
            allw = snap.get("sign_all") or {}
            if allw:
                top = sorted(allw, key=allw.get, reverse=True)[:2]
                dyn += "   " + "  ".join(f"{k}:{allw[k]:.2f}" for k in top)
            pill_text(surf, fonts.s, f"{dbg}   {dyn}", (r.right - 4, r.y - 6), anchor="bottomright")

    def draw_panel(self, surf, fonts, snap, now):
        px, pw = PANEL_X, W - PANEL_X - 20
        # Prompt word
        top = pygame.Rect(px, 96, pw, 120)
        card(surf, top)
        seq = self.prompt.sequence or [self.prompt.prompt_text]
        has_sign = any(is_word_sign(c) for c in seq)
        if self.prompt.prompt_type == "alphabet":
            kind = "LETTER"
        elif has_sign and len(seq) == 1:
            kind = "SIGN THIS WORD"
        elif self.prompt.alt_sign:
            kind = "WORD"                              # the pink pill says "or sign X"
        else:
            kind = "SPELL THIS WORD"
        level = {1: "easy", 2: "medium", 3: "hard"}.get(self.prompt.difficulty, "")
        header = f"{kind}  ·  {level}" if level else kind
        if self.dev:
            header = ("DEV TEST  -  sign it to check the match" if has_sign
                      else "DEV TEST  -  hold it to check the model")
        chip(surf, fonts.xsb, header, (top.x + 14, top.y + 10), ACCENT if self.dev else SKY,
             ON_INK if self.dev else INK)
        alt = self.prompt.alt_sign if not self.dev else None
        if alt and alt in self.signs:
            pill_text(surf, fonts.xsb, f"or sign {self.signs[alt].label}", (top.right - 14, top.y + 10),
                      anchor="topright", bg=PINK)
            self._draw_alt_progress(surf, fonts, snap, top)
        labels = [self.signs[c].label if is_word_sign(c) and c in self.signs else c for c in seq]
        size = fonts.l
        gap = 8
        widths = [max(46, int(size.size(c)[0]) + 22) for c in labels]
        while sum(widths) + gap * (len(widths) - 1) > top.width - 28 and size is not fonts.m:
            size, gap = (fonts.mb, 6) if size is fonts.l else (fonts.m, 4)
            widths = [max(30, int(size.size(c)[0]) + 14) for c in labels]
        x = top.centerx - (sum(widths) + gap * (len(widths) - 1)) // 2
        for i, (c, w_) in enumerate(zip(labels, widths)):          # one tile per letter
            tile = pygame.Rect(x, top.y + 50, w_, 56)
            if i < self.step:
                card(surf, tile, GOOD, 12, depth=3)
                color = ON_INK
            elif i == self.step:
                card(surf, tile, ACCENT, 12, depth=4)
                color = ON_INK
            else:
                card(surf, tile, CARD_HI, 12, depth=0, outline=2)
                color = MUTED
            text(surf, size, c, tile.center, color, "center")
            x += w_ + gap

        # Target + progress ring
        mid = pygame.Rect(px, 228, pw, 230)
        card(surf, mid)
        target = self.target
        if target and self.signing_alt(snap) and self.prompt.alt_sign in self.signs:
            target = self.prompt.alt_sign          # you're signing the word: coach the sign
        pinned = self.pinned_sign()
        pinned = pinned if pinned == target else None    # the video takes the hand diagram's place
        self.video_box = None
        col = 140 if pinned else 176                     # ring column (narrower beside a video)
        cx, cy = mid.x + col // 2, mid.centery - 6
        RR = 56 if pinned else 70                        # hold-ring radius
        if target:
            sign = self.signs[target]
            if sign.motion_type == "sign":
                score = (snap or {}).get("sign_score", 0.0)
                guide = (snap or {}).get("guide") or {}
                moving = guide.get("stage") == "move"
                ring(surf, (cx, cy), RR, min(score, 1.0), PINK if moving else
                     GOOD if score >= 0.3 else ACCENT)
                msg = guide.get("hint") or "make the starting hand shape"
                if guide.get("needs_face") and not guide.get("face") and not moving:
                    msg += " (face not found: place not checked)"
                lines = wrap_lines(fonts.s, msg, col - 8)
                for i, line in enumerate(reversed(lines[:2])):
                    text(surf, fonts.s, line, (cx, mid.bottom - 8 - i * 20),
                         PINK if moving else ACCENT, "midbottom")
                if sign.two_handed:
                    text(surf, fonts.s, "two hands", (cx, mid.y + 6), PINK, "midtop")
            elif sign.motion_type == "dynamic":
                state, arm = (snap or {}).get("dyn_state", {}).get(target, ("idle", 0.0))
                shape = "point your index finger" if target == "Z" else "raise your pinky"
                if state == "drawing":
                    # ring = how close the stroke is to the template
                    score = (snap or {}).get("dyn", {}).get(target, 0.0)
                    ring(surf, (cx, cy), RR, min(score / config.DYNAMIC_MATCH_THRESHOLD, 1.0), WARN)
                    msg, color = f"now draw the {target}!", WARN
                elif state == "arming":
                    ring(surf, (cx, cy), RR, arm, ACCENT)          # ring = hold-still progress
                    msg, color = "hold still...", ACCENT
                else:
                    ring(surf, (cx, cy), RR, 0.0, ACCENT)
                    msg, color = f"{shape} & hold still", MUTED
                lines = wrap_lines(fonts.s, msg, 168)[:2]
                for i, line in enumerate(reversed(lines)):        # fits the ring column
                    text(surf, fonts.s, line, (cx, mid.bottom - 8 - i * 20), color, "midbottom")
                text(surf, fonts.s, "backwards? press V", (cx, mid.y + 6), MUTED, "midtop")
            else:
                frac = self.hold / config.HOLD_SECONDS
                ring(surf, (cx, cy), RR, frac, GOOD if frac > 0 else ACCENT)
                if now < self.cooldown_until:
                    text(surf, fonts.s, "get ready...", (cx, mid.bottom - 14), MUTED, "midbottom")
            if sign.motion_type == "sign":
                wl = wrap_lines(fonts.mb, sign.label, 2 * RR - 20)[:2]
                big = fonts.l if len(wl) == 1 and fonts.l.size(sign.label)[0] <= 2 * RR - 16 else fonts.mb
                wl = [sign.label] if big is fonts.l else wl
                lh = 38 if big is fonts.l else 28
                for i, line in enumerate(wl):
                    text(surf, big, line, (cx, cy + 2 + (i - (len(wl) - 1) / 2) * lh), TEXT, "center")
            else:
                text(surf, fonts.huge, target, (cx, cy + 2), TEXT, "center")
            ref = pygame.Rect(mid.x + col, mid.y + 12, mid.width - col - 12, mid.height - 24)
            if pinned:                     # the Start ASL video plays here (its window sits on top)
                card(surf, ref, INK, 10, depth=0)
                msg = ("Start ASL video" if self.video_state == "idle" else
                       f"loading the {sign.label} video...")
                for i, line in enumerate(wrap_lines(fonts.s, msg, ref.width - 24)[:2]):
                    text(surf, fonts.s, line, (ref.centerx, ref.centery - 10 + i * 22), ON_INK, "center")
                self.video_box = ref
            else:
                # Reference hand from DB canonical landmarks + live hand overlay
                card(surf, ref, PAPER, 12, depth=0, outline=0)
                box = pygame.Rect(ref.x, ref.y + 24, ref.width, ref.height - 24)
                fit = hand_fit(sign.canonical_landmarks, box)[0]
                draw_hand_diagram(surf, box, sign.canonical_landmarks, fit)
                if snap and snap["hand"] is not None:
                    draw_hand_diagram(surf, box, snap["hand"].features, fit, live=True)
                cap = f"how {target} looks"
                if sign.motion_type == "sign":
                    cap = f"{sign.label} starts like this"
                    if fonts.xsb.size(cap.upper())[0] > ref.width - 70:
                        cap = "it starts like this"
                text(surf, fonts.xsb, cap.upper(), (ref.x + 12, ref.y + 8), MUTED)
                if snap and snap["hand"] is not None:
                    r_you = text(surf, fonts.xsb, "YOU", (ref.right - 12, ref.y + 8), INK, "topright")
                    gd.line(surf, INK, (r_you.x - 26, r_you.centery), (r_you.x - 8, r_you.centery), 3)
                    gd.circle(surf, (255, 255, 255), (r_you.x - 8, r_you.centery), 2.5)
        elif self.dev and self.dev_letter == config.NONE_LABEL:
            text(surf, fonts.mb, "NONE (invalid) class", (mid.centerx, mid.y + 60), WARN, "center")
            for i, line in enumerate(wrap_lines(fonts.s, "Record half-open hands, wiggles and "
                                                "transitions between letters so they get rejected.",
                                                mid.width - 40)):
                text(surf, fonts.s, line, (mid.centerx, mid.y + 100 + i * 22), TEXT, "center")
        else:
            text(surf, fonts.xl, "OK!", (mid.centerx, mid.centery), GOOD, "center")

        # Coaching tip (or the developer panel)
        tip_r = TIP_RECT
        tile_room = 34 if self.video_sign() else 0            # the Start ASL tile sits at its bottom
        if self.dev:
            self.draw_dev_panel(surf, fonts, tip_r, now)
            text(surf, fonts.s, "DEVELOPER MODE  (scores paused)", (px, 638), ACCENT)
            text(surf, fonts.s, "Recordings are saved in asl_game.db", (px, 662), MUTED)
            text(surf, fonts.s, "F12 leaves developer mode  ·  ESC back", (px, 686), MUTED)
            return
        struggling = target and (now - self.letter_started) > config.STRUGGLE_SECONDS
        card(surf, tip_r, STUCK if struggling else CARD)
        tsign = self.signs.get(target) if target else None
        if tsign is not None:
            self.draw_how_to(surf, fonts, tip_r, tsign, tile_room, coach=self.coach_hint)
        self.draw_video_tile(surf, fonts, (tip_r.right - 12, tip_r.bottom - 10))
        self.draw_footer(surf, fonts, px, pw)

    def draw_how_to(self, surf, fonts, r, sign, tile_room=0, coach=None):
        """How to make the target: its name, where / how (chips), the live coach correction if any,
        then the description as numbered steps. The same card for letters and word signs."""
        x0 = r.x + 16
        word = sign.motion_type == "sign"
        cap = text(surf, fonts.xsb, "HOW TO SIGN", (x0, r.y + 12), MUTED)
        text(surf, fonts.mb, sign.label, (x0, cap.bottom - 2), PINK)
        if word:
            chips = [PLACE_WORDS.get(sign.place or "", "in front of you")]
            if sign.two_handed:
                chips.append("both hands")
        else:
            chips = ["draw it in the air" if sign.motion_type == "dynamic" else "hold it still"]
        x = r.right - 14
        for c in reversed(chips):                     # small chips, top right
            cw = int(fonts.xsb.size(c)[0]) + 20
            box = chip(surf, fonts.xsb, c, (x - cw, r.y + 14), WARN if c == "both hands" else SKY, INK)
            x = box.x - 6
        y, bottom = r.y + 66, r.bottom - 10 - tile_room
        if coach:                                     # the live correction comes first
            row = pygame.Rect(x0 - 4, y - 4, r.width - 24, 30)
            gd.rect(surf, PINK, row, border_radius=15)
            text(surf, fonts.sb, coach, (row.x + 14, row.centery), ON_INK, "midleft")
            y = row.bottom + 8
        steps = tip_steps(sign.coaching_tip)
        for i, step in enumerate(steps):
            lines = wrap_lines(fonts.s, step, r.width - 32 - 30)
            room = max(1, int((bottom - y) // 22))
            if y + 22 > bottom:
                break
            gd.circle(surf, PINK if not coach else TRACK, (x0 + 11, y + 11), 11)
            text(surf, fonts.xsb, str(i + 1), (x0 + 11, y + 11), ON_INK if not coach else TEXT, "center")
            for j, line in enumerate(lines[:room]):
                text(surf, fonts.s, line, (x0 + 30, y + j * 22), TEXT)
            y += 22 * min(len(lines), room) + 6

    def draw_footer(self, surf, fonts, px, pw):
        """The four settings as clickable chips (or press their key), then the few other keys."""
        self.click_zones = []
        diff = {None: "any", 1: "easy", 2: "medium", 3: "hard"}[self.difficulty]
        mode = {None: "mixed", "alphabet": "letters", "word": "words"}.get(self.mode, self.mode)
        n = self.picked_playable()
        picked = f"{n} picked" if self.picked and self.mode != "alphabet" else "all"
        style = {"spell": "spell", "sign": "sign", "both": "spell or sign"}.get(self.style, self.style)
        nxt = ((self.difficulty or 0) + 1) % 4           # a click steps any > easy > medium > hard
        items = [("1-3", "Level", diff, pygame.K_0 if nxt == 0 else pygame.K_1 + nxt - 1),
                 ("M", "Mode", mode, {None: pygame.K_l, "alphabet": pygame.K_w, "word": pygame.K_m}[self.mode]),
                 ("T", "Words", style, pygame.K_t),
                 ("P", "Pick", picked, pygame.K_p)]
        cw = (pw - 8) // 2
        for i, (key, label, value, k) in enumerate(items):
            box = pygame.Rect(px + (i % 2) * (cw + 8), 638 + (i // 2) * 29, cw, 24)
            gd.rect(surf, INK, box.move(0, 2), border_radius=13)
            gd.rect(surf, CARD, box, border_radius=13)
            gd.rect(surf, INK, box, 2, border_radius=13)
            kw = int(fonts.xsb.size(key)[0]) + 12
            kb = pygame.Rect(box.x + 4, box.y + 4, kw, box.h - 8)
            gd.rect(surf, INK, kb, border_radius=kb.h // 2)
            text(surf, fonts.xsb, key, kb.center, ON_INK, "center")
            t1 = text(surf, fonts.xs, label, (kb.right + 7, box.centery), MUTED, "midleft")
            text(surf, fonts.xsb, value, (t1.right + 6, box.centery),
                 PINK if key == "P" and value != "all" else TEXT, "midleft")
            self.click_zones.append((box.inflate(0, 4), k))
        text(surf, fonts.xs, "SPACE  skip       O  outline       ESC  back", (px + pw // 2, 716), MUTED,
             "midbottom")

# --------------------------------------------------------------------------- main
def handle_dev_key(game: Game, k: int, shift: bool, now) -> bool:
    """Developer-mode keys (pygame key codes). Returns True if the key was consumed."""
    recording = bool(game.worker and game.worker.recording)
    if k == pygame.K_ESCAPE and recording:
        game.worker.cancel_recording()
        game.dev_status = ("Recording cancelled (nothing saved)", WARN)
        return True
    if recording:
        return True                                  # ignore other keys mid-recording
    if k in (pygame.K_LEFT, pygame.K_RIGHT):
        game.dev_select(-1 if k == pygame.K_LEFT else 1)
    elif k in (pygame.K_UP, pygame.K_DOWN):
        game.dev_jump()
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
    from asl import init_db
    if not config.DB_PATH.exists():
        init_db.create()
    else:
        conn = db.connect()
        current = init_db.is_current(conn)
        conn.close()
        if not current:                      # older letters-only database: add word signs
            init_db.create(quiet=True)
    if not config.CLASSIFIER_PATH.exists():
        print("No trained model yet - training the synthetic bootstrap model (~15 s)...")
        subprocess.run([sys.executable, "-m", "tools.train_model"], cwd=str(config.ROOT), check=True)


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

    def __init__(self, camera_index=config.CAMERA_INDEX, difficulty=None, mode="mixed", dev=False,
                 style=None, theme=None):
        set_theme(theme)
        if not pygame.font.get_init():
            pygame.font.init()
        ensure_assets()
        args = argparse.Namespace(camera=camera_index, difficulty=difficulty, mode=mode, style=style)
        self.game = Game(args)
        self.classifier = SignClassifier()
        min_conf = {k: s.min_confidence for k, s in self.game.signs.items()}
        self.fonts = Fonts()
        self.canvas = pygame.Surface((sc(W), sc(H)))
        self.worker = VisionWorker(camera_index, self.classifier, min_conf)
        self.worker.sign_refs = sign_refs(self.game.signs)
        self.worker.start()
        self.game.worker = self.worker
        self.running = True
        self._dev_pending = bool(dev)
        # Start ASL hover pop-up. The host sets locate: () -> (hwnd, view), view being
        # where the whole canvas is shown on screen (x, y, w, h in screen pixels).
        self.popup = startasl.VideoPopup() if self.game.video_ok else None
        self.locate = None

    def frame(self, now) -> "pygame.Surface":
        g, worker, surf, fonts = self.game, self.worker, self.canvas, self.fonts
        if not worker.ready.is_set():
            fill_bg(surf)
            text(surf, fonts.l, "Starting camera + hand tracker...", (W // 2, H // 2), TEXT, "center")
            text(surf, fonts.s, "ESC to go back", (W // 2, H // 2 + 46), MUTED, "center")
            return surf
        if self._dev_pending:
            self._dev_pending = False
            g.toggle_dev()
        if worker.error:
            fill_bg(surf)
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
        if g.picker is None:                 # picking words pauses the round
            g.update(snap, events, now)
        tgt = g.target
        worker.trail_letter = tgt if tgt in ("J", "Z") else None
        alt = g.prompt.alt_sign if g.prompt is not None and not g.dev else None
        worker.sign_target = tgt if is_word_sign(tgt) else (alt if tgt else None)
        worker.sign_quiet = bool(alt) and not is_word_sign(tgt)
        g.draw(surf, fonts, snap, now)
        self._video(now)
        return surf

    def _video(self, now):
        """Word sign: its Start ASL video plays in the panel's video box, always. Otherwise the
        pop-up opens / hides as the tile is hovered."""
        if self.popup is None:
            return
        g, tile, hwnd = self.game, None, None
        if g.video_box is not None and self.locate is not None:
            try:
                hwnd, view = self.locate()
            except Exception as exc:  # noqa: BLE001 - window gone / not ready
                config.log_error("Start ASL video", exc)
                view = None
            r = g.video_box
            box = startasl.to_screen((r.x, r.y, r.w, r.h), view, (W, H))
            if box is not None:
                g.video_state = self.popup.update(g.pinned_sign(), box, hwnd, now, pinned=True)
                return
        if g.video_tile is not None and self.locate is not None:
            try:
                hwnd, view = self.locate()
            except Exception as exc:  # noqa: BLE001 - window gone / not ready
                config.log_error("Start ASL video", exc)
                hwnd, view = None, None
            r = g.video_tile
            tile = startasl.to_screen((r.x, r.y, r.w, r.h), view, (W, H))
            area = startasl.to_screen(tuple(VIDEO_AREA), view, (W, H))
        else:
            area = None
        g.video_state = self.popup.update(g.video_sign() if tile else None, tile, hwnd, now, area=area)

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
        if g.picker is not None:
            if g.picker.key(k) == "close":
                g.close_picker(now)
            return
        if k == pygame.K_ESCAPE:
            self.running = False
        elif not worker.ready.is_set():
            return
        elif k == pygame.K_p and not g.dev:
            g.open_picker()
        elif k == pygame.K_SPACE:
            g.skip()
        elif k in (pygame.K_0, pygame.K_1, pygame.K_2, pygame.K_3):
            g.difficulty = None if k == pygame.K_0 else int(chr(k))
            g.next_prompt()
        elif k in (pygame.K_m, pygame.K_l, pygame.K_w):
            g.mode = {pygame.K_m: None, pygame.K_l: "alphabet", pygame.K_w: "word"}[k]
            g.next_prompt()
        elif k == pygame.K_o:
            g.show_overlay = not g.show_overlay
        elif k == pygame.K_t:
            styles = config.WORD_STYLES
            g.style = styles[(styles.index(g.style) + 1) % len(styles)] if g.style in styles else styles[0]
            config.WORD_STYLE = g.style
            config.save_user_settings()
            g.flash = ({"spell": "Words: fingerspell them", "sign": "Words: make their ASL sign",
                        "both": "Words: spell or sign"}[g.style], ACCENT, now + 1.4)
            g.prompt = None
            g.next_prompt()
        elif k == pygame.K_v:
            # Read every frame by the J/Z recogniser; takes effect immediately.
            config.REVERSE_STROKES = not config.REVERSE_STROKES
            config.save_user_settings()
            worker.dynamic.reset()
            g.flash = ("J/Z drawing direction flipped (saved)", WARN, now + 1.2)

    def mouse(self, kind: str, x: float, y: float, now=None) -> None:
        """Mouse in layout pixels. kind: "down" (left click) or "move"."""
        g = self.game
        if not self.worker.ready.is_set() or g.dev:
            return
        if g.picker is not None:
            if kind == "move":
                g.picker.hover(x, y)
            elif g.picker.click(x, y) == "close":
                g.close_picker(now)
            return
        if kind == "down":
            k = next((k for r, k in g.click_zones if r.collidepoint(x, y)), None)
            if k is not None:
                self.key(k, False, now)

    def close(self) -> None:
        self.running = False
        if self.popup is not None:
            self.popup.close()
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
    ap.add_argument("--words", choices=list(config.WORD_STYLES), default=None,
                    help="how words are played: spell, sign, or both (default: your last choice)")
    if config.DEV_TOOLS_AVAILABLE:
        ap.add_argument("--dev", action="store_true", help="start in developer mode (F12 toggles)")
    args = ap.parse_args()

    ensure_assets()
    init_render_scale()                      # before pygame.init: DPI awareness
    pygame.init()
    pygame.display.set_caption("Sign Off - Learn")
    display = pygame.display.set_mode((sc(W), sc(H)), pygame.RESIZABLE)
    fullscreen = False
    session = LearnSession(args.camera, args.difficulty, args.mode, getattr(args, "dev", False),
                           args.words)
    clock = pygame.time.Clock()
    shown = {"view": None}

    def locate():                            # Start ASL pop-up: where the canvas is on screen
        hwnd = pygame.display.get_wm_info().get("window")
        client = startasl.client_rect_on_screen(hwnd)
        if client is None or shown["view"] is None:
            return hwnd, None
        ox, oy, w, h = shown["view"]
        return hwnd, (client[0] + ox, client[1] + oy, w, h)
    session.locate = locate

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
            elif event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION) and shown["view"]:
                if event.type == pygame.MOUSEBUTTONDOWN and event.button != 1:
                    continue
                ox, oy, vw, vh = shown["view"]
                session.mouse("down" if event.type == pygame.MOUSEBUTTONDOWN else "move",
                              (event.pos[0] - ox) * W / vw, (event.pos[1] - oy) * H / vh, now)
        screen = session.frame(now)
        dw, dh = display.get_size()
        if (dw, dh) == screen.get_size():
            display.blit(screen, (0, 0))
            shown["view"] = (0, 0, dw, dh)
        else:                                # resized / fullscreen: letterbox-fit
            k = min(dw / screen.get_width(), dh / screen.get_height())
            size = (max(1, int(screen.get_width() * k)), max(1, int(screen.get_height() * k)))
            display.fill(BG)
            display.blit(pygame.transform.smoothscale(screen, size),
                         ((dw - size[0]) // 2, (dh - size[1]) // 2))
            shown["view"] = ((dw - size[0]) // 2, (dh - size[1]) // 2, size[0], size[1])
        pygame.display.flip()
        clock.tick(60)

    session.close()
    pygame.quit()


if __name__ == "__main__":
    main()
