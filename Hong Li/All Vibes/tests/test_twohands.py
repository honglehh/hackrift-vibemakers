"""Two hands in the picture (asl/twohands.py, PairedWordSigns, the camera worker):
letters come from the signing hand only, and word signs can use either hand."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import config  # noqa: E402
from asl import twohands as T, wordsigns as W  # noqa: E402
from asl.features import normalize_landmarks  # noqa: E402
from test_wordsigns import _NoMirror, perform  # noqa: E402


class Hand:
    """A fake HandObservation: an open hand whose wrist is at (x, y) pixels, ``size`` px wrist->knuckle."""

    def __init__(self, x, y, size=100.0, handedness="Right", shape="5", score=0.9):
        pts = W.pose_points(shape, "out")
        k = size / np.linalg.norm(pts[9] - pts[0])
        self.pixels = pts[:, :2] * k + np.array([x, y], float) - pts[0, :2] * k
        self.raw = np.c_[self.pixels, pts[:, 2] * k] / 720.0
        self.features = normalize_landmarks(self.raw, handedness)
        self.handedness, self.score = handedness, score


class Picking(unittest.TestCase):
    def picker(self, prefer="auto"):
        return T.HandPicker(prefer)

    def test_one_hand_is_the_signing_hand(self):
        h = Hand(600, 500)
        got = self.picker().pick([h], 0.0)
        self.assertIs(got.hand, h)
        self.assertIsNone(got.other)
        self.assertFalse(got.overlap)

    def test_the_raised_dominant_hand_wins(self):
        right, left = Hand(800, 450, handedness="Right"), Hand(300, 650, handedness="Left")
        got = self.picker().pick([left, right], 0.0)
        self.assertIs(got.hand, right)
        self.assertIs(got.other, left)

    def test_the_signing_hand_keeps_the_job_when_the_other_comes_up(self):
        p = self.picker()
        right = Hand(800, 450, handedness="Right")
        p.pick([right], 0.0)
        # the other hand comes up: higher, bigger and the same label (MediaPipe sometimes mislabels)
        left = Hand(400, 250, size=130, handedness="Right")
        for k in range(1, 10):
            got = p.pick([left, Hand(800 + k, 450, handedness="Right")], k / 30)
            self.assertEqual(round(got.hand.pixels[0][0]), 800 + k)
            self.assertFalse(got.switched)

    def test_a_left_handed_signer_is_learned(self):
        p = self.picker()
        for k in range(200):                              # spelling with the left hand alone
            p.pick([Hand(400, 400, handedness="Left")], k / 30)
        self.assertEqual(p.signing_hand, "Left")
        p.reset()
        right, left = Hand(800, 400, handedness="Right"), Hand(400, 400, handedness="Left")
        self.assertIs(p.pick([right, left], 100.0).hand, left)

    def test_the_setting_overrides_learning(self):
        with mock.patch.object(config, "SIGNING_HAND", "Left"):
            self.assertEqual(T.HandPicker().signing_hand, "Left")
        self.assertEqual(T.HandPicker("right").signing_hand, "Right")

    def test_overlapping_hands_are_flagged(self):
        a, b = Hand(600, 500, handedness="Right"), Hand(640, 470, handedness="Left")
        self.assertTrue(self.picker().pick([a, b], 0.0).overlap)
        far = Hand(200, 500, handedness="Left")
        self.assertFalse(self.picker().pick([a, far], 0.0).overlap)

    def test_the_same_hand_reported_twice_is_merged(self):
        a, twin = Hand(600, 500, score=0.9), Hand(603, 502, score=0.7)
        got = self.picker().pick([twin, a], 0.0)
        self.assertIs(got.hand, a)
        self.assertIsNone(got.other)

    def test_the_other_hand_taking_over_is_a_switch(self):
        p = self.picker()
        right, left = Hand(800, 400, handedness="Right"), Hand(300, 600, handedness="Left")
        p.pick([right, left], 0.0)
        got = p.pick([Hand(305, 600, handedness="Left")], 1 / 30)     # the signing hand went down
        self.assertTrue(got.switched)
        self.assertFalse(p.pick([Hand(306, 600, handedness="Left")], 2 / 30).switched)



class PairedWords(_NoMirror):
    def feed(self, rec, sign_frames, other_frames=None, main_still=None):
        for i, (t, raw, feats) in enumerate(sign_frames):
            if main_still is not None:                       # the sign is made by the *other* hand
                other = Obs(raw, feats)
                rec.update(main_still.raw, main_still.features, "Right", t=t, frame_h=720,
                           pixels=main_still.pixels, other_hand=other)
            else:
                other = other_frames[i] if other_frames else None
                rec.update(raw, feats, "Right", t=t, other_hand=other)

    def test_a_sign_made_by_the_other_hand_still_counts(self):
        rng = np.random.default_rng(3)
        sign = W.BY_ID["PLEASE"]
        rec = W.PairedWordSigns()
        rest = Hand(200, 690, shape="S")                     # signing hand resting at the bottom
        self.feed(rec, perform(sign, rng), main_still=rest)
        self.assertGreaterEqual(rec.scores(["PLEASE"])["PLEASE"], W.MATCH_THRESHOLD)
        self.assertLess(rec.main.scores(["PLEASE"])["PLEASE"], W.MATCH_THRESHOLD)

    def test_two_handed_signs_score_higher_with_both_hands(self):
        rng = np.random.default_rng(4)
        sign = W.BY_ID["WHAT"]
        frames = perform(sign, rng)
        alone, both = W.PairedWordSigns(), W.PairedWordSigns()
        self.feed(alone, frames)
        self.feed(both, frames, other_frames=[Obs(r, f) for _, r, f in frames])
        a, b = alone.main.scores(["WHAT"])["WHAT"], both.main.scores(["WHAT"])["WHAT"]
        self.assertGreater(b, a)
        self.assertLessEqual(b - a, W.BOTH_BONUS + 1e-9)
        # ... but a one-handed sign gets nothing extra
        frames = perform(W.BY_ID["WHERE"], rng)
        alone, both = W.PairedWordSigns(), W.PairedWordSigns()
        self.feed(alone, frames)
        self.feed(both, frames, other_frames=[Obs(r, f) for _, r, f in frames])
        self.assertAlmostEqual(alone.main.scores(["WHERE"])["WHERE"], both.main.scores(["WHERE"])["WHERE"])

    def test_swap_trades_the_histories(self):
        rec = W.PairedWordSigns()
        rec.main.frames.append("m")
        rec.other.frames.append("o")
        rec.swap()
        self.assertEqual((rec.frames, rec.other.frames), (["o"], ["m"]))
        rec.reset()
        self.assertEqual((rec.frames, rec.other.frames), ([], []))


class Obs:
    def __init__(self, raw, feats, handedness="Right"):
        self.raw, self.features, self.handedness = raw, feats, handedness
        self.pixels = np.asarray(raw)[:, :2] * 720.0


class CameraWorker(unittest.TestCase):
    """The real VisionWorker frame step with a fake tracker that reports two hands."""

    def run_frames(self, hands_per_frame):
        from game import learn as game
        from asl.classifier import SignClassifier

        class Tracker:
            i = 0

            def process(self, rgb, ts):
                h = hands_per_frame[min(Tracker.i, len(hands_per_frame) - 1)]
                Tracker.i += 1
                return list(h)

        w = game.VisionWorker(0, SignClassifier(), {})
        img = np.zeros((720, 1280, 3), np.uint8)
        with mock.patch.object(config, "FLIP_CAMERA", True):
            for k in range(len(hands_per_frame)):
                w._process(Tracker(), img, 100 + k / 30, 100.0, 30.0)
        return w, w.latest()

    def test_letters_come_from_the_signing_hand(self):
        sign = Hand(850, 420, handedness="Right", shape="B")
        other = Hand(300, 300, size=140, handedness="Left", shape="5")     # higher and bigger
        frames = [[sign]] * 5 + [[other, Hand(850, 420, handedness="Right", shape="B")]] * 10
        w, snap = self.run_frames(frames)
        self.assertEqual(round(snap["hand"].pixels[0][0]), 850)
        self.assertEqual(round(snap["other"].pixels[0][0]), 300)
        self.assertFalse(snap["overlap"])

    def test_overlapping_hands_give_no_letter(self):
        a, b = Hand(600, 500, handedness="Right", shape="B"), Hand(630, 470, handedness="Left")
        w, snap = self.run_frames([[a, b]] * 6)
        self.assertTrue(snap["overlap"])
        self.assertIsNone(snap["pred"].label)
        self.assertIn("overlap", snap["pred"].reason)


if __name__ == "__main__":
    unittest.main()
