"""Every word sign made by varied simulated signers (asl/signsim.py): turned wrists, flattened depth,
personal finger shapes, jitter, odd speeds and sizes. The Learn guide and the trained recogniser
must still catch the right sign and rarely the wrong one."""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import config  # noqa: E402
from asl import signguide as G, signsim as S, wordsigns as W  # noqa: E402

IDS = [s.sign_id for s in W.WORD_SIGNS]


class _SignerView(unittest.TestCase):
    def setUp(self):
        self._cfg = (config.FLIP_CAMERA, config.REVERSE_STROKES, config.WORD_TRAINED)
        config.FLIP_CAMERA, config.REVERSE_STROKES, config.WORD_TRAINED = True, False, True

    def tearDown(self):
        config.FLIP_CAMERA, config.REVERSE_STROKES, config.WORD_TRAINED = self._cfg


class PointingSigns(_SignerView):
    def test_pointing_signs_follow_the_index_fingertip(self):
        for sid in ("YOU", "ME", "WHERE", "WHEN", "GO", "COME", "WHO", "DEAF"):
            self.assertEqual(G.contact_point(sid), 8, sid)
        self.assertEqual(G.contact_point("PLEASE"), 9)               # flat hand: the knuckles
        self.assertEqual(G.contact_point("MOTHER"), 4)               # thumb on the chin

    def test_you_trail_is_drawn_at_the_index_tip(self):
        g = G.SignGuide("YOU")
        frames = S.performance("YOU", S.Style(seed=3))
        for k, h in enumerate(frames):
            st = g.update(h, S.FACE, k / S.FPS, False)
            if st.trail:
                np.testing.assert_allclose(st.trail[-1], h.pixels[8], atol=1e-6)
                break
        else:
            self.fail("YOU never armed")


class Guide(_SignerView):
    def test_varied_signers_finish_their_sign(self):
        rng = np.random.default_rng(101)
        missed = []
        for sid in IDS:
            for _ in range(2):
                if not S.guide_result(sid, S.performance(sid, S.Style.random(rng, 1.0))):
                    missed.append(sid)
        self.assertLessEqual(len(missed), 3, missed)                 # >= 97 %

    def test_rarely_finishes_a_different_sign(self):
        rng = np.random.default_rng(102)
        wrong = tries = 0
        for sid in IDS:
            frames = S.performance(sid, S.Style.random(rng, 1.0))
            for other in rng.choice([o for o in IDS if o != sid], 8, replace=False):
                tries += 1
                wrong += S.guide_result(sid, frames, target=str(other))
        self.assertLess(wrong / tries, 0.07, wrong)

    def test_palm_direction_matters(self):
        hello = S.performance("HELLO", S.Style(seed=1))             # palm out at the forehead
        self.assertTrue(S.guide_result("HELLO", hello))
        self.assertFalse(S.guide_result("HELLO", hello, target="KNOW"))   # palm in at the forehead
        thanks = S.performance("THANK-YOU", S.Style(seed=1))         # stays palm-in
        self.assertFalse(S.guide_result("THANK-YOU", thanks, target="GOOD"))   # GOOD ends palm-up
        self.assertTrue(S.guide_result("GOOD", S.performance("GOOD", S.Style(seed=1))))

    def test_start_shape_does_not_pass_as_the_end_shape(self):
        g = G.SignGuide("MILK")
        self.assertFalse(g._is_end(W.handshape_features("C", "side")))
        self.assertTrue(g._is_end(W.handshape_features("S", "side")))


class Trained(_SignerView):
    def test_templates_and_thresholds_load(self):
        tr = W.trained()
        self.assertEqual(set(tr["templates"]), set(IDS))
        self.assertEqual(set(tr["thresholds"]), set(IDS))
        for sid, th in tr["thresholds"].items():
            self.assertTrue(0.5 <= th <= 0.82, (sid, th))
        rec = W.WordSignRecognizer({})
        self.assertGreater(len(rec.templates["HELLO"]), 1)
        config.WORD_TRAINED = False
        self.assertEqual(len(W.WordSignRecognizer({}).templates["HELLO"]), 1)
        self.assertEqual(W.threshold_for("HELLO"), W.MATCH_THRESHOLD)

    def test_recogniser_on_unseen_signers(self):
        rng = np.random.default_rng(103)
        rec = W.WordSignRecognizer({})
        caught = top = wrong = 0
        for sid in IDS:
            rec.reset()
            best = dict.fromkeys(IDS, 0.0)
            frames = S.performance(sid, S.Style.random(rng, 1.0))
            for k, h in enumerate(frames):
                rec.update(h.raw, h.features, "Right", t=100 + k / S.FPS, frame_h=S.FH, pixels=h.pixels)
                if k % 6 == 0 or k == len(frames) - 1:
                    for o, v in rec.scores().items():
                        best[o] = max(best[o], v)
            caught += best[sid] >= W.threshold_for(sid)
            top += max(best, key=best.get) == sid
            wrong += sum(best[o] >= W.threshold_for(o) for o in IDS if o != sid)
        self.assertGreaterEqual(caught, 42)                          # >= 84 %
        self.assertGreaterEqual(top, 40)                             # right sign scores highest
        self.assertLessEqual(wrong / len(IDS), 0.6)                  # was ~1.2 before training

    def test_warped_shape_match_forgives_timing_not_order(self):
        a = np.zeros((W.K, 13))
        a[W.K // 2:] = 1.0                                          # the shape changes half-way
        late = np.zeros((W.K, 13))
        late[W.K // 2 + 2:] = 1.0                                   # ... two steps later
        backwards = 1.0 - a
        self.assertLess(W.warped_distance(late, a), 0.5 * float(np.mean(np.linalg.norm(late - a, axis=1))))
        self.assertGreater(W.warped_distance(backwards, a), 0.9)


if __name__ == "__main__":
    unittest.main()
