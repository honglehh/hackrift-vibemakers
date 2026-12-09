"""Sign coach (asl.coach) and the Learn-mode reference hand: advice between
letters, no advice for a correct shape, no flicker, hand fitted inside its card."""
import argparse
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asl import db  # noqa: E402
from asl.coach import Coach, advice  # noqa: E402

conn = db.connect()
SIGNS = db.load_signs(conn)
conn.close()


def ref(letter):
    return SIGNS[letter].canonical_landmarks


class Advice(unittest.TestCase):
    def test_correct_shape_gets_no_advice(self):
        for L in "ABCDEFGHIKLMNOPQRSTUVWXY":
            self.assertEqual(advice(ref(L), ref(L), L), [], L)

    def test_common_mixups(self):
        cases = {("K", "P"): "Point your fingers down",
                 ("U", "V"): "Spread your index and middle",
                 ("V", "U"): "Press your index and middle",
                 ("A", "B"): "Straighten all four fingers",
                 ("B", "A"): "Curl all four fingers",
                 ("D", "L"): "thumb out",
                 ("I", "Y"): "thumb out",
                 ("A", "S"): "thumb in across",
                 ("H", "G"): "Curl your middle finger"}
        for (live, target), want in cases.items():
            tips = advice(ref(live), ref(target), target)
            self.assertTrue(tips and want in tips[0], (live, target, tips))

    def test_names_the_letter_it_looks_like(self):
        tips = advice(ref("K"), ref("P"), "P", guess="K")
        self.assertTrue(tips[0].startswith("That looks like K."))


class Smoothing(unittest.TestCase):
    def test_hint_waits_then_holds(self):
        c = Coach(delay=0.3, hold=1.0)
        self.assertIsNone(c.update(ref("A"), ref("B"), "B", None, 0.0))   # not yet
        hint = c.update(ref("A"), ref("B"), "B", None, 0.4)
        self.assertIn("Straighten", hint)
        # a different mistake doesn't replace it straight away
        self.assertEqual(c.update(ref("U"), ref("V"), "V", None, 0.8), hint)
        self.assertIn("Spread", c.update(ref("U"), ref("V"), "V", None, 1.6))
        self.assertIsNone(c.update(None, ref("V"), "V", None, 2.0))        # hand gone


class ReferenceHand(unittest.TestCase):
    def test_every_letter_fits_centred_in_its_card(self):
        import numpy as np
        import pygame
        from game import learn as game
        pygame.init()
        box = pygame.Rect(100, 50, 180, 190)
        for L in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            fit, _ = game.hand_fit(ref(L), box)
            pts = np.array([fit(p) for p in np.asarray(ref(L)).reshape(21, 3)[:, :2]])
            lo, hi = pts.min(0), pts.max(0)
            self.assertTrue(box.left <= lo[0] and hi[0] <= box.right, L)
            self.assertTrue(box.top <= lo[1] and hi[1] <= box.bottom, L)
            centre = (lo + hi) / 2
            self.assertAlmostEqual(centre[0], box.centerx, delta=1.0)
            self.assertAlmostEqual(centre[1], box.centery, delta=1.0)
        surf = pygame.Surface((400, 300))
        game.draw_hand_diagram(surf, box, ref("P"))                      # draws without error
        game.draw_hand_diagram(surf, box, ref("K"), game.hand_fit(ref("P"), box)[0], live=True)

    def test_learn_mode_shows_coach_hint(self):
        import time
        import numpy as np
        import pygame
        from game import learn as game
        g = game.Game(argparse.Namespace(difficulty=None, mode="mixed", camera=0))
        g.prompt.sequence, g.step = ["B"], 0

        class Hand:
            handedness, features = "Right", ref("A")

        class Pred:
            label, top_label, confidence = None, "A", 0.8
        t0 = time.perf_counter()
        g.letter_started, g.cooldown_until = t0 - 5, 0
        for k in range(5):
            g.update({"t": t0 + k * .5, "hand": Hand(), "pred": Pred(),
                      "frame": np.zeros((4, 4, 3), np.uint8)}, [], t0 + k * .5)
        self.assertIn("Straighten all four fingers", g.coach_hint)


if __name__ == "__main__":
    unittest.main()
