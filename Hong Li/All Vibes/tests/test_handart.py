"""Line-art reference hands (asl.handart) and the Learn-mode outline overlay:
every letter renders, the image is translucent with the wrist inside it, and the
overlay follows a hand, waits without one, and hides with O."""
import argparse
import os
import sys
import time
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from asl import db  # noqa: E402
from asl.handart import render_hand  # noqa: E402

conn = db.connect()
SIGNS = db.load_signs(conn)
conn.close()


class RenderHand(unittest.TestCase):
    def test_every_letter_renders(self):
        for L, sign in SIGNS.items():
            for mirror in (False, True):
                img, (wx, wy) = render_hand(sign.canonical_landmarks, 80, mirror, L,
                                            halo=(255, 255, 255))
                self.assertEqual(img.dtype, np.uint8, L)
                self.assertEqual(img.shape[2], 4, L)
                h, w = img.shape[:2]
                self.assertTrue(0 <= wx < w and 0 <= wy < h, L)
                a = img[..., 3]
                self.assertGreater((a > 0).mean(), 0.05, L)       # something drawn
                self.assertGreater((a == 0).mean(), 0.05, L)      # with see-through space
                self.assertLess(int(a.max()), 255, L)             # never fully opaque

    def test_mirror_flips_the_hand(self):
        img, _ = render_hand(SIGNS["L"].canonical_landmarks, 80)
        flip, _ = render_hand(SIGNS["L"].canonical_landmarks, 80, mirror=True)
        cols = lambda im: np.nonzero(im[..., 3].sum(0))[0].mean() / im.shape[1]  # noqa: E731
        self.assertNotAlmostEqual(cols(img), cols(flip), places=2)

    def test_size_follows_palm(self):
        small, _ = render_hand(SIGNS["B"].canonical_landmarks, 60)
        big, _ = render_hand(SIGNS["B"].canonical_landmarks, 120)
        self.assertAlmostEqual(big.shape[0] / small.shape[0], 2, delta=0.3)


class Overlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pygame
        from game import learn as game
        cls.pg, cls.game = pygame, game
        pygame.init()
        cls.g = game.Game(argparse.Namespace(difficulty=None, mode="mixed", camera=0))
        cls.fonts = game.Fonts()

    def snap(self, hand):
        r = self.game.srect(self.game.CAM_RECT)
        return {"t": time.perf_counter(), "frame": np.zeros((r.h, r.w, 3), np.uint8),
                "frame_size": (1280, 720), "hand": hand, "pred": None, "dyn": {},
                "dyn_state": {}, "fps": 30.0, "rec": None}

    def lit(self, surf):
        r = self.game.srect(self.game.CAM_RECT)
        a = self.pg.surfarray.array3d(surf.subsurface(r))
        return int(a.sum())

    def test_draws_with_and_without_hand_and_hides(self):
        g, game = self.g, self.game
        g.prompt.sequence, g.step = ["B"], 0
        live = np.asarray(SIGNS["B"].canonical_landmarks).reshape(21, 3)
        pix = np.array([640.0, 560.0]) + live[:, :2] / np.linalg.norm(live[9, :2]) * 150

        class Hand:
            handedness, features, pixels = "Right", live.reshape(-1), pix

        surf = self.pg.Surface((game.sc(game.W), game.sc(game.H)))
        for hand in (Hand(), None):
            surf.fill((0, 0, 0))
            g._ov = None
            g.draw_overlay(surf, self.fonts, self.snap(hand))
            self.assertGreater(self.lit(surf), 0)
        # the outline sits on the wrist: something is drawn near it
        surf.fill((0, 0, 0))
        g._ov = None
        g.draw_overlay(surf, self.fonts, self.snap(Hand()))
        k = game.CAM_RECT.width / 1280
        wx = game.sc(game.CAM_RECT.x + pix[0, 0] * k)
        wy = game.sc(game.CAM_RECT.y + pix[0, 1] * k)
        near = self.pg.surfarray.array3d(surf)[int(wx) - 20:int(wx) + 20, int(wy) - 40:int(wy)]
        self.assertGreater(int(near.sum()), 0)
        # O (show_overlay) switches it on and off in the camera view
        shown = []
        for on in (True, False):
            g.show_overlay, g._ov = on, None
            surf.fill((0, 0, 0))
            g.draw_camera(surf, self.fonts, self.snap(Hand()))
            a = self.pg.surfarray.array3d(surf)
            shown.append(int(a[int(wx) - 20:int(wx) + 20, int(wy) - 40:int(wy)].sum()))
        g.show_overlay = True
        self.assertGreater(shown[0], 0)
        self.assertEqual(shown[1], 0)


if __name__ == "__main__":
    unittest.main()
