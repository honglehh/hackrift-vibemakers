"""Learn mode: choosing which words to practise (P), the how-to steps and the arrow cursor."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pygame  # noqa: E402

import config  # noqa: E402
from game import learn as game  # noqa: E402
from ui import toolkit as ui_toolkit  # noqa: E402
from asl import db  # noqa: E402


class TipSteps(unittest.TestCase):
    def test_then_splits_into_steps(self):
        self.assertEqual(game.tip_steps("C hand, then squeeze it closed into a fist and open again, "
                                        "like milking a cow."),
                         ["C hand", "Squeeze it closed into a fist and open again, like milking a cow"])

    def test_sentences_and_cap(self):
        steps = game.tip_steps("One. Two. Three. Four.")
        self.assertEqual(steps, ["One", "Two", "Three; Four"])
        self.assertEqual(game.tip_steps(""), [])


class RandomPromptOnly(unittest.TestCase):
    def setUp(self):
        self.conn = db.connect()
        self.addCleanup(self.conn.close)

    def test_only_picked_words_come_up(self):
        seen = {db.random_prompt(self.conn, style="spell", only={"CAT", "DOG"}).prompt_text
                for _ in range(40)}
        self.assertEqual(seen, {"CAT", "DOG"})

    def test_one_word_repeats_and_sign_style_skips_unsignable(self):
        self.assertEqual(db.random_prompt(self.conn, style="sign", only={"MILK"}, exclude_id=-5)
                         .prompt_text, "MILK")
        p = db.random_prompt(self.conn, style="sign", only={"MILK", "CAT"})
        self.assertEqual(p.prompt_text, "MILK")                     # CAT has no sign
        p = db.random_prompt(self.conn, style="sign", only={"CAT"})  # nothing playable: anything
        self.assertTrue(p.sequence)

    def test_playable_words(self):
        self.assertEqual({r["prompt_text"] for r in db.playable_words(self.conn, "sign", {"MILK", "CAT"})},
                         {"MILK"})
        self.assertEqual(len(db.playable_words(self.conn, "spell", {"MILK", "CAT"})), 2)


class Picker(unittest.TestCase):
    def setUp(self):
        conn = db.connect()
        self.rows = db.all_words(conn)
        conn.close()

    def test_keys(self):
        p = game.WordPicker(self.rows, {"MILK", "NOPE"}, "spell")
        self.assertEqual(p.sel, {"MILK"})                           # unknown words dropped
        p.key(pygame.K_SPACE)
        self.assertIn(self.rows[0]["prompt_text"], p.sel)
        p.key(pygame.K_RIGHT); p.key(pygame.K_DOWN)
        self.assertEqual(p.cur, 1 + p.COLS)
        p.key(pygame.K_n)
        self.assertEqual(p.sel, set())
        p.key(pygame.K_1)
        self.assertEqual(p.sel, {r["prompt_text"] for r in self.rows if r["difficulty"] == 1})
        p.key(pygame.K_1)
        self.assertEqual(p.sel, set())                              # pressing again unpicks the level
        p.key(pygame.K_a)
        self.assertEqual(len(p.sel), len(self.rows))
        self.assertEqual(p.key(pygame.K_RETURN), "close")

    def test_sign_style_greys_out_words_without_a_sign(self):
        p = game.WordPicker(self.rows, set(), "sign")
        cat = next(i for i, r in enumerate(self.rows) if r["prompt_text"] == "CAT")
        p.toggle(cat)
        self.assertEqual(p.sel, set())
        p.every()
        self.assertEqual(p.sel, {r["prompt_text"] for r in self.rows if r["sign_id"]})

    def test_click_and_draw(self):
        pygame.font.init()
        fonts = game.Fonts()
        surf = pygame.Surface((game.sc(game.W), game.sc(game.H)))
        p = game.WordPicker(self.rows, set(), "spell")
        p.draw(surf, fonts)
        chip = next(r for r, a in p.hit if a == 3)
        p.hover(*chip.center)
        self.assertEqual(p.cur, 3)
        p.click(*chip.center)
        self.assertEqual(p.sel, {self.rows[3]["prompt_text"]})
        done = next(r for r, a in p.hit if a == "done")
        self.assertEqual(p.click(*done.center), "close")
        for r, _ in p.hit:                                          # everything inside the camera card
            self.assertTrue(game.CAM_RECT.inflate(8, 8).contains(r), r)


class GamePicking(unittest.TestCase):
    def test_picked_words_are_saved_and_used(self):
        with mock.patch.object(config, "LEARN_WORDS", []), \
                mock.patch.object(config, "save_user_settings") as save:
            import argparse
            g = game.Game(argparse.Namespace(difficulty=None, mode="alphabet", style="spell"))
            self.addCleanup(g.conn.close)
            g.open_picker()
            g.picker.sel = {"CAT"}
            g.close_picker(0.0)
            save.assert_called_once()
            self.assertEqual(config.LEARN_WORDS, ["CAT"])
            self.assertEqual(g.mode, "word")                        # letters-only switches to words
            self.assertEqual(g.prompt.prompt_text, "CAT")
            g.next_prompt()
            self.assertEqual(g.prompt.prompt_text, "CAT")
            self.assertEqual(g.picked_playable(), 1)


class ArrowCursor(unittest.TestCase):
    def test_no_window_is_harmless(self):
        self.assertFalse(ui_toolkit.arrow_cursor("no such window 12345"))


if __name__ == "__main__":
    unittest.main()
