"""ui_toolkit: colour parsing, shape masks, ROI compositing, effects, widgets,
layout persistence, grid maths and the layout editor."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui import toolkit as ui  # noqa: E402


class ColorParsing(unittest.TestCase):
    def test_formats(self):
        red_bgr = (0, 0, 255)
        self.assertEqual(ui.parse_color("#FF0000"), red_bgr)
        self.assertEqual(ui.parse_color("#f00"), red_bgr)
        self.assertEqual(ui.parse_color("ff0000"), red_bgr)
        self.assertEqual(ui.parse_color("#FF0000CC"), red_bgr)          # alpha ignored
        self.assertEqual(ui.parse_color((255, 0, 0)), red_bgr)          # plain tuple = RGB
        self.assertEqual(ui.parse_color(ui.RGB(255, 0, 0)), red_bgr)
        self.assertEqual(ui.parse_color(ui.BGR(0, 0, 255)), red_bgr)
        self.assertEqual(ui.parse_color("white"), (255, 255, 255))
        self.assertEqual(ui.parse_color((300, -5, 0)), (0, 0, 255))      # clipped
        self.assertIsNone(ui.parse_color(None))

    def test_junk_raises(self):
        for junk in ("#12345", "nope", (1, 2), 42):
            with self.assertRaises(ValueError):
                ui.parse_color(junk)

    def test_mix_and_themes(self):
        self.assertEqual(ui.mix("#000000", "#FFFFFF", 0.5), (127, 127, 127))
        self.assertEqual(ui.mix("#000000", "#FFFFFF", 2.0), (255, 255, 255))
        self.assertIs(ui.get_theme("NEON_ARCADE"), ui.NEON_ARCADE)
        for th in ui.THEMES.values():
            for f in ("bg", "panel", "accent", "text", "good", "bad", "warn"):
                ui.parse_color(getattr(th, f))

    def test_gradients(self):
        g = ui.create_linear_gradient(100, 20, "#000000", "#FFFFFF", "horizontal")
        self.assertEqual(g.shape, (20, 100, 3))
        self.assertLess(g[10, 0, 0], 10)
        self.assertGreater(g[10, 99, 0], 245)
        v = ui.create_linear_gradient(10, 50, "#000000", "#FFFFFF", "vertical")
        self.assertLess(v[0, 5, 0], v[49, 5, 0])
        r = ui.create_radial_gradient(60, 60, "#FFFFFF", "#000000")
        self.assertGreater(int(r[30, 30, 0]), int(r[0, 0, 0]))


class ShapeMasks(unittest.TestCase):
    def test_rect_full(self):
        m = ui.shape_mask("rect", 40, 30)
        self.assertEqual(m.shape, (30, 40))
        self.assertAlmostEqual(float(m.mean()), 1.0, places=2)

    def test_circle_area(self):
        m = ui.shape_mask("circle", 100, 100)
        self.assertAlmostEqual(float(m.sum()), math.pi * 50 ** 2, delta=0.02 * math.pi * 50 ** 2)
        self.assertLess(m[0, 0], 0.05)
        self.assertGreater(m[50, 50], 0.95)

    def test_rounded_corners_and_pill(self):
        m = ui.shape_mask("rounded_rect", 100, 60, border_radius=20)
        self.assertLess(m[0, 0], 0.1)
        self.assertGreater(m[30, 50], 0.95)
        p = ui.shape_mask("pill", 120, 40)
        self.assertLess(p[0, 2], 0.1)

    def test_polygon_and_diamond(self):
        d = ui.shape_mask("diamond", 100, 100)
        self.assertAlmostEqual(float(d.mean()), 0.5, delta=0.03)
        hexa = ui.shape_mask("polygon", 100, 100, sides=6)
        self.assertTrue(0.55 < float(hexa.mean()) < 0.75)
        tri = ui.shape_mask("polygon", 100, 100, points=[(0, 1), (0.5, 0), (1, 1)])
        self.assertAlmostEqual(float(tri.mean()), 0.5, delta=0.05)

    def test_outline_has_hole(self):
        o = ui.shape_mask("rect", 50, 50, outline=3)
        self.assertGreater(o[1, 25], 0.9)
        self.assertLess(o[25, 25], 0.05)


class Compositing(unittest.TestCase):
    def test_alpha_blend_only_touches_roi(self):
        c = np.zeros((50, 50, 3), np.uint8)
        ui.composite(c, 10, 10, "#FFFFFF", np.full((10, 10), 0.5, np.float32))
        self.assertTrue(np.all(np.abs(c[10:20, 10:20].astype(int) - 128) <= 1))
        self.assertEqual(int(c[:10].sum()) + int(c[20:].sum()), 0)

    def test_clipping_off_canvas(self):
        c = np.zeros((20, 20, 3), np.uint8)
        ui.composite(c, -5, -5, "#FFFFFF", np.ones((10, 10), np.float32))
        self.assertEqual(int(c[0, 0, 0]), 255)
        self.assertEqual(int(c[6, 6, 0]), 0)
        ui.composite(c, 100, 100, "#FFFFFF", np.ones((10, 10), np.float32))   # fully outside

    def test_image_layer(self):
        c = np.zeros((20, 20, 3), np.uint8)
        layer = np.full((20, 20, 3), (10, 20, 30), np.uint8)
        ui.composite(c, 0, 0, layer, np.ones((20, 20), np.float32))
        self.assertEqual(tuple(int(v) for v in c[5, 5]), (10, 20, 30))

    def test_glow_spills_outside_shape(self):
        plain = np.zeros((100, 100, 3), np.uint8)
        ui.draw_shape(plain, "rect", (40, 40, 20, 20), "#FFFFFF")
        glow = np.zeros((100, 100, 3), np.uint8)
        ui.draw_shape(glow, "rect", (40, 40, 20, 20), "#FFFFFF",
                      effects=ui.Effects(glow_color="#00FF00", glow_radius=12))
        self.assertEqual(int(plain[50, 33].sum()), 0)
        self.assertGreater(int(glow[50, 33, 1]), 20)       # green halo left of the square

    def test_shadow_and_alpha(self):
        c = np.full((80, 80, 3), 200, np.uint8)
        ui.draw_shape(c, "rect", (20, 20, 20, 20), None,
                      effects=ui.Effects(shadow_offset=(10, 10), shadow_blur=4, shadow_alpha=0.8))
        self.assertLess(int(c[45, 45, 0]), 120)            # shadow darkens below-right
        c2 = np.zeros((10, 10, 3), np.uint8)
        ui.draw_shape(c2, "rect", (0, 0, 10, 10), "#FFFFFF", effects=ui.Effects(alpha=0.25))
        self.assertAlmostEqual(int(c2[5, 5, 0]), 64, delta=2)

    def test_flash_decays(self):
        f = ui.Flash(duration=1.0, peak=0.8)
        f.trigger(now=0.0)
        self.assertAlmostEqual(f.alpha(0.0), 0.8)
        self.assertLess(f.alpha(0.5), 0.8)
        self.assertEqual(f.alpha(1.0), 0.0)

    def test_progress_ring_and_bar_draw(self):
        c = np.zeros((100, 200, 3), np.uint8)
        ui.draw_radial_ring(c, (50, 50), 30, 6, 0.5, "#FFFFFF")
        self.assertGreater(int(c[20, 52].sum()), 0)        # top of ring drawn (starts at -90 deg)
        ui.draw_progress_bar(c, (100, 10, 90, 10), 0.5, "#FF0000", segments=5)
        self.assertGreater(int(c[15, 105, 2]), 100)
        self.assertLess(int(c[15, 185, 2]), 100)


class Widgets(unittest.TestCase):
    def test_button_hit_test_and_click(self):
        mgr = ui.UIManager()
        clicks, bg = [], []
        mgr.add(ui.UIButton("b", "B", rect=(10, 10, 100, 40), on_click=lambda b: clicks.append(b.id)))
        mgr.on_background_click(lambda x, y: bg.append((x, y)))
        self.assertIs(mgr.widget_at(50, 30), mgr.get("b"))
        self.assertIsNone(mgr.widget_at(150, 30))
        mgr.click_at(50, 30)
        mgr.click_at(300, 300)
        self.assertEqual(clicks, ["b"])
        self.assertEqual(bg, [(300, 300)])
        mgr.get("b").enabled = False
        mgr.click_at(50, 30)
        self.assertEqual(clicks, ["b"])

    def test_press_then_release_elsewhere_does_not_click(self):
        mgr = ui.UIManager()
        clicks = []
        mgr.add(ui.UIButton("b", "B", rect=(0, 0, 50, 50), on_click=lambda b: clicks.append(1)))
        mgr.handle_mouse(cv2.EVENT_LBUTTONDOWN, 10, 10)
        mgr.handle_mouse(cv2.EVENT_LBUTTONUP, 200, 200)
        self.assertEqual(clicks, [])

    def test_toggle_and_z_order(self):
        mgr = ui.UIManager()
        low = mgr.add(ui.UIButton("low", rect=(0, 0, 50, 50), z=0))
        high = mgr.add(ui.UIButton("high", rect=(0, 0, 50, 50), z=5, toggle=True))
        self.assertIs(mgr.widget_at(10, 10), high)
        mgr.click_at(10, 10)
        self.assertTrue(high.on)
        self.assertFalse(low.pressed)

    def test_anchor_follows_area(self):
        layout = ui.Layout(path="unused.json")
        mgr = ui.UIManager(layout=layout)
        b = mgr.add(ui.UIButton("b", size=(40, 20), anchor=("toolbar_area", 5, 5)))
        a = layout.get("toolbar_area")
        self.assertEqual(b.rect[:2], (a.x + 5, a.y + 5))
        a.set_rect((300, 300, a.w, a.h))
        self.assertEqual(b.rect[:2], (305, 305))

    def test_draw_all_widgets(self):
        mgr = ui.UIManager("CLEAN_SLATE")
        mgr.add(ui.UIButton("b", "Go", rect=(10, 10, 100, 40), shape="pill"))
        mgr.add(ui.UILabel("l", "hello", pos=(10, 60), bg="#000"))
        mgr.add(ui.UIBadge("g", "#1", rect=(10, 90, 60, 30)))
        mgr.add(ui.UIProgressBar("p", rect=(10, 130, 100, 12), value=0.5, label="HP"))
        mgr.add(ui.UIRadialRing("r", center=(200, 60), radius=30, value=0.7, label="A"))
        c = np.zeros((200, 300, 3), np.uint8)
        mgr.draw(c, 0.0)
        self.assertGreater(int(c.sum()), 0)


class LayoutPersistence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "layout_config.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_load_roundtrip(self):
        layout = ui.Layout.load(self.path)
        self.assertIn("local_player_area", layout.areas)
        layout.get("local_player_area").set_rect((11, 22, 333, 444))
        layout.get("opponent_slot_3").enabled = True
        layout.add(ui.UIArea("temp", 0, 0, 100, 100, persist=False))
        layout.save()
        data = json.loads(self.path.read_text())
        self.assertNotIn("temp", data["areas"])
        again = ui.Layout.load(self.path)
        self.assertEqual(again.get("local_player_area").rect, (11, 22, 333, 444))
        self.assertTrue(again.get("opponent_slot_3").enabled)

    def test_partial_and_broken_files(self):
        self.path.write_text(json.dumps({"areas": {"toolbar_area": {"x": 5}}}))
        layout = ui.Layout.load(self.path)
        self.assertEqual(layout.get("toolbar_area").x, 5)
        self.assertEqual(layout.get("toolbar_area").w, ui.default_areas()["toolbar_area"].w)
        self.path.write_text("{not json")
        self.assertEqual(ui.Layout.load(self.path).get("toolbar_area").rect,
                         ui.default_areas()["toolbar_area"].rect)

    def test_reset_and_min_size(self):
        layout = ui.Layout.load(self.path)
        a = layout.get("local_player_area")
        a.set_rect((0, 0, 1, 1))
        self.assertEqual((a.w, a.h), (a.min_w, a.min_h))
        layout.reset()
        self.assertEqual(layout.get("local_player_area").rect,
                         ui.default_areas()["local_player_area"].rect)

    def test_editor_drag_move_and_resize(self):
        layout = ui.Layout.load(self.path)
        ed = ui.LayoutEditor(layout, grid=10)
        ed.toggle()
        a = layout.get("opponent_matrix_area")
        (cx, cy, hs, _), (rx, ry, _, _) = ed._handles(a)
        x0, y0 = a.x, a.y
        ed.handle_mouse(cv2.EVENT_LBUTTONDOWN, cx + 2, cy + 2)
        ed.handle_mouse(cv2.EVENT_MOUSEMOVE, cx + 2 - 33, cy + 2 + 17)
        ed.handle_mouse(cv2.EVENT_LBUTTONUP, cx + 2 - 33, cy + 2 + 17)
        self.assertEqual((a.x, a.y), (round((x0 - 33) / 10) * 10, round((y0 + 17) / 10) * 10))
        w0 = a.w
        (_, _, _, _), (rx, ry, _, _) = ed._handles(a)
        ed.handle_mouse(cv2.EVENT_LBUTTONDOWN, rx + 2, ry + 2)
        ed.handle_mouse(cv2.EVENT_MOUSEMOVE, rx + 2 - 100, ry + 2)
        ed.handle_mouse(cv2.EVENT_LBUTTONUP, rx + 2 - 100, ry + 2)
        self.assertEqual(a.w, round((w0 - 100) / 10) * 10)          # snapped to the grid
        ed.handle_key(ord("g"))
        self.assertFalse(ed.snap)
        c = np.zeros((720, 1280, 3), np.uint8)
        ed.draw(c)                                      # renders without error
        ed.save()
        self.assertTrue(self.path.exists())

    def test_editor_ignores_events_when_inactive(self):
        ed = ui.LayoutEditor(ui.Layout.load(self.path))
        self.assertFalse(ed.handle_mouse(cv2.EVENT_LBUTTONDOWN, 100, 100))


class Fonts(unittest.TestCase):
    def test_boogaloo_is_the_game_font(self):
        for weight in ("regular", "semibold", "bold", "display"):
            path = ui.font_path(weight)
            self.assertTrue(path and path.endswith("Boogaloo-Regular.ttf"), (weight, path))
        self.assertGreater(ui.font_scale("regular"), 1.0)
        w, h = ui.text_size("Hello", 0.6)
        self.assertGreater(w, 20)


class GridMath(unittest.TestCase):
    EXPECTED = {0: (0, 0), 1: (1, 1), 2: (1, 2), 3: (2, 2), 4: (2, 2), 5: (2, 3), 6: (2, 3),
                7: (3, 3), 8: (3, 3), 9: (3, 3)}

    def test_grid_dims(self):
        for k, dims in self.EXPECTED.items():
            self.assertEqual(ui.grid_dims(k), dims, k)

    def test_subdivide_inside_and_disjoint(self):
        rect = (792, 72, 472, 560)
        for k in range(1, 10):
            tiles = ui.subdivide_grid(rect, k, gap=8, pad=8, top=22)
            self.assertEqual(len(tiles), k)
            rows, cols = ui.grid_dims(k, rect[2] - 16, rect[3] - 16 - 22)
            for (x, y, w, h) in tiles:
                self.assertGreaterEqual(x, rect[0])
                self.assertGreaterEqual(y, rect[1] + 22)
                self.assertLessEqual(x + w, rect[0] + rect[2])
                self.assertLessEqual(y + h, rect[1] + rect[3])
                self.assertGreater(w, 0)
                self.assertGreater(h, 0)
            for i, a in enumerate(tiles):
                for b in tiles[i + 1:]:
                    overlap = (a[0] < b[0] + b[2] and b[0] < a[0] + a[2]
                               and a[1] < b[1] + b[3] and b[1] < a[1] + a[3])
                    self.assertFalse(overlap, (k, a, b))
            self.assertEqual(len({t[2] for t in tiles}), 1)     # equal tile sizes
            self.assertEqual(len({t[0] for t in tiles}), cols if k > 1 else 1)

    def test_tall_area_stacks_landscape_tiles(self):
        tiles = ui.subdivide_grid((792, 72, 472, 560), 2, gap=8, pad=8, top=22)
        (x1, y1, w1, h1), (x2, y2, w2, h2) = tiles
        self.assertEqual(x1, x2)                 # player 2 directly above player 3
        self.assertLess(y1 + h1, y2)
        for k in range(1, 10):
            for (_, _, w, h) in ui.subdivide_grid((792, 72, 472, 560), k, top=22):
                self.assertGreaterEqual(w, h * 0.85, k)   # tiles are landscape-ish
        self.assertEqual(ui.grid_dims(2, 900, 300), (1, 2))   # a wide area stays side by side

    def test_opponent_tiles_detach(self):
        layout = ui.Layout(path="unused.json")
        tiles = ui.opponent_tile_rects(layout, 5)
        self.assertEqual([i for i, _, _ in tiles], [1, 2, 3, 4, 5])
        self.assertFalse(any(d for _, _, d in tiles))
        slot = layout.get("opponent_slot_2")
        slot.enabled = True
        slot.set_rect((10, 10, 200, 150))
        tiles = ui.opponent_tile_rects(layout, 5)
        self.assertEqual(tiles[1], (2, (10, 10, 200, 150), True))
        attached = [r for _, r, d in tiles if not d]
        self.assertEqual(len(attached), 4)
        self.assertEqual(attached, ui.subdivide_grid(layout.get("opponent_matrix_area").rect, 4, 8, top=22))


if __name__ == "__main__":
    unittest.main()
