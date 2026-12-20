"""Tests for Phase 1.2 continuous VAD -> music mapping and web resolution."""

import tomllib
import unittest

from m2m.ace import build_ace_config
from m2m.mapping import DIM_CENTROIDS, map_dimensions, map_emotion, nearest_label


class TestDimensionMapping(unittest.TestCase):
    def test_bpm_tracks_arousal(self):
        calm = map_dimensions(-0.3, -0.3, -0.1)
        hot = map_dimensions(-0.3, 0.5, 0.1)
        self.assertLess(calm.bpm, hot.bpm)
        self.assertEqual(calm.bpm, 70)   # 95 + 84 * -0.3 = 69.8 -> 70
        self.assertEqual(hot.bpm, 137)   # 95 + 84 * 0.5

    def test_bpm_clamped(self):
        self.assertEqual(map_dimensions(0, 1.0, 0).bpm, 160)
        self.assertEqual(map_dimensions(0, -1.0, 0).bpm, 60)

    def test_keyscale_hint(self):
        self.assertEqual(map_dimensions(0.0, 0, 0).keyscale, "C Major")
        self.assertEqual(map_dimensions(-0.6, 0, 0).keyscale, "A Minor")

    def test_caption_buckets(self):
        calm = map_dimensions(0, -0.5, -0.5)
        hot = map_dimensions(0, 0.5, 0.5)
        self.assertIn("slow calm", calm.caption)
        self.assertIn("sparse gentle", calm.caption)
        self.assertIn("energetic driving", hot.caption)
        self.assertIn("full-band", hot.caption)
        self.assertIn("instrumental", hot.caption)

    def test_source_and_display_label(self):
        p = map_dimensions(-0.546, 0.516, 0.544)  # ANGRY centroid
        self.assertEqual(p.source, "dimensions")
        self.assertEqual(p.label, "ANGRY")
        self.assertAlmostEqual(p.valence, -0.546)
        q = map_emotion("HAPPY")
        self.assertEqual(q.source, "label")
        self.assertEqual(q.dominance, 0.5)
        self.assertEqual(q.bpm, 120)

    def test_nearest_label_on_centroids(self):
        for lab, (v, a, d) in DIM_CENTROIDS.items():
            self.assertEqual(nearest_label(v, a, d), lab)

    def test_config_from_dimensions(self):
        cfg = tomllib.loads(build_ace_config(map_dimensions(-0.4, 0.5, 0.2), save_dir="/tmp/x", duration=30))
        self.assertEqual(cfg["task_type"], "text2music")
        self.assertTrue(cfg["instrumental"])
        self.assertEqual(cfg["duration"], 30)
        self.assertTrue(60 <= cfg["bpm"] <= 160)
        self.assertIn(cfg["keyscale"], ("C Major", "A Minor"))


class TestWebResolve(unittest.TestCase):
    def test_source_controls_dims_vs_label(self):
        from m2m.web import _resolve_params

        p = _resolve_params("HAPPY", None, 0.0, 0.5, 0.0, "dimensions")
        self.assertEqual(p.source, "dimensions")
        self.assertEqual(p.bpm, 137)

        q = _resolve_params("ANGRY", None, 0.0, 0.5, 0.0, "label")
        self.assertEqual(q.source, "label")
        self.assertEqual(q.label, "ANGRY")
        self.assertEqual(q.bpm, 132)

        r = _resolve_params(None, None, 0.0, 0.5, 0.0, "label")
        self.assertEqual(r.source, "dimensions")

    def test_caption_override(self):
        from m2m.web import _resolve_params

        p = _resolve_params(None, "custom prompt", 0.0, 0.5, 0.0, "dimensions")
        self.assertEqual(p.caption, "custom prompt")


class TestValenceProbe(unittest.TestCase):
    def test_probe_weights_load(self):
        import numpy as np

        from m2m.valence import PROBE_PATH, score_valence

        self.assertTrue(PROBE_PATH.exists())
        v = score_valence(np.zeros(1024, dtype=np.float32))
        self.assertTrue(-1.0 <= v <= 1.0)

    def test_signed_prefers_probe_valence(self):
        from m2m.dimensional import Dimensions

        d = Dimensions(arousal=0.5, dominance=0.5, valence=0.3, valence_probe=0.25)
        self.assertAlmostEqual(d.signed()[0], 0.25)
        d2 = Dimensions(arousal=0.5, dominance=0.5, valence=0.3)
        self.assertAlmostEqual(d2.signed()[0], -0.4)


if __name__ == "__main__":
    unittest.main()
