"""Mapping tests: every emotion maps to a valid ACE-Step config."""

import tomllib
import unittest

from m2m.ace import build_ace_config
from m2m.emotion import EMOTIONS, normalize_emotion
from m2m.mapping import map_emotion

# keys that ACE-Step 1.5 cli.py reads (verified against its defaults dict)
ACE_KEYS = {
    "task_type", "caption", "lyrics", "instrumental", "vocal_language",
    "duration", "bpm", "keyscale", "seed", "use_random_seed", "thinking",
    "use_cot_metas", "use_cot_caption", "use_cot_lyrics", "use_cot_language",
    "inference_steps", "audio_format", "batch_size", "save_dir",
}


class TestMapping(unittest.TestCase):
    def test_all_emotions_map(self):
        for label in EMOTIONS:
            p = map_emotion(label)
            self.assertEqual(p.label, label)
            self.assertTrue(p.caption)
            self.assertTrue(-1.0 <= p.valence <= 1.0)
            self.assertTrue(-1.0 <= p.arousal <= 1.0)
            self.assertTrue(30 <= p.bpm <= 300)
            self.assertTrue(p.keyscale)

    def test_unknown_falls_back_to_neutral(self):
        self.assertEqual(map_emotion("WEIRD").label, "NEUTRAL")

    def test_normalize_emotion(self):
        self.assertEqual(normalize_emotion("<|HAPPY|>"), "HAPPY")
        self.assertEqual(normalize_emotion(""), "NEUTRAL")
        self.assertEqual(normalize_emotion("<|BOGUS|>"), "NEUTRAL")

    def test_config_parses_and_only_known_keys(self):
        for label in EMOTIONS:
            text = build_ace_config(map_emotion(label), save_dir="/tmp/x", duration=45)
            cfg = tomllib.loads(text)
            self.assertTrue(set(cfg) <= ACE_KEYS, set(cfg) - ACE_KEYS)
            self.assertEqual(cfg["task_type"], "text2music")
            self.assertEqual(cfg["lyrics"], "[Instrumental]")
            self.assertEqual(cfg["duration"], 45)
            self.assertTrue(cfg["instrumental"])

    def test_duration_bounds(self):
        cfg = tomllib.loads(build_ace_config(map_emotion("HAPPY"), save_dir="/tmp/x", duration=5))
        self.assertEqual(cfg["duration"], 10)
        cfg = tomllib.loads(build_ace_config(map_emotion("HAPPY"), save_dir="/tmp/x", duration=900))
        self.assertEqual(cfg["duration"], 600)


if __name__ == "__main__":
    unittest.main()
