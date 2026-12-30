import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.legacy.prepare_emotion_data import assign_speaker_splits, parse_crema, parse_ravdess


class ParseTests(unittest.TestCase):
    def test_crema_selected_emotion(self):
        item = parse_crema(Path("1001_IEO_ANG_HI.wav"))
        self.assertIsNotNone(item)
        self.assertEqual(item.speaker_id, "1001")
        self.assertEqual(item.emotion, "angry")
        self.assertEqual(item.intensity, "HI")

    def test_crema_excluded_emotion(self):
        self.assertIsNone(parse_crema(Path("1001_IEO_HAP_HI.wav")))

    def test_ravdess_selected_emotion(self):
        item = parse_ravdess(Path("03-01-06-02-01-01-24.wav"))
        self.assertIsNotNone(item)
        self.assertEqual(item.speaker_id, "24")
        self.assertEqual(item.emotion, "fearful")
        self.assertEqual(item.intensity, "strong")

    def test_ravdess_excluded_emotion(self):
        self.assertIsNone(parse_ravdess(Path("03-01-03-02-01-01-24.wav")))


if __name__ == "__main__":
    unittest.main()
