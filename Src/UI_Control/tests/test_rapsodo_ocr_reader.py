"""How the Rapsodo OCR reader turns a field into a number (RapsodoMetricsOCRV2/modes/pitching.py):
what is cleaned off the field, which texts count, and what happens when the engines disagree.
Drawn fields and stand-in engines: no Tesseract or EasyOCR run here."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

try:
    import Src.rapsodo.RapsodoMetricsOCRV2.modes.pitching as pitching
except ImportError:  # no pytesseract
    pitching = None

BACKGROUND = 175  # the captured screen is a dim gray, the digits near black


def field(digits_top=30, label=True, remnant=True):
    """A velocity field as captured: '75.1', the unit written upright beside it, the bottom of
    the label above clipped by the field's top edge."""
    image = np.full((100, 170, 3), BACKGROUND, np.uint8)
    # 121×51 px, from x = 8 to 129
    cv2.putText(image, "75.1", (8, digits_top + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (20, 20, 20), 6)
    if label:  # 'MPH' upright: three small letters stacked
        for row in range(3):
            cv2.rectangle(image, (140, 40 + row * 11), (147, 48 + row * 11), (110, 110, 110), -1)
    if remnant:  # the stem of the label's Y, cut by the top edge
        cv2.rectangle(image, (2, 0), (5, 6), (40, 40, 40), -1)
    return image


@unittest.skipIf(pitching is None, "pytesseract is not installed")
class CleanFieldTests(unittest.TestCase):
    def test_only_the_number_is_left(self):
        image = field()
        cleaned, cut = pitching._isolate_number(image)
        self.assertFalse(cut)
        self.assertTrue((cleaned[38:75, 138:150] > 150).all())  # the upright unit: gone
        self.assertTrue((cleaned[0:8, 0:8] > 150).all())  # the label's stem: gone
        digits = cleaned[25:85, 6:132]
        np.testing.assert_array_equal(digits, image[25:85, 6:132])  # the number: untouched

    def test_a_field_with_nothing_else_is_unchanged(self):
        image = field(label=False, remnant=False)
        cleaned, cut = pitching._isolate_number(image)
        self.assertFalse(cut)
        np.testing.assert_array_equal(cleaned, image)

    def test_a_number_cut_by_the_field_edge_is_reported(self):
        # The field rectangle sits too low: the tops of the digits are cut off.
        _, cut = pitching._isolate_number(field(digits_top=-14))
        self.assertTrue(cut)

    def test_a_cut_number_is_not_read(self):
        reader = pitching.PitchingOCRReader("mph", "in")
        screen = np.full((900, 1200, 3), BACKGROUND, np.uint8)
        with patch.object(reader, "_crop_field", return_value=field(digits_top=-14)), \
                patch.object(reader, "_read_field", return_value=75.1) as tesseract, \
                patch.object(reader, "_read_easyocr", return_value=75.1) as easyocr:
            self.assertIsNone(reader._read_numeric_field(screen, "velocity_mph", 1))
        tesseract.assert_not_called()
        easyocr.assert_not_called()

    def test_tesseract_gets_the_digits_upright_and_widened(self):
        image = pitching._clean_field(field(label=False, remnant=False))
        upright = pitching._upright(image, 4 / 3)
        self.assertEqual(upright.shape[0], image.shape[0])
        self.assertGreaterEqual(upright.shape[1], round(image.shape[1] * 4 / 3))


@unittest.skipIf(pitching is None, "pytesseract is not installed")
class EasyOcrTextTests(unittest.TestCase):
    parse = staticmethod(lambda text, name="velocity_mph": pitching.PitchingOCRReader._parse_number(text, name))

    def test_one_decimal_as_on_the_screen(self):
        self.assertEqual(self.parse("75.1"), 75.1)
        self.assertEqual(self.parse("121.5"), 121.5)
        self.assertIsNone(self.parse("75."))  # not 75.0
        self.assertIsNone(self.parse("75.11"))  # the upright unit read as a 1
        self.assertIsNone(self.parse("75.411"))

    def test_digits_alone_are_the_number_with_its_dot_lost(self):
        self.assertEqual(self.parse("751"), 75.1)
        self.assertEqual(self.parse("1215"), 121.5)
        self.assertEqual(self.parse("952", "spin_efficiency_pct"), 95.2)
        self.assertIsNone(self.parse("7"))

    def test_spin(self):
        self.assertEqual(self.parse("1848", "total_spin_rpm"), 1848)
        self.assertEqual(self.parse("18481", "total_spin_rpm"), 1848)  # the RPM label as a 1
        self.assertIsNone(self.parse("848", "total_spin_rpm"))
        self.assertIsNone(self.parse("18.48", "total_spin_rpm"))

    def test_pieces_are_joined_left_to_right_without_specks(self):
        box = lambda x: [[x, 0], [x + 10, 0], [x + 10, 20], [x, 20]]
        results = [(box(60), "2", 1.0), (box(0), "95.", 0.94), (box(40), "1", 0.37)]
        texts = pitching.PitchingOCRReader._easyocr_texts(results, "spin_efficiency_pct")
        self.assertIn(("95.2", 0.94), texts)
        self.assertNotIn("95.12", [text for text, _ in texts])


@unittest.skipIf(pitching is None, "pytesseract is not installed")
class EngineAgreementTests(unittest.TestCase):
    def read(self, tesseract, easyocr, name="spin_efficiency_pct"):
        reader = pitching.PitchingOCRReader("mph", "in")
        screen = np.full((900, 1200, 3), BACKGROUND, np.uint8)
        with patch.object(reader, "_crop_field", return_value=field(label=False, remnant=False)), \
                patch.object(reader, "_read_field", return_value=tesseract), \
                patch.object(reader, "_read_easyocr", return_value=easyocr):
            return reader._read_numeric_field(screen, name, 1)

    def test_agreeing_engines_give_the_value(self):
        self.assertEqual(self.read(95.2, 95.2), 95.2)

    def test_disagreeing_engines_give_nothing(self):
        # EasyOCR misread 95.2 as 49.2 / 93.2 on a captured screen; Tesseract had it right.
        self.assertIsNone(self.read(95.2, 93.2))

    def test_one_engine_alone_is_taken(self):
        self.assertEqual(self.read(None, 75.1, "velocity_mph"), 75.1)
        self.assertEqual(self.read(95.2, None), 95.2)


if __name__ == "__main__":
    unittest.main()
