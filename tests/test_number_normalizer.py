"""
Unit tests for Step 1: Financial Number Normalizer.
Covers French/EU/US/space formats, currency suffixes, and loud failure on ambiguous inputs.
"""

import sys
import unittest
from decimal import Decimal
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.number_normalizer import normalize_number, NumberNormalizationError


class TestNumberNormalizer(unittest.TestCase):
    """Test suite for normalize_number."""

    def test_required_prompt_formats(self):
        expected = Decimal("13840.98")
        samples = [
            "13840,98",
            "13 840,98",
            "13\u00a0840,98",
            "13\u202f840,98",
            "13.840,98",
            "13,840.98",
            "13840.98",
            "13 840.98",
        ]
        for s in samples:
            with self.subTest(sample=s):
                self.assertEqual(normalize_number(s), expected)

    def test_currency_suffixes_and_prefixes(self):
        self.assertEqual(normalize_number("13 840,98 MAD"), Decimal("13840.98"))
        self.assertEqual(normalize_number("13840.98 dh"), Decimal("13840.98"))
        self.assertEqual(normalize_number("13.840,98 DHS"), Decimal("13840.98"))
        self.assertEqual(normalize_number("13,840.98 EUR"), Decimal("13840.98"))
        self.assertEqual(normalize_number("13840,98 €"), Decimal("13840.98"))
        self.assertEqual(normalize_number("$1,234.50"), Decimal("1234.50"))

    def test_integers_zeros_and_small_decimals(self):
        self.assertEqual(normalize_number("0.20"), Decimal("0.20"))
        self.assertEqual(normalize_number("0,20"), Decimal("0.20"))
        self.assertEqual(normalize_number("0.125"), Decimal("0.125"))
        self.assertEqual(normalize_number("0,125"), Decimal("0.125"))
        self.assertEqual(normalize_number("13 840"), Decimal("13840"))
        self.assertEqual(normalize_number("1 234 567,89"), Decimal("1234567.89"))
        self.assertEqual(normalize_number("-1 250,00 MAD"), Decimal("-1250.00"))
        self.assertEqual(normalize_number(100), Decimal("100"))
        self.assertEqual(normalize_number(Decimal("42.50")), Decimal("42.50"))

    def test_ambiguous_strings_fail_loudly(self):
        ambiguous = [
            "13,840",
            "13.840",
            "1,000",
            "1.000",
            "125,000",
        ]
        for s in ambiguous:
            with self.subTest(ambiguous=s):
                with self.assertRaises(NumberNormalizationError):
                    normalize_number(s)

    def test_malformed_and_invalid_inputs_fail_loudly(self):
        invalid = [
            None,
            True,
            False,
            "",
            "   ",
            "N/A",
            "abc",
            "MAD",
            "1,23.45",
            "13.84,98",
            "1,234,56",
            "1.234.56",
            "13 84",
            "1 2345",
            "12..34",
            "12,,34",
            "12,34 XYZ",
            float("nan"),
            float("inf"),
        ]
        for bad in invalid:
            with self.subTest(bad=bad):
                with self.assertRaises(NumberNormalizationError):
                    normalize_number(bad)


if __name__ == "__main__":
    unittest.main()
