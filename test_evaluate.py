import json
import tempfile
import unittest
from pathlib import Path

from evaluate import char_similarity, evaluate_receipt, main, relative_numeric_score


class EvaluateTests(unittest.TestCase):
    def test_char_similarity_with_and_without_whitespace(self):
        with_ws = char_similarity("Toko Roti Ceri", "Ceri", ignore_whitespace=False)
        self.assertEqual(with_ws.edit_distance, 10)
        self.assertAlmostEqual(with_ws.similarity, 4 / 14)

        no_ws = char_similarity("Toko Roti Ceri", "Ceri", ignore_whitespace=True)
        self.assertEqual(no_ws.edit_distance, 8)
        self.assertAlmostEqual(no_ws.similarity, 4 / 12)

    def test_numeric_modes_differ_on_extra_zero(self):
        cs = char_similarity("14000", "140000")
        rs = relative_numeric_score(14000, 140000)
        self.assertAlmostEqual(cs.similarity, 5 / 6)
        self.assertEqual(rs, 0.0)

    def test_item_alignment_handles_missed_first_item(self):
        truth = {
            "merchant_name": "Toko Roti Ceri",
            "date": "2026-12-08",
            "items": [
                {"name": "Croissant", "qty": 1, "price": 15000, "total": 15000},
                {"name": "Salt Bread", "qty": 2, "price": 14000, "total": 28000},
            ],
            "subtotal": 43000,
            "tax": 0,
            "service_charge": 0,
            "discounts": 0,
            "grand_total": 43000,
        }
        pred = {
            "merchant_name": "Ceri",
            "date": "2026-12-08",
            "items": [
                {"name": "Salt Bread", "qty": 2, "price": 14000, "total": 28000},
            ],
            "subtotal": 28000,
            "tax": 0,
            "service_charge": 0,
            "discounts": 0,
            "grand_total": 28000,
        }
        res = evaluate_receipt(truth, pred, ignore_whitespace=False, case_sensitive=False)
        self.assertEqual(res["items"]["missed"], ["Croissant"])
        self.assertEqual(res["items"]["extra"], [])
        self.assertEqual(len(res["items"]["matched"]), 1)
        self.assertEqual(res["items"]["matched"][0]["char_avg"], 1.0)
        self.assertAlmostEqual(res["items"]["char_score"], 0.5)

    def test_cli_from_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cases = tmp_path / "cases"
            preds = tmp_path / "preds"
            results_dir = tmp_path / "results"
            cases.mkdir()
            preds.mkdir()

            sample = json.loads(
                (Path(__file__).resolve().parent / "template.json").read_text(encoding="utf-8")
            )
            sample["merchant_name"] = "Toko Roti Ceri"
            (cases / "r1.jpg").write_bytes(b"fake")
            (cases / "r1.json").write_text(json.dumps(sample), encoding="utf-8")
            (preds / "r1.json").write_text(json.dumps(sample), encoding="utf-8")

            exit_code = main(
                [
                    "--cases-dir",
                    str(cases),
                    "--from-predictions",
                    str(preds),
                    "--results-dir",
                    str(results_dir),
                    "--numeric-mode",
                    "both",
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue((results_dir / "r1.txt").exists())
            self.assertTrue((results_dir / "overall.txt").exists())
            self.assertIn("Toko Roti Ceri", (results_dir / "r1.txt").read_text(encoding="utf-8"))
            self.assertIn("Mean accuracy", (results_dir / "overall.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
