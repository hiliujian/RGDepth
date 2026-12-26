import tempfile
import unittest
from pathlib import Path

from rgdepth.score import COUNTS, VIEWS, compare, load_runs, rank


class ScoreTests(unittest.TestCase):
    def test_signs_and_weather_order(self):
        b = {(v, w): (0.1, 2.0, 6.0, 0.8) for w in COUNTS for v in VIEWS}
        k = "multi", "night"
        b[k] = (0.2, 4.0, 12.0, 0.4)
        a = dict(b)
        a[k] = (0.1, 2.0, 6.0, 0.6)
        scores = compare(a, b)
        self.assertEqual(scores["single"], 0.0)
        self.assertAlmostEqual(scores["multi"], 0.5 / 3)
        self.assertAlmostEqual(scores["joint"], 0.5 / 6)

    def test_csv_contract(self):
        header = "tag,mode,data,view,weather,n,abs_rel,sq_rel,rmse,a1"
        lines = [
            f"A,pp,nu,{v},{w},{n},0.2,1,7,0.8" for v in VIEWS for w, n in COUNTS.items()
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runs.csv"

            def write(rows):
                path.write_text("\n".join([header, *rows]), encoding="utf-8")

            write(lines)
            ref = load_runs(path)["A", "pp"]
            self.assertEqual(rank([path], ref)[0]["joint"], 0)
            for rows in [
                lines[:-1],
                lines + lines[:1],
                [s.replace("4449", "4448") for s in lines],
                [s.replace("0.8", "80") for s in lines],
                [s.replace("0.8", "nan") for s in lines],
            ]:
                write(rows)
                with self.assertRaises(ValueError):
                    load_runs(path)


if __name__ == "__main__":
    unittest.main()
