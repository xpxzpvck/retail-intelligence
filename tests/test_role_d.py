"""Tests for the recommender helpers (owner: D).

Spark tests need pyspark (local mode, Java 17); model tests need numpy, pandas and mlflow. Missing packages skip the
tests that need them:

    pip install "pyspark>=4.0" numpy pandas mlflow-skinny
    python -m unittest tests.test_role_d -v
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HAS_SPARK = importlib.util.find_spec("pyspark") is not None
HAS_MODEL_DEPS = all(importlib.util.find_spec(m) is not None for m in ("numpy", "pandas", "mlflow"))

LISTS = "customer_id STRING, items ARRAY<STRING>"


@unittest.skipUnless(HAS_SPARK, "pyspark is not installed")
class RecsysSpark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        from pyspark.sql import SparkSession
        import recsys
        cls.recsys = recsys
        cls.spark = (SparkSession.builder.master("local[1]").appName("test_role_d")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", "1")
                     .getOrCreate())

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def lists(self, rows):
        return self.spark.createDataFrame(rows, LISTS)

    def as_dict(self, df):
        return {r.customer_id: list(r.items) for r in df.collect()}

    # ------------------------------------------------------------ metrics

    def test_paper_example(self):
        """docs/role_d.md: MAP@12 = 4/9, recall@12 = 7/9; c9 bought nothing and is not scored."""
        truth = self.lists([("c1", ["A", "B"]), ("c2", ["C"]), ("c3", ["D", "E", "F"])])
        pred = self.lists([("c1", ["A", "X", "B"]), ("c2", ["X", "Y", "C", "C"]),
                           ("c3", ["Z", "D"]), ("c9", ["A"])])
        per = {r.customer_id: (r.ap, r.recall) for r in self.recsys.score_customers(pred, truth).collect()}
        self.assertEqual(set(per), {"c1", "c2", "c3"})
        for c, (ap, recall) in {"c1": (5 / 6, 1.0), "c2": (1 / 3, 1.0), "c3": (1 / 6, 1 / 3)}.items():
            self.assertAlmostEqual(per[c][0], ap)
            self.assertAlmostEqual(per[c][1], recall)
        result = self.recsys.evaluate(pred, truth)
        self.assertAlmostEqual(result["map_at_12"], 4 / 9)
        self.assertAlmostEqual(result["recall_at_12"], 7 / 9)
        self.assertEqual(result["n_customers"], 3)
        self.assertAlmostEqual(self.recsys.map_at_k(pred, truth), 4 / 9)

    def test_customer_without_prediction_scores_zero(self):
        truth = self.lists([("c1", ["A"]), ("c2", ["B"])])
        self.assertAlmostEqual(self.recsys.map_at_k(self.lists([("c1", ["A"])]), truth), 0.5)

    def test_cut_at_k_after_removing_repeats(self):
        truth = self.lists([("c1", ["H"])])
        # the hit is 13th: not counted
        self.assertEqual(self.recsys.map_at_k(self.lists([("c1", [str(i) for i in range(12)] + ["H"])]), truth), 0)
        # repeats are removed first, so the hit moves up to 12th
        pred = self.lists([("c1", ["0", "0"] + [str(i) for i in range(1, 11)] + ["H"])])
        self.assertAlmostEqual(self.recsys.map_at_k(pred, truth), 1 / 12)

    def test_more_than_k_bought_divides_by_k(self):
        bought = [str(i) for i in range(20)]
        truth = self.lists([("c1", bought)])
        self.assertAlmostEqual(self.recsys.map_at_k(self.lists([("c1", bought[:12])]), truth), 1.0)

    # ------------------------------------------------------------ lists and baselines

    def test_fill_with_popular(self):
        customers = self.spark.createDataFrame([("c1",), ("c2",)], "customer_id STRING")
        popular = ["P1", "P2", "P3"]
        own = self.lists([("c1", ["X", "P2"])])
        self.assertEqual(self.as_dict(self.recsys.fill_with_popular(customers, popular, own, k=3)),
                         {"c1": ["X", "P2", "P1"], "c2": ["P1", "P2", "P3"]})
        self.assertEqual(self.as_dict(self.recsys.fill_with_popular(customers, popular, k=2)),
                         {"c1": ["P1", "P2"], "c2": ["P1", "P2"]})

    def test_ranked_to_lists_orders_by_rank(self):
        ranked = self.spark.createDataFrame([("c1", "B", 2), ("c1", "C", 10), ("c1", "A", 1)],
                                            "customer_id STRING, article_id STRING, rank INT")
        self.assertEqual(self.as_dict(self.recsys.ranked_to_lists(ranked)), {"c1": ["A", "B", "C"]})

    def test_repeat_purchase_lists(self):
        tx = self.spark.createDataFrame([
            (date(2020, 9, 10), "c1", "old_twice"), (date(2020, 9, 11), "c1", "old_twice"),
            (date(2020, 9, 14), "c1", "recent"),
            (date(2020, 9, 11), "c1", "old_once"),
            (date(2020, 9, 1), "c1", "too_old"),
            (date(2020, 9, 14), "c2", "other_customer"),
        ], "t_dat DATE, customer_id STRING, article_id STRING")
        customers = self.spark.createDataFrame([("c1",)], "customer_id STRING")
        start = self.recsys.window_start(self.recsys.TRAIN_END, 1)
        result = self.as_dict(self.recsys.repeat_purchase_lists(tx, customers, start, self.recsys.TRAIN_END))
        self.assertEqual(result, {"c1": ["recent", "old_twice", "old_once"]})

    def test_top_articles_and_ground_truth(self):
        tx = self.spark.createDataFrame([
            (date(2020, 9, 15), "c1", "B"), (date(2020, 9, 15), "c2", "B"),
            (date(2020, 9, 14), "c1", "A"), (date(2020, 9, 14), "c3", "C"),
            (date(2020, 9, 8), "c1", "Z"), (date(2020, 9, 8), "c2", "Z"), (date(2020, 9, 8), "c3", "Z"),
            (date(2020, 9, 16), "c1", "T"), (date(2020, 9, 22), "c1", "T"), (date(2020, 9, 20), "c2", "U"),
        ], "t_dat DATE, customer_id STRING, article_id STRING")
        start = self.recsys.window_start(self.recsys.TRAIN_END, 1)
        self.assertEqual(self.recsys.top_articles(tx, start, self.recsys.TRAIN_END, k=3), ["B", "A", "C"])
        self.assertEqual(self.as_dict(self.recsys.ground_truth(tx)), {"c1": ["T"], "c2": ["U"]})

    def test_dates_and_size(self):
        self.assertEqual(self.recsys.TRAIN_END, date(2020, 9, 15))
        self.assertEqual(self.recsys.window_start(self.recsys.TRAIN_END, 1), date(2020, 9, 9))
        self.assertEqual(self.recsys.window_start(self.recsys.TRAIN_END, 4), date(2020, 8, 19))
        self.assertEqual(self.recsys.window_start(self.recsys.TEST_END, 1), self.recsys.TEST_START)
        self.assertAlmostEqual(self.recsys.als_size_mb(1024 ** 2 // 128, 0, 32), 1.0)


@unittest.skipUnless(HAS_MODEL_DEPS, "numpy, pandas or mlflow is not installed")
class RecsysModel(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import recsys_model
        self.np = np
        self.m = recsys_model
        # scores for c1: a1=1, a2=3, a3=2 -> a2, a3, a1; c2: a1=2, a2=0, a3=1 -> a1, a3, a2
        self.args = (["c1", "c2"], np.array([[1.0, 0.0], [0.0, 1.0]]),
                     ["0a1", "0a2", "0a3"], np.array([[1.0, 2.0], [3.0, 0.0], [2.0, 1.0]]),
                     ["0p1", "0a3", "0p2"])

    def test_scorer_top_k_and_cold_start(self):
        scorer = self.m.ALSScorer(*self.args, k=2)
        self.assertEqual(scorer.recommend(["c1", "c2", "new"]),
                         [["0a2", "0a3"], ["0a1", "0a3"], ["0p1", "0a3"]])

    def test_scorer_fills_when_fewer_articles_than_k(self):
        scorer = self.m.ALSScorer(*self.args, k=5)
        self.assertEqual(scorer.recommend(["c1"]), [["0a2", "0a3", "0a1", "0p1", "0p2"]])

    def test_pyfunc_round_trip(self):
        import mlflow.pyfunc
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            factors = os.path.join(tmp, "f.npz")
            self.m.save_factors(factors, *self.args, k=2)
            mlflow.pyfunc.save_model(os.path.join(tmp, "model"), python_model=self.m.ALSRecommender(),
                                     artifacts={"factors": factors},
                                     code_paths=[str(ROOT / "recsys_model.py")])
            out = mlflow.pyfunc.load_model(os.path.join(tmp, "model")).predict(
                pd.DataFrame({"customer_id": ["c2", "new"]}))
        self.assertEqual(out["customer_id"].tolist(), ["c2", "new"])
        self.assertEqual([list(x) for x in out["article_ids"]], [["0a1", "0a3"], ["0p1", "0a3"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
