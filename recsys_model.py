"""The registered model hm.ml.als_recommender = ALS factors + the popular-items fallback (owner: D).

No Spark here: the model is loaded and served without a Spark session. 06d_ml_register_recommend saves the factors
with save_factors() and logs ALSRecommender with code_paths=["recsys_model.py"].
"""
import mlflow.pyfunc
import numpy as np
import pandas as pd


class ALSScorer:
    """Top-k articles by the ALS score x_u · y_i; customers without factors (cold start) get the popular items."""

    def __init__(self, customer_ids, customer_factors, article_ids, article_factors, popular, k=12):
        self.customer_pos = {str(c): i for i, c in enumerate(customer_ids)}
        self.customer_factors = np.asarray(customer_factors, dtype=np.float32)
        self.article_ids = np.asarray([str(a) for a in article_ids])
        self.article_factors = np.asarray(article_factors, dtype=np.float32)
        self.popular = [str(a) for a in popular]
        self.k = k

    def _fill(self, items):
        """Own items first, then popular ones not in the list yet, cut to k."""
        out = list(dict.fromkeys(list(items) + self.popular))
        return out[:self.k]

    def recommend(self, customer_ids, chunk=4096):
        customer_ids = [str(c) for c in customer_ids]
        known = list(dict.fromkeys(c for c in customer_ids if c in self.customer_pos))
        k = min(self.k, len(self.article_ids))
        found = {}
        for start in range(0, len(known), chunk):
            part = known[start:start + chunk]
            scores = self.customer_factors[[self.customer_pos[c] for c in part]] @ self.article_factors.T
            top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
            top = np.take_along_axis(top, order, axis=1)
            found.update(zip(part, (self.article_ids[row].tolist() for row in top)))
        return [self._fill(found.get(c, [])) for c in customer_ids]


def save_factors(path, customer_ids, customer_factors, article_ids, article_factors, popular, k=12):
    """One compressed .npz file. Ids are stored as ASCII bytes: 4x smaller than numpy unicode."""
    np.savez_compressed(
        path,
        customer_ids=np.array(customer_ids, dtype="S"),
        customer_factors=np.asarray(customer_factors, dtype=np.float32),
        article_ids=np.array(article_ids, dtype="S"),
        article_factors=np.asarray(article_factors, dtype=np.float32),
        popular=np.array(popular, dtype="S"),
        k=np.array(k))


def load_factors(path):
    d = np.load(path, allow_pickle=False)
    return ALSScorer(d["customer_ids"].astype(str), d["customer_factors"],
                     d["article_ids"].astype(str), d["article_factors"],
                     d["popular"].astype(str), int(d["k"]))


class ALSRecommender(mlflow.pyfunc.PythonModel):
    """Input: DataFrame with `customer_id`. Output: `customer_id`, `article_ids` (k article ids, best first)."""

    def load_context(self, context):
        self.scorer = load_factors(context.artifacts["factors"])

    def predict(self, context, model_input, params=None):
        ids = model_input["customer_id"].astype(str).tolist()
        return pd.DataFrame({"customer_id": ids, "article_ids": self.scorer.recommend(ids)})
