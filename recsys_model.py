"""The registered model hm.ml.als_recommender = ALS factors + the popular-items fallback (owner: D).

No Spark here: the model is loaded and served without a Spark session. 06d_ml_register_recommend saves the factors
with save_factors() and logs ALSRecommender with code_paths=["recsys_model.py"].
"""
import mlflow.pyfunc
import numpy as np
import pandas as pd


def top_k(user_factors, item_factors, k, chunk=4096):
    """Per chunk of users: (first row of the chunk, item positions of the k best x_u · y_i, their scores), best first."""
    k = min(k, len(item_factors))
    for start in range(0, len(user_factors), chunk):
        scores = user_factors[start:start + chunk] @ item_factors.T
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        top_scores = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-top_scores, axis=1, kind="stable")
        yield start, np.take_along_axis(top, order, axis=1), np.take_along_axis(top_scores, order, axis=1)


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
        rows = self.customer_factors[[self.customer_pos[c] for c in known]]
        found = {}
        for start, top, _ in top_k(rows, self.article_factors, self.k, chunk):
            found.update(zip(known[start:start + len(top)], (self.article_ids[row].tolist() for row in top)))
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
