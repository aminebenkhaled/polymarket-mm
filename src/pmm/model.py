"""Predict which trades will go wrong for the market maker."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

HORIZON = 600  # the answer is known 10 minutes after the trade


def split_by_day(trades, day):
    """Learn on everything before the day, test on the day itself.

    The last 10 minutes before the day are left out: their answer uses
    prices that belong to the test.
    """
    start = pd.Timestamp(day).timestamp()
    train = trades[trades["ts"] < start - HORIZON]
    test = trades[(trades["ts"] >= start) & (trades["ts"] < start + 86400)]
    return train, test


def simple_model():
    """Logistic regression: a weighted sum of the signs."""
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression())


def complex_model():
    """Gradient boosting: many small decision trees, each fixing the last."""
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=300, random_state=0
    )


def caught(bad, risk, share=0.1):
    """Share of the bad trades found among the riskiest 10%."""
    riskiest = risk >= np.quantile(risk, 1 - share)
    return bad[riskiest].sum() / bad.sum()