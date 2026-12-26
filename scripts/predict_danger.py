"""Can a model see the bad trades coming better than volatility alone?"""

import pandas as pd
from sklearn.metrics import roc_auc_score

from pmm.markout import add_mid, markout
from pmm.model import HORIZON, caught, complex_model, simple_model, split_by_day
from pmm.signs import add_signs

DAYS = ["2026-01-22", "2026-01-23", "2026-01-24"]  # the 25th stays locked
THREE = ["volatility", "imbalance", "pace"]
FOUR = THREE + ["burst"]
MODELS = {
    "3 signs, complex": (complex_model, THREE),
    "4 signs, complex": (complex_model, FOUR),
    "4 signs, simple": (simple_model, FOUR),
}

trades = add_signs(add_mid(pd.read_parquet("data/clean/trades.parquet")))
usual_price = trades.groupby("market")["price"].transform("median")
trades = trades[usual_price.between(0.05, 0.95)]
trades["gain"] = markout(trades, HORIZON)
trades = trades.dropna(subset=["gain"])
trades["bad"] = trades["gain"] < -1

scores, tests = [], []
for day in DAYS:
    train, test = split_by_day(trades, day)
    tests.append(test)
    print(f"{day}: learn on {len(train):,}, test on {len(test):,} ({test['bad'].mean():.1%} bad)")

    risks = {"volatility alone": test["volatility"]}
    for name, (make, signs) in MODELS.items():
        model = make().fit(train[signs], train["bad"])
        risks[name] = model.predict_proba(test[signs])[:, 1]

    for name, risk in risks.items():
        bad = test["bad"].to_numpy()
        scores.append({"model": name, "AUC": roc_auc_score(bad, risk), "caught": caught(bad, risk)})

scores = pd.DataFrame(scores)
print("\nAverage over the three days")
print(scores.groupby("model", sort=False).mean().round(3).to_string())

# What does a dangerous moment really change?
tests = pd.concat(tests)
danger = tests["volatility"] >= tests["volatility"].quantile(0.9)
table = tests.groupby(danger.map({False: "calm 90%", True: "agitated 10%"}))["gain"]
print("\nGain of the market maker after 10 minutes, in cents")
print(table.agg(["mean", "std"]).round(2).to_string())