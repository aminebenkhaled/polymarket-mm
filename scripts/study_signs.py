"""Do the warning signs announce the bad trades?"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pmm.markout import add_mid, markout
from pmm.signs import add_signs
from pmm.stats import margin

BLUE = "#257de0"
LOCKED = pd.Timestamp("2026-01-25").timestamp()  # kept for the final test

trades = add_signs(add_mid(pd.read_parquet("data/clean/trades.parquet")))
markets = pd.read_csv("data/clean/markets.csv", index_col="market")
trades["event"] = trades["market"].map(markets["event"])

usual_price = trades.groupby("market")["price"].transform("median")
trades = trades[usual_price.between(0.05, 0.95)]

trades["gain_10min"] = markout(trades, 600)
trades["lost"] = markout(trades, 0) - trades["gain_10min"]
trades = trades.dropna(subset=["lost"])
trades = trades[trades["ts"] < LOCKED]
print(f"Trades: {len(trades):,}")

fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True, layout="constrained")
for ax, sign in zip(axes, ["volatility", "imbalance", "pace","burst"]):
    # With very few recent trades, the imbalance means nothing.
    known = trades[trades["pace"] >= 5] if sign == "imbalance" else trades
    low, high = known[sign].quantile([1 / 3, 2 / 3])
    group = np.select([known[sign] <= low, known[sign] <= high], ["low", "medium"], "high")

    rows = []
    for name in ["low", "medium", "high"]:
        part = known[group == name]
        bottom, top = margin(part["lost"], part["event"])
        rows.append({
            sign: name,
            "trades": len(part),
            "lost": part["lost"].mean(),
            "from": bottom,
            "to": top,
            "bad trades": f"{(part['gain_10min'] < -1).mean():.1%}",
        })
    result = pd.DataFrame(rows).set_index(sign)
    print(f"\nCuts: {low:.2f} and {high:.2f}")
    print(result.round(2).to_string())

    errors = [result["lost"] - result["from"], result["to"] - result["lost"]]
    ax.bar(result.index, result["lost"], yerr=errors, color=BLUE, width=0.6, error_kw={"elinewidth": 1})
    ax.set_title(sign.capitalize(), loc="left")
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("Cents lost after 10 minutes")
fig.savefig("figures/signs.png", dpi=150)