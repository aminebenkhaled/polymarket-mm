"""How much does the market maker earn, and how much is left later?"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pmm.markout import add_mid, markout
from pmm.stats import margin

HORIZONS = {"at trade": 0, "1 min": 60, "10 min": 600, "1 hour": 3600}
BLUE, GREY = "#257de0", "#666666"

trades = add_mid(pd.read_parquet("data/clean/trades.parquet"))
markets = pd.read_csv("data/clean/markets.csv", index_col="market")
trades["event"] = trades["market"].map(markets["event"])

# Leave out the markets that are almost decided.
usual_price = trades.groupby("market")["price"].transform("median")
trades = trades[usual_price.between(0.05, 0.95)]

for name, seconds in HORIZONS.items():
    trades[name] = markout(trades, seconds)

# Compare the same trades at every horizon.
trades = trades.dropna(subset=list(HORIZONS))
print(f"Trades: {len(trades):,}   Markets: {trades['market'].nunique()}   Events: {trades['event'].nunique()}")

rows = []
for name in HORIZONS:
    low, high = margin(trades[name], trades["event"])
    rows.append({"horizon": name, "gain": trades[name].mean(), "low": low, "high": high})
result = pd.DataFrame(rows).set_index("horizon")
print(result.round(2).to_string())

# Draw the result.
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
errors = [result["gain"] - result["low"], result["high"] - result["gain"]]
ax.errorbar(result.index, result["gain"], yerr=errors, color=BLUE, marker="o", linewidth=2, elinewidth=1.2)
for x, gain in enumerate(result["gain"]):
    ax.annotate(f"{gain:.2f}", (x, gain), xytext=(8, 6), textcoords="offset points")
ax.axhline(0, color=GREY, linewidth=1)
ax.set_ylim(-0.05, None)
ax.set_ylabel("Cents per share")
ax.set_title("What a market maker earns per trade, and what is left later", loc="left")
ax.spines[["top", "right", "bottom"]].set_visible(False)

Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/markout.png", dpi=150)