"""Draw one agitated night, seen by two of our market makers."""

import matplotlib.pyplot as plt
import pandas as pd

from pmm.backtest import SERVED, replay
from pmm.markout import add_mid, add_mid_before
from pmm.signs import add_signs
from pmm.strategy import FIXED, WIDEN

QUESTION = "Will Jannik Sinner win the 2026 Australian Open?"
BLUE, GREY = "#257de0", "#8a8a8a"

markets = pd.read_csv("data/clean/markets.csv", index_col="market")
market = markets.index[markets["question"] == QUESTION][0]
trades = add_signs(add_mid_before(add_mid(pd.read_parquet("data/clean/trades.parquet"))))
trades = trades[trades["market"] == market].dropna(subset=["mid_before"])
time = pd.to_datetime(trades["ts"], unit="s")
night = time.between("2026-01-23 12:00", "2026-01-24 12:00")

fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
top.step(time[night], 100 * trades["mid"][night], where="post", color=GREY)
top.set_ylim(0, 100)
top.set_ylabel("Price of YES, in cents")
top.set_title(QUESTION, loc="left")

for name, strategy, color in [("Fixed prices", FIXED, GREY), ("Wider when agitated", WIDEN, BLUE)]:
    gains, _ = replay(trades, strategy, markets.loc[market, "tick"], **SERVED["generous"])
    gains = pd.Series(gains, index=trades.index)[night]
    bottom.step(time[night], gains, where="post", color=color, linewidth=2)
    bottom.annotate(name, (time[night].iloc[-1], gains.iloc[-1]), xytext=(0, 8), textcoords="offset points", ha="right")
bottom.axhline(0, color=GREY, linewidth=0.8)
bottom.set_ylabel("Our gain, in dollars")
bottom.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d Jan\n%H:%M"))
for ax in (top, bottom):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig("figures/night.png", dpi=150)
