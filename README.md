# When should a market maker be careful? Evidence from Polymarket

A market maker posts a buying price and a selling price, and earns the gap between them. Its danger is
the client who trades just before the price moves. This project uses 478,000 real trades to ask two
questions: can those moments be seen coming, and does it help to widen the prices when they do?

**Short answer.** Recent volatility is enough to see the risk coming. A market maker that widens its
prices when volatility rises divided the loss of its worst market by about 9 or more, on a day kept
aside for the final test. Its total gain was about the same or better, depending on the assumptions.

![One agitated night, seen by two market makers](figures/night.png)

*A quiet market earns about a dollar an hour, then one hour costs more than 300 dollars. The market
maker with wider prices also fell, but much less. It then recovered, partly because the price came back.*

## What I found

**Market makers keep part of the gap.** They earn 0.53 cents per share at the time of the trade, and
0.32 cents are left an hour later (95% interval: 0.13 to 0.44).

**Volatility announces the risk, not the loss.** The most agitated 10% of the trades contain 68% of the
bad ones (more than 1 cent lost after 10 minutes). But their average gain is not lower, because market
makers already charge more at those moments. What changes is the spread of the results: 7 times larger.

**More complex models did not help.** Tested on three later days:

| | AUC | Bad trades found in the riskiest 10% |
|---|---:|---:|
| Volatility alone | 0.898 | 68% |
| Logistic regression, 4 signs | 0.901 | 69% |
| Gradient boosting, 4 signs | 0.889 | 63% |

**Trades come in bursts.** A Hawkes process finds that 32% of the trades in a typical market are
triggered by an earlier one, within about 30 seconds. On trades placed at random, it finds none. This
describes the market well, but adds little to predict bad trades.

## The final test

Two market makers replay the trades. One keeps a fixed gap, the other adds half a cent on each side for
every cent of recent volatility. The settings were chosen on 22 to 24 January, and the
[prediction](PREDICTION.md) was written before opening 25 January.

There is no order book, so nobody can say which clients would have come. I use three rules: our price is
as good and we take the whole order (generous), as good and we take a quarter (shared), or strictly
better (strict).

| Rule | Prices | Total gain | Worst drop | Worst market |
|---|---|---:|---:|---:|
| Generous | Fixed | $1,063 | $163 | -$110 |
| | Wider | $1,062 | $38 | **-$12** |
| Shared | Fixed | $418 | $245 | -$149 |
| | Wider | $552 | $29 | **-$7** |
| Strict | Fixed | -$246 | $298 | -$113 |
| | Wider | $90 | $42 | **-$12** |

The risk falls under every rule. The difference in total gain is only clear under the strict one.

## Four traps in the data

- **Copies.** 56% of the raw rows were repeated, because the API returned its last page again and again.
- **Two buyers.** A YES buyer is often matched with a NO buyer. Everything is converted to YES (buying NO
  at 0.51 is selling YES at 0.49). Bought and sold shares then match in 99.3% of the trades.
- **Who is the client?** When one client takes several offers, its size equals the sum of the others. For
  the other trades, I use the tick rule, which is right 90% of the time where the answer is known.
- **The future.** Every sign uses earlier seconds only, and a test checks that changing a trade does not
  change its own signs.

## Limits

- The final test covers one morning. An earlier version of this project had already used these dates.
- No market in the sample had ended, so the final jump to 0 or 1 is not measured.
- Without an order book, the total gain depends heavily on the rule. The result on risk does not.
- The tick rule is an estimate. The true client is recorded on the blockchain and could replace it.
- Fees, delays and the effect of our own orders are ignored.

## Run it

```bash
pip install -e ".[dev]"
python -m pytest

python scripts/measure_markout.py   # what a market maker earns
python scripts/study_signs.py       # which signs announce bad trades
python scripts/study_bursts.py      # Hawkes process
python scripts/predict_danger.py    # simple and complex models
python scripts/run_backtest.py      # the three market makers, 22 to 24 January
```

The cleaned trades are included, without any wallet address. `clean_data.py`, `check_tick_rule.py` and
`find_clients.py` need the raw files, which are not included because they contain wallet addresses.

This follows a team project at CentraleSupélec. The pricing rule is a simplified version of Avellaneda
and Stoikov, *High-frequency trading in a limit order book* (2008).
