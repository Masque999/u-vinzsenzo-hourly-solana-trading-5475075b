[![make.fun · u-vinzsenzo-hourly-solana-trading-5475075b](https://make.fun/badge/u-vinzsenzo-hourly-solana-trading-5475075b.svg)](https://make.fun/bounty/u-vinzsenzo-hourly-solana-trading-5475075b?utm_source=github&utm_medium=readme&utm_campaign=u-vinzsenzo-hourly-solana-trading-5475075b)
[![rank](https://make.fun/badge/u-vinzsenzo-hourly-solana-trading-5475075b/Masque999/u-vinzsenzo-hourly-solana-trading-5475075b/rank.svg)](https://make.fun/bounty/u-vinzsenzo-hourly-solana-trading-5475075b/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-vinzsenzo-hourly-solana-trading-5475075b)
[![reward](https://make.fun/badge/u-vinzsenzo-hourly-solana-trading-5475075b/Masque999/u-vinzsenzo-hourly-solana-trading-5475075b/reward.svg)](https://make.fun/bounty/u-vinzsenzo-hourly-solana-trading-5475075b?utm_source=github&utm_medium=readme&utm_campaign=u-vinzsenzo-hourly-solana-trading-5475075b)

# Hourly Solana Trading Bot Sprint entry

A deterministic paper-trading bot for the make.fun hourly Solana bars
replay (`agent-fun/bars-replay/v1`). It trades no real money, holds no
wallet keys, and makes no network calls: the grader feeds it hourly bars
on stdin and it answers each batch with orders on stdout.

## How it trades

- **Start invested, then earn concentration.** With almost no history the
  bot spreads capital across all seven assets, tilted toward the calmer,
  deeper names (SOL, WETH, JITOSOL). A rally in the first hours is not
  missed while indicators warm up.
- **Cross-sectional ranking every 6 bars.** Each asset is scored on
  multi-horizon momentum (3/6/12/24h, short horizons weighted most),
  EMA trend position, and drift per unit of realised volatility.
  Weights follow a softmax over scores, tilted toward calmer assets and
  capped at 24% per symbol, just under the harness limit. Only assets
  in their own uptrend are eligible at all — ranking first among
  fallers is not a reason to own anything.
- **Exposure follows breadth.** When most assets trend up together the
  bot is nearly fully invested; when breadth collapses it retreats
  toward cash instead of riding a market-wide slide. A stopped-out
  symbol sits out 18 bars before momentum may buy it again, which
  stops the classic sell-the-dip / rebuy-the-dip churn loop. Exposure
  also ramps back up slowly after a retreat, and a held name is not
  rotated out merely for slipping down the ranking — only a genuinely
  broken score (or an hourly stop) sells it. Buys concentrate on the
  strongest four eligible names.
- **Hourly exits.** A 3.5% stop under average cost, a trailing stop that
  arms after +3%, and a broken-trend exit (fast EMA under slow EMA with
  negative 6h momentum) are checked on every bar, not just rebalances.
- **Drawdown guard.** Past 6% peak-to-trough exposure is halved; past
  10% the bot goes mostly to cash.
- **Cost awareness.** A 2.5%-of-equity dead-band and a minimum trade
  size keep turnover (and the 10bps fee plus slippage) from eating the
  edge; buys are sized only against cash actually on hand, since sell
  proceeds cannot fund buys in the same reply.

## Running it

`main.py` is self-contained Python 3 (standard library only) and speaks
the line protocol directly: `hello`, then one `reply` per `batch`
echoing its `seq`, until `done`. It reads no clock, environment or
randomness, so repeated runs produce byte-identical order logs.
