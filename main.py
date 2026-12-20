"""Hourly Solana paper-trading bot for agent-fun/bars-replay/v1.

Strategy in one paragraph: start broadly invested so a rally is not missed
while history is still short, then every few hourly bars re-rank the seven
assets by multi-horizon momentum, trend position and realised volatility.
Capital migrates toward the strongest, calmest names (capped per symbol),
total exposure follows market breadth, and any holding that breaks its
trailing stop or falls clearly out of trend is sold.  A drawdown guard
cuts exposure when equity falls away from its peak.  Rebalancing uses a
dead-band so fees and slippage are not paid for noise.  The bot is purely
deterministic: no clock, no randomness, no network, no files.
"""

import json
import math
import sys

# --------------------------------------------------------------------------
# Tunables.  Weights are fractions of equity; returns are simple fractions.
# --------------------------------------------------------------------------
MAX_WEIGHT = 0.24          # stay a touch under the 25% harness cap
REBALANCE_EVERY = 6        # bars between full re-ranks
BAND = 0.04                # ignore target changes smaller than 4% of equity
MIN_TRADE_FRAC = 0.012     # never bother with trades under 1.2% of equity
COOLDOWN_BARS = 18         # after an exit, leave that symbol alone a while
SCORE_MIN = 0.12           # minimum momentum score to be buyable at all
MAX_NAMES = 4              # concentrate on the strongest few, not all seven
EXPOSURE_RAMP_UP = 0.30    # exposure may rise at most this much per rebalance
HOLD_SCORE = -0.30         # a held name above this is kept, not rotated out
STOP_LOSS = -0.035         # hard exit 3.5% under average cost
TRAIL_ARM = 0.03           # trailing stop arms after +3% from cost
TRAIL_GAP = 0.025         # ... and exits 2.5% under the best close seen
DRAWDOWN_SOFT = 0.06      # halve exposure past 6% peak-to-trough
DRAWDOWN_HARD = 0.10      # go mostly to cash past 10%
SLIPPAGE_BPS = 300         # generous cap: hourly crypto can gap between bars
# Calmer, deeper assets get a head start before any history exists; the
# meme names must earn their allocation through momentum instead.
PRIOR = {
    "SOL": 0.16,
    "WETH": 0.16,
    "JITOSOL": 0.14,
    "RAY": 0.10,
    "WIF": 0.08,
    "POPCAT": 0.07,
    "FARTCOIN": 0.07,
}


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def ema(values, span):
    """Exponential moving average of the tail of values (span in bars)."""
    if not values:
        return None
    k = 2.0 / (span + 1.0)
    out = values[0]
    for v in values[1:]:
        out += k * (v - out)
    return out


def ret_over(closes, bars):
    """Return over the last `bars` bars, or None without enough history."""
    if len(closes) <= bars or closes[-1 - bars] <= 0:
        return None
    return closes[-1] / closes[-1 - bars] - 1.0


def realised_vol(closes, bars=24):
    """Stdev of hourly log returns over the recent window."""
    window = closes[-(bars + 1):]
    if len(window) < 4:
        return 0.01
    logs = [math.log(b / a) for a, b in zip(window, window[1:]) if a > 0 and b > 0]
    if len(logs) < 3:
        return 0.01
    mean = sum(logs) / len(logs)
    var = sum((x - mean) ** 2 for x in logs) / len(logs)
    return max(math.sqrt(var), 0.0005)


def drawdown_now(closes, bars=48):
    """How far the latest close sits below the recent high (<= 0)."""
    window = closes[-bars:]
    if not window:
        return 0.0
    peak = max(window)
    return closes[-1] / peak - 1.0 if peak > 0 else 0.0


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}          # symbol -> (qty_units, cost_units)
        self.closes = {s: [] for s in self.symbols}
        self.best_close = {}         # symbol -> best close while held
        self.peak_equity = self.equity
        self.seq = -1
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.counter = 0
        self.started = False
        self.cooldown_until = {}     # symbol -> first seq it may be bought again
        self.last_exposure = None    # exposure used at the previous rebalance

    # -- accounting helpers -------------------------------------------------
    def price(self, symbol):
        """Latest close as a float in quote currency, or None."""
        hist = self.closes.get(symbol) or []
        if not hist:
            return None
        return hist[-1]

    def position_value(self, symbol):
        """Current value of a holding in quote units (int)."""
        qty_cost = self.positions.get(symbol)
        if not qty_cost or qty_cost[0] <= 0:
            return 0
        meta = self.meta[symbol]
        # closes are stored already scaled to quote currency floats, so
        # value = qty / 10^qty_scale * price, back into quote units.
        value = qty_cost[0] / (10 ** meta["qty_scale"]) * (self.price(symbol) or 0.0)
        return int(value * (10 ** self.quote_scale))

    def weight(self, symbol):
        if self.equity <= 0:
            return 0.0
        return self.position_value(symbol) / self.equity

    def next_id(self):
        self.counter += 1
        return "o%d" % self.counter

    # -- scoring ------------------------------------------------------------
    def score(self, symbol):
        """Momentum/trend score; higher is stronger.  None if no data."""
        closes = self.closes[symbol]
        if len(closes) < 3:
            return None
        r6 = ret_over(closes, 6)
        r12 = ret_over(closes, 12)
        r24 = ret_over(closes, 24)
        r3 = ret_over(closes, 3)
        # Shorter horizons count more: the final window is only 72 bars,
        # so a 24h trend that already reversed must not dominate.
        parts = []
        if r3 is not None:
            parts.append((0.30, r3 / 3.0))
        if r6 is not None:
            parts.append((0.35, r6 / 6.0))
        if r12 is not None:
            parts.append((0.25, r12 / 12.0))
        if r24 is not None:
            parts.append((0.10, r24 / 24.0))
        if not parts:
            return None
        total_w = sum(w for w, _ in parts)
        momentum = sum(w * v for w, v in parts) / total_w  # per-hour drift
        fast = ema(closes[-30:], 6)
        slow = ema(closes[-60:], 18)
        trend = 0.0
        if fast and slow and slow > 0:
            trend = clamp((fast / slow - 1.0) / 6.0, -0.004, 0.004)
        vol = realised_vol(closes)
        # Reward drift per unit of volatility, but keep raw drift in the
        # mix so a sleepy asset cannot outrank a genuine mover.
        return momentum * 60.0 + trend * 40.0 + momentum / max(vol, 0.002) * 0.35

    def market_regime(self):
        """(exposure 0..1, breadth) from cross-asset trend agreement."""
        votes = []
        drifts = []
        for symbol in self.symbols:
            closes = self.closes[symbol]
            if len(closes) < 7:
                continue
            r6 = ret_over(closes, 6)
            fast = ema(closes[-30:], 6)
            slow = ema(closes[-60:], 18)
            if r6 is None or not fast or not slow:
                continue
            votes.append(1.0 if (r6 > 0 and fast > slow) else
                         -1.0 if (r6 < 0 and fast < slow) else 0.0)
            drifts.append(r6 / 6.0)
        if not votes:
            return 0.55, 0.5
        breadth = sum(1 for v in votes if v > 0) / len(votes)
        bear = sum(1 for v in votes if v < 0) / len(votes)
        median_drift = sorted(drifts)[len(drifts) // 2]
        # Cash is a position: when nothing trends up, exposure collapses
        # instead of spreading money over the least-bad falling assets.
        exposure = 0.10 + 0.90 * breadth - 0.30 * bear
        exposure += clamp(median_drift * 120.0, -0.25, 0.25)
        if breadth == 0:
            exposure = min(exposure, 0.10)
        return clamp(exposure, 0.0, 0.97), breadth

    def target_weights(self):
        """Desired weight per symbol for this rebalance."""
        exposure, _breadth = self.market_regime()
        # Drawdown guard: protect the peak, because the guardrail fails
        # the whole entry past 25% and ranking is on net PnL.
        if self.peak_equity > 0:
            dd = 1.0 - self.equity / self.peak_equity
            if dd > DRAWDOWN_HARD:
                exposure = min(exposure, 0.10)
            elif dd > DRAWDOWN_SOFT:
                exposure *= 0.55
        # Risk comes off fast but goes back on slowly: a six-hour bounce
        # inside a downtrend must not refill the book in one rebalance.
        if self.last_exposure is not None:
            exposure = min(exposure, self.last_exposure + EXPOSURE_RAMP_UP)
        self.last_exposure = exposure
        scored = []
        for symbol in self.symbols:
            s = self.score(symbol)
            if s is not None:
                scored.append((symbol, s))
        if len(scored) < 3:
            # Not enough history yet: use the calm-asset prior, scaled to
            # the (deliberately modest) opening exposure.
            base = {s: PRIOR.get(s, 0.08) for s in self.symbols}
            total = sum(base.values()) or 1.0
            return {s: min(MAX_WEIGHT, exposure * w / total)
                    for s, w in base.items()}
        scored.sort(key=lambda item: item[1], reverse=True)
        # Softmax over scores with a floor: leaders get real size, the
        # tail keeps a toe-hold only while its own trend is not broken.
        weights = {}
        denom = 0.0
        raw = {}
        for rank, (symbol, s) in enumerate(scored):
            closes = self.closes[symbol]
            r6 = ret_over(closes, 6)
            r12 = ret_over(closes, 12)
            fast = ema(closes[-30:], 6)
            slow = ema(closes[-60:], 18)
            # Only assets in their own uptrend may be bought or topped up.
            # A weak score means cash beats it; ranking first among
            # fallers is not a reason to own anything.  The 12h check
            # keeps a brief bounce inside a downtrend from qualifying.
            in_uptrend = s > SCORE_MIN and (r6 is None or r6 > 0.0) and \
                (r12 is None or r12 > -0.01) and \
                (not fast or not slow or fast > slow)
            cooling = self.seq < self.cooldown_until.get(symbol, -1)
            if not in_uptrend or cooling or rank >= MAX_NAMES:
                raw[symbol] = 0.0
                continue
            vol = realised_vol(closes)
            calm = clamp(0.008 / max(vol, 0.002), 0.45, 1.6)
            value = math.exp(clamp(s, -1.5, 1.5)) * calm
            if rank >= 5:
                value *= 0.35
            raw[symbol] = value
            denom += value
        if denom <= 0:
            return {s: 0.0 for s in self.symbols}
        for symbol in self.symbols:
            weights[symbol] = min(MAX_WEIGHT, exposure * raw.get(symbol, 0.0) / denom)
        # Eligibility gates buying, not holding.  Rotating out of a name
        # merely because it slipped to fifth, or its score dipped under
        # the buy bar, pays fees to sell strength and rebuy it later.
        # A held name keeps its weight until its score is truly broken;
        # the hourly stops still guard it in between rebalances.
        score_of = dict(scored)
        for symbol in self.symbols:
            if weights[symbol] == 0.0 and symbol in self.positions:
                closes = self.closes[symbol]
                r6 = ret_over(closes, 6)
                if score_of.get(symbol, -9.0) > HOLD_SCORE and \
                        (r6 is None or r6 > -0.02):
                    weights[symbol] = min(MAX_WEIGHT, self.weight(symbol))
        # Redistribute what the per-symbol cap clipped to uncapped names,
        # once, so a strong tape still ends up fully invested.
        clipped = exposure - sum(weights.values())
        if clipped > 0.01:
            room = [s for s in self.symbols if 0.0 < weights[s] < MAX_WEIGHT - 0.005]
            for symbol in room:
                add = min(MAX_WEIGHT - weights[symbol], clipped / max(len(room), 1))
                weights[symbol] += add
                clipped -= add
                if clipped <= 0.001:
                    break
        return weights

    # -- order construction ---------------------------------------------------
    def sell_order(self, symbol, fraction=1.0):
        qty_cost = self.positions.get(symbol)
        if not qty_cost or qty_cost[0] <= 0:
            return None
        qty = int(qty_cost[0] * fraction)
        if qty <= 0:
            return None
        if fraction >= 0.999:
            qty = qty_cost[0]
        return {"side": "sell", "client_id": self.next_id(), "symbol": symbol,
                "qty": str(qty), "max_slippage_bps": SLIPPAGE_BPS}

    def buy_order(self, symbol, notional):
        notional = int(notional)
        if notional < max(self.min_notional, int(self.equity * MIN_TRADE_FRAC)):
            return None
        return {"side": "buy", "client_id": self.next_id(), "symbol": symbol,
                "notional_quote_units": str(notional),
                "max_slippage_bps": SLIPPAGE_BPS}

    def exits(self):
        """Stop-loss / trailing-stop / broken-trend sells, checked hourly."""
        orders = []
        for symbol in list(self.positions):
            qty, cost = self.positions[symbol]
            if qty <= 0 or cost <= 0:
                continue
            value = self.position_value(symbol)
            pnl = value / cost - 1.0 if cost else 0.0
            price = self.price(symbol)
            if price:
                self.best_close[symbol] = max(self.best_close.get(symbol, price), price)
            closes = self.closes[symbol]
            r6 = ret_over(closes, 6)
            fast = ema(closes[-30:], 6)
            slow = ema(closes[-60:], 18)
            trend_down = bool(fast and slow and fast < slow * 0.995
                              and r6 is not None and r6 < -0.015)
            trailing = False
            best = self.best_close.get(symbol)
            if pnl > TRAIL_ARM and best and price and price < best * (1.0 - TRAIL_GAP):
                trailing = True
            if pnl <= STOP_LOSS or trailing or (trend_down and pnl < -0.01):
                order = self.sell_order(symbol, 1.0)
                if order:
                    orders.append(order)
                    self.best_close.pop(symbol, None)
                    # No revenge re-entry: a stopped-out symbol must sit
                    # out half a day before momentum can buy it again.
                    self.cooldown_until[symbol] = self.seq + COOLDOWN_BARS
        return orders

    def on_batch(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            if symbol not in self.meta:
                continue
            scale = self.meta[symbol]["price_scale"]
            close = int(bar["c"]) / (10 ** scale)
            if close > 0:
                self.closes[symbol].append(close)
                if len(self.closes[symbol]) > 400:
                    self.closes[symbol] = self.closes[symbol][-400:]
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
            for p in account["positions"] if int(p["qty"]) > 0
        }
        self.peak_equity = max(self.peak_equity, self.equity)
        if self.seq < self.warmup:
            return []
        orders = self.exits()
        sold = {o["symbol"] for o in orders}
        due = (not self.started) or (self.seq % REBALANCE_EVERY == 0)
        if not due:
            return orders[:self.max_orders]
        self.started = True
        targets = self.target_weights()
        # Sells first in the list (their proceeds cannot fund buys in the
        # same reply, so buys are sized against cash actually on hand).
        for symbol in self.symbols:
            if symbol in sold:
                continue
            current = self.weight(symbol)
            target = targets.get(symbol, 0.0)
            if current - target > BAND and current > 0:
                frac = clamp((current - target) / current, 0.0, 1.0)
                order = self.sell_order(symbol, frac)
                if order:
                    orders.append(order)
                    sold.add(symbol)
        cash_left = self.cash
        # Buy the biggest shortfalls first.
        shortfalls = []
        for symbol in self.symbols:
            if symbol in sold:
                continue
            gap = targets.get(symbol, 0.0) - self.weight(symbol)
            if gap > BAND:
                shortfalls.append((gap, symbol))
        shortfalls.sort(reverse=True)
        for gap, symbol in shortfalls:
            want = int(gap * self.equity)
            spend = min(want, int(cash_left * 0.995))
            order = self.buy_order(symbol, spend)
            if order:
                orders.append(order)
                cash_left -= spend
            if len(orders) >= self.max_orders:
                break
        return orders[:self.max_orders]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot else []
            out.write(json.dumps(
                {"type": "reply", "seq": msg["seq"], "orders": orders},
                separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
