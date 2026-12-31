"""One simulated market, run with or without our orders, plus a replay of its recording.

The market is ABIDES' own rmsc04 crowd. Two things are pinned to the seed so that our
orders are the only difference between two runs: the path of the hidden true value, and
the random draws each trader makes at each wake-up.
"""
import json
import logging
import sys
import types

import numpy as np

# rmsc04 asks pomegranate for one thing: samples of order size. That release no longer
# installs here, so the same mixture is sampled with numpy instead.
class _Mixture:
    @classmethod
    def from_json(cls, text):
        m, spec = cls(), json.loads(text)
        m.parts = [(d["name"], *d["parameters"]) for d in spec["distributions"]]
        m.cum = np.cumsum(spec["weights"]) / np.sum(spec["weights"])
        return m

    def sample(self, random_state):
        name, a, b = self.parts[int(np.searchsorted(self.cum, random_state.random_sample()))]
        return float((random_state.lognormal if name == "LogNormalDistribution" else random_state.normal)(a, b))


sys.modules.setdefault("pomegranate", types.SimpleNamespace(GeneralMixtureModel=_Mixture))

# On Windows numpy's default whole number is 32-bit, too small for ABIDES' seeds and its
# nanosecond clock. Both are put back to 64-bit here, as on Linux.
_randint = np.random.randint
np.random.randint = lambda low, high=None, size=None, dtype="int64": _randint(low, high, size, dtype)

import pandas as pd  # noqa: E402
import abides_core.utils  # noqa: E402

abides_core.utils.str_to_ns = lambda text: int(pd.to_timedelta(text).value)

from abides_core import abides  # noqa: E402
from abides_core.kernel import Kernel  # noqa: E402
from abides_markets.agents import AdaptiveMarketMakerAgent, MomentumAgent, NoiseAgent, TradingAgent, ValueAgent  # noqa: E402
from abides_markets.configs import rmsc04  # noqa: E402
from abides_markets.messages.query import QuerySpreadResponseMsg  # noqa: E402
from abides_markets.oracles import SparseMeanRevertingOracle  # noqa: E402
from abides_markets.orders import Side  # noqa: E402
from abides_markets.utils import config_add_agents  # noqa: E402

Kernel.write_summary_log = lambda self: None  # otherwise every run leaves a file in ./log

SEC = 1_000_000_000
STEP = 60 * SEC          # one decision a minute
FIRST, STEPS = 10, 46    # first decision 10 minutes after the open, 46 decisions
DEPTH = 100_000          # ask for the whole book


def _pin(cls):
    original = cls.wakeup

    def wakeup(self, now):
        if not hasattr(self, "_base"):
            self._base, self._n = int(self.random_state.randint(2**31)), 0
        self._n += 1
        self.random_state = np.random.RandomState([self._base, self._n])
        return original(self, now)

    cls.wakeup = wakeup


for _cls in (ValueAgent, NoiseAgent, MomentumAgent, AdaptiveMarketMakerAgent):
    _pin(_cls)


class PinnedOracle(SparseMeanRevertingOracle):
    """The true value on a one-second grid, drawn once, with rmsc04's own parameters."""

    def pin(self, seed, symbol="ABM"):
        s, rng = self.symbols[symbol], np.random.RandomState([seed, 7])
        n, k = int((self.mkt_close - self.mkt_open) // SEC) + 1, np.exp(-s["kappa"] * SEC)
        sd = s["fund_vol"] * np.sqrt((1 - k * k) / (2 * s["kappa"]))
        self.path, noise = np.empty(n), rng.normal(0, sd, n)
        self.path[0] = s["r_bar"]
        for i in range(1, n):
            self.path[i] = s["r_bar"] + (self.path[i - 1] - s["r_bar"]) * k + noise[i]

    def advance_fundamental_value_series(self, now, symbol):
        i = min(max(int((now - self.mkt_open) // SEC), 0), len(self.path) - 1)
        return int(round(self.path[i]))


class Trader(TradingAgent):
    """Looks at the full book once a minute and trades to the position `decide` returns."""

    def __init__(self, decide, **kw):
        super().__init__(**kw)
        self.decide, self.books, self.fills, self.waiting = decide, [], [], False

    def get_wake_frequency(self):
        return 1  # wake as soon as the market opens

    def wakeup(self, now):
        ready = super().wakeup(now)
        if not self.mkt_open:
            return
        start = self.mkt_open + FIRST * STEP
        if now < start:
            self.set_wakeup(start)
        elif ready and len(self.books) < STEPS:
            self.waiting = True
            self.get_current_spread("ABM", depth=DEPTH)
            self.set_wakeup(start + (len(self.books) + 1) * STEP)

    def receive_message(self, now, sender, msg):
        super().receive_message(now, sender, msg)
        if self.waiting and isinstance(msg, QuerySpreadResponseMsg):
            self.waiting = False
            self.books.append((list(msg.bids), list(msg.asks)))
            want = self.decide(len(self.books) - 1, self.books) - self.get_holdings("ABM")
            if want:
                self.place_market_order("ABM", abs(want), Side.BID if want > 0 else Side.ASK, ignore_risk=True)

    def order_executed(self, order):
        super().order_executed(order)
        q = order.quantity if order.side.is_bid() else -order.quantity
        self.fills.append((len(self.books) - 1, q, order.fill_price))


def flat(i, books):
    return 0


def run(seed, decide=flat, end="10:30:00", **crowd):
    """Run the live market. With `flat` this is the recording: nobody but the crowd trades."""
    logging.disable(logging.CRITICAL)
    c = rmsc04.build_config(seed=seed, end_time=end, stdout_log_level="CRITICAL", log_orders=False,
                            book_logging=False, exchange_log_orders=False, **crowd)
    c["custom_properties"]["oracle"].__class__ = PinnedOracle
    c["custom_properties"]["oracle"].pin(seed)
    me = Trader(decide, id=len(c["agents"]), name="ME", type="Trader", starting_cash=0,
                random_state=np.random.RandomState(seed))
    c = config_add_agents(c, [me])
    state = abides.run(c)
    book = state["agents"][0].order_books["ABM"]
    open_, crowd = me.mkt_open + FIRST * STEP, 0
    for t, q in book.buy_transactions + book.sell_transactions:
        crowd += q if open_ <= t < open_ + (STEPS - 1) * STEP else 0
    return {"books": me.books, "fills": me.fills, "volume": crowd}


def mids(books):
    """Middle price at each decision; nan when one side of the market is empty."""
    return np.array([(b[0][0] + a[0][0]) / 2 if b and a else np.nan for b, a in books])


def replay(books, decide, depth=True):
    """The same trader on the recording, where nobody reacts.

    With depth, orders eat through the recorded book. Without it, every share trades at the
    recorded best price, which is all a price chart can tell you."""
    held, fills = 0, []
    for i in range(len(books)):
        want = decide(i, books[: i + 1]) - held
        for price, size in books[i][1] if want > 0 else books[i][0]:
            if not want:
                break
            q = int(np.sign(want)) * (min(abs(want), size) if depth else abs(want))
            fills.append((i, q, price))
            held, want = held + q, want - q
    return fills


def profit(fills, last_price):
    """Cents made, and shares left open at the end (counted at the recording's last price)."""
    left = sum(q for _, q, _ in fills)
    return left * last_price - sum(q * p for _, q, p in fills), left
