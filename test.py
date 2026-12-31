"""python test.py : about a minute, runs four simulated markets."""
import json
from pathlib import Path

import numpy as np

import market as m
from experiment import AHEAD, CLOSE, plan, split

# Replay by hand: buy 150 into 100 @ 11 and 100 @ 12, then sell 150 into 200 @ 10.
books = [([(10, 200)], [(11, 100), (12, 100)])] * 2
hold = lambda i, b: 150 if i == 0 else 0  # noqa: E731
assert m.replay(books, hold) == [(0, 100, 11), (0, 50, 12), (1, -150, 10)]
assert m.profit(m.replay(books, hold), 0) == (1500 - 1700, 0)
assert m.profit(m.replay(books, hold, depth=False), 0) == (1500 - 1650, 0)
assert m.profit([(0, 5, 10)], 12) == (10, 5), "open shares are counted at the last price"

# The rule: long before a rise, short before a fall, nothing near the end.
up = plan([0] * 10 + [100] * 20)
assert up[4] == 0 and up[5:10] == [1] * 5 and up[10:] == [0] * 20
assert plan([100] * 10 + [0] * 20)[7] == -1 and not any(plan(list(range(0, 300, 10)))[-(AHEAD + CLOSE):])

# The split: gaps of 0% at 10 and 20% at 1,000 cross 10% at 100. No crossing gives None.
assert abs(split([10, 10], [10, 8], [10, 1000]) - 100) < 1e-9
assert split([10, 10], [10, 9.5], [10, 1000]) is None

# Real market: same seed, same market. One share changes nothing. A large order changes the
# market only after it arrives, and its first fill is exactly the replay's.
rec = m.run(5)
one = lambda i, b: 1 if 10 <= i < 20 else 0  # noqa: E731
big = lambda i, b: 300 if 10 <= i < 20 else 0  # noqa: E731
assert m.run(5)["books"] == rec["books"]
small, large = m.run(5, one), m.run(5, big)
assert np.array_equal(m.mids(small["books"]), m.mids(rec["books"]))
assert small["fills"] == m.replay(rec["books"], one)
assert large["books"][:11] == rec["books"][:11] and large["books"][11:] != rec["books"][11:]


def first(fills):  # shares bought at each price; the market reports every matched order, the replay every price
    out = {}
    for i, q, p in fills:
        if i == 10:
            out[p] = out.get(p, 0) + q
    return out


assert first(large["fills"]) == first(m.replay(rec["books"], big)), (first(large["fills"]), first(m.replay(rec["books"], big)))

# Every saved run: the chart-price replay earns the same per share at every size.
runs = Path(__file__).with_name("runs.jsonl")
if runs.exists():
    for r in map(json.loads, runs.read_text().splitlines()):
        assert len({round(row["chart"][0] / row["size"], 6) for row in r["rows"]}) == 1
# The page's tables and headline numbers come from results.json.
docs = Path(__file__).with_name("docs")
res, page = json.loads((docs / "results.json").read_text()), (docs / "index.html").read_text(encoding="utf8")
for r in res["usual"]["by_size"]:
    cells = [f"{100 * r['share_of_volume']:.1f}%", f"<b>${r['live']:,.0f}</b>", f"${r['book']:,.0f}", f"${r['chart']:,.0f}"]
    assert f'<th scope="row">{r["size"]}</th>' + "".join(f"<td>{c}</td>" for c in cells) in page
for c in res.values():
    for k in ("book", "chart"):
        assert f"<b>{100 * (1 - c['by_size'][-1][k + '_gap']):.0f}%</b>" in page
s = res["usual"]["split"]
assert round(s["chart"]["size"], -1) == 120 and s["book"]["size"] is None and [round(x / 5) * 5 for x in s["chart"]["range"]] == [35, 230]
assert round(100 * res["usual"]["by_size"][-1]["direction_right"]) == 92 and res["usual"]["top_of_book"] == 100
print("ok")
