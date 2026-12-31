"""A trader who holds tomorrow's chart: what each replay promises, and what a reacting market pays.

Rules, fixed after a pilot on markets 1001 to 1008 and before running markets 1 to 60:
- Once a minute the trader looks five minutes ahead on the recorded chart. If the price there
  is more than 5 cents higher it holds +Q shares, if more than 5 cents lower -Q, otherwise none.
- It stops opening trades five minutes before the end, and uses that time to close.
- The split is the size where a replay's average profit is 10% above the reacting market's,
  measured against the replay's profit, on a straight line between tested sizes (log scale).
- The 95% range comes from resampling whole markets 5,000 times.

The two other crowds were added after seeing the main result, to test whether it depends on
the crowd. They use markets 1 to 30 and three sizes. A first try, with 60 followers or 25
value traders, was dropped: prices ran away before this trader did anything. The gentler
numbers were chosen on markets 1001 to 1008 without any trades by this trader. A market whose
own recording still moves more than $3 in a minute is skipped and counted.

    python experiment.py run        about 15 minutes on 8 cores, adds to runs.jsonl, can be resumed
    python experiment.py summary    writes docs/results.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RUNS = HERE / "runs.jsonl"
SIZES = [10, 30, 100, 200, 400, 800]
CROWDS = {"usual": {}, "followers": {"num_momentum_agents": 24}, "few_value": {"num_value_agents": 60}}  # usual: 12 and 102
JOBS = [("usual", s) for s in range(1, 61)] + [(c, s) for c in ("followers", "few_value") for s in range(1, 31)]
AHEAD, MOVE, CLOSE, LIMIT, BROKEN = 5, 5, 5, 0.10, 300


def plan(chart):
    n, out = len(chart), []
    for i in range(n):
        d = chart[i + AHEAD] - chart[i] if i < n - AHEAD - CLOSE else 0
        out.append(int(d > MOVE) - int(d < -MOVE))
    return out


def fill_gaps(x):
    for i in range(1, len(x)):
        if np.isnan(x[i]):
            x[i] = x[i - 1]
    return x


def one_market(job):
    import market as m

    crowd, seed = job
    rec = m.run(seed, **CROWDS[crowd])
    chart = fill_gaps(m.mids(rec["books"]))
    way, last, rows = plan(chart), chart[-1], []
    for q in SIZES if crowd == "usual" else [100, 400, 800]:
        decide = lambda i, books: q * way[i]  # noqa: E731
        live = m.run(seed, decide, **CROWDS[crowd])
        rows.append({
            "size": q,
            "live": m.profit(live["fills"], last),
            "book": m.profit(m.replay(rec["books"], decide), last),
            "chart": m.profit(m.replay(rec["books"], decide, depth=False), last),
            "traded": sum(abs(f[1]) for f in live["fills"]),
            "mids": [None if np.isnan(x) else x for x in m.mids(live["books"])],
        })
    top = [side[0][1] for b in rec["books"] for side in b if side]
    return {"crowd": crowd, "seed": seed, "volume": rec["volume"], "top": float(np.median(top)), "chart": list(chart), "plan": way, "rows": rows}


def split(replay, live, sizes=SIZES):
    """Size where the replay first overstates by LIMIT, or None. Inputs are averages by size."""
    gap = (np.asarray(replay) - np.asarray(live)) / np.abs(replay)
    for i, g in enumerate(gap):
        if g >= LIMIT:
            if i == 0:
                return float(sizes[0])
            a, b = np.log(sizes[i - 1]), np.log(sizes[i])
            return float(np.exp(a + (b - a) * (LIMIT - gap[i - 1]) / (g - gap[i - 1])))
    return None


def rng(x):
    return [None if not np.isfinite(v) else round(float(v), 4) for v in np.percentile(x, [2.5, 97.5], method="nearest")]


def summarise(everything):
    runs = [r for r in everything if np.max(np.abs(np.diff(r["chart"]))) <= BROKEN]
    sizes = [row["size"] for row in runs[0]["rows"]]
    got = {k: np.array([[row[k][0] / 100 for row in r["rows"]] for r in runs]) for k in ("live", "book", "chart")}
    pick = np.random.RandomState(0).randint(len(runs), size=(5000, len(runs)))
    boot = {k: v[pick].mean(1) for k, v in got.items()}
    move = [np.mean(np.abs(np.array(r["chart"])[5:] - np.array(r["chart"])[:-5])) for r in runs]
    out = {"markets": len(runs), "skipped": len(everything) - len(runs), "volume_per_minute": round(float(np.mean([r["volume"] for r in runs]) / 45)),
           "top_of_book": float(np.median([r["top"] for r in runs])), "five_minute_move": round(float(np.mean(move)), 1),
           "trades": round(float(np.mean([np.sum(np.diff([0] + r["plan"]) != 0) for r in runs])), 1), "by_size": [], "split": {}}
    for j, q in enumerate(sizes):
        rows, right = [r["rows"][j] for r in runs], []
        for x, r in zip(rows, runs):
            mids = np.array(x["mids"], float)
            right += [np.sign(mids[i + AHEAD] - mids[i]) == w for i, w in enumerate(r["plan"]) if w]
        d = {"size": q, "share_of_volume": round(float(np.mean([x["traded"] / r["volume"] for x, r in zip(rows, runs)])), 5),
             "left_open": sum(1 for x in rows if x["live"][1]), "direction_right": round(float(np.mean(right)), 3),
             "chart_error": round(float(np.mean([np.nanmean(np.abs(np.array(x["mids"], float) - np.array(r["chart"]))) for x, r in zip(rows, runs)])), 1)}
        for k in got:
            d[k], d[k + "_range"] = round(float(got[k][:, j].mean()), 2), rng(boot[k][:, j])
        for k in ("book", "chart"):
            d[k + "_gap"] = round(float(1 - got["live"][:, j].mean() / got[k][:, j].mean()), 4)
            d[k + "_gap_range"] = rng((boot[k][:, j] - boot["live"][:, j]) / np.abs(boot[k][:, j]))
        out["by_size"].append(d)
    for k in ("book", "chart"):
        many = [split(boot[k][i], boot["live"][i], sizes) for i in range(5000)]
        out["split"][k] = {"size": split(got[k].mean(0), got["live"].mean(0), sizes), "reached_in": sum(x is not None for x in many) / 5000,
                           "range": rng([np.inf if x is None else x for x in many])}
    return out


def summary():
    runs = sorted((json.loads(x) for x in RUNS.read_text().splitlines()), key=lambda r: (r["crowd"], r["seed"]))
    assert sorted(JOBS) == [(r["crowd"], r["seed"]) for r in runs], "not all markets have been run"
    out = {c: summarise([r for r in runs if r["crowd"] == c]) for c in CROWDS}
    (HERE / "docs").mkdir(exist_ok=True)
    (HERE / "docs" / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        done = {(json.loads(x)["crowd"], json.loads(x)["seed"]) for x in RUNS.read_text().splitlines()} if RUNS.exists() else set()
        with Pool(8) as pool, RUNS.open("a") as f:
            for r in pool.imap_unordered(one_market, [j for j in JOBS if j not in done]):
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(r["crowd"], r["seed"], flush=True)
    else:
        summary()
