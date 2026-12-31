# When do your own trades break the chart?

A trader holding tomorrow's chart, run two ways in the [ABIDES](https://github.com/jpmorganchase/abides-jpmc-public) market simulator: on a fixed replay, and in the same market with its orders really in it.

Page: https://yashpatil25.github.io/replay-split/

- `market.py` runs one market, records it, and replays the recording.
- `experiment.py` holds the trading rule, the definition of the split, and the summary. The rules are at the top.
- `runs.jsonl` holds every market that was run. `docs/results.json` is the summary the page uses.
- `test.py` checks the replay by hand, checks that one share changes nothing in the live market, and checks the page's main numbers.

## Run it

Needs Python 3.10.

```
git clone https://github.com/jpmorganchase/abides-jpmc-public abides
git -C abides checkout f9cbe51342b7dedd9587e4e069040d68a5c6477f
pip install -r requirements.txt
```

Put `abides/abides-core` and `abides/abides-markets` on `PYTHONPATH`, then run `python test.py`. `python experiment.py summary` rebuilds the results from the saved runs. To run the markets again, delete `runs.jsonl` first and use `python experiment.py run`.

## Changes to ABIDES

The traders are ABIDES' own `rmsc04` crowd. `market.py` changes four things when it loads, without editing ABIDES:

- The hidden true value of the stock is drawn once per seed, so it doesn't change when an order is added. Rare large price shocks are left out.
- Each trader's random draws are fixed per wake-up, for the same reason.
- Order sizes come from the same mixture, but sampled with numpy instead of pomegranate.
- Seeds and times use 64-bit numbers on Windows.
