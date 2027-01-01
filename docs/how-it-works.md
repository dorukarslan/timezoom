# How it works

## From data to answer

1. **Load.** Every signal becomes sorted times and values. Missing values are dropped and counted.
2. **Select.** A request picks signals and a window.
3. **Try raw.** `zoom` lists all samples if they fit the budget.
4. **Summarize.** Otherwise the answer consists of exact statistics and a timeline.

## Where the timeline is cut

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/cuts-dark.svg">
  <img width="100%" alt="Motor temperature over 8 hours, described with 1, 4, 10 and 24 rows. More rows follow the signal more closely." src="images/cuts-light.svg">
</picture>

The window is divided into at most about 2,000 small cells. The timeline starts as one row and is then split again
and again. Each step makes the cut that explains the most remaining variance:

- A **level shift** is one cut.
- A **short burst** needs two cuts. Because it costs two rows, it only wins if it explains more than twice as much.

Each signal is divided by its own variance, so a voltage in the hundreds does not outweigh a percentage. All
signals share the same cuts, so a row describes the same period for each of them.

The cuts are ranked. The first 10 are the best 10-cut summary this method finds, the first 20 add detail to it. That
makes it cheap to search for the largest number of rows that fits.

## How the budget is spent

- Statistics get up to half of the budget, the timeline the rest.
- If a useful timeline of at least 8 cuts does not fit, columns are dropped from the end, and the answer says so.
  Constant signals never take up a column.
- A timeline has at most 400 rows.

Tokens are counted with `count_tokens`. The built-in estimate needs no tokenizer and leans high for numeric tables.
Pass your model's tokenizer for an exact limit:

```python no-run
import tiktoken

encoding = tiktoken.get_encoding("o200k_base")
lens = Lens(df, count_tokens=lambda text: len(encoding.encode(text)))
```

## Stopping early

By default the timeline uses the whole budget. `Lens(data, min_row_gain=0.001)` stops once a further row would explain
less than 0.1% of the variation. In the synthetic data of the benchmark, whole overviews then cost:

| Data | Tokens | Error |
|---|---|---|
| Server load with bursts | 1,361 → 535 | 0.16 → 0.16 |
| Random walk | 1,260 → 726 | 0.12 → 0.19 |
| Steady sine | 1,292 → 1,109 | 0.14 → 0.16 |
| Vehicle day, 6 signals | 1,365 → 1,365 | 0.17 → 0.17 |

It is off by default, because its effect on the answers of a model has not been tested. Statistics, `find`, `at` and
`compare` are never affected.

## Many similar signals

When at least 8 signals differ only in the numbers of their names, such as `host001` to `host200`, TimeZoom compares them.
Those whose mean or standard deviation is far from the others are named first, and keep their statistics and timeline if
not all fit:

```python
import numpy as np

from timezoom import Lens

noise = np.random.default_rng(0)
hosts = {f"host{i:03d}": (range(600), noise.normal(95 if i == 173 else 30, 2, 600)) for i in range(200)}
print(Lens(hosts).overview().splitlines()[1])
```

```text
Unlike similar signals: host173 mean 95 (typical 30)
```

"Far" means more than 6 robust standard deviations from the median, and more than the usual fluctuation of these signals.

## What is exact and what is not

| Exact, from all raw samples | Reduced |
|---|---|
| Statistics and extremes | Timeline rows: mean and range per period |
| `find` and `compare` | |
| Raw windows | |

Means and percentiles are rounded for display.

## Known weaknesses

- **Fast oscillation.** Cuts follow the mean. When a vibration or an ECG gets stronger around the same mean, the
  timeline can miss when it started. Use `find` with a threshold, or add a signal such as a rolling standard
  deviation.
- **Spending the budget on noise.** The timeline keeps adding rows while they explain anything at all, so small
  fluctuations can use tokens that a shorter answer would save. Set [`min_row_gain`](#stopping-early) or lower `budget`.
- **Many signals, small budget.** Apart from [unusual ones among similar signals](#many-similar-signals), the first
  signals are kept, not the most interesting ones. Put important signals
  first, name them in the call, or raise the budget.
- **Events.** Aggregate them first, see [Loading data](loading-data.md#events-aggregate-them-first).

The [benchmarks](../README.md#benchmarks) measure how much of a signal survives, and how well two small models answer
questions about synthetic recordings. Larger models and real recordings have not been compared yet.
