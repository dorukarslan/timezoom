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
  fluctuations can use tokens that a shorter answer would save. Lower `budget` if you see this.
- **Many signals, small budget.** The first signals are kept, not the most interesting ones. Put important signals
  first, name them in the call, or raise the budget.
- **Events.** Aggregate them first, see [Loading data](loading-data.md#events-aggregate-them-first).

The [benchmarks](../README.md#benchmarks) measure how much of a signal survives. They do not measure how well a
model answers questions; that has not been tested yet.
