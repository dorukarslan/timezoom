# Reading the answers

The examples use the synthetic vehicle day from [`examples/vehicle_day.py`](../examples/vehicle_day.py): six
signals over eight hours, with a motor overheat, a short voltage dip and a data gap.

```python
import vehicle_day

from timezoom import Lens

lens = Lens(vehicle_day.make(), units=vehicle_day.UNITS)
```

## Overview

```python
print(lens.overview(["motor_temp", "ignition"], budget=500))
```

```text
2026-03-02 08:00:00 to 2026-03-02 15:59:59 (UTC, 7h59m) | 55800 samples
All signals: 1 data gap(s): 14:06:39-14:21:40 (15m1s)
- motor_temp [°C]: n=27900 every ~1s; min 24 @08:00:00; max 109.4 @10:33:33; mean 52.5; first 24; last 24
- ignition: n=27900 every ~1s; states on 77%, off 23%; 8 changes
Timeline: each row lasts until the next one; rows are denser where signals change. Cells: mean[min..max], range shown only if it exceeds 5% of the signal's span; - = no data. A row's time is not the time of its extreme: see min and max above, or zoom in.
start|motor_temp|ignition
2026-03-02 08:00:00|24|off
08:09:45|54.1[24..58.1]|on (briefly off)
09:30:15|36.1[26.3..56.8]|off
09:49:45|44.6[26.3..57.7]|on (briefly off)
10:00:00|72[57.8..109.4]|on (briefly off)
11:30:15|53.9[42..70]|off
11:37:45|27.7[24..41.9]|off
12:09:45|45.7[24..49]|on (briefly off)
13:30:15|37.2[30.8..46.6]|off
13:39:45|44.4[30.7..53.3]|on (briefly off)
13:49:45|62.9[53.3..64.5]|on (briefly off)
15:30:15|33.6[24..62.2]|off
```

From top to bottom:

1. **Window**: start, end, time zone, duration and number of samples. If a request reached beyond the recording, it
   adds `no data before the start` or `no data after the end`. Up to two sampling distances are not worth a mention: a
   complete day of minutes ends at 23:59.
2. **Gaps** shared by all signals. A gap that affects one signal is listed with that signal.
3. **Statistics** per signal, from all raw samples. `@` gives the time of an extreme value.
4. **Timeline**: a row lasts until the next row starts. The date is written only when it changes. In the hour that
   happens twice when clocks go back, times carry their UTC offset, such as `02:30+02:00`.

In a timeline cell, `95.2[73.6..109.2]` means a mean of 95.2 with values between 73.6 and 109.2. The range is left
out when it is at most 5% of the signal's span in this view. `-` means no data. For states,
`on 60%/off 40%` gives the two most frequent ones, and `on (briefly off)` means that the second one covers less
than 1% of the samples.

When not everything fits, the answer says what is missing, for example
`2 varying signal(s) not shown; name them to see them.`

## Zoom

`zoom` answers like `overview` until every sample of the window fits the budget. Then it lists them exactly.

Evenly spaced samples state their distance once:

```python
print(lens.zoom("12:43:18", "12:43:24", ["pack_voltage"]))
```

```text
2026-03-02 12:43:18 to 2026-03-02 12:43:24 (UTC, 6s) | 7 samples, all shown exactly
@ = time of the next row; rows after it are 1s apart
pack_voltage[V]
@2026-03-02 12:43:18
374.2
373.9
304.1
303.7
303.8
304.6
374.2
```

`@` gives the time of the **next** row. It is repeated every 10 rows and after every irregular step.

Uneven samples carry an offset in seconds after the last `@`:

```python
uneven = Lens({"x": ([0, 1.5, 9, 9.2], [10, 11, 15, 12])})
print(uneven.zoom("start", "end"))
```

```text
1970-01-01 00:00:00 to 1970-01-01 00:00:09 (UTC, 9.2s) | 4 samples, all shown exactly
+ = seconds after the last @ time
+s|x
@1970-01-01 00:00:00.000
+0|10
+1.5|11
+9|15
+9.2|12
```

With several signals, an empty cell means that this signal has no sample at that time. A signal that starts late or
stops early in the window is named above the rows.

## Find

```python
print(lens.find("motor_temp", ">", 90, min_duration=60))
```

```text
motor_temp > 90°C for at least 1m | 2026-03-02 08:00:00 to 2026-03-02 15:59:59 (UTC, 7h59m)
1 interval(s), total 4m38s, 27900 samples checked
start|end|duration|peak
2026-03-02 10:31:14|10:35:52|4m38s|109.4
Not recorded, so not checked: 1 data gap(s): 14:06:39-14:21:40 (15m1s)
```

`Not recorded, so not checked` lists when data is missing. It is kept apart from the result, because a model tends to
read a hedged "0 intervals" as "yes, it happened". If nothing was found, the answer says so and gives the range of the
recorded values.

`start` and `end` are the first and last sample that meet the condition, so a single sample has a duration of
`0ms`. `peak` is the highest value of the interval; for the other operators it is `low`, the lowest. If there are
too many intervals for the budget, the longest are shown, and the total still counts all of them.

## At

```python
print(lens.at("min pack_voltage"))
print(lens.at("14:10", ["speed"]))
```

```text
At 2026-03-02 12:43:21 (UTC), min of pack_voltage: 303.7V
Each value is the last sample at or before this moment; @ gives its time if it is earlier
signal|value
speed [km/h]|49.5
soc [%]|55.5
motor_temp [°C]|47.5
pack_voltage [V]|303.7
current [A]|81.5
ignition|on
At 2026-03-02 14:10:00 (UTC)
Each value is the last sample at or before this moment; @ gives its time if it is earlier
signal|value
speed [km/h]|no data (last 68.5 @14:06:39, next 73.7 @14:21:40)
```

`first of 2 samples` after an extreme means that the signal reached that value more than once. `@` after a value gives
the time of its sample if there is none at the exact moment. `no data` means that the signal was silent, with the
samples before and after.

## Compare

```python
print(lens.compare("10:30", "10:37", "09:00", "09:20"))
```

```text
window: 2026-03-02 10:30:00 to 2026-03-02 10:37:00 (UTC, 7m)
baseline: 2026-03-02 09:00:00 to 2026-03-02 09:20:00 (UTC, 20m)
cells: mean [p5..p95]; shift in baseline standard deviations
signal|baseline|window|shift
motor_temp [°C]|57.3 [56.4..58]|95.2 [73.6..109.2]|+62.0 sd
soc [%]|83.08 [81.7..84.4]|70.94 [70.3..71.6]|-14.2 sd
pack_voltage [V]|386.55 [385.1..387.8]|378.26 [377.4..379.2]|-9.8 sd
speed [km/h]|62.3 [53..71.1]|90.4 [81.7..96.7]|+4.5 sd
current [A]|99.8 [82.6..116.1]|144.3 [127.8..157.6]|+4.1 sd
ignition|share of 'off': 0% -> 0%
```

Signals are sorted by how far their mean moved, in standard deviations of the baseline. `[p5..p95]` is the range
that holds the middle 90% of the samples. For state signals, the state whose share changed most is shown.

`coverage 49%` after a value means that only 49% of that window has data, so the comparison rests on less than it
seems.

The ranking points to what changed. It is not a significance test: a very quiet baseline makes small changes look
large.
