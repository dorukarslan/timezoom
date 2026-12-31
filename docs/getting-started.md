# Getting started

## Install

TimeZoom needs Python 3.10 or newer.

```bash
pip install timezoom                # the library, needs only numpy
pip install "timezoom[langchain]"   # plus LangChain tools
pip install "timezoom[mcp]"         # plus the command line and the MCP server
```

## Load a recording

A `Lens` holds one recording: one or more signals over time. This page uses a 40-minute run with one sample per
second and three hard intervals.

```python
import numpy as np
import pandas as pd

from timezoom import Lens

seconds = np.arange(2400)
hard = (seconds % 600 >= 420) & (seconds < 1800)  # three intervals of three minutes
run = pd.DataFrame(
    {
        "heart_rate": np.where(hard, 172, 141) + seconds // 600,  # rises a little over time
        "speed": np.where(hard, 15.5, 10.2),
    },
    index=pd.date_range("2026-05-03 07:30", periods=2400, freq="s"),
)

lens = Lens(run, units={"heart_rate": "bpm", "speed": "km/h"})
```

## Look at all of it

```python
print(lens.overview())
```

```text
2026-05-03 07:30:00 to 2026-05-03 08:09:59 (UTC, 39m59s) | 4800 samples
- heart_rate [bpm]: n=2400 every ~1s; min 141 @07:30:00; max 174 @07:57:00; mean 149.5; first 141; last 144
- speed [km/h]: n=2400 every ~1s; min 10.2 @07:30:00; max 15.5 @07:37:00; mean 11.39; first 10.2; last 10.2
Timeline: each row lasts until the next one; rows are denser where signals change. Cells: mean[min..max], range shown only if it exceeds 5% of the signal's span; - = no data. A row's time is not the time of its extreme: see min and max above, or zoom in.
start|heart_rate|speed
2026-05-03 07:30:00|141|10.2
07:37:00|172|15.5
07:39:08|172|15.5
07:40:00|142|10.2
07:47:00|173|15.5
07:49:08|173|15.5
07:50:00|143|10.2
07:57:00|174|15.5
07:57:48|174|15.5
07:59:56|174|15.5
08:00:00|144|10.2
```

This is the text a model gets. The three intervals are visible although the run has 4,800 values.
[Reading the answers](answers.md) explains every part.

## Zoom in

```python
print(lens.zoom("07:36:58", "07:37:03"))
```

```text
2026-05-03 07:36:58 to 2026-05-03 07:37:03 (UTC, 5s) | 12 samples, all shown exactly
@ = time of the next row; rows after it are 1s apart
heart_rate[bpm]|speed[km/h]
@2026-05-03 07:36:58
141|10.2
141|10.2
172|15.5
172|15.5
172|15.5
172|15.5
```

A window that is small enough shows every sample exactly.

## Ask when something happened

```python
print(lens.find("heart_rate", ">", 160))
```

```text
heart_rate > 160bpm | 2026-05-03 07:30:00 to 2026-05-03 08:09:59 (UTC, 39m59s)
3 interval(s), total 8m57s, 2400 samples checked
start|end|duration|peak
2026-05-03 07:37:00|07:39:59|2m59s|172
07:47:00|07:49:59|2m59s|173
07:57:00|07:59:59|2m59s|174
```

## Compare two windows

```python
print(lens.compare("07:37", "07:40", "07:30", "07:37"))
```

```text
window: 2026-05-03 07:37:00 to 2026-05-03 07:40:00 (UTC, 3m)
baseline: 2026-05-03 07:30:00 to 2026-05-03 07:37:00 (UTC, 7m)
cells: mean [p5..p95]; shift in baseline standard deviations
signal|baseline|window|shift
heart_rate [bpm]|141.1 [141..141]|171.8 [172..172]|+20.4 sd
speed [km/h]|10.21 [10.2..10.2]|15.47 [15.5..15.5]|+20.4 sd
```

## Give it to a model

Every answer is a plain string, so the shortest integration is a prompt:

```python
prompt = f"Summarize this run for the athlete.\n\n{lens.overview()}"
```

To let the model call `zoom`, `find` and `compare` itself, continue with [Integrations](integrations.md).
