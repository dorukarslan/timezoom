"""A synthetic vehicle day: six signals at 1 Hz over 8 hours, with planted events."""

import numpy as np
import pandas as pd

UNITS = {"speed": "km/h", "soc": "%", "motor_temp": "°C", "pack_voltage": "V", "current": "A"}
# name -> (start second, end second)
EVENTS = {"overheat": (9000, 9420), "voltage_dip": (17000, 17004), "telemetry_gap": (22000, 22900)}


def make(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 8 * 3600
    t = np.arange(n)
    speed = np.zeros(n)
    for a, b, v in [(600, 5400, 62), (6600, 12600, 88), (15000, 19800, 45), (20400, 27000, 74)]:
        speed[a:b] = v + 9 * np.sin(t[a:b] / 90) + rng.normal(0, 3, b - a)
    speed = np.clip(np.convolve(speed, np.ones(25) / 25, "same"), 0, None)
    current = speed * 1.6 + rng.normal(0, 4, n) * (speed > 1)
    soc = 92 - np.cumsum(current) / np.sum(current) * 61
    temp = 24 + np.convolve(speed, np.exp(-np.arange(1800) / 500) / 500, "full")[:n] * 0.55
    a, b = EVENTS["overheat"]
    temp[a:b] += 38 * np.sin(np.linspace(0, np.pi, b - a))
    volt = 350 + soc * 0.5 - current * 0.05 + rng.normal(0, 0.3, n)
    a, b = EVENTS["voltage_dip"]
    volt[a:b] -= 70
    df = pd.DataFrame(
        {
            "speed": speed.round(1),
            "soc": soc.round(1),
            "motor_temp": temp.round(1),
            "pack_voltage": volt.round(1),
            "current": current.round(1),
            "ignition": speed > 0.5,
        },
        index=pd.date_range("2026-03-02 08:00", periods=n, freq="s"),
    )
    a, b = EVENTS["telemetry_gap"]
    return df.drop(df.index[a:b])
