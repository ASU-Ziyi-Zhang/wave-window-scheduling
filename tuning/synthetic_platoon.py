"""Makes a platoon data set to try the calibration on: five runs of 25 cars, written in the format that the calibration
reads. The head changes speed between plateaus; each driver has an IDM of its own and random fluctuations
(random_driver.py). The true parameters are stored with it, so the calibration can be compared with them.
Replace the files by your own recording to calibrate on real drivers: one CSV per run, 10 Hz, columns "1#V(km/h)",
"1#S(m)" for the head and "2#V", "2#S", ... for the cars behind it (speed in km/h, position in m).
Run:  python tuning/synthetic_platoon.py        -> data/synthetic/NS_run1.csv ... NS_run5.csv, true_idm.json
"""
import json

import numpy as np
import pandas as pd

import random_driver as R
from car_following import CONFIG, DT, ROOT

OUT = ROOT / "data" / "synthetic"
LEVELS = [47, 28, 47, 19, 37, 19, 47, 9, 28, 47]                   # km/h, 60 to 90 s each
rng = np.random.default_rng(1)
idm = {m: dict(T=float(rng.uniform(0.6, 1.2)), s0=float(rng.uniform(1.5, 3.5)), a=float(rng.uniform(0.9, 1.6)),
               b=float(rng.uniform(1.5, 3.0)), v0=20.0) for m in range(2, 26)}
noise = json.loads((CONFIG / "driver_noise.json").read_text())
OUT.mkdir(parents=True, exist_ok=True)
for run in range(1, 6):
    v = [np.full(600, LEVELS[0] / 3.6)]
    order = LEVELS if run % 2 else LEVELS[::-1]
    v[0][:] = order[0] / 3.6
    for a, b in zip(order[:-1], order[1:]):
        s = np.linspace(0, 1, int(rng.uniform(60, 120)))
        v += [(a + (b - a) * (3 * s ** 2 - 2 * s ** 3)) / 3.6, np.full(int(rng.uniform(600, 900)), b / 3.6)]
    v = np.concatenate(v)
    x = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * DT)]
    d = {"1#V(km/h)": v * 3.6, "1#S(m)": x}
    for m in range(2, 26):
        x, v = R.follow(idm[m], x, v, None, float(v[0]), noise, np.random.default_rng([run, m]))
        d[f"{m}#V"], d[f"{m}#S"] = v * 3.6, x
    pd.DataFrame(d).round(4).to_csv(OUT / f"NS_run{run}.csv", index=False)
    print("run", run, f"{len(v) * DT:.0f} s")
(OUT / "true_idm.json").write_text(json.dumps(idm, indent=1))
