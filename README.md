# Wave-window scheduling (W²S)

A planning layer for connected and automated vehicles (CAVs) in mixed traffic. A CAV that learns early where the vehicle
ahead will end its change of speed can spread its own change over a longer time, and pass a weaker wave to the human
drivers behind. W²S plans that change and leaves the vehicle's own controller (ACC, CACC or MPC) in place.

## Dashboard

[![Dashboard](docs/overview.png)](dashboard/w2s_dashboard.html)

**[Open the file](dashboard/w2s_dashboard.html)**, click *Download raw file*, and open it in a browser. Nothing to install.

| Try the method on a small platoon | Replay recorded freeway traffic |
|---|---|
| ![Module 1](docs/playground.png) | ![Module 2](docs/freeway.png) |

## Contents

```
dashboard/  the interactive page: a simplified version of the method to try, and twelve replayed freeway records
config/     the parameters and settings
tuning/     how each parameter was set, with the calibration scripts and a synthetic platoon to run them on
data/i24/   six recorded head vehicles of I-24 MOTION, and the rule that selects all of them
```

The code of the full method is not part of this repository.

## Run the calibration

```bash
git clone https://github.com/ASU-Ziyi-Zhang/wave-window-scheduling.git && cd wave-window-scheduling
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python tuning/synthetic_platoon.py
.venv/bin/python tuning/calibrate_idm.py
```

The other steps are in [`tuning/README.md`](tuning/README.md).

## Data

The human drivers were calibrated on a 25-car platoon experiment of Beijing Jiaotong University. The recording belongs to its
authors and is not distributed; neither are the parameters of single drivers and the tables derived from the recording.
The I-24 MOTION sample keeps the terms of its data use agreement ([`data/i24/README.md`](data/i24/README.md)).

## License

Code: MIT (see `LICENSE`). Data in `data/i24`: terms of I-24 MOTION.
