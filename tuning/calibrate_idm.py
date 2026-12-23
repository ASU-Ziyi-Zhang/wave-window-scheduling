"""Step 1. One intelligent driver model (IDM) per recorded car.

Every follower is simulated behind its recorded predecessor in 60-s pieces that restart from the recorded state. The
residual is the error of the net gap, with a Huber loss. Fitted: time gap T, standstill gap s0, acceleration a, braking
b; the desired speed is fixed at 20 m/s and the exponent at 4. Runs 1, 2, 4 and 5 are used for the fit, run 3 for checking.
Data: W2S_DATA, by default data/synthetic (synthetic_platoon.py).
Run:  python tuning/calibrate_idm.py  -> results/idm_params.json
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import least_squares

from car_following import DT, L_EFF, OUT, idm_acc, load_run

TRAIN, TEST = (1, 2, 4, 5), 3
CHUNK = 600
BOUNDS = dict(T=(0.3, 3.0), s0=(0.5, 10.0), a=(0.3, 3.0), b=(0.5, 4.0))
NAMES = list(BOUNDS)
V0 = 20.0
OUT.mkdir(exist_ok=True)
RUNS = {r: load_run(r) for r in (1, 2, 3, 4, 5)}


def chunks(vid, runs):
    """Arrays (n_chunks, CHUNK): predecessor x, v; follower x, v."""
    XP, VP, XF, VF = [], [], [], []
    for r in runs:
        t, ids, x, v = RUNS[r]
        p = vid - 1                              # true predecessor; unrecorded vehicles still drive in the platoon
        if vid not in ids or p not in ids:
            continue
        n = (len(t) - 1) // CHUNK
        for c in range(n):
            s = slice(c * CHUNK, (c + 1) * CHUNK)
            if v[vid][s].mean() < 1.0:           # skip standing chunks
                continue
            XP.append(x[p][s]); VP.append(v[p][s]); XF.append(x[vid][s]); VF.append(v[vid][s])
    return [np.array(a) for a in (XP, VP, XF, VF)]


def simulate(th, XP, VP, XF, VF):
    n, m = XF.shape
    x = np.empty((n, m)); v = np.empty((n, m))
    x[:, 0], v[:, 0] = XF[:, 0], VF[:, 0]
    for k in range(m - 1):
        a = idm_acc(th, XP[:, k] - x[:, k] - L_EFF, v[:, k], VP[:, k])
        v[:, k + 1] = np.maximum(0.0, v[:, k] + a * DT)
        x[:, k + 1] = x[:, k] + 0.5 * (v[:, k] + v[:, k + 1]) * DT
    return x, v


def fit(vid):
    data = chunks(vid, TRAIN)
    gap_obs = data[0] - data[2] - L_EFF

    def res(p):
        th = dict(zip(NAMES, p), v0=V0)
        x, _ = simulate(th, *data)
        return ((data[0] - x - L_EFF) - gap_obs)[:, ::5].ravel()

    lo = [BOUNDS[k][0] for k in NAMES]; hi = [BOUNDS[k][1] for k in NAMES]
    best = None
    for p0 in ([1.0, 2.0, 1.0, 1.5], [0.6, 4.0, 1.5, 2.5], [1.5, 1.5, 0.7, 1.0]):
        sol = least_squares(res, p0, bounds=(lo, hi), loss="huber", f_scale=2.0, max_nfev=200)
        if best is None or sol.cost < best.cost:
            best = sol
    th = dict(zip(NAMES, map(float, best.x)), v0=V0)
    out = dict(vid=vid, theta=th, n_train_chunks=int(len(gap_obs)))
    for tag, runs in (("train", TRAIN), ("test", (TEST,))):
        d = chunks(vid, runs)
        if len(d[0]) == 0:
            continue
        x, v = simulate(th, *d)
        out[f"rmse_gap_{tag}"] = float(np.sqrt(np.mean(((d[0] - x - L_EFF) - (d[0] - d[2] - L_EFF)) ** 2)))
        out[f"rmse_v_{tag}"] = float(np.sqrt(np.mean((v - d[3]) ** 2)))
    return out


if __name__ == "__main__":
    ids = sorted(set().union(*[set(RUNS[r][1][1:]) for r in RUNS]))
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(fit, ids))
    for r in rows:
        print(r["vid"], {k: round(v, 2) for k, v in r["theta"].items()},
              {k: round(v, 2) for k, v in r.items() if k.startswith("rmse")})
    th = np.array([[r["theta"][k] for k in NAMES] for r in rows])
    med = dict(zip(NAMES, map(float, np.median(th, axis=0))), v0=V0)
    (OUT / "idm_params.json").write_text(json.dumps(dict(
        per_vehicle={r["vid"]: r["theta"] for r in rows}, median=med, fits=rows,
        note="v0 fixed 20 m/s, delta 4; 60-s chunks from recorded state; train runs 1,2,4,5, test run 3"), indent=1))
    print("median", med)
