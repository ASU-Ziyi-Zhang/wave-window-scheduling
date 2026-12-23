# How the parameters were set

Every value comes from one of four sources: the **method** (it follows from a formula), **data** (fitted to recorded
drivers), **convergence** (a numerical setting, refined until the results stop changing) or a **weight** (a real trade-off,
chosen from a sweep). The order below matters: the drivers are fitted first, the base controllers next, and W²S last, on
base controllers that are already fixed.

| Step | What | Script | Result |
|---|---|---|---|
| 1 | one car-following model (IDM) per recorded driver | `calibrate_idm.py` | not distributed (see Data) |
| 2 | r-Safety spacing and one population IDM | `calibrate_population_idm.py` | `config/population_idm.json` |
| 3 | weights of the MPC, without W²S | `calibrate_mpc.py` | `config/mpc_weights.json` |
| 4 | random part of the drivers | described below | `config/driver_noise.json` |
| 5 | weights and settings of W²S | table below | `config/settings.json` |

## Try it

The recording behind the published parameters cannot be passed on. `synthetic_platoon.py` makes a platoon of 25 cars with
known drivers in the same format, so the scripts run without it:

```bash
python tuning/synthetic_platoon.py               # data/synthetic, a few seconds
python tuning/calibrate_idm.py                   # compare with data/synthetic/true_idm.json
python tuning/calibrate_population_idm.py
python tuning/calibrate_mpc.py 8 --quick         # a few minutes; without --quick about an hour
```

Results go to `results/` and never overwrite `config/`. To calibrate on your own recording, write it in the format given in
`synthetic_platoon.py`, point `W2S_DATA` to its folder, and copy the files you want to use into `config/`.
On random drivers the time gap T is recovered well, the standstill gap and the acceleration roughly, and the
comfortable braking b poorly: a recording of ordinary following says little about b, and real data has the same limit.

## Step 4: the random part of the drivers

Two slowly varying random terms are added to the IDM: a drift of the desired spacing (standard deviation 4.5 m, correlation
time 30 s) and a fluctuation of the acceleration (0.3 m/s², 2 s). They are chosen on a grid so that a simulated platoon
reproduces two things of the recorded one: the energy of the random part of the acceleration along the platoon (periods of
10–25 s), and the scatter of the instant at which a change of speed reaches the first, second, fourth and eighth driver
behind. The fit takes the least sum of squared log ratios, slowdowns and speed-ups together, on four runs; the fifth is
kept for checking.

## Step 5: the settings of W²S

| Setting | Value | What it does | Source |
|---|---|---|---|
| spacing weight | 0.2 m/s² | using the whole spacing band costs as much as accelerating at this rate. Larger keeps the CAV closer to its spacing and smooths less | weight; the main trade-off |
| revision cost | 0.3 | cost of changing a plan that has been announced. Larger means fewer revisions | weight |
| commit margin | 2 % | a plan must be at least this much cheaper than the base controller | weight; little influence between 0 and 5 % |
| abandon margin | 1 % | a plan is given up only if the base controller is at least this much cheaper | weight |
| review interval | 0.5 s | time between two reviews of the schedule | convergence, 0.1 to 2 s |
| recognition time | 5 s | how long the new speed must be in view before it is taken as the end of the change. Shorter mistakes a pause for the end, longer wastes preview | weight, 2, 5 and 10 s |
| preview | 30 s | how far ahead the CAV knows the vehicle in front | assumption of the study |
| smallest change | 2 m/s | smallest change worth a plan | above the ordinary fluctuation of the traffic |
| latest start | 10 % | a plan starts before the vehicle ahead has made this part of its change | method, the 10–90 % definition of a transition |
| jerk weight | τ²/2, τ = 0.275 s | actuation lag in the cost | Ard et al. (2021) |
| horizon of the MPC | 16 s | how far the MPC looks ahead | convergence, up to 120 s |
| step of the MPC | 1 s | prediction step | Ard et al. (2021) |
| hand-over | 1 m/s³ | jerk limit when a plan starts or ends | comfort |

## Data

The published parameters were fitted to a 25-car platoon experiment of Beijing Jiaotong University (five runs, head speed
changing between 47, 37, 28, 19 and 9 km/h). The recording belongs to its authors. Neither it nor the parameters of single
drivers are distributed.
