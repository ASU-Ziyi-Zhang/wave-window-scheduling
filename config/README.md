# Parameters

| File | Content |
|---|---|
| `population_idm.json` | r-Safety spacing (`rsafety`) and the population IDM of each run of the recorded platoon (`pop_idm[run]`, fitted on the other four runs); the model a CAV forecasts human drivers with |
| `driver_noise.json` | random part of the human driver: spacing drift (`sg` m, `tg` s) and acceleration noise (`sa` m/s², `ta` s) |
| `mpc_weights.json` | weights of the MPC base controller |
| `settings.json` | settings of W²S, vehicle limits and base controllers, each with its unit and meaning |

The r-Safety spacing is S_r(v) = d0 + τ_h v + r v²/(2 a_ref), with r = 0.307 and a_ref = 3.41 m/s² (Zhou and Zhang, 2026),
d0 = 4.57 m and τ_h = 0.10 s. All simulations use a time step of 0.1 s.

How each value was set: [`tuning/README.md`](../tuning/README.md).
