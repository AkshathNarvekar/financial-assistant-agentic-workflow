# Stochastic volatility for the index fan: plan written 18 Nov 2026, before any result

Problem: the fan's variance path is a fixed decay from today's EWMA level to the long-run level, with i.i.d. standardised shocks. It has no uncertainty about the volatility level itself. At 63 sessions the walk-forward coverage is regime dependent: 2019-22 middle half 0.42 and nine in ten 0.86 (too narrow), 2023 onward 0.56 and 0.96 (too wide).

## One design (not tuned)
Each simulated path carries a log-variance factor `x_t`, an AR(1): `x_t = rho x_{t-1} + eta e_t`, `e_t` standard normal, `x_0 = 0`. The day's variance is the existing deterministic path times `exp(x_t - Var(x_t)/2)`, so the average variance is unchanged and only its dispersion across paths is added.
- Parameters are estimated from data before each as-of date, never from coverage: take the EWMA variance series `s2` over the last 1,000 sessions; `rho = corr(log s2_t, log s2_{t+21})^(1/21)` clipped to [0.90, 0.999]; `eta^2 = Var(log s2) x (1 - rho^2)`.
- Index only. Stocks and sectors inherit the index paths through beta as before; their own residual variance path is unchanged.
- Off by default; `SimParams.stoch_vol = True` turns it on. One run of this design is made.

## Test (walk-forward, same dates and periods as `calibrate_forecast.py`, 1,000 paths)
Adopt as the default only if all hold:
1. 63-session coverage in both periods (2019-22 and 2023 onward): middle half in [0.43, 0.57] and nine in ten in [0.83, 0.97]. (The current fan fails this in 2019-22 on both bands.)
2. At every horizon (1, 5, 21, 63) and over all dates, pinball loss is not more than 0.5% worse than the current fan.
3. At 1 and 5 sessions, coverage over all dates stays within 0.45 to 0.55 (middle half) and 0.86 to 0.94 (nine in ten).

If any condition fails, keep the current fan, publish the result, and do not retry variants on the same data without labelling them post hoc.

## Known limits
- The variance factor has no leverage (return sign and volatility are independent).
- Overlapping windows make the 63-session result an effective sample of a few dozen independent periods.
- Condition 1 can be met by widening everything; conditions 2 and 3 are there so that widening is not bought at the cost of shorter horizons.
