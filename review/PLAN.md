# External review: additional tests, plan written before any fit (2026-12-24)

Three comments ask for new calculations. Priors are those of the paper unless stated. Results are reported whatever they show.

## A. Coherent beating with red noise, periods free
The paper fits the doublet with red noise only inside +-3% period windows. Here both periods are free over 15-250 d (log-uniform), as in the free-period oscillator fits.
* Models: doublet + Matern-3/2 (C32), doublet + Matern-5/2 (C52), oscillator (O), oscillator + Matern-3/2 (O32), oscillator + Matern-5/2 (O52).
* Stars: the twelve of the main sample and the five added ones. Each doublet fit is run twice with different seeds.
* Headline quantity, defined as in the paper: D = lnZ(C32) - max(lnZ(O), lnZ(O32)). Also D52 = max(C32, C52) - max(O, O32, O52).
* Threshold: |D| >= 5. A star with D > -5 is reported as not decided.
* Check: the free evidence of the doublet cannot be much lower than the windowed one with its Occam term. If it is, the sampler missed the mode and the fit is repeated with more live points.

## B. Larger calibration of D
Simulations on the full, real light-curve sampling (all bands) of the ten Valparaiso shells, all fitted with free periods.
* 300 coherent doublets with red noise (30 per star): P1 log-uniform 35-160 d; period ratio exp(+-U(0.04, 0.15)); A1 log-uniform 0.03-0.15 mag; A2/A1 uniform 0.4-1; red-noise rms / A1 log-uniform 0.25-1; correlation time log-uniform 30-300 d; Matern-3/2 and Matern-5/2 alternating.
* 150 oscillators (15 per star): same periods; rms log-uniform 0.02-0.12 mag; Q log-uniform 1-8; every second one with red noise as above.
* Jitter 0.015 mag, band scale 0.78, as in the earlier simulations.
* Reported: rate of D <= -5 for coherent truth, rate of D >= 5 for oscillator truth, overall and per star.

## C. IRAS 19500-1709 and IRAS 05113+1347 without the spline
Only a straight line per band is removed. The slow variation is modelled together with the oscillation.
* Oscillator models: O, O32, O52, O + cubic trend, O32 + cubic trend.
* Noise models: Matern-3/2, Matern-5/2, two Ornstein-Uhlenbeck, two Matern-3/2, Matern-3/2 + Matern-5/2, and Matern-3/2 and two Matern-3/2 with a cubic trend.
* Verdict: best oscillator model minus best noise model. The oscillation survives if this is at least 5.

## D. Drift prior
The drifting oscillator is refitted with a uniform prior of +-6 d/yr instead of +-2, and the period free over 15-250 d. Parameter combinations whose warped time axis is not monotonic are excluded.
* Twelve stars, plus 300 simulations on the five stars used before: drifts 0, -1, -2, -4 d/yr (200) and drifts drawn from the prior (100, for a direct test of coverage).

## E. Nonlinearity test with fewer terms
The test is repeated with the three quadratic terms only, because ten regression coefficients are many for the light curves with few forecasts. Same null and controls.

## Changes
* 2026-12-24, bug fix: half of the simulations in B (those with Matern-5/2 noise) crashed because the approximate form of that kernel cannot be simulated without measurement noise. They are now drawn from the exact covariance and all of B is run again. Seven simulations of one star had been seen.
