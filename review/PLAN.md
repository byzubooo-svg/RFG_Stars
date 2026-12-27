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

# Internal review: additional tests, plan written before any fit (2026-12-27)

Results are reported whatever they show. Priors and thresholds as above, periods free, red noise (Matern-3/2) in every model.

## F. Richer coherent models
The main comparison allows only two modes of constant amplitude. For the ten shells we add three coherent alternatives:
* CA: both modes with a quadratic amplitude and phase envelope over the baseline (extra terms with prior width 0.125 mag);
* CH: both modes with a second harmonic (0.125 mag);
* C3: three modes of constant amplitude.
Each is fitted twice. D is recomputed with the best of all coherent models against the better of O and O32. A shell keeps its verdict only if D <= -5 still holds.

## G. Doublets hidden in strong noise
The simulations in B have red noise no stronger than the main mode. Here its rms is 1 to 3 times the amplitude of the main mode (20 light curves for each of the seven shells in which beating is rejected). We count how often a doublet would pass the two criteria used for these shells together: D <= -5 and lnZ(O) - lnZ(noise) >= 5.

## H. Is the oscillator an adequate description?
One-step forecast errors of the preferred oscillator model (O or O32) at its median parameters, all bands together: variance, excess kurtosis, and correlation between successive errors, compared with 500 simulations of the same model on the same dates. An excess means that the model is incomplete even where it is the best of those compared.

## I. Measurement errors of the Valparaiso photometry
Found while preparing H: the archived tables give no error for single measurements, and our pipeline assigned 0.015 mag to every point. Hrivnak et al. (2022) quote 0.005-0.010 mag, and the night-to-night scatter agrees. The white-noise term could only add to 0.015 mag, never reduce it.
* The assigned error becomes 0.005 mag, the lower end of the quoted range. The fitted jitter (0.001-0.2 mag per band) can raise it.
* The complete current analysis is repeated for the ten Valparaiso shells: free-period fits, simulations (A, B), fits without the spline (C), drift (D), population model with its 40 simulated populations, nonlinearity test (both versions), second program, and F to H. In the simulations the added jitter is 0.006 mag, so the total is close to the real noise.
* **The corrected errors replace the old ones as the main analysis whatever the outcome.** Every change of class or verdict is reported. The old values are kept in the repository.

## J. Outliers (added after H had been seen, 2026-12-27)
With the corrected errors the variance and correlation of the forecast errors are as expected, but four stars have heavy tails. Points whose standardized forecast error exceeds 4.5 are removed, using a model without an oscillation (two Matern-3/2 terms) so that the choice does not favor the oscillator, and the main fits are repeated for the seven shells in which beating is rejected.

## Class definition with the corrected errors (written after the results of I had been seen)
A single damped oscillator plus white noise is no longer the best oscillator model for most stars: they need a second, faster component. Comparing that single oscillator with two-component noise would set one component against two. Classes therefore compare the best oscillator model (alone, or with Matern-3/2 or Matern-5/2 noise) with the best of the six noise models: Oscillator if the difference is at least 5, Noise if at most -5, Undecided otherwise. Q is taken from the oscillator with Matern-3/2 noise. The outcome of the earlier rule is also stated in the paper.

## K. Two tests completed with a fast-noise component (written before these fits, 2026-12-27)
With the corrected errors the shells need a fast noise component (correlation time of days) next to the oscillation. Tests C and D did not contain one.
* C, without the spline: slow variation, oscillation, and fast noise together. Oscillator with two Matern terms (3/2 + 3/2, 3/2 + 5/2, 3/2 + 3/2 + cubic trend) against three-component noise (three Matern-3/2; two Matern-3/2 and one Matern-5/2; two and three Matern-3/2 with a cubic trend). Verdict as before: the oscillation survives if the best oscillator model wins by at least 5 over the best noise model of any size.
* D, drift: the drifting oscillator with a Matern-3/2 term, for the ten shells, and on the 300 simulated light curves, to which fast noise (0.010 mag, 2 d) is added.

## L. One coherent mode, and two noise components on both sides (written before these fits, 2026-12-27)
Asked for by a reviewer. (1) A single coherent sinusoid with red noise was never fitted, although it is the limit of the oscillator for large Q. (2) Three shells need noise with a correlation time of 1-3 d. The doublet had only one noise term, which must describe either this noise or slower variability.
* Models, periods free, same sampler settings as the main fits: single sinusoid with one or two noise terms (s3, s5, s33, s35), doublet with two noise terms (c33, c35), oscillator with two noise terms (o33, o35). Ten Valparaiso shells; every fit is run twice.
* D_all = best coherent model of any kind (these, and the earlier c3, c5, CA, CH, C3) minus best oscillator model of any kind (o, o3, o5, o33, o35).
* A shell keeps the verdict "beating rejected" only if D_all <= -5. The result is reported for all ten shells whatever it is, and the headline changes if a shell fails.

## M. Follow-up of L (written after L had been seen, before these fits, 2026-12-27)
L left the seven verdicts in place, but IRAS 22223+4327 passes with 6.2 only, and its Q is poorly bounded when two noise terms are allowed. A first estimate from stored percentiles suggested that the typical Q could be much higher with two noise terms.
* M1: the oscillator with two noise terms (o33, o35) is refitted for the ten shells and the posterior samples are kept. The population fit is repeated with, for each star, the better of the two, and separately with the best oscillator of all (one or two terms). Both results are reported next to the present one, and the abstract must state the range if the medians differ by more than the 68% interval.
* M2: 40 light curves with the dates of IRAS 22223+4327, with one (half) or two coherent modes, fast noise (0.006 mag, 1.1 d) and slow noise (0.038 mag, 22 d; half Matern-3/2, half Matern-5/2). D_all as in L is computed from s33, s35, c33, c35, o3, o5, o33, o35. If more than 2 of 40 give D_all <= -5, the verdict for this star is changed to inconclusive.

## N. Richer coherent models with other noise (written before these fits, 2026-12-28)
CA, CH and C3 (test F) were fitted with Matern-3/2 noise only. For the seven shells in which beating is rejected they are repeated with Matern-5/2 noise and with Matern-3/2 plus Matern-5/2 noise, each fit twice, same settings. They enter D_all of test L. The rule is that of L: a shell keeps its verdict only if D_all <= -5.
