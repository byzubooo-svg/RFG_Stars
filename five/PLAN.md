# Five missed stars: plan, written before any fit (2026-12-24)

IRAS 01259+6823, 06530-0213, 18075-0924, 19207+2023 and 19589+4020 meet the paper's epoch and baseline cuts in ZTF DR24 but were missed by the original query. They are fitted with the paper's models, priors, sampler settings and thresholds, unchanged.

**Already known when this was written:** the light curves had been plotted. By eye, 06530-0213, 18075-0924 and 19207+2023 vary with g and r in step; 01259+6823 and 19589+4020 look nearly constant. No model had been fitted.

## Data
ZTF DR24, `catflags == 0`, the object with most epochs in each band within 3 arcsec, HJD converted to BJD(TDB). The pipeline then applies its own cuts (25 epochs per band, 80 in total, five cycles) and its own choice of detrending.

## Fits
1. The primary seven-model ladder with its robustness variants (`analyze_single_cool_star`), and M1H.
2. M1 and M2 with red-noise residuals (M1RN, M2RN), seeded windows.
3. M2, M4, M52 and M2RN with the period free over 15-250 d.
4. The nonlinearity test (1000 null simulations, 400 per control).

## Rules
* All five are reported, whatever the result. None is dropped for its Q, its class or a weak signal.
* Classes use the paper's thresholds: oscillator if lnZ(M2) - lnZ(M4) >= 5, border if the difference is within 5 either way, red noise if it is <= -5.
* The population model is run for (a) the nine shells of the paper and (b) the nine plus all five. Both are reported. (b) needs no variability cut: a star without signal has a broad Q posterior and carries little weight.
* A secondary run (c) uses the nine plus the three stars that vary by eye. It is labelled as such.
* If the typical Q in (b) falls outside the 68% interval of (a), the abstract says that the result depends on the sample.

## Added after the first results (2026-12-24)
IRAS 06530-0213 is fitted poorly by M2 alone but strongly prefers M2RN (71 d oscillation plus red noise) over every single-kernel model. A single red-noise kernel is not a fair null for a two-component model, so all five stars are also fitted with two red-noise components and no oscillation: two Ornstein-Uhlenbeck, two Matern-3/2, and Matern-3/2 plus Matern-5/2. The star is called an oscillator with red noise only if M2RN beats the best of these by 5. For stars with an oscillation, the share of chaotic control signals that look as linear as the data is also computed.

Population runs with red noise (`_rn`) average the null of the five stars over the two single and three two-component noise models.
All fits are in `five/results/`.
