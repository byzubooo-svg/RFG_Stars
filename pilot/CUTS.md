# Pilot selection rules

Written 2026-12-24, before any light curve of the new samples was downloaded. Changes after that date must be listed at the bottom with a reason.

**Question.** How many cool post-AGB, post-RGB and RV Tauri stars have public light curves good enough to measure the pulsation damping Q?

## Samples
| Sample | Source | Star cuts |
|---|---|---|
| LMC post-AGB, post-RGB | Kamath et al. 2015, tables 4 and 5 | 4000 K < Teff < 8500 K |
| SMC post-AGB, post-RGB | Kamath et al. 2014, tables 4 and 5 | same |
| RV Tauri | OGLE collection of type II Cepheids (LMC, SMC, bulge, disc) | OGLE class RVTau |
| Galactic post-AGB candidates | our catalog of 422 stars, not already in the paper | coordinates known; Teff in range or unknown |

## Light curves
OGLE I and V; Gaia DR4 epoch photometry (G, BP, RP); ZTF DR24 (g, r, i) north of -28 deg.

## A star passes if one survey alone gives
1. at least 80 epochs in total and at least 25 in each band kept (same as the paper);
2. a baseline of at least 1250 d (five cycles of the longest period allowed, 250 d);
3. at least 2.5 occupied 5-day bins per 80 d, averaged over the baseline (cadence);
4. real variability: excess variance at least 4 times the median squared error, in the band with most epochs, after 5-sigma clipping and removal of a straight line.

**No cut uses a period, a periodogram peak or Q.** Selecting stars with clear periods would favor high Q and bias the result.

## Decision
* 30 or more stars pass in LMC + SMC + Galactic post-AGB/post-RGB: go.
* RV Tauri stars are counted separately. They are a distinct class, mostly binaries with discs, and do not count toward the 30.

## Changes
No rule or threshold has changed.

* 2026-12-24, bug fix in the collector: the 19-digit Gaia source IDs were rounded, so most Gaia requests returned nothing. Gaia light curves were downloaded again for every candidate with the correct IDs (`gaia_pass2.py`); archive requests that had failed were retried. When this was found, a partial count for one fifth of the candidates (9 passing) had already been seen.
* 2026-12-24, download fix: OGLE refused single-file requests from three of the five collection jobs, so OGLE photometry for every candidate is taken from the catalogs' own bulk archives (`finish.py`), and ZTF requests that timed out are retried. The first run's count (16) misses these data and is not used.
