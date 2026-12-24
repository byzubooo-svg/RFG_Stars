# Pilot result (2026-12-24)

**29 stars pass after vetting; the threshold set in [CUTS.md](CUTS.md) was 30. The sample is not expanded in the current paper.**

Final run: [51547857480](https://github.com/byzubooo-svg/RFG_Stars/actions/runs/51547857480), artifact `PILOT_FINAL`. 754 candidates; Gaia light curves for 739.

| Group | Checked | Pass the rules | After vetting |
|---|---|---|---|
| LMC post-AGB, post-RGB | 137 | 15 | 10 |
| SMC post-AGB, post-RGB | 58 | 9 | 8 |
| Galactic candidates | 182 | 18 | 11 |
| **Decision count** | **377** | **42** | **29** |
| RV Tauri (counted separately) | 377 | 285 | not vetted |

## Removed in vetting (13)
The rules in CUTS.md exclude RV Tauri stars from the count. The other removals are catalog errors found after the count was seen.
* Listed as type II Cepheids by OGLE (5 RV Tauri, 1 W Virginis): J051418.09-691234.9, J055122.52-695351.4, J052519.48-705410.0, J050304.95-684024.7, J005107.19-734133.3, J050738.94-682005.9
* RV Tauri in VSX: CLNGC6779SAWV6 (V899 Lyr), V399 Cyg, V590 Aql
* The same star twice: IRAS 20160+2734 = AU Vul, IRAS 07140-2321 = V421 CMa
* Already in the paper: "IRAS 2229+6208" is IRAS Z02229+6208
* Dwarf nova: LX And

## Uncertain
* IRAS 18084-1737 is a young stellar object in VSX. Without it the count is 28.
* ZTF timed out for five Galactic candidates in the final run. IRAS 21525+5643 and IRAS 2550-1937 were fetched later and fail rule 4. IRAS 0579-0842, IRAS 20174+3222 and Gaia DR3 4104509513893397760 remain undetermined: their best-sampled band could not be downloaded. If all three passed, the count would be 32.
* The Galactic candidates were not checked in SIMBAD, which could not be reached.

## Why not expand even at the threshold
The decision was close, so it does not rest on the count alone. The sample is mixed: of the 18 Magellanic stars, 6 are labelled shell sources, 9 disc sources and 3 uncertain, and most Galactic stars are unconfirmed candidates. A comparison of shell, disc and RV Tauri stars is a separate study.
