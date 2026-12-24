# Reply to the external review

| Comment | Checked | What was done |
|---|---|---|
| Main results still rest on superseded methods | Correct | Free-period fits with red noise in both models are now the primary analysis (Table 3, Figs. 1 and 3). The white-residual ladder, the 3% windows, and the single-chirp limits are in Appendix A.2 as examples of what goes wrong. Classes changed for three stars. |
| Red-noise calibration is thin | Correct in substance (the old set had two amplitudes, not one) | 450 new simulations on all ten cadences, random periods, amplitudes, ratios, and two noise shapes, periods free. With 300 or more epochs, 3 of 240 beating stars are misread as oscillators; with about 100 epochs, 22 of 60. |
| Check the doublet with free periods and other noise | Correct, and it matters | Beating is rejected in seven of ten shells, not ten. IRAS 05113+1347 and 05341+0852 are too sparse to tell; IRAS Z02229+6208 depends on the noise model. Abstract and conclusions changed. |
| Spline may create the peak | Fair concern | Oscillation and slow variation fitted together without the spline (Table A6). IRAS 19500-1709: oscillation survives by 17.0, P = 37.4 d, Q = 2.4. IRAS 05113+1347: undecided (-0.4). |
| R Sct preparation not described | Correct | Section 3.7: three-day medians, error 9% of the rms, not smoothed, target noise added on top. |
| Ten coefficients for n = 28 | Fair; p values stay valid because the null is refitted | Test repeated with three quadratic terms. No light curve is significant after correction for 16 tests; the group hint is weaker, and the text says so. |
| Drift prior clips the posteriors | Correct | Prior widened to +-6 d/yr, periods free. Coverage 94 of 100 for drifts drawn from the prior. Predicted rates for the two hottest shells are now inside the prior and still excluded. |
| Incomplete ZTF query | Correct | The wider documented search (377 candidates, southern sky included, 29 pass) is now described in Section 2.2 with the reason it is a separate study. The 22 unclassified stars were not fitted. |
| Plot Q against cycles | Done | Fig. 3b. |
| IRAS 04296+3429 inconsistent | Correct | One value everywhere in the main text: P = 71.9 d, Q = 9.0, unresolved. |
| 16.96 or 7.54 yr | Correct, 7.54 yr | Table A3 note corrected. |
| Two repositories | Correct | All scripts, plans, results, and workflows are now in github.com/zabdax/postagb-pulsation. A new release and Zenodo version must still be made by the author. |
| AI disclosure | Partly followed | Reworded. It does not claim that the author checked every reference and every result personally, because only the author can state that. |

Also found while checking: five references had wrong titles or DOIs (Hrivnak 2020, 2022, 2024; Kamath 2022; Lombard & Koen 1993). Corrected against Crossref.

## Second check of citations and results
Statements attributed to cited papers were compared with the abstracts, and with the full text where one could be opened (Hrivnak 2010, 2020, 2022; Kamath 2022; Miller Bertolami 2016; Fadeyev 2019; Bedding 2005; Christensen-Dalsgaard 2001; Cunha 2020; Buchler 1996; Ueta 2006, 2013). Corrected:
* The coherence of these stars does **not** resemble that of L2 Pup, whose mode lifetime is about 12 cycles (Bedding 2005).
* Cunha 2020 class L2 Pup as mainly coherently driven; Bedding 2005 dispute the energy argument of Buchler 2004. Both are now stated.
* Buchler 1996 excluded linear stochastic processes for R Sct; our result supports that.
* Three of the five additional stars had published periods (Hrivnak 2020, 2022), which are now cited and compared.
* Our periods differ from Hrivnak 2022 in three shells; this is now stated.
* The predicted drift rates are quoted for three initial masses, not one.
* The statement attributed to Fadeyev 2019 about the thermal timescale was not in the paper and is removed.

Only the abstract was available for Van Winckel 2003, Koenig 1999, Lombard & Koen 1993, Foster 1996, Buchler 2004, Plachy 2018, Kluska 2022, Szczerba 2007, Lindegren 2021, Breger 2002, and Hrivnak 2015 and 2024. No text was available for Eddington & Plakidis 1929 and Kass & Raftery 1995. Software and survey papers were checked for bibliographic details only.

The main fits were repeated with a second program that shares no code with the first (`scripts/r6_independent.py`, `results/summary_main/independent_check.csv`), and the population model, error rates, coverage, correlation, and multiple-test corrections were recomputed separately.
