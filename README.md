# RFG_Stars

Cloud runs for a study of whether cool post-AGB stars pulsate coherently or as damped stochastic oscillators.

**To run:** Actions → *R2 models and simulations* → *Run workflow*. It also starts by itself on a push that changes the scripts or workflow.

**To download:** open the finished run and take the artifact `R2_RESULTS_DOWNLOAD_THIS`.

| Job | What it does |
|---|---|
| Likelihood check | Compares the compiled likelihood with celerite2 on all 12 stars |
| `mock-*` | 40 simulated populations with known answers (800 fits), to calibrate the hierarchical model |
| `rednoise-*` | Damped oscillator plus red noise for ten stars |
| `chaos-*` | Linear versus nonlinear test for each star, with R Scuti and a chaotic model as controls |
| Hierarchical model and figures | Combines everything |

Data: Valparaiso photometry (Hrivnak et al.), ZTF and ASAS-SN light curves, and R Scuti visual observations from the AAVSO International Database, contributed by observers worldwide (binned here to three-day means).
