# Post-resuscitation motor awakening unmasks reversible coma for conformal survival triage after traumatic brain injury

Open analytical pipeline, six-cohort external validation scripts, clinical acuity & multi-endpoint audits, sequential 0-to-72-h Mondrian split-conformal triage, and zero-server 1,500-tree bedside calculator for:

> Sheng J\*, Liu X, Lin R, Sun Q, Chen X, Li K, Chen W\*. **Post-resuscitation motor awakening unmasks reversible coma for conformal survival triage after traumatic brain injury.** *Critical Care* (submitted to Thematic Collection: *The Logic of Critical Care: Integrating Physiology and Evidence*).

## Overview (`v6.1` Six-Cohort Transcontinental Edition)
- **Study scale**: `12,181` primary trauma/TBI admissions (`21,131` expanded acute brain injury [ABI] stays) across `134` unique hospitals in North America, Europe, and Asia (`MIMIC-IV`, `MIMIC-III CareVue`, `eICU-CRD`, Swiss `HiRID`, Dutch `AmsterdamUMCdb`, and Chinese `JinhuaNSICU` [CNCB-NGDC `OMIX011033`]).
- **Sedation-decoupled 24-h bedside motor awakening & dilution-paradox resolution**: Across `1,443` severe TBI stays (`MIMIC-IV` `n = 683`, `HiRID` `n = 376`, `AmsterdamUMCdb` `n = 384`) with patient-level IV sedation and RASS verification in three countries, `60.5%` (`782/1,293`) of actively sedated stays awakened to `mGCS >= 5` by 24 h with `4.0-fold` lower 28-day mortality (`10.0%` vs `40.1%`), while unsedated coma (`n = 150`; median age `68.5` vs `55.0` yr) preserved `60.7%` awakening and `2.6-fold` separation (`56.9%` [`1,076/1,891`] and `4.3-fold` across all five flowsheet cohorts). Severity stratification shows mild-injury ceiling effects dilute whole-cohort dynamic gains (`+0.060` to `+0.130` AUROC jump in severe TBI), while primary 25-feature trees outperform raw 24-h motor-GCS (`0.701–0.857`), first-24-h `SOFA` (`0.661–0.741`), charted `APACHE IVa` (`0.880` vs `0.851`), and refitted `IMPACT-core` (`+0.080` to `+0.107`), with zero-laboratory `Bedside-5` retaining `92.7%–99.3%` of point discrimination.
- **Within-patient multi-endpoint invariance & Simpson's flowsheet resolution**: Evaluating the locked model without retraining across 28-day in-hospital, direct ICU, and coma-discharge mortality yielded invariant or higher discrimination (`0.935`, `0.900`, `0.866/0.879`, and `0.810`), while pooled flowsheet-charted hospital/ICU cohorts (`n = 4,098`) matched civil-registry cohorts (`n = 2,374`) in recalibrated AUROC (`0.881` vs `0.880`; Mondrian coverage `90.5%` vs `90.6%`).
- **Modality-adaptive routing & locally calibrated 0-to-72-h Mondrian conformal corridor**: Dynamic-feature-free static and structured bilingual head-CT routing (`6,551` stays `<= 24 h`) prevented naive MICE degradation (`+0.050` to `+0.110` AUROC). Paired with mandatory 150-stay local Platt and Mondrian calibration (`90.0%–93.9%` coverage; `0.844–0.970` singleton AUROC; `0.919` out-of-hospital across 130 US ICUs), 24-h re-checking resolved `59.6%` (`1,691/2,837`, `NNR = 1.68`; doubling five-variable `25.4%` [`NNR = 3.93`] and adding `41.6%` marginal motor gain) of arrival-uncertain stays and `79.9%` of admissions by 72 h alongside `10.4%` clinical ICU exits.
- **Public repository**: https://github.com/SJT503/motor-gcs-trajectory-tbi-prediction
- **Standalone bedside calculator**: `deployment/tbi_conformal_bedside_calculator.html` embeds all `1,500` `Bedside-5` and `1,000` `Static-3` LightGBM trees with Local Site Calibration Mode, `< 72 h` anti-WLST safeguard, and explicit override on any subsequent motor drop.

## Key 24-h Discrimination & Conformal Summary (`Supplementary Table S1 & S5`)
| Cohort (Country) | Primary `n` (Deaths) | Primary 24-h AUROC | 90% Conformal Coverage | Definitive Singleton AUROC |
|---|---:|---:|---:|---:|
| MIMIC-IV Validation (USA) | 483 (81) | 0.911 | 92.3% | 0.970 |
| MIMIC-III CareVue (USA) | 839 (155) | 0.885 | 90.3% | 0.924 |
| HiRID Trauma (Switzerland) | 1,209 (101) | 0.894 | 90.0% | 0.924 |
| AmsterdamUMCdb Trauma (Netherlands) | 1,052 (92) | 0.845 | 90.1% | 0.908 |
| eICU-CRD 130 Hospitals (USA) | 4,440 (520; charted: 2,889) | 0.826 (0.876 charted) | 93.9% | 0.921 (0.919 LHO) |
| JinhuaNSICU Neurotrauma (China) | 1,941 (240) | 0.809 | 93.0% | 0.844 |

## Repository Structure
- `scripts/` — SQL/Python/R cohort harmonization, train-only `lcmm` LCGM projection, multi-architecture benchmark (`LightGBM`, `CatBoost`, `Tabular-MLP`, `CT-DecayNet`, `Bedside-5`), clinical acuity & multi-endpoint audits (`19a`–`19l`).
- `fig_scripts/` — Deterministic `600 DPI` figure scripts (`make_fig1_v6_1_cc.py`–`make_supp_v6_1_cc.py`).
- `deployment/tbi_conformal_bedside_calculator.html` — Audited standalone client-side calculator.
- `reports/` & `models/` — Summary JSON metrics and model artifacts (zero patient-level data).

## License
MIT
