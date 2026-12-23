<div align="center">
  <img src="assets/hero-banner.svg" alt="CardioWave: PPG + IMU Estimator" width="100%" />
  <br/><br/>
  <p>
    <a href="https://github.com/kenseiAmit/cardiowave-ppg-imu-pulse-estimator/actions/workflows/ci.yml"><img src="https://github.com/kenseiAmit/cardiowave-ppg-imu-pulse-estimator/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/DSP-NLMS%20%2B%20Viterbi%20DP-0EA5E9?style=flat-square" alt="DSP" />
    <img src="https://img.shields.io/badge/Troika%20MAE%4090%25-4.67%20BPM%20%28SLA%20%3C15%29-16A34A?style=flat-square" alt="MAE" />
    <img src="https://img.shields.io/badge/CAST%20Cohort-1%2C537%20Subjects-7C3AED?style=flat-square" alt="CAST" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="License" /></a>
  </p>
  <img src="assets/live-demo.svg" alt="Live Execution Trace" width="96%" />
</div>

---

![CardioWave Enterprise Architecture Blueprint](docs/images/architecture_blueprint.png)

Motion-compensated **wearable Photoplethysmography (PPG) + 3-axis Accelerometer (IMU)** pulse rate estimation and clinical cohort analytics suite. Uses a 4th-order Butterworth cardiac bandpass (`40–240 BPM`), multi-channel **NLMS adaptive noise cancellation**, **Viterbi dynamic programming** heart-rate tracking, and spectral-energy confidence scoring—achieving **`4.67 BPM` MAE at `90%` availability** across `1,726` Troika windows (well below the `< 15.0 BPM` clinical threshold) and **`0.71 BPM`** on held-out verification.

---

## 1. Benchmark Summary & Troika Signal Evidence

| Evaluation Metric | CardioWave Result | Clinical SLA Target |
| :--- | :---: | :---: |
| **Troika MAE @ 90% Availability (`1,726` windows)** | **`4.67 BPM`** | `< 15.0 BPM` |
| **Troika MAE @ 100% Availability** | `5.41 BPM` | — |
| **Cold-Start Mid-Run MAE @ 90% Availability** | `5.91 BPM` | `< 15.0 BPM` |
| **Held-Out Workspace Unit Test Error** | **`0.71 BPM`** | `< 15.0 BPM` |
| **NHLBI CAST Post-MI Clinical Cohort** | **`1,537` 24h Recordings** | `Age × Sex` RHR Validation |

![Troika 12-Trial MAE](docs/images/troika_12_trial_mae.png)

| Error vs. Confidence Availability | CAST Resting HR by Age & Sex (`N=1,537`) |
| :---: | :---: |
| ![Error vs Availability](docs/images/error_vs_availability.png) | ![CAST Cohort](docs/images/cast_resting_hr_by_age_sex.png) |

---

## 2. Quickstart & Offline Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
cardiowave --data data/samples/DATA_01_TYPE01.mat --ref data/samples/REF_01_TYPE01.mat
```


### Additional Empirical Telemetry

![Per-Trial Spectral Confidence Gating MAE Reduction vs. 15 BPM Clinical Floor](docs/images/troika_confidence_gating_gains.png)

![Optical PPG & IMU Motion-Artifact Spectral Separation](docs/images/ppg_mechanics.png)
