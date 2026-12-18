# YC 2026 Success Predictor & Explorer

🇬🇧 **English** | 🇫🇷 [Version française](README.fr.md)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-FF6600?logo=github&logoColor=white)](https://fredericdlx.github.io/yc-2026-success-predictor/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Data: yc-oss](https://img.shields.io/badge/Data-yc--oss%2Fapi-FF6600)](https://yc-oss.github.io/api/)
[![License: MIT](https://img.shields.io/badge/License-MIT-15803D.svg)](LICENSE)

A **leak-free machine learning pipeline** predicting 5+ year success probabilities for all **855 Y Combinator 2026 startups** (*Winter, Spring, Summer, Fall 2026*), paired with a **minimalist, self-contained HTML explorer** ready for GitHub Pages.

> **Live Explorer (GitHub Pages):** Browse all 855 startups directly online at **[https://fredericdlx.github.io/yc-2026-success-predictor/](https://fredericdlx.github.io/yc-2026-success-predictor/)** — or open [`yc_2026_explorer.html`](yc_2026_explorer.html) locally with zero server required.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["yc-oss/api (6,408 YC startups)"] --> B["Anti-Leakage Sanitizer & Ex-Ante Features"]
    B --> C["5-Fold OOF Target Encoding + TF-IDF + SVD"]
    C --> D["Calibrated Ensemble (LR + RF + HistGB)"]
    D --> E["Out-of-Time Backtests (2020-21 & 2022-23)"]
    D --> F["855 Predictions for 2026 + Local Explainability"]
    F --> G["Standalone Explorer (docs/index.html)"]
```

---

## Methodology & Anti-Leakage Protocol

Most naive startup success models suffer from **look-ahead bias (target leakage)** because public startup directories reflect a company's *current* state rather than its state at founding. This pipeline enforces strict ex-ante hygiene:

### 1. Three Calibrated 5+ Year Targets (Trained on 3,197 Mature Cohorts: 2005–2021)
| Target | Definition | Historical Base Rate (2005–2021) | Weight in Composite Score |
| :--- | :--- | :---: | :---: |
| **`P(Scale-up / Unicorn / IPO)`** | `top_company = True` OR `status = 'Public'` OR `stage = 'Growth'` | 28.9% | 45% |
| **`P(Major Success)`** | `top_company = True` OR `status IN ('Public', 'Acquired')` OR `stage = 'Growth'` | 44.0% | 35% |
| **`P(5+ Year Survival)`** | `status != 'Inactive'` | 75.1% | 20% |

### 2. Strictly Excluded Post-Hoc / Leaky Variables
- `team_size` & `isHiring` *(current headcount and hiring status are consequences of past success over 5–15 years)*.
- `partners` *(unpopulated before 2020 — acts as a cohort-age proxy)*.
- `multi_location`, `Remote`, `website`, `demo_day_video_public` *(accumulated post-scaling or retrospectively curated)*.
- **Retrospective text sanitization**: regex & stop-word scrubbing removes post-hoc outcome/funding/PR phrasing from `one_liner` and `long_description` (`acquired by`, `IPO`, `raised $`, `Series A–F`, `shut down`, `leading`, `millions`, `headquartered`, URLs, and raw numbers).

### 3. Leak-Free Ex-Ante Features & Modeling
- **Text semantics**: Cleaned unigram/bigram TF-IDF (`one_liner` upweighted 2× + sanitized `long_description`) + 30 `TruncatedSVD` axes for tree models.
- **14 normalized domain signals**: Derived consistently from text, tags, and subindustry (compensating for the 31% of 2026 startups with empty YC directory tags).
- **Structured features**: `industry`, `subindustry`, primary HQ bucket (first city only) via **5-fold Out-of-Fold Bayesian Target Encoding** + One-Hot encoding.
- **Calibrated Ensemble**: Platt-scaled (`CalibratedClassifierCV`) weighted blend of **Logistic Regression L2 (45%)**, **Random Forest (30%)**, and **HistGradientBoosting (25%)**, with exact local feature attributions per startup.
- **Live 2026 overlay kept separate**: Observed 2026 team size and active hiring are displayed separately in the UI without ever entering the ML model.

---

## Strict Out-of-Time Temporal Validation

Models are trained strictly on past cohorts and evaluated on unseen future cohorts (no random-split leakage). The calibrated ensemble outperforms every single base model on ROC-AUC across both rolling backtests:

| Temporal Backtest | Target | Ensemble ROC-AUC | PR-AUC | Brier Score | Top-10% Precision | Top-10% Lift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train 2005–2019 → Test 2020–2021** *(N = 1,163)* | Scale-up / Unicorn / IPO | **0.5876** | 0.2586 | 0.1965 | **31.9%** *(base 19.4%)* | **1.64×** |
| **Train 2005–2019 → Test 2020–2021** *(N = 1,163)* | 5+ Year Survival | **0.6676** | 0.8772 | 0.1559 | **91.4%** *(base 79.4%)* | **1.15×** |
| **Train 2005–2021 → Test 2022–2023** *(N = 1,125)* | Scale-up / Unicorn / IPO | **0.6234** | 0.1650 | 0.1407 | **21.4%** *(base 10.9%)* | **1.96×** |
| **Train 2005–2021 → Test 2022–2023** *(N = 1,125)* | Major Success (Exit/Growth) | **0.5852** | 0.2633 | 0.2121 | **33.9%** *(base 20.2%)* | **1.68×** |
| **Train 2005–2021 → Test 2022–2023** *(N = 1,125)* | 5+ Year Survival | **0.6359** | 0.9128 | 0.1213 | **94.6%** *(base 86.2%)* | **1.10×** |

---

## Top 10 Predicted YC 2026 Startups (Ex-Ante Snapshot)

| Rank | Company | Batch | Sector | ML Score | P(Scale-up) | P(Major) | P(Survival) | Consensus |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **#1** | **Voltair** | Winter 2026 | Industrials → Drones | **64.7** | 57.6% | 62.7% | 84.0% | 95.9% |
| **#2** | **Callab AI** | Spring 2026 | B2B → Operations | **64.0** | 56.3% | 58.1% | 91.8% | 70.5% |
| **#3** | **Fire Wallet** | Fall 2026 | Fintech | **63.8** | 55.4% | 60.1% | 89.4% | 92.6% |
| **#4** | **Grep AI** | Fall 2026 | B2B → Productivity | **63.6** | 53.5% | 60.7% | 91.2% | 87.5% |
| **#5** | **Kita** | Winter 2026 | Fintech | **62.5** | 50.4% | 61.5% | 91.3% | 92.4% |
| **#6** | **Standard Physics** | Winter 2026 | Industrials | **62.0** | 52.3% | 57.8% | 91.1% | 84.8% |
| **#7** | **Masterpiece** | Spring 2026 | Fintech → Credit & Lending | **61.9** | 52.1% | 57.0% | 92.6% | 90.0% |
| **#8** | **Dispatch** | Spring 2026 | Industrials → Aviation & Space | **61.6** | 54.9% | 57.6% | 83.8% | 91.3% |
| **#9** | **Invertix** | Fall 2026 | Industrials → Energy | **61.3** | 52.8% | 56.6% | 88.5% | 82.2% |
| **#10** | **ernd** | Fall 2026 | Fintech | **60.9** | 49.2% | 59.0% | 90.5% | 86.6% |

---

## Quickstart

```bash
# 1. Create a virtual environment and install ML dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. (Optional) Refresh the latest live dataset from yc-oss/api
curl -fsSL https://yc-oss.github.io/api/companies/all.json -o data/all.json

# 3. Train & validate the ML ensemble -> outputs data/ml_2026_artifacts.json
.venv/bin/python scripts/train_ml_2026.py

# 4. Build the standalone minimalist explorer -> outputs yc_2026_explorer.html & docs/index.html
python3 scripts/build_clean_2026_html.py
```

Then open [`yc_2026_explorer.html`](yc_2026_explorer.html) (or [`docs/index.html`](docs/index.html)) directly in any browser.

---

## Project Structure

```text
.
├── .github/workflows/update.yml   # Weekly auto-refresh + GitHub Pages deploy
├── data/
│   ├── all.json                   # Public YC directory snapshot from yc-oss/api
│   └── ml_2026_artifacts.json     # Validation metrics, 855 predictions & local explanations
├── docs/
│   └── index.html                 # GitHub Pages-ready standalone explorer
├── scripts/
│   ├── train_ml_2026.py           # Training & rolling temporal validation CLI
│   └── build_clean_2026_html.py   # Static HTML explorer generator
├── yc_generator/
│   ├── __init__.py
│   ├── scoring.py                 # YC batch year/season parser
│   └── ml_predictor.py            # Anti-leakage pipeline & calibrated ensemble
├── yc_2026_explorer.html          # Local copy of the standalone explorer
├── requirements.txt
├── README.md                      # English documentation
├── README.fr.md                   # French documentation
└── LICENSE                        # MIT License
```

---

## Limitations & Disclaimer

- **Public directory data only**: Predictions rely exclusively on public [`yc-oss/api`](https://yc-oss.github.io/api/) metadata and text. They do not incorporate private revenue, cap tables, valuation rounds, or founder CVs.
- **Statistical probabilities, not investment advice**: Early-stage startup outcomes carry high inherent uncertainty; scores represent calibrated historical base-rate lifts, not financial or investment advice.
- **Data credit**: Powered by the community-maintained [`yc-oss/api`](https://github.com/yc-oss/api) project. Not affiliated with Y Combinator.
