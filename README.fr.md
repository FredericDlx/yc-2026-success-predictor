# YC 2026 Success Predictor & Explorer

🇬🇧 [English version](README.md) | 🇫🇷 **Français**

[![Démo en ligne](https://img.shields.io/badge/D%C3%A9mo%20en%20ligne-GitHub%20Pages-FF6600?logo=github&logoColor=white)](https://fredericdlx.github.io/yc-2026-success-predictor/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Données : yc-oss](https://img.shields.io/badge/Donn%C3%A9es-yc--oss%2Fapi-FF6600)](https://yc-oss.github.io/api/)
[![Licence : MIT](https://img.shields.io/badge/Licence-MIT-15803D.svg)](LICENSE)

Un **pipeline de Machine Learning anti-fuite** prédisant les probabilités de réussite à horizon 5+ ans des **855 startups Y Combinator de 2026** (*Winter, Spring, Summer, Fall 2026*), accompagné d'un **explorateur HTML épuré et 100 % autonome** prêt pour GitHub Pages.

> **Démo en ligne (GitHub Pages) :** Explorez directement les 855 startups en ligne sur **[https://fredericdlx.github.io/yc-2026-success-predictor/](https://fredericdlx.github.io/yc-2026-success-predictor/)** — ou ouvrez simplement [`yc_2026_explorer.html`](yc_2026_explorer.html) en local sans aucun serveur.

---

## Architecture du Pipeline

```mermaid
flowchart LR
    A["yc-oss/api (6 408 startups YC)"] --> B["Purge Anti-Fuite & Features Ex-Ante"]
    B --> C["Target Encoding OOF 5-folds + TF-IDF + SVD"]
    C --> D["Ensemble Calibré (LR + RF + HistGB)"]
    D --> E["Backtests Temporels (2020-21 & 2022-23)"]
    D --> F["855 Prédictions 2026 + Explicabilité Locale"]
    F --> G["Explorateur Autonome (docs/index.html)"]
```

---

## Méthodologie & Protocole Anti-Fuite

La majorité des modèles naïfs sur les annuaires de startups souffrent d'un **biais d'anticipation (*data leakage*)** car les champs publics reflètent l'état *actuel* de l'entreprise et non celui de sa création. Ce projet applique un protocole ex-ante strict :

### 1. Trois Cibles Calibrées à 5+ ans (Entraînement sur 3 197 startups matures : 2005–2021)
| Cible Prédite | Définition | Taux Historique (2005–2021) | Poids dans le Score |
| :--- | :--- | :---: | :---: |
| **`P(Scale-up / Licorne / IPO)`** | `top_company = True` OU `status = 'Public'` OU `stage = 'Growth'` | 28,9 % | 45 % |
| **`P(Réussite Majeure)`** | `top_company = True` OU `status IN ('Public', 'Acquired')` OU `stage = 'Growth'` | 44,0 % | 35 % |
| **`P(Survie à 5+ ans)`** | `status != 'Inactive'` | 75,1 % | 20 % |

### 2. Variables Post-Hoc / Fuyantes Strictement Exclues
- `team_size` et `isHiring` *(l'effectif actuel et le recrutement sont la conséquence du succès passé sur 5 à 15 ans)*.
- `partners` *(non renseigné avant 2020 — agirait comme proxy de l'âge de la promotion)*.
- `multi_location`, `Remote`, `website`, `demo_day_video_public` *(acquis après la croissance ou sélectionnés rétrospectivement)*.
- **Purge textuelle rétrospective** : suppression par regex et stop-words des formulations post-hoc dans `one_liner` et `long_description` (`acquired by`, `IPO`, `raised $`, `Series A–F`, `shut down`, `leading`, `millions`, `headquartered`, URLs et chiffres bruts).

### 3. Features Ex-Ante & Modélisation
- **Sémantique du pitch** : TF-IDF nettoyé (unigrammes + bigrammes, `one_liner` pondéré 2× + `long_description` purgée) + 30 axes `TruncatedSVD` pour les modèles à arbres.
- **14 signaux métier normalisés** : extraits de façon homogène du texte, des tags et du sous-secteur (compense les 31 % de startups 2026 dont les tags YC sont encore vides).
- **Variables structurées** : `industry`, `subindustry`, siège principal (première ville uniquement) via **Target Encoding Bayésien Out-Of-Fold (5-folds)** + One-Hot.
- **Ensemble calibré** : combinaison calibrée par *Platt Scaling* (`CalibratedClassifierCV`) de **Régression Logistique L2 (45 %)**, **Random Forest (30 %)** et **HistGradientBoosting (25 %)**, avec explicabilité locale exacte par startup.
- **Signaux Live 2026 séparés** : la taille d'équipe et le recrutement observés fin 2026 sont affichés à part dans l'interface sans jamais entrer dans le modèle ML.

---

## Validation Temporelle Stricte (Out-of-Time)

Les modèles sont entraînés uniquement sur les promotions passées et testés sur des promotions futures jamais vues. L'ensemble calibré bat chaque modèle individuel en ROC-AUC sur les deux backtests :

| Backtest Temporel | Cible Prédite | ROC-AUC (Ensemble) | PR-AUC | Brier | Précision Top 10 % | Lift Top 10 % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train 2005–2019 → Test 2020–2021** *(N = 1 163)* | Scale-up / Licorne / IPO | **0.5876** | 0.2586 | 0.1965 | **31,9 %** *(base 19,4 %)* | **1.64×** |
| **Train 2005–2019 → Test 2020–2021** *(N = 1 163)* | Survie à 5+ ans | **0.6676** | 0.8772 | 0.1559 | **91,4 %** *(base 79,4 %)* | **1.15×** |
| **Train 2005–2021 → Test 2022–2023** *(N = 1 125)* | Scale-up / Licorne / IPO | **0.6234** | 0.1650 | 0.1407 | **21,4 %** *(base 10,9 %)* | **1.96×** |
| **Train 2005–2021 → Test 2022–2023** *(N = 1 125)* | Réussite Majeure (Exit/Growth) | **0.5852** | 0.2633 | 0.2121 | **33,9 %** *(base 20,2 %)* | **1.68×** |
| **Train 2005–2021 → Test 2022–2023** *(N = 1 125)* | Survie à 5+ ans | **0.6359** | 0.9128 | 0.1213 | **94,6 %** *(base 86,2 %)* | **1.10×** |

---

## Aperçu du Top 10 YC 2026 Prédit (Ex-Ante)

| Rang | Startup | Promotion | Secteur | Score ML | P(Scale-up) | P(Réussite Maj.) | P(Survie) | Consensus |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **#1** | **Voltair** | Winter 2026 | Industrials → Drones | **64.7** | 57,6 % | 62,7 % | 84,0 % | 95,9 % |
| **#2** | **Callab AI** | Spring 2026 | B2B → Operations | **64.0** | 56,3 % | 58,1 % | 91,8 % | 70,5 % |
| **#3** | **Fire Wallet** | Fall 2026 | Fintech | **63.8** | 55,4 % | 60,1 % | 89,4 % | 92,6 % |
| **#4** | **Grep AI** | Fall 2026 | B2B → Productivity | **63.6** | 53,5 % | 60,7 % | 91,2 % | 87,5 % |
| **#5** | **Kita** | Winter 2026 | Fintech | **62.5** | 50,4 % | 61,5 % | 91,3 % | 92,4 % |
| **#6** | **Standard Physics** | Winter 2026 | Industrials | **62.0** | 52,3 % | 57,8 % | 91,1 % | 84,8 % |
| **#7** | **Masterpiece** | Spring 2026 | Fintech → Credit & Lending | **61.9** | 52,1 % | 57,0 % | 92,6 % | 90,0 % |
| **#8** | **Dispatch** | Spring 2026 | Industrials → Aviation & Space | **61.6** | 54,9 % | 57,6 % | 83,8 % | 91,3 % |
| **#9** | **Invertix** | Fall 2026 | Industrials → Energy | **61.3** | 52,8 % | 56,6 % | 88,5 % | 82,2 % |
| **#10** | **ernd** | Fall 2026 | Fintech | **60.9** | 49,2 % | 59,0 % | 90,5 % | 86,6 % |

---

## Démarrage Rapide

```bash
# 1. Créer un environnement virtuel et installer les dépendances ML
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. (Optionnel) Télécharger la dernière version live de yc-oss/api
curl -fsSL https://yc-oss.github.io/api/companies/all.json -o data/all.json

# 3. Entraîner et valider le modèle ML -> génère data/ml_2026_artifacts.json
.venv/bin/python scripts/train_ml_2026.py

# 4. Générer l'explorateur HTML épuré -> génère yc_2026_explorer.html et docs/index.html
python3 scripts/build_clean_2026_html.py
```

Ouvrez ensuite [`yc_2026_explorer.html`](yc_2026_explorer.html) (ou [`docs/index.html`](docs/index.html)) directement dans votre navigateur.

---

## Structure du Projet

```text
.
├── .github/workflows/update.yml   # Mise à jour hebdomadaire + déploiement GitHub Pages
├── data/
│   ├── all.json                   # Snapshot public de l'annuaire YC (yc-oss/api)
│   └── ml_2026_artifacts.json     # Métriques, 855 prédictions et explicabilité locale
├── docs/
│   └── index.html                 # Explorateur autonome prêt pour GitHub Pages
├── scripts/
│   ├── train_ml_2026.py           # CLI d'entraînement et de validation temporelle
│   └── build_clean_2026_html.py   # Générateur de la page HTML statique
├── yc_generator/
│   ├── __init__.py
│   ├── scoring.py                 # Parsing des promotions YC (année / saison)
│   └── ml_predictor.py            # Pipeline anti-fuite et ensemble calibré
├── yc_2026_explorer.html          # Copie locale de l'explorateur autonome
├── requirements.txt
├── README.md                      # Documentation anglaise
├── README.fr.md                   # Documentation française
└── LICENSE                        # Licence MIT
```

---

## Limites & Avertissement

- **Données publiques uniquement** : les prédictions reposent exclusivement sur les métadonnées et descriptions publiques de [`yc-oss/api`](https://yc-oss.github.io/api/). Elles n'intègrent ni les chiffres d'affaires, ni les valorisations privées, ni le parcours individuel des fondateurs.
- **Outil analytique, pas un conseil financier** : la réussite d'une startup early-stage comporte une forte part d'incertitude ; ces scores mesurent un *lift* statistique calibré sur l'historique YC et ne constituent pas un conseil en investissement.
- **Source des données** : projet communautaire [`yc-oss/api`](https://github.com/yc-oss/api). Projet indépendant, non affilié à Y Combinator.
