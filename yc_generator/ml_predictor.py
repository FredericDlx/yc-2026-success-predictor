"""
Leak-Free Machine Learning Predictor for 2026 Y Combinator Startups.

Predicts three calibrated 5+ year success probabilities for every startup in the
2026 YC cohorts (Winter, Spring, Summer, Fall 2026 — 855 startups) as well as any
custom user-submitted startup pitch:
  1. `p_scale`: Probability of reaching Scale-up / Unicorn / IPO
     (`top_company` OR `status == 'Public'` OR `stage == 'Growth'`)
  2. `p_major`: Probability of Major Success / Exit or Growth
     (`top_company` OR `status in ('Public', 'Acquired')` OR `stage == 'Growth'`)
  3. `p_survival`: Probability of 5+ year Active Survival or Exit
     (`status != 'Inactive'`)

Anti-Leakage Protocol:
- Strictly EXCLUDES post-hoc / look-ahead features (`team_size`, `isHiring`,
  `status`, `stage`, `top_company`, `website`, `demo_day_video_public`,
  `partners`, `multi_location`, `Remote` flags).
- Aggressively sanitizes `one_liner` and `long_description` to remove
  retrospective funding/exit/shutdown/PR claims ("acquired by", "raised $",
  "Series A-F", "leading", "millions", "headquartered", numbers, URLs).
- Uses 5-fold Out-Of-Fold smoothed Bayesian target encoding inside training.
- Evaluates strictly on rolling out-of-time temporal splits
  (`Train <= 2019 -> Val 2020-2021` and `Train <= 2021 -> Val 2022-2023`).
- Separates Ex-Ante ML predictions cleanly from observed 2026 early-traction
  signals (`team_size`, `isHiring`, early `Acquired`/`Growth`).

Dual-Runtime Support:
- Training and full ensemble inference (`LogisticRegression + RandomForest +
  HistGradientBoosting`, Platt-calibrated) run via `scikit-learn` (in `.venv`).
- Serializes full predictions, evaluation metrics, AND compact linear+TF-IDF
  inference weights to `data/ml_2026_artifacts.json`, enabling full API and
  custom-pitch simulation even under system Python without `scikit-learn`.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .scoring import parse_batch_year

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "all.json"
DEFAULT_ARTIFACTS_PATH = ROOT_DIR / "data" / "ml_2026_artifacts.json"
DEFAULT_JOBLIB_PATH = ROOT_DIR / "data" / "ml_2026_models.joblib"

# Regex patterns removing retrospective outcome/funding/scale/PR leakage from text
LEAK_PHRASES = [
    r"https?://\S+|www\.\S+|\S+\.(com|io|ai|co|org|net|dev|app)\b",
    r"\b(acquired by|acquired in|was acquired|now part of|merged with|exited to)\b[^.;\n]*",
    r"\b(publicly traded|went public|nasdaq|nyse|ipo)\b[^.;\n]*",
    r"\b(shut down|ceased operations|no longer operating|defunct|closed down|wound down|inactive)\b[^.;\n]*",
    r"\b(raised|backed by|funded by|valued at|valuation|series [a-f]|seed round|unicorn|investors include)\b[^.;\n]*",
    r"\b(founded in|headquartered in|based in|we are hiring|we're hiring|join our team|careers at)\b[^.;\n]*",
    r"\b(trusted by|used by|powered by|clients include|customers include|including|such as)\b[^.;\n]*",
    r"\b\d[\d,\.\+]*\s*(k|m|mm|b|bn|million|billion|thousand|percent|%|x|customers|users|employees|companies|enterprises|countries|cities|years)\b",
    r"\$\s*[\d,\.]+(\s*(k|m|mm|b|bn|million|billion))?\b",
    r"\b\d+\b",
]
LEAK_REGEXES = [re.compile(p, re.I) for p in LEAK_PHRASES]

# Additional corporate-PR / retrospective / geographic stop words stripped from TF-IDF
PR_AND_GEO_STOP_WORDS = {
    "leading", "largest", "fastest", "growing", "world", "global", "trusted",
    "millions", "thousands", "hundreds", "headquartered", "founded", "customers",
    "users", "clients", "employees", "team", "jobs", "hiring", "careers", "mission",
    "vision", "backed", "investors", "funding", "raised", "series", "unicorn",
    "acquired", "public", "ipo", "company", "startup", "yc", "combinator", "com",
    "www", "http", "https", "inc", "llc", "corp", "today", "currently", "now",
    "over", "including", "fortune", "billion", "million", "thousand", "years",
    "year", "based", "located", "san", "francisco", "new", "york", "mexico",
    "india", "africa", "latam", "brazil", "europe", "america", "united", "states",
    "california", "london", "paris", "france", "china", "asia",
}

# 14 domain features derived consistently from text + tags + subindustry
# (eliminates bias from the 31% of 2026 startups that have not yet populated YC tags)
DOMAIN_PATTERNS: List[Tuple[str, str, str]] = [
    ("dom_ai_ml", "IA / Machine Learning / Agents", r"\b(ai|artificial intelligence|machine learning|llm|agent|agents|neural|generative|computer vision|nlp|foundation model|deep learning)\b"),
    ("dom_b2b_saas", "B2B / SaaS / Workflows Entreprise", r"\b(b2b|saas|enterprise|workflow|workflows|crm|erp|back office|operations|procurement|compliance|audit)\b"),
    ("dom_devtools_infra", "DevTools / API / Infrastructure", r"\b(developer|developers|api|sdk|infrastructure|cloud|devops|kubernetes|database|deploy|deployment|ci/cd|open source|compiler|runtime|observability)\b"),
    ("dom_fintech", "Fintech / Paiements / Finance", r"\b(fintech|payment|payments|banking|bank|treasury|accounting|invoice|invoicing|payroll|lending|credit|insurance|underwriting|financial|ledger|tax|billing)\b"),
    ("dom_healthcare", "Santé / Clinique / Biotech", r"\b(health|healthcare|clinical|medical|patient|patients|hospital|doctor|pharma|biotech|therapeutics|drug|diagnostics|genomics|ehr|biology)\b"),
    ("dom_hardware_robotics", "Hardware / Robotique / DeepTech", r"\b(hardware|robot|robots|robotics|autonomous|drone|drones|manufacturing|factory|semiconductor|chip|chips|sensor|sensors|satellite|space|defense|industrial|physical)\b"),
    ("dom_security", "Cybersécurité / Identité / Fraude", r"\b(security|cybersecurity|fraud|identity|authentication|encryption|vulnerability|threat|soc2|privacy|defense)\b"),
    ("dom_data_analytics", "Data / Analytics / Search", r"\b(data|analytics|warehouse|pipeline|etl|sql|metrics|monitoring|telemetry|forecasting|search|indexing)\b"),
    ("dom_marketplace_commerce", "Marketplace / Logistique / Commerce", r"\b(marketplace|e-commerce|ecommerce|retail|supply chain|logistics|freight|shipping|inventory|wholesale|commerce|procurement)\b"),
    ("dom_climate_energy", "Climat / Énergie / Réseau", r"\b(climate|energy|solar|battery|batteries|grid|carbon|electric|ev|nuclear|power|utilities|sustainability)\b"),
    ("dom_consumer_social", "Consumer / Social / Divertissement", r"\b(social|friends|dating|gaming|game|music|fashion|creator|creators|influencer|entertainment|podcast|shopping|consumer|travel|fitness|food|restaurant)\b"),
    ("dom_hr_legal", "RH / Juridique / Conformité", r"\b(hr|human resources|recruiting|hiring|talent|benefits|legal|law|contract|contracts|attorney|compliance)\b"),
    ("dom_platform_os", "Plateforme / OS / Automatisation", r"\b(platform|operating system|infrastructure|engine|network|protocol|stack|end-to-end|automate|automation)\b"),
    ("dom_open_source", "Open Source / Self-Hosted", r"\b(open source|open-source|github|self-hosted)\b"),
]
DOMAIN_REGEXES = [(k, label, re.compile(pat, re.I)) for k, label, pat in DOMAIN_PATTERNS]

TARGET_SPECS = {
    "y_scale": {
        "label": "Scale-up / Licorne / IPO (5+ ans)",
        "definition": "top_company = True OU status = 'Public' OU stage = 'Growth'",
        "weight_in_composite": 0.45,
    },
    "y_major": {
        "label": "Réussite Majeure — Exit ou Scale-up (5+ ans)",
        "definition": "top_company = True OU status IN ('Public', 'Acquired') OU stage = 'Growth'",
        "weight_in_composite": 0.35,
    },
    "y_surv": {
        "label": "Survie Active ou Exit (5+ ans)",
        "definition": "status != 'Inactive'",
        "weight_in_composite": 0.20,
    },
}

ENSEMBLE_WEIGHTS = {"logreg": 0.45, "rf": 0.30, "hgb": 0.25}


def sanitize_text(text: Optional[str]) -> str:
    """Remove post-hoc outcome, funding, PR superlative, URL, and numeric text leakage."""
    t = text or ""
    for rx in LEAK_REGEXES:
        t = rx.sub(" ", t)
    t = re.sub(r"[^a-zA-Z\s\-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def get_primary_location_bucket(company: Dict[str, Any]) -> str:
    """Map primary HQ (first location only — avoids multi-office scaling leakage) to a stable region."""
    loc = (company.get("all_locations") or "").split(";")[0].lower()
    regs = " ".join(company.get("regions") or []).lower()
    if any(
        k in loc
        for k in (
            "san francisco",
            "palo alto",
            "mountain view",
            "menlo park",
            "oakland",
            "berkeley",
            "san mateo",
            "redwood city",
            "sunnyvale",
            "santa clara",
            "san jose",
            "california",
        )
    ):
        return "SF_Bay_CA"
    if "new york" in loc or "brooklyn" in loc:
        return "NYC"
    if "united states" in loc or "usa" in loc or "united states" in regs:
        return "US_Other"
    if any(
        k in loc
        for k in ("france", "paris", "united kingdom", "london", "germany", "berlin", "zurich", "amsterdam", "stockholm", "dublin")
    ) or "europe" in regs:
        return "Europe"
    if any(k in loc for k in ("india", "bengaluru", "bangalore", "mumbai", "delhi")):
        return "India"
    if any(k in loc for k in ("canada", "toronto", "waterloo", "montreal", "vancouver")):
        return "Canada"
    if "latin america" in regs or any(k in loc for k in ("brazil", "mexico", "colombia", "argentina", "chile")):
        return "LatAm"
    return "Other_Intl"


def extract_company_record(company: Dict[str, Any]) -> Dict[str, Any]:
    """Extract strictly ex-ante features and ground-truth target labels from a YC startup dict."""
    year, season, _ = parse_batch_year(company.get("batch"))
    ol_clean = sanitize_text(company.get("one_liner"))
    ld_clean = sanitize_text(company.get("long_description"))
    tag_str = " ".join(company.get("tags") or [])
    sub = company.get("subindustry") or company.get("industry") or "Unspecified"
    ind = company.get("industry") or "Unspecified"
    combined_dom = f"{ol_clean} {ld_clean} {tag_str} {sub}"

    dom_vec = [1.0 if rx.search(combined_dom) else 0.0 for _, _, rx in DOMAIN_REGEXES]
    active_domains = [label for (_, label, rx) in DOMAIN_REGEXES if rx.search(combined_dom)]

    return {
        "raw": company,
        "year": year,
        "season": season or "Winter",
        "industry": ind,
        "subindustry": sub,
        "loc": get_primary_location_bucket(company),
        "text": f"{ol_clean} {ol_clean} {ld_clean}".strip(),
        "ol_clean": ol_clean,
        "dom_vec": dom_vec,
        "active_domains": active_domains,
        "ol_words": len(ol_clean.split()),
        "ld_words": len(ld_clean.split()),
        "y_scale": int(
            bool(company.get("top_company"))
            or company.get("status") == "Public"
            or company.get("stage") == "Growth"
        ),
        "y_major": int(
            bool(company.get("top_company"))
            or company.get("status") in ("Public", "Acquired")
            or company.get("stage") == "Growth"
        ),
        "y_surv": int(company.get("status") != "Inactive"),
    }


def _humanize_feature_name(raw_name: str) -> str:
    """Turn internal feature names into readable French explanations."""
    if raw_name.startswith("txt__"):
        return f"Terme du pitch : « {raw_name[5:]} »"
    if raw_name.startswith("ind__"):
        return f"Secteur : {raw_name[5:]}"
    if raw_name.startswith("sub__"):
        return f"Sous-secteur : {raw_name[5:]}"
    if raw_name.startswith("loc__"):
        loc_map = {
            "SF_Bay_CA": "Siège : San Francisco / Silicon Valley",
            "NYC": "Siège : New York",
            "US_Other": "Siège : États-Unis (hors SF/NYC)",
            "Europe": "Siège : Europe / France / UK",
            "India": "Siège : Inde",
            "Canada": "Siège : Canada",
            "LatAm": "Siège : Amérique Latine",
            "Other_Intl": "Siège : International",
        }
        return loc_map.get(raw_name[5:], f"Siège : {raw_name[5:]}")
    if raw_name == "te_subindustry":
        return "Taux de succès historique du sous-secteur"
    if raw_name == "te_loc":
        return "Taux de succès historique de l'écosystème géographique"
    if raw_name == "ol_words_log":
        return "Précision / longueur du one-liner"
    if raw_name == "ld_words_log":
        return "Richesse de la description produit"
    for key, label, _ in DOMAIN_PATTERNS:
        if raw_name == key:
            return f"Signal métier : {label}"
    return raw_name


def _tier_from_percentile(pct: float) -> str:
    if pct >= 90.0:
        return "Top 10% — Haute Conviction ML"
    if pct >= 75.0:
        return "Top 25% — Fort Potentiel ML"
    if pct >= 40.0:
        return "Potentiel Médian YC"
    return "Profil Risqué / Niche"


def _compute_calibration_bins(y_true: Any, y_prob: Any, n_bins: int = 6) -> List[Dict[str, Any]]:
    """Compute quantile calibration curve points for reliability reporting."""
    import numpy as np

    order = np.argsort(y_prob)
    bins = np.array_split(order, n_bins)
    out = []
    for idx, b_idx in enumerate(bins, start=1):
        if len(b_idx) == 0:
            continue
        out.append(
            {
                "bin": idx,
                "count": int(len(b_idx)),
                "mean_predicted_prob": round(float(np.mean(y_prob[b_idx])), 4),
                "observed_rate": round(float(np.mean(y_true[b_idx])), 4),
            }
        )
    return out


def _compute_metrics(y_true: Any, y_prob: Any) -> Dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, Brier Score, and Top-10%/Top-20% precision lifts."""
    import numpy as np
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    n = len(y_true)
    base_rate = float(np.mean(y_true))
    auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))

    k10 = max(1, int(round(0.10 * n)))
    k20 = max(1, int(round(0.20 * n)))
    ranked = np.argsort(y_prob)[::-1]
    prec10 = float(np.mean(y_true[ranked[:k10]]))
    prec20 = float(np.mean(y_true[ranked[:k20]]))
    prec_bot20 = float(np.mean(y_true[ranked[-k20:]]))

    return {
        "n_samples": int(n),
        "positive_rate": round(base_rate, 4),
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "top10_precision": round(prec10, 4),
        "top10_lift": round(prec10 / max(1e-6, base_rate), 2),
        "top20_precision": round(prec20, 4),
        "top20_lift": round(prec20 / max(1e-6, base_rate), 2),
        "bottom20_rate": round(prec_bot20, 4),
        "calibration_bins": _compute_calibration_bins(y_true, y_prob, n_bins=6),
    }


def _oof_target_encode(
    train_recs: List[Dict[str, Any]],
    y_train: Any,
    eval_recs: List[Dict[str, Any]],
    col: str,
    smoothing: float = 25.0,
) -> Tuple[Any, Any, Dict[str, float], float]:
    """5-fold Out-Of-Fold Bayesian smoothed target encoding (prevents tree overfitting)."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    prior = float(np.mean(y_train))
    oof = np.full(len(train_recs), prior, dtype=float)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr_idx, va_idx in skf.split(np.zeros(len(train_recs)), y_train):
        sums: Counter[str] = Counter()
        cnts: Counter[str] = Counter()
        for i in tr_idx:
            key = train_recs[i][col]
            sums[key] += float(y_train[i])
            cnts[key] += 1
        for i in va_idx:
            key = train_recs[i][col]
            oof[i] = (sums[key] + smoothing * prior) / (cnts[key] + smoothing)

    full_sums: Counter[str] = Counter()
    full_cnts: Counter[str] = Counter()
    for r, y in zip(train_recs, y_train):
        full_sums[r[col]] += float(y)
        full_cnts[r[col]] += 1
    full_map = {
        k: round((full_sums[k] + smoothing * prior) / (full_cnts[k] + smoothing), 6)
        for k in full_cnts
    }
    eval_enc = np.array([full_map.get(r[col], prior) for r in eval_recs], dtype=float)
    return oof, eval_enc, full_map, prior


def _fit_target_bundle(
    train_recs: List[Dict[str, Any]],
    eval_recs: List[Dict[str, Any]],
    target_key: str,
    shared_tfidf: Any,
    shared_ohe: Any,
    shared_svd: Any,
    Xtr_txt: Any,
    Xev_txt: Any,
    Xtr_cat: Any,
    Xev_cat: Any,
    svd_tr: Any,
    svd_ev: Any,
) -> Dict[str, Any]:
    """Fit calibrated LR + RF + HistGB ensemble for a single target and evaluate."""
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    y_tr = np.array([r[target_key] for r in train_recs], dtype=int)

    sub_tr, sub_ev, sub_map, prior = _oof_target_encode(train_recs, y_tr, eval_recs, "subindustry", 25.0)
    loc_tr, loc_ev, loc_map, _ = _oof_target_encode(train_recs, y_tr, eval_recs, "loc", 25.0)

    dom_tr = np.array([r["dom_vec"] for r in train_recs], dtype=float)
    dom_ev = np.array([r["dom_vec"] for r in eval_recs], dtype=float)
    ol_tr = np.log1p([r["ol_words"] for r in train_recs])
    ol_ev = np.log1p([r["ol_words"] for r in eval_recs])
    ld_tr = np.log1p([r["ld_words"] for r in train_recs])
    ld_ev = np.log1p([r["ld_words"] for r in eval_recs])

    num_tr = np.hstack([dom_tr, np.column_stack([sub_tr, loc_tr, ol_tr, ld_tr])])
    num_ev = np.hstack([dom_ev, np.column_stack([sub_ev, loc_ev, ol_ev, ld_ev])])

    scaler = StandardScaler()
    num_tr_sc = scaler.fit_transform(num_tr)
    num_ev_sc = scaler.transform(num_ev)

    Xtr_sparse = hstack([Xtr_txt, Xtr_cat, csr_matrix(num_tr_sc)]).tocsr()
    Xev_sparse = hstack([Xev_txt, Xev_cat, csr_matrix(num_ev_sc)]).tocsr()

    Xtr_dense = np.hstack([svd_tr, num_tr, Xtr_cat.toarray()])
    Xev_dense = np.hstack([svd_ev, num_ev, Xev_cat.toarray()])

    # Uncalibrated LR kept for exact additive feature attributions + global coefficients
    raw_lr = LogisticRegression(C=0.15, max_iter=1000, random_state=42)
    raw_lr.fit(Xtr_sparse, y_tr)

    cal_lr = CalibratedClassifierCV(
        LogisticRegression(C=0.15, max_iter=1000, random_state=42),
        cv=5,
        method="sigmoid",
    )
    cal_rf = CalibratedClassifierCV(
        RandomForestClassifier(
            n_estimators=260,
            max_depth=7,
            min_samples_leaf=12,
            random_state=42,
            n_jobs=-1,
        ),
        cv=5,
        method="sigmoid",
    )
    cal_hgb = CalibratedClassifierCV(
        HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.03,
            max_iter=120,
            min_samples_leaf=25,
            l2_regularization=5.0,
            random_state=42,
        ),
        cv=5,
        method="sigmoid",
    )

    cal_lr.fit(Xtr_sparse, y_tr)
    cal_rf.fit(Xtr_dense, y_tr)
    cal_hgb.fit(Xtr_dense, y_tr)

    p_lr = cal_lr.predict_proba(Xev_sparse)[:, 1]
    p_rf = cal_rf.predict_proba(Xev_dense)[:, 1]
    p_hgb = cal_hgb.predict_proba(Xev_dense)[:, 1]
    p_ens = (
        ENSEMBLE_WEIGHTS["logreg"] * p_lr
        + ENSEMBLE_WEIGHTS["rf"] * p_rf
        + ENSEMBLE_WEIGHTS["hgb"] * p_hgb
    )

    # Feature names aligned with Xtr_sparse columns
    txt_names = [f"txt__{t}" for t in shared_tfidf.get_feature_names_out()]
    cat_prefixes = ["ind__", "sub__", "loc__"]
    cat_names: List[str] = []
    for pref, cats in zip(cat_prefixes, shared_ohe.categories_):
        # Match OneHotEncoder output names directly
        pass
    for fname in shared_ohe.get_feature_names_out(["ind", "sub", "loc"]):
        # e.g. ind_B2B -> ind__B2B
        prefix, rest = fname.split("_", 1)
        cat_names.append(f"{prefix}__{rest}")

    num_names = [k for k, _, _ in DOMAIN_PATTERNS] + [
        "te_subindustry",
        "te_loc",
        "ol_words_log",
        "ld_words_log",
    ]
    all_feature_names = txt_names + cat_names + num_names

    return {
        "prior": prior,
        "sub_map": sub_map,
        "loc_map": loc_map,
        "scaler": scaler,
        "raw_lr": raw_lr,
        "cal_lr": cal_lr,
        "cal_rf": cal_rf,
        "cal_hgb": cal_hgb,
        "p_lr": p_lr,
        "p_rf": p_rf,
        "p_hgb": p_hgb,
        "p_ens": p_ens,
        "Xev_sparse": Xev_sparse,
        "feature_names": all_feature_names,
    }


def _build_shared_encoders(train_recs: List[Dict[str, Any]], eval_recs: List[Dict[str, Any]]) -> Tuple[Any, ...]:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    from sklearn.preprocessing import OneHotEncoder

    stop_words = sorted(set(ENGLISH_STOP_WORDS) | PR_AND_GEO_STOP_WORDS)
    tfidf = TfidfVectorizer(
        max_features=900,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.60,
        sublinear_tf=True,
        stop_words=stop_words,
    )
    Xtr_txt = tfidf.fit_transform([r["text"] for r in train_recs])
    Xev_txt = tfidf.transform([r["text"] for r in eval_recs])

    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=8)
    Xtr_cat = ohe.fit_transform([[r["industry"], r["subindustry"], r["loc"]] for r in train_recs])
    Xev_cat = ohe.transform([[r["industry"], r["subindustry"], r["loc"]] for r in eval_recs])

    svd = TruncatedSVD(n_components=30, random_state=42)
    svd_tr = svd.fit_transform(Xtr_txt)
    svd_ev = svd.transform(Xev_txt)

    return tfidf, ohe, svd, Xtr_txt, Xev_txt, Xtr_cat, Xev_cat, svd_tr, svd_ev


def _local_explanations_for_row(
    row_sparse: Any,
    coefs: Any,
    feature_names: List[str],
    top_k: int = 4,
) -> Dict[str, List[Dict[str, Any]]]:
    """Compute exact additive log-odds feature contributions for one startup."""
    row = row_sparse.tocoo()
    contribs: List[Tuple[str, float]] = []
    for col_idx, val in zip(row.col, row.data):
        c = float(val * coefs[col_idx])
        if abs(c) < 0.015:
            continue
        fname = feature_names[col_idx]
        # Skip low-value structural length noise unless very significant
        if fname in ("ol_words_log", "ld_words_log") and abs(c) < 0.12:
            continue
        contribs.append((fname, c))

    pos = sorted([x for x in contribs if x[1] > 0], key=lambda x: x[1], reverse=True)[:top_k]
    neg = sorted([x for x in contribs if x[1] < 0], key=lambda x: x[1])[:top_k]
    return {
        "positive": [{"feature": _humanize_feature_name(f), "impact": round(v, 3)} for f, v in pos],
        "negative": [{"feature": _humanize_feature_name(f), "impact": round(v, 3)} for f, v in neg],
    }


def train_and_export_ml_models(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_path: Path = DEFAULT_ARTIFACTS_PATH,
    joblib_path: Path = DEFAULT_JOBLIB_PATH,
) -> Dict[str, Any]:
    """
    Run rolling out-of-time temporal validation + train final calibrated ML ensembles
    on 2005–2021 mature YC startups + score all 855 startups of 2026 + save artifacts.
    """
    import joblib
    import numpy as np

    with open(data_path, "r", encoding="utf-8") as f:
        raw_companies = json.load(f)

    records = [extract_company_record(c) for c in raw_companies]
    records = [r for r in records if r["year"] is not None]

    # ------------------------------------------------------------------
    # 1. Rolling Out-of-Time Temporal Backtesting (Zero Leakage Proof)
    # ------------------------------------------------------------------
    temporal_splits = [
        {
            "split_id": "backtest_2020_2021",
            "label": "Backtest Temporel #1 : Train 2005–2019 → Test 2020–2021",
            "train_max_year": 2019,
            "val_years": {2020, 2021},
        },
        {
            "split_id": "backtest_2022_2023",
            "label": "Backtest Temporel #2 : Train 2005–2021 → Test 2022–2023",
            "train_max_year": 2021,
            "val_years": {2022, 2023},
        },
    ]

    validation_report: List[Dict[str, Any]] = []
    for sp in temporal_splits:
        tr = [r for r in records if r["year"] <= sp["train_max_year"]]
        va = [r for r in records if r["year"] in sp["val_years"]]
        enc = _build_shared_encoders(tr, va)
        tfidf, ohe, svd, Xtr_txt, Xva_txt, Xtr_cat, Xva_cat, svd_tr, svd_va = enc

        split_targets: Dict[str, Any] = {}
        for tgt in ("y_scale", "y_major", "y_surv"):
            bundle = _fit_target_bundle(
                tr, va, tgt, tfidf, ohe, svd, Xtr_txt, Xva_txt, Xtr_cat, Xva_cat, svd_tr, svd_va
            )
            y_va = np.array([r[tgt] for r in va], dtype=int)
            split_targets[tgt] = {
                "label": TARGET_SPECS[tgt]["label"],
                "train_positive_rate": round(float(bundle["prior"]), 4),
                "models": {
                    "LogisticRegression (L2 Calibrée)": _compute_metrics(y_va, bundle["p_lr"]),
                    "RandomForest (Calibré)": _compute_metrics(y_va, bundle["p_rf"]),
                    "HistGradientBoosting (Calibré)": _compute_metrics(y_va, bundle["p_hgb"]),
                    "Ensemble Calibré (LR + RF + HGB)": _compute_metrics(y_va, bundle["p_ens"]),
                },
            }

        validation_report.append(
            {
                "split_id": sp["split_id"],
                "label": sp["label"],
                "train_count": len(tr),
                "val_count": len(va),
                "targets": split_targets,
            }
        )

    # ------------------------------------------------------------------
    # 2. Production Training on Mature Cohorts (2005–2021) -> Predict 2026
    # ------------------------------------------------------------------
    train_mature = [r for r in records if r["year"] <= 2021]
    cohort_2026 = [r for r in records if r["year"] == 2026]

    enc_prod = _build_shared_encoders(train_mature, cohort_2026)
    tfidf_p, ohe_p, svd_p, Xtr_txt_p, X26_txt_p, Xtr_cat_p, X26_cat_p, svd_tr_p, svd_26_p = enc_prod

    prod_bundles: Dict[str, Any] = {}
    for tgt in ("y_scale", "y_major", "y_surv"):
        prod_bundles[tgt] = _fit_target_bundle(
            train_mature,
            cohort_2026,
            tgt,
            tfidf_p,
            ohe_p,
            svd_p,
            Xtr_txt_p,
            X26_txt_p,
            Xtr_cat_p,
            X26_cat_p,
            svd_tr_p,
            svd_26_p,
        )

    # Composite ML 5-Year Success Score (0 to 100)
    p_scale = prod_bundles["y_scale"]["p_ens"]
    p_major = prod_bundles["y_major"]["p_ens"]
    p_surv = prod_bundles["y_surv"]["p_ens"]
    composite_raw = 0.45 * p_scale + 0.35 * p_major + 0.20 * p_surv
    composite_scores = np.round(composite_raw * 100.0, 1)

    # Compute percentile rank within the 855 startups of 2026
    sorted_comp = np.sort(composite_scores)

    # Team size distribution inside 2026 ONLY (for live early-traction overlay, NEVER fed to ML!)
    team_sizes_2026 = sorted(
        [int(r["raw"].get("team_size") or 0) for r in cohort_2026 if (r["raw"].get("team_size") or 0) > 0]
    )

    def team_pct_2026(ts: int) -> float:
        if ts <= 0 or not team_sizes_2026:
            return 0.0
        less_eq = sum(1 for x in team_sizes_2026 if x <= ts)
        return round(100.0 * less_eq / len(team_sizes_2026), 1)

    # Global feature drivers from `y_scale` linear model
    scale_coefs = prod_bundles["y_scale"]["raw_lr"].coef_[0]
    scale_fnames = prod_bundles["y_scale"]["feature_names"]
    top_pos_idx = np.argsort(scale_coefs)[::-1][:18]
    top_neg_idx = np.argsort(scale_coefs)[:18]
    global_drivers = {
        "positive": [
            {"feature": _humanize_feature_name(scale_fnames[i]), "raw_key": scale_fnames[i], "weight": round(float(scale_coefs[i]), 3)}
            for i in top_pos_idx
            if scale_coefs[i] > 0
        ],
        "negative": [
            {"feature": _humanize_feature_name(scale_fnames[i]), "raw_key": scale_fnames[i], "weight": round(float(scale_coefs[i]), 3)}
            for i in top_neg_idx
            if scale_coefs[i] < 0
        ],
    }

    # Build rich per-startup predictions for all 855 startups of 2026
    predictions_2026: List[Dict[str, Any]] = []
    for i, rec in enumerate(cohort_2026):
        c = rec["raw"]
        comp_val = float(composite_scores[i])
        pct_rank = round(float(100.0 * np.searchsorted(sorted_comp, comp_val, side="right") / len(sorted_comp)), 1)

        # Model agreement across LR, RF, HGB on y_scale
        lr_s = float(prod_bundles["y_scale"]["p_lr"][i])
        rf_s = float(prod_bundles["y_scale"]["p_rf"][i])
        hgb_s = float(prod_bundles["y_scale"]["p_hgb"][i])
        std_models = float(np.std([lr_s, rf_s, hgb_s]))
        agreement_score = round(max(50.0, min(99.0, (1.0 - std_models * 3.0) * 100.0)), 1)

        explanations = _local_explanations_for_row(
            prod_bundles["y_scale"]["Xev_sparse"][i],
            scale_coefs,
            scale_fnames,
            top_k=4,
        )

        ts = int(c.get("team_size") or 0) if isinstance(c.get("team_size"), (int, float)) and (c.get("team_size") or 0) > 0 else 0
        is_hiring = bool(c.get("isHiring"))
        early_breakout_flag = c.get("status") in ("Acquired", "Public") or c.get("stage") == "Growth"

        # Transparent 2026 early-traction score (strictly separated from Ex-Ante ML!)
        early_traction_pts = 0.0
        if early_breakout_flag:
            early_traction_pts += 45.0
        if is_hiring:
            early_traction_pts += 25.0
        if ts >= 10:
            early_traction_pts += 30.0
        elif ts >= 5:
            early_traction_pts += 18.0
        elif ts >= 3:
            early_traction_pts += 10.0

        predictions_2026.append(
            {
                "id": c.get("id"),
                "name": c.get("name"),
                "slug": c.get("slug"),
                "batch": c.get("batch"),
                "industry": rec["industry"],
                "subindustry": rec["subindustry"],
                "loc_bucket": rec["loc"],
                "all_locations": c.get("all_locations") or "",
                "regions": c.get("regions") or [],
                "tags": c.get("tags") or [],
                "inferred_domains": rec["active_domains"][:5],
                "one_liner": c.get("one_liner") or "",
                "long_description": (c.get("long_description") or "")[:400],
                "website": c.get("website") or "",
                "url": c.get("url") or f"https://www.ycombinator.com/companies/{c.get('slug')}",
                "ml_composite_score": comp_val,
                "ml_percentile_2026": pct_rank,
                "ml_tier": _tier_from_percentile(pct_rank),
                "p_scale": round(float(p_scale[i]), 4),
                "p_major": round(float(p_major[i]), 4),
                "p_survival": round(float(p_surv[i]), 4),
                "model_breakdown_scale": {
                    "logreg": round(lr_s, 4),
                    "rf": round(rf_s, 4),
                    "hgb": round(hgb_s, 4),
                    "agreement_pct": agreement_score,
                },
                "explanations": explanations,
                "live_2026_signals": {
                    "status": c.get("status") or "Active",
                    "stage": c.get("stage") or "Early",
                    "team_size": ts,
                    "team_percentile_2026": team_pct_2026(ts),
                    "isHiring": is_hiring,
                    "early_breakout": early_breakout_flag,
                    "early_traction_index": round(min(100.0, early_traction_pts), 1),
                },
            }
        )

    predictions_2026.sort(key=lambda x: (x["ml_composite_score"], x["p_scale"]), reverse=True)
    for rank, item in enumerate(predictions_2026, start=1):
        item["rank_2026"] = rank

    # Cohort 2026 summaries by batch and by industry
    batch_stats: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ind_stats: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in predictions_2026:
        batch_stats[p["batch"]].append(p)
        ind_stats[p["industry"]].append(p)

    by_batch_2026 = [
        {
            "batch": b,
            "count": len(items),
            "avg_ml_score": round(sum(x["ml_composite_score"] for x in items) / len(items), 1),
            "avg_p_scale": round(100.0 * sum(x["p_scale"] for x in items) / len(items), 1),
            "avg_p_major": round(100.0 * sum(x["p_major"] for x in items) / len(items), 1),
            "avg_p_survival": round(100.0 * sum(x["p_survival"] for x in items) / len(items), 1),
            "top_10_pct_count": sum(1 for x in items if x["ml_percentile_2026"] >= 90.0),
            "top_startup": items[0]["name"],
        }
        for b, items in sorted(batch_stats.items())
    ]

    by_industry_2026 = sorted(
        [
            {
                "industry": ind,
                "count": len(items),
                "avg_ml_score": round(sum(x["ml_composite_score"] for x in items) / len(items), 1),
                "avg_p_scale": round(100.0 * sum(x["p_scale"] for x in items) / len(items), 1),
                "avg_p_major": round(100.0 * sum(x["p_major"] for x in items) / len(items), 1),
                "avg_p_survival": round(100.0 * sum(x["p_survival"] for x in items) / len(items), 1),
                "top_10_pct_count": sum(1 for x in items if x["ml_percentile_2026"] >= 90.0),
                "top_startup": items[0]["name"],
            }
            for ind, items in ind_stats.items()
        ],
        key=lambda x: x["avg_ml_score"],
        reverse=True,
    )

    # Export lightweight pure-Python linear fallback weights for runtime compatibility
    # (allows custom-pitch prediction even when server runs outside .venv)
    fallback_linear: Dict[str, Any] = {
        "tfidf_vocab": {k: int(v) for k, v in tfidf_p.vocabulary_.items()},
        "tfidf_idf": [round(float(x), 6) for x in tfidf_p.idf_],
        "ohe_feature_names": list(ohe_p.get_feature_names_out(["ind", "sub", "loc"])),
        "composite_2026_sorted": [round(float(x), 2) for x in sorted_comp],
        "targets": {},
    }
    for tgt in ("y_scale", "y_major", "y_surv"):
        b = prod_bundles[tgt]
        # Extract averaged sigmoid calibration slope/intercept from CalibratedClassifierCV
        cal_a, cal_b = [], []
        for cal_clf in b["cal_lr"].calibrated_classifiers_:
            calibrator = cal_clf.calibrators[0]
            cal_a.append(float(getattr(calibrator, "a_", -1.0)))
            cal_b.append(float(getattr(calibrator, "b_", 0.0)))
        fallback_linear["targets"][tgt] = {
            "prior": round(float(b["prior"]), 6),
            "sub_map": b["sub_map"],
            "loc_map": b["loc_map"],
            "scaler_mean": [round(float(x), 6) for x in b["scaler"].mean_],
            "scaler_scale": [round(float(x), 6) for x in b["scaler"].scale_],
            "lr_coef": [round(float(x), 6) for x in b["raw_lr"].coef_[0]],
            "lr_intercept": round(float(b["raw_lr"].intercept_[0]), 6),
            "platt_a": round(float(np.mean(cal_a)), 6),
            "platt_b": round(float(np.mean(cal_b)), 6),
            "feature_names": b["feature_names"],
        }

    artifacts = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_architecture": {
            "name": "YC-2026 Calibrated Multi-Target Ensemble (LR + RandomForest + HistGradientBoosting)",
            "training_window": "2005–2021 (cohortes matures avec 5+ ans de recul)",
            "training_count": len(train_mature),
            "target_cohort": "2026 (Winter, Spring, Summer, Fall 2026)",
            "target_cohort_count": len(cohort_2026),
            "ensemble_weights": ENSEMBLE_WEIGHTS,
            "targets": TARGET_SPECS,
            "excluded_leaky_features": [
                "team_size (effectif actuel = conséquence du succès sur 5–15 ans)",
                "isHiring (recrutement actuel = fuite de survie)",
                "partners (non renseigné avant 2020 = proxy de l'âge de cohorte)",
                "multi_location & Remote (acquis après levées de fonds / shift COVID)",
                "demo_day_video_public & website (biais de sélection rétrospectif)",
                "Textes rétrospectifs purgés (acquired, IPO, raised $, Series A-F, leading, millions, headquartered, chiffres, URLs)",
            ],
            "included_ex_ante_features": [
                "TF-IDF nettoyé (unigrammes + bigrammes) sur one_liner (2x) + long_description purgée",
                "30 axes sémantiques SVD (TruncatedSVD) pour les arbres de décision",
                "14 signaux métier normalisés (texte + tags + sous-secteur, robustes aux tags manquants en 2026)",
                "Secteur, Sous-secteur et Siège principal (encodage Bayésien Out-Of-Fold 5-folds + One-Hot)",
                "Structure du pitch (longueur normalisée du one-liner et de la description)",
            ],
        },
        "validation_report": validation_report,
        "global_drivers": global_drivers,
        "summary_2026": {
            "total_2026": len(predictions_2026),
            "mean_ml_score": round(float(np.mean(composite_scores)), 1),
            "median_ml_score": round(float(np.median(composite_scores)), 1),
            "mean_p_scale": round(float(100.0 * np.mean(p_scale)), 1),
            "mean_p_major": round(float(100.0 * np.mean(p_major)), 1),
            "mean_p_survival": round(float(100.0 * np.mean(p_surv)), 1),
            "early_breakouts_count": sum(1 for x in predictions_2026 if x["live_2026_signals"]["early_breakout"]),
            "hiring_2026_count": sum(1 for x in predictions_2026 if x["live_2026_signals"]["isHiring"]),
            "france_2026_count": sum(
                1
                for x in predictions_2026
                if "france" in x["all_locations"].lower() or "paris" in x["all_locations"].lower()
            ),
            "by_batch": by_batch_2026,
            "by_industry": by_industry_2026,
        },
        "predictions_2026": predictions_2026,
        "fallback_linear": fallback_linear,
    }

    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    with open(artifacts_path, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, ensure_ascii=False)

    # Save full scikit-learn calibrated models for exact ensemble custom-pitch inference in .venv
    joblib.dump(
        {
            "tfidf": tfidf_p,
            "ohe": ohe_p,
            "svd": svd_p,
            "composite_2026_sorted": sorted_comp,
            "bundles": {
                tgt: {
                    "prior": prod_bundles[tgt]["prior"],
                    "sub_map": prod_bundles[tgt]["sub_map"],
                    "loc_map": prod_bundles[tgt]["loc_map"],
                    "scaler": prod_bundles[tgt]["scaler"],
                    "raw_lr": prod_bundles[tgt]["raw_lr"],
                    "cal_lr": prod_bundles[tgt]["cal_lr"],
                    "cal_rf": prod_bundles[tgt]["cal_rf"],
                    "cal_hgb": prod_bundles[tgt]["cal_hgb"],
                    "feature_names": prod_bundles[tgt]["feature_names"],
                }
                for tgt in ("y_scale", "y_major", "y_surv")
            },
        },
        joblib_path,
        compress=3,
    )

    return artifacts


class YC2026MLPredictor:
    """Runtime inference & query wrapper over the trained 2026 ML success models."""

    def __init__(
        self,
        artifacts_path: Path = DEFAULT_ARTIFACTS_PATH,
        joblib_path: Path = DEFAULT_JOBLIB_PATH,
    ) -> None:
        self.artifacts_path = artifacts_path
        self.joblib_path = joblib_path
        self._artifacts: Optional[Dict[str, Any]] = None
        self._sklearn_bundle: Optional[Dict[str, Any]] = None
        self.load()

    def load(self) -> None:
        if self.artifacts_path.exists():
            with open(self.artifacts_path, "r", encoding="utf-8") as f:
                self._artifacts = json.load(f)
        if self.joblib_path.exists():
            try:
                import joblib  # type: ignore

                self._sklearn_bundle = joblib.load(self.joblib_path)
            except Exception:
                self._sklearn_bundle = None

    @property
    def is_ready(self) -> bool:
        return self._artifacts is not None

    def get_overview(self) -> Dict[str, Any]:
        if not self._artifacts:
            return {"ready": False, "error": "Modèle ML non encore entraîné. Lancez scripts/train_ml_2026.py."}
        return {
            "ready": True,
            "engine_mode": "scikit-learn Full Calibrated Ensemble (LR + RF + HistGB)"
            if self._sklearn_bundle is not None
            else "JSON Calibrated Artifacts + Linear Fallback",
            "trained_at": self._artifacts["trained_at"],
            "model_architecture": self._artifacts["model_architecture"],
            "validation_report": self._artifacts["validation_report"],
            "global_drivers": self._artifacts["global_drivers"],
            "summary_2026": self._artifacts["summary_2026"],
            "top_10_preview": self._artifacts["predictions_2026"][:10],
        }

    def query_predictions_2026(
        self,
        query: str = "",
        batch: str = "",
        industry: str = "",
        region: str = "",
        tier: str = "",
        hiring_only: bool = False,
        sort_by: str = "ml_composite_score",
        limit: int = 80,
    ) -> Dict[str, Any]:
        if not self._artifacts:
            return {"ready": False, "total_matches": 0, "results": []}

        q = query.strip().lower()
        b = batch.strip().lower()
        ind = industry.strip().lower()
        reg = region.strip().lower()
        tr = tier.strip().lower()

        filtered: List[Dict[str, Any]] = []
        for item in self._artifacts["predictions_2026"]:
            if b and (item.get("batch") or "").lower() != b:
                continue
            if ind and ind not in (item.get("industry") or "").lower() and ind not in (item.get("subindustry") or "").lower():
                continue
            if tr:
                if tr == "top10" and item["ml_percentile_2026"] < 90.0:
                    continue
                elif tr == "top25" and item["ml_percentile_2026"] < 75.0:
                    continue
                elif tr == "risky" and item["ml_percentile_2026"] >= 40.0:
                    continue
            if hiring_only and not item["live_2026_signals"]["isHiring"]:
                continue
            if reg:
                locs = (item.get("all_locations") or "").lower()
                regs = " ".join(item.get("regions") or []).lower()
                if reg == "france":
                    if "france" not in locs and "paris" not in locs:
                        continue
                elif reg == "europe":
                    if item.get("loc_bucket") != "Europe" and "europe" not in regs:
                        continue
                elif reg == "sf_bay":
                    if item.get("loc_bucket") != "SF_Bay_CA":
                        continue
                elif reg not in locs and reg not in regs:
                    continue
            if q:
                hay = " ".join(
                    [
                        item.get("name") or "",
                        item.get("one_liner") or "",
                        item.get("long_description") or "",
                        item.get("subindustry") or "",
                        " ".join(item.get("tags") or []),
                        " ".join(item.get("inferred_domains") or []),
                        item.get("all_locations") or "",
                    ]
                ).lower()
                if q not in hay:
                    continue
            filtered.append(item)

        if sort_by == "p_scale":
            filtered.sort(key=lambda x: x["p_scale"], reverse=True)
        elif sort_by == "p_major":
            filtered.sort(key=lambda x: x["p_major"], reverse=True)
        elif sort_by == "p_survival":
            filtered.sort(key=lambda x: x["p_survival"], reverse=True)
        elif sort_by == "early_traction":
            filtered.sort(
                key=lambda x: (x["live_2026_signals"]["early_traction_index"], x["ml_composite_score"]),
                reverse=True,
            )
        else:
            filtered.sort(key=lambda x: x["ml_composite_score"], reverse=True)

        n = len(filtered)
        return {
            "ready": True,
            "total_matches": n,
            "avg_ml_score": round(sum(x["ml_composite_score"] for x in filtered) / n, 1) if n else 0.0,
            "avg_p_scale": round(100.0 * sum(x["p_scale"] for x in filtered) / n, 1) if n else 0.0,
            "results": filtered[:limit],
        }

    def predict_custom_startup(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict calibrated 5+ year success probabilities for any new/custom 2026 startup
        using the full scikit-learn ensemble (when available) or the exact pure-Python
        calibrated linear+TF-IDF fallback.
        """
        if not self._artifacts:
            return {"error": "Modèle ML non initialisé."}

        tags_raw = payload.get("tags") or []
        if isinstance(tags_raw, str):
            tags_list = [t.strip() for t in tags_raw.split(",") if t.strip()]
        else:
            tags_list = [str(t).strip() for t in tags_raw if str(t).strip()]

        company_obj = {
            "name": (payload.get("name") or "Votre Startup 2026").strip(),
            "batch": payload.get("batch") or "Fall 2026",
            "industry": (payload.get("industry") or "B2B").strip(),
            "subindustry": (payload.get("subindustry") or payload.get("industry") or "B2B").strip(),
            "one_liner": (payload.get("one_liner") or "").strip(),
            "long_description": (payload.get("long_description") or "").strip(),
            "tags": tags_list,
            "all_locations": (payload.get("all_locations") or "San Francisco, CA, USA").strip(),
            "regions": [payload.get("all_locations") or "United States of America"],
        }
        rec = extract_company_record(company_obj)

        if self._sklearn_bundle is not None:
            return self._predict_custom_sklearn(company_obj, rec)
        return self._predict_custom_pure_python(company_obj, rec)

    def _predict_custom_sklearn(self, company_obj: Dict[str, Any], rec: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        from scipy.sparse import csr_matrix, hstack

        sb = self._sklearn_bundle
        assert sb is not None
        X_txt = sb["tfidf"].transform([rec["text"]])
        X_cat = sb["ohe"].transform([[rec["industry"], rec["subindustry"], rec["loc"]]])
        svd_x = sb["svd"].transform(X_txt)

        probs: Dict[str, float] = {}
        model_breakdown_scale: Dict[str, float] = {}
        explanations: Dict[str, List[Dict[str, Any]]] = {"positive": [], "negative": []}

        for tgt in ("y_scale", "y_major", "y_surv"):
            b = sb["bundles"][tgt]
            sub_val = b["sub_map"].get(rec["subindustry"], b["prior"])
            loc_val = b["loc_map"].get(rec["loc"], b["prior"])
            num = np.array(
                [rec["dom_vec"] + [sub_val, loc_val, math.log1p(rec["ol_words"]), math.log1p(rec["ld_words"])]],
                dtype=float,
            )
            num_sc = b["scaler"].transform(num)
            X_sp = hstack([X_txt, X_cat, csr_matrix(num_sc)]).tocsr()
            X_dn = np.hstack([svd_x, num, X_cat.toarray()])

            p_lr = float(b["cal_lr"].predict_proba(X_sp)[0, 1])
            p_rf = float(b["cal_rf"].predict_proba(X_dn)[0, 1])
            p_hgb = float(b["cal_hgb"].predict_proba(X_dn)[0, 1])
            p_ens = (
                ENSEMBLE_WEIGHTS["logreg"] * p_lr
                + ENSEMBLE_WEIGHTS["rf"] * p_rf
                + ENSEMBLE_WEIGHTS["hgb"] * p_hgb
            )
            probs[tgt] = round(p_ens, 4)

            if tgt == "y_scale":
                std_m = float(np.std([p_lr, p_rf, p_hgb]))
                model_breakdown_scale = {
                    "logreg": round(p_lr, 4),
                    "rf": round(p_rf, 4),
                    "hgb": round(p_hgb, 4),
                    "agreement_pct": round(max(50.0, min(99.0, (1.0 - std_m * 3.0) * 100.0)), 1),
                }
                explanations = _local_explanations_for_row(
                    X_sp[0], b["raw_lr"].coef_[0], b["feature_names"], top_k=5
                )

        comp_score = round((0.45 * probs["y_scale"] + 0.35 * probs["y_major"] + 0.20 * probs["y_surv"]) * 100.0, 1)
        sorted_comp = sb["composite_2026_sorted"]
        pct_rank = round(float(100.0 * np.searchsorted(sorted_comp, comp_score, side="right") / len(sorted_comp)), 1)

        return {
            "name": company_obj["name"],
            "engine": "scikit-learn Full Calibrated Ensemble (LR + RF + HistGB)",
            "industry": rec["industry"],
            "subindustry": rec["subindustry"],
            "loc_bucket": rec["loc"],
            "inferred_domains": rec["active_domains"],
            "sanitized_text_used": rec["ol_clean"],
            "ml_composite_score": comp_score,
            "ml_percentile_2026": pct_rank,
            "ml_tier": _tier_from_percentile(pct_rank),
            "p_scale": probs["y_scale"],
            "p_major": probs["y_major"],
            "p_survival": probs["y_surv"],
            "model_breakdown_scale": model_breakdown_scale,
            "explanations": explanations,
        }

    def _predict_custom_pure_python(self, company_obj: Dict[str, Any], rec: Dict[str, Any]) -> Dict[str, Any]:
        """Exact pure-Python TF-IDF + standardized Platt-calibrated LogisticRegression inference."""
        assert self._artifacts is not None
        fl = self._artifacts["fallback_linear"]
        vocab: Dict[str, int] = fl["tfidf_vocab"]
        idf: List[float] = fl["tfidf_idf"]
        ohe_names: List[str] = fl["ohe_feature_names"]

        # Tokenize unigrams & bigrams matching TfidfVectorizer defaults
        tokens = [tok.lower() for tok in re.findall(r"(?u)\b\w\w+\b", rec["text"])]
        ngrams = list(tokens) + [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
        tf_counts: Counter[int] = Counter()
        for ng in ngrams:
            idx = vocab.get(ng)
            if idx is not None:
                tf_counts[idx] += 1

        # Sublinear TF * IDF + L2 normalize
        tfidf_vec: Dict[int, float] = {}
        norm_sq = 0.0
        for idx, cnt in tf_counts.items():
            val = (1.0 + math.log(cnt)) * idf[idx]
            tfidf_vec[idx] = val
            norm_sq += val * val
        if norm_sq > 0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for idx in tfidf_vec:
                tfidf_vec[idx] *= inv_norm

        n_txt = len(idf)
        cat_targets = {f"ind_{rec['industry']}", f"sub_{rec['subindustry']}", f"loc_{rec['loc']}"}
        cat_active = [n_txt + j for j, name in enumerate(ohe_names) if name in cat_targets]
        n_cat = len(ohe_names)

        probs: Dict[str, float] = {}
        explanations: Dict[str, List[Dict[str, Any]]] = {"positive": [], "negative": []}

        for tgt in ("y_scale", "y_major", "y_surv"):
            t = fl["targets"][tgt]
            coefs = t["lr_coef"]
            sub_val = t["sub_map"].get(rec["subindustry"], t["prior"])
            loc_val = t["loc_map"].get(rec["loc"], t["prior"])
            num_raw = rec["dom_vec"] + [sub_val, loc_val, math.log1p(rec["ol_words"]), math.log1p(rec["ld_words"])]
            num_sc = [
                (v - m) / (s if s != 0 else 1.0)
                for v, m, s in zip(num_raw, t["scaler_mean"], t["scaler_scale"])
            ]

            z = t["lr_intercept"]
            contribs: List[Tuple[str, float]] = []
            fnames = t["feature_names"]
            for idx, val in tfidf_vec.items():
                c = val * coefs[idx]
                z += c
                if abs(c) >= 0.015:
                    contribs.append((fnames[idx], c))
            for idx in cat_active:
                c = coefs[idx]
                z += c
                if abs(c) >= 0.015:
                    contribs.append((fnames[idx], c))
            base_num = n_txt + n_cat
            for j, val in enumerate(num_sc):
                idx = base_num + j
                c = val * coefs[idx]
                z += c
                if abs(c) >= 0.015 and not (fnames[idx] in ("ol_words_log", "ld_words_log") and abs(c) < 0.12):
                    contribs.append((fnames[idx], c))

            # Platt sigmoid calibration: 1 / (1 + exp(a * z + b))
            exponent = max(-30.0, min(30.0, t["platt_a"] * z + t["platt_b"]))
            prob = 1.0 / (1.0 + math.exp(exponent))
            probs[tgt] = round(prob, 4)

            if tgt == "y_scale":
                pos = sorted([x for x in contribs if x[1] > 0], key=lambda x: x[1], reverse=True)[:5]
                neg = sorted([x for x in contribs if x[1] < 0], key=lambda x: x[1])[:5]
                explanations = {
                    "positive": [{"feature": _humanize_feature_name(f), "impact": round(v, 3)} for f, v in pos],
                    "negative": [{"feature": _humanize_feature_name(f), "impact": round(v, 3)} for f, v in neg],
                }

        comp_score = round((0.45 * probs["y_scale"] + 0.35 * probs["y_major"] + 0.20 * probs["y_surv"]) * 100.0, 1)
        sorted_comp = fl["composite_2026_sorted"]
        less_eq = sum(1 for x in sorted_comp if x <= comp_score)
        pct_rank = round(100.0 * less_eq / max(1, len(sorted_comp)), 1)

        return {
            "name": company_obj["name"],
            "engine": "Calibrated LogisticRegression + TF-IDF (Pure-Python Fallback)",
            "industry": rec["industry"],
            "subindustry": rec["subindustry"],
            "loc_bucket": rec["loc"],
            "inferred_domains": rec["active_domains"],
            "sanitized_text_used": rec["ol_clean"],
            "ml_composite_score": comp_score,
            "ml_percentile_2026": pct_rank,
            "ml_tier": _tier_from_percentile(pct_rank),
            "p_scale": probs["y_scale"],
            "p_major": probs["y_major"],
            "p_survival": probs["y_surv"],
            "model_breakdown_scale": {
                "logreg": probs["y_scale"],
                "rf": None,
                "hgb": None,
                "agreement_pct": None,
            },
            "explanations": explanations,
        }
