#!/usr/bin/env python3
"""
Train, temporally backtest, and export the YC 2026 Startup Success ML Models.

Run with the project's virtual environment containing scikit-learn:
    .venv/bin/python scripts/train_ml_2026.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yc_generator.ml_predictor import (
    DEFAULT_ARTIFACTS_PATH,
    DEFAULT_DATA_PATH,
    DEFAULT_JOBLIB_PATH,
    train_and_export_ml_models,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement et évaluation du modèle ML de prédiction YC 2026")
    parser.add_argument("--top", type=int, default=15, help="Nombre de startups 2026 à afficher dans le Top")
    args = parser.parse_args()

    print("🚀 Entraînement du modèle ML anti-fuite (LogisticRegression + RandomForest + HistGradientBoosting)...")
    artifacts = train_and_export_ml_models(
        data_path=DEFAULT_DATA_PATH,
        artifacts_path=DEFAULT_ARTIFACTS_PATH,
        joblib_path=DEFAULT_JOBLIB_PATH,
    )

    arch = artifacts["model_architecture"]
    print(f"\n✅ Modèle entraîné sur {arch['training_count']} startups matures ({arch['training_window']})")
    print(f"   Prédictions générées pour {arch['target_cohort_count']} startups de {arch['target_cohort']}")
    print(f"   Artefacts sauvegardés : {DEFAULT_ARTIFACTS_PATH} et {DEFAULT_JOBLIB_PATH}")

    print("\n" + "=" * 86)
    print("VALIDATION TEMPORELLE STRICTE (OUT-OF-TIME BACKTESTS SANS FUITE DE DONNÉES)")
    print("=" * 86)
    for sp in artifacts["validation_report"]:
        print(f"\n▸ {sp['label']} (Train={sp['train_count']} | Test={sp['val_count']})")
        for tgt_key, tgt_data in sp["targets"].items():
            print(f"  [{tgt_data['label']}]")
            for m_name, m in tgt_data["models"].items():
                print(
                    f"    • {m_name:34s} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
                    f"Brier={m['brier_score']:.4f} | Top10%={m['top10_precision']*100:4.1f}% (Lift {m['top10_lift']:.2f}x)"
                )

    print("\n" + "=" * 86)
    print(f"TOP {args.top} STARTUPS YC 2026 PRÉDITES PAR LE MODÈLE ML (EX-ANTE 100% SANS FUITE)")
    print("=" * 86)
    for item in artifacts["predictions_2026"][: args.top]:
        pos_reasons = ", ".join(x["feature"] for x in item["explanations"]["positive"][:2])
        live = item["live_2026_signals"]
        print(
            f"{item['rank_2026']:2d}. {item['name']} ({item['batch']}) — Score ML: {item['ml_composite_score']}/100 "
            f"[P(Scale)={item['p_scale']*100:.1f}% | P(Major)={item['p_major']*100:.1f}% | P(Surv)={item['p_survival']*100:.1f}%]\n"
            f"    Secteur: {item['subindustry']} | HQ: {item['all_locations']} | Live 2026: {live['team_size']} pers.{' 🔥 Recrute' if live['isHiring'] else ''}\n"
            f"    Pitch : {item['one_liner']}\n"
            f"    Moteurs ML : {pos_reasons}"
        )

    fr_2026 = [
        x
        for x in artifacts["predictions_2026"]
        if "france" in x["all_locations"].lower() or "paris" in x["all_locations"].lower()
    ]
    if fr_2026:
        print("\n" + "=" * 86)
        print(f"FOCUS FRANCE / PARIS — {len(fr_2026)} STARTUPS YC 2026 PRÉDITES")
        print("=" * 86)
        for item in fr_2026[:10]:
            print(
                f"#{item['rank_2026']:3d}/855 | {item['name']} ({item['batch']}) — Score ML: {item['ml_composite_score']}/100 "
                f"(Top {100.0 - item['ml_percentile_2026']:.1f}%) | P(Scale)={item['p_scale']*100:.1f}% | {item['one_liner']}"
            )


if __name__ == "__main__":
    main()
