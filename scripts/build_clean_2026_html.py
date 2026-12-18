#!/usr/bin/env python3
"""
Builds a standalone, minimalist light-mode HTML explorer (`yc_2026_explorer.html`)
for all 855 Y Combinator 2026 startups ranked by ML predicted success probability.

Features:
- Clean, airy light editorial aesthetic
- Exactly ONE Y Combinator logo in the entire page
- Left master list of the 855 startups from 2026 sorted by predicted success
- Right detail view with full company summary, calibrated success probabilities,
  3-model consensus, local explainability factors, and live 2026 signals
- 100% self-contained (works directly via file:// with no server required)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_PATH = ROOT_DIR / "data" / "ml_2026_artifacts.json"
ALL_DATA_PATH = ROOT_DIR / "data" / "all.json"
OUTPUT_HTML_PATH = ROOT_DIR / "yc_2026_explorer.html"
DOCS_HTML_PATH = ROOT_DIR / "docs" / "index.html"


def build_compact_dataset() -> Dict[str, Any]:
    with open(ARTIFACTS_PATH, "r", encoding="utf-8") as f:
        artifacts = json.load(f)
    with open(ALL_DATA_PATH, "r", encoding="utf-8") as f:
        raw_by_id = {c["id"]: c for c in json.load(f)}

    companies: List[Dict[str, Any]] = []
    for item in artifacts["predictions_2026"]:
        raw = raw_by_id.get(item["id"], {})
        companies.append(
            {
                "rank": item["rank_2026"],
                "name": item["name"],
                "batch": item["batch"],
                "industry": item["industry"],
                "subindustry": item["subindustry"],
                "loc": item["all_locations"] or item["loc_bucket"],
                "loc_bucket": item["loc_bucket"],
                "regions": item.get("regions") or [],
                "tags": item.get("tags") or [],
                "domains": item.get("inferred_domains") or [],
                "one_liner": item.get("one_liner") or "",
                "long_description": (raw.get("long_description") or item.get("long_description") or "").strip(),
                "former_names": raw.get("former_names") or [],
                "website": item.get("website") or "",
                "url": item.get("url") or "",
                "score": item["ml_composite_score"],
                "pct": item["ml_percentile_2026"],
                "tier": item["ml_tier"],
                "p_scale": round(item["p_scale"] * 100.0, 1),
                "p_major": round(item["p_major"] * 100.0, 1),
                "p_surv": round(item["p_survival"] * 100.0, 1),
                "models": {
                    "lr": round(item["model_breakdown_scale"]["logreg"] * 100.0, 1),
                    "rf": round(item["model_breakdown_scale"]["rf"] * 100.0, 1),
                    "hgb": round(item["model_breakdown_scale"]["hgb"] * 100.0, 1),
                    "agree": item["model_breakdown_scale"]["agreement_pct"],
                },
                "pos": item["explanations"]["positive"][:4],
                "neg": item["explanations"]["negative"][:3],
                "live": {
                    "team": item["live_2026_signals"]["team_size"],
                    "team_pct": item["live_2026_signals"]["team_percentile_2026"],
                    "hiring": item["live_2026_signals"]["isHiring"],
                    "status": item["live_2026_signals"]["status"],
                    "stage": item["live_2026_signals"]["stage"],
                    "breakout": item["live_2026_signals"]["early_breakout"],
                },
            }
        )

    bt_latest = artifacts["validation_report"][-1]
    ens_scale = bt_latest["targets"]["y_scale"]["models"]["Ensemble Calibré (LR + RF + HGB)"]
    ens_surv = bt_latest["targets"]["y_surv"]["models"]["Ensemble Calibré (LR + RF + HGB)"]

    return {
        "meta": {
            "total": len(companies),
            "mean_score": artifacts["summary_2026"]["mean_ml_score"],
            "mean_scale": artifacts["summary_2026"]["mean_p_scale"],
            "mean_major": artifacts["summary_2026"]["mean_p_major"],
            "mean_surv": artifacts["summary_2026"]["mean_p_survival"],
            "backtest_auc_scale": ens_scale["roc_auc"],
            "backtest_lift_scale": ens_scale["top10_lift"],
            "backtest_auc_surv": ens_surv["roc_auc"],
        },
        "companies": companies,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>YC 2026 — Classement par Probabilité de Réussite</title>
  <style>
    :root {
      --bg: #ffffff;
      --bg-sidebar: #fafaf9;
      --bg-subtle: #f5f5f4;
      --bg-hover: #f0efec;
      --border: #e7e5e4;
      --border-soft: #f0eeeb;
      --ink: #18181b;
      --ink-secondary: #52525b;
      --ink-muted: #8a8a93;
      --yc-orange: #ff6600;
      --yc-orange-soft: #fff4ed;
      --green: #15803d;
      --green-bg: #f0fdf4;
      --green-border: #dcfce7;
      --blue: #1d4ed8;
      --blue-bg: #eff6ff;
      --red: #b91c1c;
      --red-bg: #fef2f2;
      --red-border: #fee2e2;
      --radius: 10px;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    html, body {
      height: 100%;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      -webkit-font-smoothing: antialiased;
      line-height: 1.55;
    }

    .app {
      display: grid;
      grid-template-columns: 390px 1fr;
      height: 100vh;
      overflow: hidden;
    }

    /* ================= LEFT SIDEBAR ================= */
    .sidebar {
      background: var(--bg-sidebar);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      height: 100vh;
      overflow: hidden;
    }

    .sidebar-header {
      padding: 20px 20px 14px;
      border-bottom: 1px solid var(--border);
      background: var(--bg-sidebar);
    }

    .brand-row {
      display: flex;
      align-items: center;
      gap: 11px;
      margin-bottom: 14px;
    }

    /* Unique Y Combinator Logo (rendered once in the entire page) */
    .yc-mark {
      width: 30px;
      height: 30px;
      border-radius: 6px;
      background: var(--yc-orange);
      color: #ffffff;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-weight: 800;
      font-size: 17px;
      letter-spacing: -0.02em;
      flex-shrink: 0;
      user-select: none;
    }

    .brand-title {
      font-size: 15px;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--ink);
      line-height: 1.2;
    }

    .brand-sub {
      font-size: 12px;
      color: var(--ink-muted);
      margin-top: 1px;
    }

    .search-box {
      position: relative;
      margin-bottom: 10px;
    }

    .search-box input {
      width: 100%;
      padding: 9px 12px 9px 34px;
      font-size: 13px;
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--ink);
      outline: none;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }

    .search-box input:focus {
      border-color: var(--yc-orange);
      box-shadow: 0 0 0 3px rgba(255, 102, 0, 0.10);
    }

    .search-icon {
      position: absolute;
      left: 11px;
      top: 50%;
      transform: translateY(-50%);
      color: var(--ink-muted);
      font-size: 13px;
      pointer-events: none;
    }

    .filter-row {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      align-items: center;
    }

    .pill-btn {
      border: 1px solid var(--border);
      background: #ffffff;
      color: var(--ink-secondary);
      font-size: 11.5px;
      font-weight: 500;
      padding: 4px 9px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 0.12s ease;
    }

    .pill-btn:hover {
      border-color: #d4d4d8;
      color: var(--ink);
    }

    .pill-btn.active {
      background: var(--ink);
      color: #ffffff;
      border-color: var(--ink);
    }

    .list-meta {
      padding: 8px 20px;
      font-size: 11.5px;
      color: var(--ink-muted);
      display: flex;
      justify-content: space-between;
      border-bottom: 1px solid var(--border-soft);
      background: var(--bg-sidebar);
    }

    .company-list {
      flex: 1;
      overflow-y: auto;
      padding: 6px 10px 24px;
    }

    .company-item {
      width: 100%;
      text-align: left;
      background: transparent;
      border: 1px solid transparent;
      border-radius: 8px;
      padding: 10px 12px;
      margin-bottom: 2px;
      cursor: pointer;
      display: grid;
      grid-template-columns: 38px 1fr auto;
      gap: 10px;
      align-items: center;
      transition: background 0.1s ease, border-color 0.1s ease;
      font-family: inherit;
    }

    .company-item:hover {
      background: var(--bg-hover);
    }

    .company-item.active {
      background: #ffffff;
      border-color: var(--border);
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }

    .item-rank {
      font-size: 12px;
      font-weight: 600;
      color: var(--ink-muted);
      font-variant-numeric: tabular-nums;
    }

    .company-item.active .item-rank {
      color: var(--yc-orange);
    }

    .item-main {
      min-width: 0;
    }

    .item-title-line {
      display: flex;
      align-items: baseline;
      gap: 6px;
    }

    .item-name {
      font-size: 13.5px;
      font-weight: 600;
      color: var(--ink);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .item-batch {
      font-size: 11px;
      color: var(--ink-muted);
      flex-shrink: 0;
    }

    .item-pitch {
      font-size: 12px;
      color: var(--ink-secondary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      margin-top: 1px;
    }

    .item-score {
      font-size: 12.5px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: var(--ink);
      background: var(--bg-subtle);
      padding: 3px 8px;
      border-radius: 6px;
    }

    .company-item.active .item-score {
      background: var(--yc-orange-soft);
      color: var(--yc-orange);
    }

    .empty-state {
      padding: 36px 20px;
      text-align: center;
      color: var(--ink-muted);
      font-size: 13px;
    }

    /* ================= RIGHT DETAIL PANE ================= */
    .detail-pane {
      height: 100vh;
      overflow-y: auto;
      background: var(--bg);
      padding: 40px 56px 72px;
    }

    .detail-inner {
      max-width: 780px;
      margin: 0 auto;
    }

    .detail-top-meta {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 12px;
    }

    .rank-pill {
      font-size: 12px;
      font-weight: 600;
      color: var(--yc-orange);
      background: var(--yc-orange-soft);
      padding: 4px 10px;
      border-radius: 999px;
      font-variant-numeric: tabular-nums;
    }

    .tier-label {
      font-size: 12px;
      font-weight: 500;
      color: var(--ink-secondary);
    }

    .detail-name-row {
      display: flex;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
    }

    .ext-links {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .ext-link {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 13px;
      font-weight: 600;
      text-decoration: none;
      padding: 6px 13px;
      border-radius: 8px;
      transition: all 0.14s ease;
      line-height: 1.2;
    }

    .ext-link-primary {
      background: var(--ink);
      color: #ffffff;
      border: 1px solid var(--ink);
    }

    .ext-link-primary:hover {
      background: var(--yc-orange);
      border-color: var(--yc-orange);
      color: #ffffff;
    }

    .ext-link-secondary {
      background: var(--yc-orange-soft);
      color: #c2410c;
      border: 1px solid #fed7aa;
    }

    .ext-link-secondary:hover {
      background: #ffedd5;
      border-color: var(--yc-orange);
      color: #9a3412;
    }

    .detail-name {
      font-size: 32px;
      font-weight: 750;
      letter-spacing: -0.03em;
      color: var(--ink);
      line-height: 1.15;
    }

    .detail-oneliner {
      font-size: 17px;
      color: var(--ink-secondary);
      margin-top: 8px;
      font-weight: 450;
      line-height: 1.45;
    }

    .facts-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 8px 18px;
      margin-top: 16px;
      padding-bottom: 24px;
      border-bottom: 1px solid var(--border);
      font-size: 13px;
      color: var(--ink-secondary);
    }

    .fact-item strong {
      color: var(--ink);
      font-weight: 600;
    }

    /* Metrics Section */
    .section-block {
      margin-top: 28px;
    }

    .section-label {
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
      margin-bottom: 14px;
    }

    .score-hero-grid {
      display: grid;
      grid-template-columns: 200px 1fr;
      gap: 20px;
      align-items: stretch;
    }

    .composite-box {
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px;
      background: var(--bg-sidebar);
      display: flex;
      flex-direction: column;
      justify-content: center;
    }

    .composite-num {
      font-size: 40px;
      font-weight: 800;
      letter-spacing: -0.04em;
      color: var(--ink);
      line-height: 1;
      font-variant-numeric: tabular-nums;
    }

    .composite-num span {
      font-size: 16px;
      font-weight: 500;
      color: var(--ink-muted);
    }

    .composite-caption {
      font-size: 12.5px;
      color: var(--ink-secondary);
      margin-top: 8px;
    }

    .composite-pct {
      font-size: 12px;
      font-weight: 600;
      color: var(--yc-orange);
      margin-top: 6px;
    }

    .probs-card {
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px 22px;
      background: #ffffff;
      display: flex;
      flex-direction: column;
      justify-content: center;
      gap: 14px;
    }

    .prob-item-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 5px;
    }

    .prob-title {
      font-size: 13px;
      font-weight: 600;
      color: var(--ink);
    }

    .prob-desc {
      font-size: 11.5px;
      color: var(--ink-muted);
      margin-left: 6px;
      font-weight: 400;
    }

    .prob-val {
      font-size: 14px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: var(--ink);
    }

    .bar-track {
      height: 7px;
      background: var(--bg-subtle);
      border-radius: 999px;
      overflow: hidden;
    }

    .bar-fill {
      height: 100%;
      border-radius: 999px;
      transition: width 0.25s ease;
    }

    .fill-scale { background: var(--yc-orange); }
    .fill-major { background: #16a34a; }
    .fill-surv { background: #2563eb; }

    /* Model consensus strip */
    .consensus-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-top: 12px;
    }

    .mini-metric {
      border: 1px solid var(--border-soft);
      background: var(--bg-sidebar);
      border-radius: 8px;
      padding: 10px 12px;
    }

    .mini-metric-lbl {
      font-size: 11px;
      color: var(--ink-muted);
    }

    .mini-metric-val {
      font-size: 15px;
      font-weight: 700;
      color: var(--ink);
      font-variant-numeric: tabular-nums;
      margin-top: 2px;
    }

    /* Explainability */
    .explain-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
    }

    .explain-col {
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 16px;
      background: #ffffff;
    }

    .explain-col-title {
      font-size: 12px;
      font-weight: 600;
      margin-bottom: 10px;
    }

    .title-pos { color: var(--green); }
    .title-neg { color: var(--red); }

    .factor-list {
      list-style: none;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .factor-chip {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      font-size: 12.5px;
      padding: 5px 9px;
      border-radius: 6px;
    }

    .chip-pos {
      background: var(--green-bg);
      border: 1px solid var(--green-border);
      color: #14532d;
    }

    .chip-neg {
      background: var(--red-bg);
      border: 1px solid var(--red-border);
      color: #7f1d1d;
    }

    .factor-val {
      font-size: 11.5px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      flex-shrink: 0;
    }

    /* Summary Prose */
    .summary-prose {
      font-size: 14.5px;
      color: #27272a;
      line-height: 1.7;
    }

    .summary-prose p + p {
      margin-top: 12px;
    }

    .tags-wrap {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 16px;
    }

    .tag-chip {
      font-size: 12px;
      color: var(--ink-secondary);
      background: var(--bg-subtle);
      border: 1px solid var(--border-soft);
      padding: 3px 10px;
      border-radius: 999px;
    }

    .live-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 22px;
      padding: 14px 16px;
      border-radius: var(--radius);
      background: var(--bg-sidebar);
      border: 1px solid var(--border);
      font-size: 13px;
      color: var(--ink-secondary);
    }

    .live-strip strong {
      color: var(--ink);
    }

    .hiring-dot {
      display: inline-block;
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #16a34a;
      margin-right: 5px;
      vertical-align: middle;
    }

    .footnote {
      margin-top: 34px;
      padding-top: 16px;
      border-top: 1px solid var(--border-soft);
      font-size: 12px;
      color: var(--ink-muted);
    }

    /* Responsive */
    @media (max-width: 920px) {
      .app {
        grid-template-columns: 1fr;
        height: auto;
        overflow: visible;
      }
      .sidebar {
        height: 46vh;
        border-right: none;
        border-bottom: 1px solid var(--border);
      }
      .detail-pane {
        height: auto;
        padding: 24px 20px 48px;
      }
      .score-hero-grid, .explain-grid {
        grid-template-columns: 1fr;
      }
      .consensus-grid {
        grid-template-columns: repeat(2, 1fr);
      }
    }
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <div class="sidebar-header">
        <div class="brand-row">
          <div class="yc-mark" aria-label="Y Combinator">Y</div>
          <div>
            <div class="brand-title">Cohortes 2026 — Prédictions ML</div>
            <div class="brand-sub" id="sidebar-subtitle">855 sociétés classées par réussite probable</div>
          </div>
        </div>

        <div class="search-box">
          <span class="search-icon">⌕</span>
          <input type="text" id="search-input" placeholder="Rechercher une société, secteur, ville..." autocomplete="off" />
        </div>

        <div class="filter-row" id="filter-pills">
          <button class="pill-btn active" data-filter="all">Toutes</button>
          <button class="pill-btn" data-filter="top10">Top 10%</button>
          <button class="pill-btn" data-filter="france">France</button>
          <button class="pill-btn" data-filter="europe">Europe</button>
          <button class="pill-btn" data-filter="hiring">Recrute</button>
        </div>
      </div>

      <div class="list-meta">
        <span id="visible-count">855 sociétés</span>
        <span>Score ML /100</span>
      </div>

      <div class="company-list" id="company-list" role="listbox" aria-label="Liste des sociétés YC 2026"></div>
    </aside>

    <main class="detail-pane" id="detail-pane">
      <div class="detail-inner" id="detail-content"></div>
    </main>
  </div>

  <script>
    const DATA = __EMBEDDED_DATA__;
    const COMPANIES = DATA.companies;
    const META = DATA.meta;

    let currentFilter = "all";
    let currentQuery = "";
    let filteredList = [...COMPANIES];
    let selectedRank = COMPANIES.length ? COMPANIES[0].rank : null;

    const listEl = document.getElementById("company-list");
    const detailEl = document.getElementById("detail-content");
    const detailPane = document.getElementById("detail-pane");
    const countEl = document.getElementById("visible-count");
    const searchEl = document.getElementById("search-input");

    function shortBatch(batch) {
      if (!batch) return "";
      return batch
        .replace("Winter ", "W")
        .replace("Spring ", "Sp")
        .replace("Summer ", "S")
        .replace("Fall ", "F")
        .replace("2026", "26");
    }

    function escapeHtml(str) {
      return String(str || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function applyFilters() {
      const q = currentQuery.trim().toLowerCase();
      filteredList = COMPANIES.filter((c) => {
        if (currentFilter === "top10" && c.pct < 90.0) return false;
        if (currentFilter === "france") {
          const loc = c.loc.toLowerCase();
          if (!loc.includes("france") && !loc.includes("paris")) return false;
        }
        if (currentFilter === "europe") {
          const regs = c.regions.join(" ").toLowerCase();
          if (c.loc_bucket !== "Europe" && !regs.includes("europe")) return false;
        }
        if (currentFilter === "hiring" && !c.live.hiring) return false;

        if (q) {
          const hay = [
            c.name,
            c.one_liner,
            c.subindustry,
            c.batch,
            c.loc,
            c.tags.join(" "),
            c.domains.join(" "),
          ]
            .join(" ")
            .toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      countEl.textContent =
        filteredList.length === 1
          ? "1 société"
          : `${filteredList.length} sociétés`;

      if (filteredList.length && !filteredList.some((c) => c.rank === selectedRank)) {
        selectedRank = filteredList[0].rank;
      }

      renderList();
      const activeCompany = filteredList.find((c) => c.rank === selectedRank) || null;
      renderDetail(activeCompany);
    }

    function renderList() {
      if (!filteredList.length) {
        listEl.innerHTML = `<div class="empty-state">Aucune société 2026 ne correspond à ce filtre.</div>`;
        return;
      }

      const frag = document.createDocumentFragment();
      filteredList.forEach((c) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "company-item" + (c.rank === selectedRank ? " active" : "");
        btn.dataset.rank = String(c.rank);
        btn.setAttribute("role", "option");
        btn.setAttribute("aria-selected", c.rank === selectedRank ? "true" : "false");
        btn.innerHTML = `
          <span class="item-rank">#${c.rank}</span>
          <span class="item-main">
            <span class="item-title-line">
              <span class="item-name">${escapeHtml(c.name)}</span>
              <span class="item-batch">${escapeHtml(shortBatch(c.batch))}</span>
            </span>
            <span class="item-pitch">${escapeHtml(c.one_liner)}</span>
          </span>
          <span class="item-score">${c.score.toFixed(1)}</span>
        `;
        btn.addEventListener("click", () => selectCompany(c.rank));
        frag.appendChild(btn);
      });

      listEl.innerHTML = "";
      listEl.appendChild(frag);
    }

    function selectCompany(rank) {
      selectedRank = rank;
      const prev = listEl.querySelector(".company-item.active");
      if (prev) {
        prev.classList.remove("active");
        prev.setAttribute("aria-selected", "false");
      }
      const next = listEl.querySelector(`.company-item[data-rank="${rank}"]`);
      if (next) {
        next.classList.add("active");
        next.setAttribute("aria-selected", "true");
        next.scrollIntoView({ block: "nearest" });
      }
      const company = filteredList.find((c) => c.rank === rank);
      renderDetail(company || null);
      detailPane.scrollTo({ top: 0, behavior: "instant" });
    }

    function formatDescription(text) {
      const cleaned = (text || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim();
      if (!cleaned) {
        return `<p style="color:var(--ink-muted);">Aucune description détaillée publiée dans l'annuaire pour le moment.</p>`;
      }
      const paras = cleaned
        .split(/\n{2,}|\n/)
        .map((p) => p.trim())
        .filter(Boolean);
      return paras.map((p) => `<p>${escapeHtml(p)}</p>`).join("");
    }

    function renderDetail(c) {
      if (!c) {
        detailEl.innerHTML = `<div class="empty-state">Sélectionnez une société dans la liste à gauche.</div>`;
        return;
      }

      const topPct = Math.max(0.1, 100 - c.pct + 0.1).toFixed(1);
      const allTags = [...new Set([...c.tags, ...c.domains])].slice(0, 8);

      const posHtml = c.pos.length
        ? c.pos
            .map(
              (e) =>
                `<li class="factor-chip chip-pos"><span>${escapeHtml(e.feature)}</span><span class="factor-val">+${Number(e.impact).toFixed(2)}</span></li>`
            )
            .join("")
        : `<li class="factor-chip chip-pos"><span>Profil équilibré</span></li>`;

      const negHtml = c.neg.length
        ? c.neg
            .map(
              (e) =>
                `<li class="factor-chip chip-neg"><span>${escapeHtml(e.feature)}</span><span class="factor-val">${Number(e.impact).toFixed(2)}</span></li>`
            )
            .join("")
        : `<li class="factor-chip chip-pos"><span>Aucun frein majeur détecté</span></li>`;

      const formerNote = c.former_names.length
        ? `<div class="fact-item">Ancien(s) nom(s) : <strong>${escapeHtml(c.former_names.slice(0, 3).join(", "))}</strong></div>`
        : "";

      detailEl.innerHTML = `
        <div class="detail-top-meta">
          <span class="rank-pill">#${c.rank} sur ${META.total}</span>
          <span class="tier-label">${escapeHtml(c.tier)}</span>
        </div>

        <div class="detail-name-row">
          <h1 class="detail-name">${escapeHtml(c.name)}</h1>
          <div class="ext-links">
            ${c.website ? `<a class="ext-link ext-link-primary" href="${escapeHtml(c.website)}" target="_blank" rel="noopener">Site web ↗</a>` : ""}
            ${c.url ? `<a class="ext-link ext-link-secondary" href="${escapeHtml(c.url)}" target="_blank" rel="noopener">Fiche annuaire ↗</a>` : ""}
          </div>
        </div>
        <p class="detail-oneliner">${escapeHtml(c.one_liner)}</p>

        <div class="facts-strip">
          <div class="fact-item">Promotion : <strong>${escapeHtml(c.batch)}</strong></div>
          <div class="fact-item">Secteur : <strong>${escapeHtml(c.subindustry)}</strong></div>
          <div class="fact-item">Siège : <strong>${escapeHtml(c.loc)}</strong></div>
          ${formerNote}
        </div>

        <section class="section-block">
          <div class="section-label">Métriques de chances de réussite (horizon 5+ ans)</div>

          <div class="score-hero-grid">
            <div class="composite-box">
              <div class="composite-num">${c.score.toFixed(1)}<span> / 100</span></div>
              <div class="composite-caption">Score ML Composite<br/>Moyenne 2026 : ${META.mean_score}/100</div>
              <div class="composite-pct">Top ${topPct}% de la cohorte 2026</div>
            </div>

            <div class="probs-card">
              <div>
                <div class="prob-item-head">
                  <span class="prob-title">Scale-up / Licorne / IPO <span class="prob-desc">(moy. 2026 : ${META.mean_scale}%)</span></span>
                  <span class="prob-val">${c.p_scale.toFixed(1)}%</span>
                </div>
                <div class="bar-track"><div class="bar-fill fill-scale" style="width:${Math.min(100, c.p_scale)}%"></div></div>
              </div>

              <div>
                <div class="prob-item-head">
                  <span class="prob-title">Réussite Majeure — Exit ou Growth <span class="prob-desc">(moy. 2026 : ${META.mean_major}%)</span></span>
                  <span class="prob-val">${c.p_major.toFixed(1)}%</span>
                </div>
                <div class="bar-track"><div class="bar-fill fill-major" style="width:${Math.min(100, c.p_major)}%"></div></div>
              </div>

              <div>
                <div class="prob-item-head">
                  <span class="prob-title">Survie Active ou Exit à 5+ ans <span class="prob-desc">(moy. 2026 : ${META.mean_surv}%)</span></span>
                  <span class="prob-val">${c.p_surv.toFixed(1)}%</span>
                </div>
                <div class="bar-track"><div class="bar-fill fill-surv" style="width:${Math.min(100, c.p_surv)}%"></div></div>
              </div>
            </div>
          </div>

          <div class="consensus-grid">
            <div class="mini-metric">
              <div class="mini-metric-lbl">Logistic Regression</div>
              <div class="mini-metric-val">${c.models.lr.toFixed(1)}%</div>
            </div>
            <div class="mini-metric">
              <div class="mini-metric-lbl">Random Forest</div>
              <div class="mini-metric-val">${c.models.rf.toFixed(1)}%</div>
            </div>
            <div class="mini-metric">
              <div class="mini-metric-lbl">HistGradientBoosting</div>
              <div class="mini-metric-val">${c.models.hgb.toFixed(1)}%</div>
            </div>
            <div class="mini-metric">
              <div class="mini-metric-lbl">Consensus des 3 modèles</div>
              <div class="mini-metric-val">${c.models.agree}%</div>
            </div>
          </div>
        </section>

        <section class="section-block">
          <div class="section-label">Pourquoi ce score ? (Explicabilité du modèle)</div>
          <div class="explain-grid">
            <div class="explain-col">
              <div class="explain-col-title title-pos">Facteurs favorables</div>
              <ul class="factor-list">${posHtml}</ul>
            </div>
            <div class="explain-col">
              <div class="explain-col-title title-neg">Points de vigilance</div>
              <ul class="factor-list">${negHtml}</ul>
            </div>
          </div>
        </section>

        <section class="section-block">
          <div class="section-label">Résumé de la société</div>
          <div class="summary-prose">${formatDescription(c.long_description)}</div>
          ${allTags.length ? `<div class="tags-wrap">${allTags.map((t) => `<span class="tag-chip">${escapeHtml(t)}</span>`).join("")}</div>` : ""}
        </section>

        <section class="section-block">
          <div class="section-label">Signaux observés en 2026 (séparés du modèle ex-ante)</div>
          <div class="live-strip">
            <div>Statut actuel : <strong>${escapeHtml(c.live.status)}</strong> (${escapeHtml(c.live.stage)})</div>
            <div>Équipe : <strong>${c.live.team || "N/A"} pers.</strong>${c.live.team ? ` (P${c.live.team_pct} en 2026)` : ""}</div>
            <div>Recrutement : ${c.live.hiring ? `<strong><span class="hiring-dot"></span>Recrute activement</strong>` : `<strong>Non affiché</strong>`}</div>
          </div>
        </section>

        <div class="footnote">
          Modèle ML calibré anti-fuite (LR + Random Forest + HistGradientBoosting) entraîné sur 3 197 startups matures (2005–2021). Backtest temporel 2022–2023 : ROC-AUC Scale-up ${META.backtest_auc_scale} (Lift Top 10% : ${META.backtest_lift_scale}×), ROC-AUC Survie ${META.backtest_auc_surv}. Astuce : utilisez les touches ↑ et ↓ pour naviguer dans la liste.
        </div>
      `;
    }

    // Event wiring
    searchEl.addEventListener("input", (e) => {
      currentQuery = e.target.value;
      applyFilters();
    });

    document.querySelectorAll("#filter-pills .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#filter-pills .pill-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentFilter = btn.dataset.filter;
        applyFilters();
      });
    });

    document.addEventListener("keydown", (e) => {
      if (document.activeElement === searchEl) return;
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      if (!filteredList.length) return;
      e.preventDefault();
      const idx = filteredList.findIndex((c) => c.rank === selectedRank);
      const nextIdx =
        e.key === "ArrowDown"
          ? Math.min(filteredList.length - 1, idx + 1)
          : Math.max(0, idx - 1);
      selectCompany(filteredList[nextIdx].rank);
    });

    applyFilters();
  </script>
</body>
</html>
"""


def main() -> None:
    dataset = build_compact_dataset()
    json_blob = json.dumps(dataset, ensure_ascii=False).replace("</script>", "<\\/script>")
    html = HTML_TEMPLATE.replace("__EMBEDDED_DATA__", json_blob)
    OUTPUT_HTML_PATH.write_text(html, encoding="utf-8")
    DOCS_HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_HTML_PATH.write_text(html, encoding="utf-8")
    size_kb = OUTPUT_HTML_PATH.stat().st_size / 1024.0
    print(
        f"✅ Pages HTML autonomes générées : {OUTPUT_HTML_PATH} et {DOCS_HTML_PATH} "
        f"({size_kb:.1f} KB, {len(dataset['companies'])} startups 2026)"
    )


if __name__ == "__main__":
    main()
