"""
YC Startup Success Scoring Engine.

Computes an auditable, cohort-age-adjusted composite Success Score (0-100)
for each startup in the yc-oss dataset based on:
1. Status & Exit outcome (Public, Acquired, Active, Inactive)
2. Top Company / Growth stage distinction (top_company, stage)
3. Cohort-age-adjusted team scale & growth velocity (team_size, batch)
4. Active traction signals (isHiring, website, public demo videos)
5. Survival & longevity across cohorts (years since batch)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

CURRENT_YEAR = 2026

SEASON_OFFSET = {
    "Winter": 0.0,
    "Spring": 0.25,
    "Summer": 0.5,
    "Fall": 0.75,
}

BATCH_REGEX = re.compile(r"^(Winter|Spring|Summer|Fall)\s+(\d{4})$")


@dataclass
class ScoringWeights:
    """Customizable weights for the 5 pillars of the YC Success Score (normalized to 100)."""

    status_exit: float = 32.0
    top_and_stage: float = 26.0
    team_growth: float = 22.0
    traction_hiring: float = 10.0
    longevity_survival: float = 10.0

    def normalized(self) -> "ScoringWeights":
        total = (
            self.status_exit
            + self.top_and_stage
            + self.team_growth
            + self.traction_hiring
            + self.longevity_survival
        )
        if total <= 0:
            return ScoringWeights()
        scale = 100.0 / total
        return ScoringWeights(
            status_exit=self.status_exit * scale,
            top_and_stage=self.top_and_stage * scale,
            team_growth=self.team_growth * scale,
            traction_hiring=self.traction_hiring * scale,
            longevity_survival=self.longevity_survival * scale,
        )

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ScoringWeights":
        if not data:
            return cls()
        return cls(
            status_exit=float(data.get("status_exit", 32.0)),
            top_and_stage=float(data.get("top_and_stage", 26.0)),
            team_growth=float(data.get("team_growth", 22.0)),
            traction_hiring=float(data.get("traction_hiring", 10.0)),
            longevity_survival=float(data.get("longevity_survival", 10.0)),
        )


def parse_batch_year(batch_str: Optional[str]) -> Tuple[Optional[int], Optional[str], float]:
    """
    Parse a YC batch string like 'Winter 2024' into (year, season, fractional_year).
    Returns (None, None, CURRENT_YEAR) if unspecified.
    """
    if not batch_str or not isinstance(batch_str, str):
        return None, None, float(CURRENT_YEAR)
    match = BATCH_REGEX.match(batch_str.strip())
    if not match:
        return None, None, float(CURRENT_YEAR)
    season, year_s = match.group(1), match.group(2)
    year = int(year_s)
    frac = year + SEASON_OFFSET.get(season, 0.0)
    return year, season, frac


def compute_company_score(
    company: Dict[str, Any],
    weights: Optional[ScoringWeights] = None,
    reference_year: float = 2026.75,
) -> Dict[str, Any]:
    """
    Compute the composite YC Success Score (0 to 100) and breakdown for a single startup.
    Returns a dictionary of computed metrics and score components.
    """
    w = (weights or ScoringWeights()).normalized()

    status = (company.get("status") or "Active").strip()
    top_company = bool(company.get("top_company"))
    stage = (company.get("stage") or "").strip()
    is_hiring = bool(company.get("isHiring"))
    raw_team_size = company.get("team_size")
    team_size = int(raw_team_size) if isinstance(raw_team_size, (int, float)) and raw_team_size and raw_team_size > 0 else 0
    former_names = company.get("former_names") or []
    has_pivoted = len(former_names) > 0

    batch_year, batch_season, batch_frac = parse_batch_year(company.get("batch"))
    age_years = max(0.5, reference_year - batch_frac) if batch_year else 2.0

    # 1. Status & Exit Score (0.0 to 1.0)
    if status == "Public":
        status_norm = 1.0
    elif status == "Acquired":
        status_norm = 0.85
    elif status == "Active":
        status_norm = 0.50
    else:  # Inactive
        status_norm = 0.0

    # 2. Top Company & Growth Stage Score (0.0 to 1.0)
    if top_company:
        top_norm = 1.0
    elif stage == "Growth":
        top_norm = 0.55
    elif status in ("Public", "Acquired"):
        top_norm = 0.45
    else:
        top_norm = 0.0

    # 3. Team Scale & Age-Adjusted Velocity Score (0.0 to 1.0)
    # Log scale of absolute headcount (up to ~1000+ employees) + hires per year velocity
    if team_size > 0 and status != "Inactive":
        scale_factor = min(1.0, math.log2(1.0 + team_size) / 10.0)  # 1023 employees -> 1.0
        hires_per_year = team_size / max(1.0, age_years)
        velocity_factor = min(1.0, math.log2(1.0 + hires_per_year) / 6.5)  # ~90 hires/yr -> 1.0
        team_norm = 0.55 * scale_factor + 0.45 * velocity_factor
    elif team_size > 0 and status == "Inactive":
        team_norm = min(0.25, math.log2(1.0 + team_size) / 20.0)
    else:
        team_norm = 0.0

    # 4. Active Traction Signals (0.0 to 1.0)
    traction_norm = 0.0
    if status != "Inactive":
        if is_hiring:
            traction_norm += 0.75
        if company.get("demo_day_video_public") or company.get("app_video_public"):
            traction_norm += 0.15
        if company.get("website"):
            traction_norm += 0.10
        traction_norm = min(1.0, traction_norm)

    # 5. Longevity & Resilience (0.0 to 1.0)
    if status in ("Public", "Acquired"):
        longevity_norm = min(1.0, 0.65 + 0.035 * min(10.0, age_years))
    elif status == "Active":
        # Surviving actively for 8+ years or thriving in early years
        longevity_norm = min(1.0, age_years / 10.0)
    else:
        longevity_norm = 0.0

    status_pts = round(status_norm * w.status_exit, 2)
    top_pts = round(top_norm * w.top_and_stage, 2)
    team_pts = round(team_norm * w.team_growth, 2)
    traction_pts = round(traction_norm * w.traction_hiring, 2)
    longevity_pts = round(longevity_norm * w.longevity_survival, 2)

    raw_total = status_pts + top_pts + team_pts + traction_pts + longevity_pts
    # Cap inactive companies that did not exit
    if status == "Inactive" and not top_company:
        raw_total = min(raw_total, 12.0)

    total_score = round(min(100.0, max(0.0, raw_total)), 1)

    # Success tier label
    if total_score >= 78 or top_company or status == "Public":
        tier = "Licorne / Champion YC"
    elif total_score >= 55 or status == "Acquired" or stage == "Growth":
        tier = "Scale-up / Sortie Réussie"
    elif total_score >= 34:
        tier = "Traction Active"
    elif status == "Inactive":
        tier = "Inactif"
    else:
        tier = "Early Stage"

    return {
        "success_score": total_score,
        "success_tier": tier,
        "batch_year": batch_year,
        "batch_season": batch_season,
        "age_years": round(age_years, 2),
        "hires_per_year": round(team_size / max(1.0, age_years), 2) if team_size > 0 else 0.0,
        "has_pivoted": has_pivoted,
        "pivot_count": len(former_names),
        "score_breakdown": {
            "status_exit": status_pts,
            "top_and_stage": top_pts,
            "team_growth": team_pts,
            "traction_hiring": traction_pts,
            "longevity_survival": longevity_pts,
        },
    }
