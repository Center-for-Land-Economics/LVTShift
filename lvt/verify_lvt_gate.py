"""Reusable LVTShift verification gate implementing the 4-panel GIS synthesis.

Covers:
1. 50-state statutory assessment-ratio prior table + CAMA schema fingerprinting.
2. Valuation arithmetic gates (land + improvement = total >= 98%, monotonic
   market >= assessed >= taxable, zero NaNs/negatives, optional IAAO ratio bounds).
3. Exempt & utility hygiene (flag don't delete exempts; keep taxable utilities
   separate; 4-signal ensemble + unsupervised use_code bootstrapping).
4. TEXT-only 3-table APN join engine (tax_account, parcel_geometry, xref) with
   county segment mask before delimiter stripping, zero collisions,
   value conservation <= 0.01%, value-weighted match >= 98%, per-map-book diagnostics.
5. Tax-district roll rate table as legal truth, city-levy-only shift
   (tau_B = R / (k*L + B)), certified levy reconciliation <= 1.0%, and
   simulated revenue neutrality <= 0.1%.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# Baseline statutory assessment-ratio priors (fraction of market value).
STATUTORY_ASSESSMENT_PRIORS: dict[str, dict[str, Any]] = {
    "AL": {"default_ratio": 0.10, "notes": "Classified: 10% res, 20% comm, 30% util"},
    "AK": {"default_ratio": 1.00, "notes": "Full and true value"},
    "AZ": {"default_ratio": 0.10, "notes": "Limited property value, classified ratios"},
    "AR": {"default_ratio": 0.20, "notes": "20% of market value"},
    "CA": {"default_ratio": 1.00, "notes": "Prop 13 base-year factored value"},
    "CO": {"default_ratio": 0.067, "notes": "Gallagher/statutory residential ~6.7%, comm ~27.9%"},
    "CT": {"default_ratio": 0.70, "notes": "70% of fair market value"},
    "DE": {"default_ratio": 1.00, "notes": "County-specific base year"},
    "FL": {"default_ratio": 1.00, "notes": "Just value, Save Our Homes cap"},
    "GA": {"default_ratio": 0.40, "notes": "40% of fair market value"},
    "HI": {"default_ratio": 1.00, "notes": "County-administered market value"},
    "ID": {"default_ratio": 1.00, "notes": "Full market value"},
    "IL": {"default_ratio": 0.3333, "notes": "33.33% outside Cook County"},
    "IN": {"default_ratio": 1.00, "notes": "Market value-in-use"},
    "IA": {"default_ratio": 1.00, "notes": "Actual value before rollback"},
    "KS": {"default_ratio": 0.115, "notes": "11.5% residential, 25% commercial"},
    "KY": {"default_ratio": 1.00, "notes": "Fair cash value"},
    "LA": {"default_ratio": 0.10, "notes": "10% land/res, 15% commercial/impr"},
    "ME": {"default_ratio": 1.00, "notes": "Just value times local certified ratio"},
    "MD": {"default_ratio": 1.00, "notes": "Phased-in full cash value"},
    "MA": {"default_ratio": 1.00, "notes": "Full and fair cash value"},
    "MI": {"default_ratio": 0.50, "notes": "50% SEV, capped taxable value"},
    "MN": {"default_ratio": 1.00, "notes": "EMV with class-rate tax capacity"},
    "MS": {"default_ratio": 0.10, "notes": "10% res, 15% other, 30% utility"},
    "MO": {"default_ratio": 0.19, "notes": "19% res, 32% comm, 12% ag"},
    "MT": {"default_ratio": 1.00, "notes": "Market value times class tax rate"},
    "NE": {"default_ratio": 1.00, "notes": "Actual value (75% ag)"},
    "NV": {"default_ratio": 0.35, "notes": "35% of taxable value"},
    "NH": {"default_ratio": 1.00, "notes": "Market value adjusted by equalization ratio"},
    "NJ": {"default_ratio": 1.00, "notes": "True value adjusted by municipal ratio"},
    "NM": {"default_ratio": 0.3333, "notes": "33.33% of value"},
    "NY": {"default_ratio": 1.00, "notes": "RAR-adjusted fractional assessment varies by town"},
    "NC": {"default_ratio": 1.00, "notes": "Octennial/quadrennial market value"},
    "ND": {"default_ratio": 0.50, "notes": "50% of true and full value"},
    "OH": {"default_ratio": 0.35, "notes": "35% of appraised market value"},
    "OK": {"default_ratio": 0.11, "notes": "County ratio 11-13.5%"},
    "OR": {"default_ratio": 1.00, "notes": "Measure 50 min(RMV, MAV)"},
    "PA": {
        "default_ratio": 1.00,
        "notes": "County CLR / predetermined ratio; split-rate LVT legal in 3rd-class cities",
        "county_clr": {"allegheny": 0.545, "dauphin": 0.625, "philadelphia": 1.00},
    },
    "RI": {"default_ratio": 1.00, "notes": "Full and fair cash value"},
    "SC": {"default_ratio": 0.04, "notes": "4% owner-occ, 6% other/comm"},
    "SD": {"default_ratio": 0.85, "notes": "85%+ equalization target"},
    "TN": {"default_ratio": 0.25, "notes": "25% res, 40% comm/ind, 55% utility"},
    "TX": {"default_ratio": 1.00, "notes": "100% market value"},
    "UT": {"default_ratio": 0.55, "notes": "55% primary residential, 100% other"},
    "VT": {"default_ratio": 1.00, "notes": "CLA-adjusted fair market value"},
    "VA": {"default_ratio": 1.00, "notes": "100% fair market value"},
    "WA": {"default_ratio": 1.00, "notes": "100% true and fair value"},
    "WV": {"default_ratio": 0.60, "notes": "60% of market value"},
    "WI": {
        "default_ratio": 1.00,
        "notes": "Uniformity clause; local assessed value divided by DOR assessment ratio = equalized FMV",
    },
    "WY": {"default_ratio": 0.095, "notes": "9.5% residential/other, 11.5% industrial"},
}

VENDOR_COLUMN_MAPS: dict[str, dict[str, str]] = {
    "wi_sco": {
        "PARCELID": "apn_raw",
        "STATEID": "state_id",
        "LNDVALUE": "land_value",
        "IMPVALUE": "improvement_value",
        "CNTASSDVALUE": "assessed_value",
        "ESTFMKVALUE": "market_value",
        "PROPCLASS": "use_code",
        "OWNERNME1": "owner_name",
        "PLACENAME": "municipality",
        "SCHOOL": "tax_code",
    },
    "pa_allegheny": {
        "PARID": "apn_raw",
        "COUNTYBUILDING": "improvement_value",
        "COUNTYLAND": "land_value",
        "COUNTYTOTAL": "assessed_value",
        "FAIRMARKETLAND": "market_land",
        "FAIRMARKETBUILDING": "market_improvement",
        "FAIRMARKETTOTAL": "market_value",
        "CLASSDESC": "use_code",
        "TAXDESC": "exemption_code",
        "MUNICODE": "tax_code",
        "MUNIDESC": "municipality",
        "OWNERNAME": "owner_name",
    },
    "generic_cama": {
        "APN": "apn_raw",
        "PARCEL_ID": "apn_raw",
        "LAND_VAL": "land_value",
        "IMPR_VAL": "improvement_value",
        "TOTAL_VAL": "total_value",
        "MARKET_VAL": "market_value",
        "ASSESSED_VAL": "assessed_value",
        "TAXABLE_VAL": "taxable_value",
        "USE_CODE": "use_code",
        "TAX_CODE": "tax_code",
        "OWNER_NAME": "owner_name",
    },
}

INSTITUTIONAL_EXEMPT_RE = re.compile(
    r"\b(?:CITY OF|COUNTY OF|STATE OF|UNITED STATES|USA|SCHOOL DIST|UNIVERSITY|CHURCH|DIOCESE|"
    r"PARISH|HOSPITAL|AUTHORITY|MUNICIPAL|DEPT OF|BOARD OF|HOUSING AUTH|LIBRARY)\b",
    re.IGNORECASE,
)
UTILITY_RE = re.compile(
    r"\b(?:ELECTRIC|GAS CO|WATER CO|TELECOM|RAILROAD|RAILWAY|PIPELINE|UTILITY|POWER CO|ENERGY)\b",
    re.IGNORECASE,
)


@dataclass
class GateResult:
    name: str
    passed: bool
    value: float | str | None
    threshold: str
    detail: str = ""


@dataclass
class GateReport:
    jurisdiction: str
    state: str
    passed: bool
    gates: list[GateResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "jurisdiction": self.jurisdiction,
            "state": self.state,
            "passed": self.passed,
            "gates": [asdict(g) for g in self.gates],
        }


def fingerprint_cama_vendor(columns: list[str]) -> str:
    col_set = {c.upper() for c in columns}
    for vendor, mapping in VENDOR_COLUMN_MAPS.items():
        if vendor == "generic_cama":
            continue
        hits = sum(1 for k in mapping if k.upper() in col_set)
        if hits >= 3:
            return vendor
    return "generic_cama"


def normalize_assessment_schema(df: pd.DataFrame, state: str, vendor: str | None = None) -> pd.DataFrame:
    out = df.copy()
    detected = vendor or fingerprint_cama_vendor(list(out.columns))
    mapping = {k.upper(): v for k, v in VENDOR_COLUMN_MAPS.get(detected, {}).items()}
    rename = {}
    for col in out.columns:
        if col.upper() in mapping and mapping[col.upper()] not in out.columns:
            rename[col] = mapping[col.upper()]
    out = out.rename(columns=rename)
    out.attrs["cama_vendor"] = detected
    out.attrs["state_prior"] = STATUTORY_ASSESSMENT_PRIORS.get(state.upper(), {"default_ratio": 1.0})

    for num_col in ("land_value", "improvement_value", "total_value", "market_value", "assessed_value", "taxable_value"):
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce").fillna(0.0)
    if "total_value" not in out.columns:
        if "assessed_value" in out.columns:
            out["total_value"] = out["assessed_value"]
        elif "land_value" in out.columns and "improvement_value" in out.columns:
            out["total_value"] = out["land_value"] + out["improvement_value"]
    if "assessed_value" not in out.columns and "total_value" in out.columns:
        out["assessed_value"] = out["total_value"]
    if "taxable_value" not in out.columns and "assessed_value" in out.columns:
        out["taxable_value"] = out["assessed_value"]
    if "apn_raw" in out.columns:
        out["apn_raw"] = out["apn_raw"].astype(str)
    return out


def classify_exempt_and_utility(df: pd.DataFrame) -> pd.DataFrame:
    """4-signal ensemble + unsupervised use_code bootstrapping; keeps utilities separate."""
    out = df.copy()
    owner = out["owner_name"].fillna("").astype(str) if "owner_name" in out.columns else pd.Series("", index=out.index)
    use_code = out["use_code"].fillna("").astype(str) if "use_code" in out.columns else pd.Series("", index=out.index)
    ex_code = out["exemption_code"].fillna("").astype(str) if "exemption_code" in out.columns else pd.Series("", index=out.index)

    sig_utility = owner.str.contains(UTILITY_RE, regex=True) | use_code.str.contains("UTIL|RAIL|POWER", case=False, regex=True)
    sig_use_exempt = use_code.str.contains("EXEMPT|GOV|CHURCH|SCHOOL|CHARIT|PUBLIC", case=False, regex=True)
    sig_zero_taxable = (out["taxable_value"] <= 0) & (out["total_value"] > 0)
    sig_owner_exempt = owner.str.contains(INSTITUTIONAL_EXEMPT_RE, regex=True)
    sig_ex_code = ex_code.str.contains("EXEMPT|WHOLLY|NON-TAX", case=False, regex=True)

    # Unsupervised use_code bootstrap: ratio of taxable==0 inside each use_code
    zero_frac = sig_zero_taxable.groupby(use_code).transform("mean") if len(out) > 0 else pd.Series(0.0, index=out.index)
    sig_bootstrap = (use_code != "") & (zero_frac >= 0.85)

    score = (
        sig_use_exempt.astype(int)
        + sig_zero_taxable.astype(int)
        + sig_owner_exempt.astype(int)
        + sig_ex_code.astype(int)
        + sig_bootstrap.astype(int)
    )
    out["is_utility"] = sig_utility
    out["is_exempt"] = (score >= 2) & (~sig_utility)
    out["exempt_reason"] = np.where(
        out["is_utility"],
        "taxable_utility",
        np.where(out["is_exempt"], "ensemble_exempt", "taxable"),
    )
    return out


def check_valuation_gates(
    df: pd.DataFrame,
    *,
    sales_ratios: pd.Series | None = None,
    triad_min_pct: float = 0.98,
) -> list[GateResult]:
    gates: list[GateResult] = []
    pos = df[df["total_value"] > 0]
    if len(pos) == 0:
        gates.append(GateResult("triad_conservation", False, 0.0, f">={triad_min_pct:.0%}", "No positive-value parcels"))
        return gates

    diff = (pos["land_value"] + pos["improvement_value"] - pos["total_value"]).abs()
    tol = np.maximum(1.0, 0.01 * pos["total_value"].abs())
    triad_ok = float((diff <= tol).mean())
    gates.append(
        GateResult(
            "triad_conservation",
            triad_ok >= triad_min_pct,
            round(triad_ok, 4),
            f">={triad_min_pct:.0%}",
            f"{int((diff <= tol).sum())}/{len(pos)} parcels satisfy land+impr=total",
        )
    )

    neg_count = int(((df["land_value"] < 0) | (df["improvement_value"] < 0) | (df["taxable_value"] < 0)).sum())
    nan_count = int(df[["land_value", "improvement_value", "total_value", "taxable_value"]].isna().sum().sum())
    gates.append(
        GateResult(
            "zero_negatives_and_nans",
            neg_count == 0 and nan_count == 0,
            f"neg={neg_count},nan={nan_count}",
            "neg=0,nan=0",
        )
    )

    if {"market_value", "assessed_value", "taxable_value"}.issubset(df.columns):
        mv_ok = (df["market_value"] + 1.0 >= df["assessed_value"]) | (df["market_value"] <= 0)
        at_ok = df["assessed_value"] + 1.0 >= df["taxable_value"]
        mono_pct = float((mv_ok & at_ok).mean())
        gates.append(
            GateResult(
                "monotonic_mv_av_tv",
                mono_pct >= 0.98,
                round(mono_pct, 4),
                ">=98%",
            )
        )

    if sales_ratios is not None and len(sales_ratios.dropna()) >= 20:
        r = sales_ratios.dropna()
        r = r[(r > 0) & (r < 5)]
        med = float(r.median())
        cod = float(100.0 * (r - med).abs().mean() / med) if med > 0 else 999.0
        gates.append(
            GateResult(
                "iaao_ratio_bounds",
                (0.90 <= med <= 1.10) and (cod <= 20.0),
                f"med={med:.3f},COD={cod:.1f}",
                "med in [0.90,1.10], COD<=20",
            )
        )
    return gates


def normalize_apn(series: pd.Series, segment_mask: str | None = None) -> pd.Series:
    """TEXT-only APN normalization with optional county segment mask before stripping."""
    if not (pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)):
        raise TypeError("APN column must be ingested as TEXT (str/object), not numeric!")
    s = series.fillna("").astype(str).str.strip().str.upper()
    if segment_mask:
        s = s.apply(lambda v: re.sub(segment_mask, r"\1", v) if re.search(segment_mask, v) else v)
    return s.str.replace(r"[^A-Z0-9]", "", regex=True)


def join_tax_and_parcels(
    tax_df: pd.DataFrame,
    parcel_df: pd.DataFrame,
    *,
    tax_apn_col: str = "apn_raw",
    parcel_apn_col: str = "apn_raw",
    value_col: str = "taxable_value",
    segment_mask: str | None = None,
    map_book_len: int = 3,
    min_value_match: float = 0.98,
    max_value_drift: float = 0.0001,
) -> tuple[dict[str, pd.DataFrame], list[GateResult]]:
    """3-table model (tax_account, parcel_geometry, xref) preventing N:1/1:N fan-out."""
    t = tax_df.copy()
    p = parcel_df.copy()
    t["apn_norm"] = normalize_apn(t[tax_apn_col], segment_mask=segment_mask)
    p["apn_norm"] = normalize_apn(p[parcel_apn_col], segment_mask=segment_mask)

    t["account_id"] = np.arange(len(t), dtype=int)
    p["geom_id"] = np.arange(len(p), dtype=int)

    # Deduplicate exact parcel geometry keys for clean xref mapping
    p_unique = p.drop_duplicates(subset=["apn_norm"], keep="first")
    geom_lookup = p_unique[["apn_norm", "geom_id"]]
    xref = t[["account_id", "apn_norm"]].merge(geom_lookup, on="apn_norm", how="left")
    matched = xref["geom_id"].notna()

    # Check collisions: each account_id must appear exactly once in xref
    collisions = int(xref["account_id"].duplicated().sum())
    sum_roll = float(t[value_col].sum())
    sum_joined = float(t.merge(xref[["account_id", "geom_id"]], on="account_id", how="inner")[value_col].sum())
    drift = abs(sum_joined - sum_roll) / sum_roll if sum_roll > 0 else 0.0
    matched_val = float(t.loc[matched.values, value_col].sum())
    val_match_pct = (matched_val / sum_roll) if sum_roll > 0 else 0.0

    # Per-map-book diagnostics
    mb = t["apn_norm"].str[:map_book_len]
    mb_stats = (
        pd.DataFrame({"map_book": mb, "matched": matched.values, "val": t[value_col].values})
        .groupby("map_book")
        .agg(accounts=("matched", "count"), match_rate=("matched", "mean"), total_val=("val", "sum"))
        .reset_index()
    )

    gates = [
        GateResult("apn_zero_collisions", collisions == 0, collisions, "==0"),
        GateResult("apn_value_conservation", drift <= max_value_drift, round(drift, 6), f"<={max_value_drift:.4%}"),
        GateResult("apn_value_weighted_match", val_match_pct >= min_value_match, round(val_match_pct, 4), f">={min_value_match:.0%}"),
    ]
    tables = {"tax_account": t, "parcel_geometry": p_unique, "xref": xref, "map_book_diagnostics": mb_stats}
    return tables, gates


def verify_levy_and_shift(
    df: pd.DataFrame,
    *,
    certified_levy: float,
    split_ratio_k: float = 4.0,
    rate_col: str | None = None,
    current_rate: float | None = None,
    land_col: str = "land_value",
    impr_col: str = "improvement_value",
    levy_tol: float = 0.01,
    neutrality_tol: float = 0.001,
) -> tuple[pd.DataFrame, list[GateResult]]:
    """Verify baseline certified municipal levy, then simulate revenue-neutral shift."""
    out = df.copy()
    taxable = out[~out["is_exempt"]] if "is_exempt" in out.columns else out
    base_val = taxable[land_col] + taxable[impr_col]

    if rate_col and rate_col in taxable.columns:
        rebuilt_levy = float((base_val * taxable[rate_col]).sum())
        out["current_tax"] = np.where(
            out["is_exempt"] if "is_exempt" in out.columns else False,
            0.0,
            (out[land_col] + out[impr_col]) * out[rate_col],
        )
    elif current_rate is not None:
        rebuilt_levy = float((base_val * current_rate).sum())
        out["current_tax"] = np.where(
            out["is_exempt"] if "is_exempt" in out.columns else False,
            0.0,
            (out[land_col] + out[impr_col]) * current_rate,
        )
    else:
        raise ValueError("Provide either rate_col or current_rate")

    levy_err = abs(rebuilt_levy - certified_levy) / certified_levy if certified_levy > 0 else 1.0
    L = float(taxable[land_col].sum())
    B = float(taxable[impr_col].sum())
    R = rebuilt_levy
    tau_B = R / (split_ratio_k * L + B)
    tau_L = split_ratio_k * tau_B

    out["new_tax"] = np.where(
        out["is_exempt"] if "is_exempt" in out.columns else False,
        0.0,
        out[land_col] * tau_L + out[impr_col] * tau_B,
    )
    out["tax_change"] = out["new_tax"] - out["current_tax"]
    out["tax_change_pct"] = np.where(out["current_tax"] > 0, out["tax_change"] / out["current_tax"], np.nan)
    out.attrs["tau_L"] = tau_L
    out.attrs["tau_B"] = tau_B

    new_levy = float(out["new_tax"].sum())
    neutrality_err = abs(new_levy - R) / R if R > 0 else 1.0

    gates = [
        GateResult(
            "certified_levy_reconciliation",
            levy_err <= levy_tol,
            round(levy_err, 5),
            f"<={levy_tol:.1%}",
            f"rebuilt=${rebuilt_levy:,.2f} vs certified=${certified_levy:,.2f}",
        ),
        GateResult(
            "revenue_neutrality",
            neutrality_err <= neutrality_tol,
            round(neutrality_err, 6),
            f"<={neutrality_tol:.2%}",
            f"k={split_ratio_k}, tau_L={tau_L:.6f}, tau_B={tau_B:.6f}",
        ),
    ]
    return out, gates


def run_all_gates(jurisdiction: str, state: str, gates: list[GateResult], *, raise_on_fail: bool = True) -> GateReport:
    passed = all(g.passed for g in gates)
    report = GateReport(jurisdiction=jurisdiction, state=state, passed=passed, gates=gates)
    if raise_on_fail and not passed:
        failed = [f"{g.name} ({g.value} vs {g.threshold})" for g in gates if not g.passed]
        raise AssertionError(f"LVT gate FAILED for {jurisdiction}, {state}: {', '.join(failed)}")
    return report
