"""Pennsylvania county-level adapter (Allegheny/Dauphin/Philadelphia) for LVTShift."""
from __future__ import annotations

import pandas as pd

from lvt.verify_lvt_gate import (
    GateReport,
    check_valuation_gates,
    classify_exempt_and_utility,
    join_tax_and_parcels,
    normalize_assessment_schema,
    run_all_gates,
    verify_levy_and_shift,
)

# County-specific APN segment masks applied before delimiter stripping.
PA_COUNTY_MASKS: dict[str, str] = {
    "allegheny": r"^([0-9A-Z]{4}-[A-Z]-[0-9]{5}-[0-9]{4}-[0-9]{2})",
    "dauphin": r"^([0-9]{2}-[0-9]{3}-[0-9]{3})",
    "philadelphia": r"^([0-9]{9})",
}


def run_pa_county_pipeline(
    df: pd.DataFrame,
    municipality: str,
    county: str,
    *,
    certified_city_levy: float,
    city_mill_rate: float,
    split_ratio_k: float = 4.0,
) -> tuple[pd.DataFrame, GateReport]:
    """Normalize, gate, and model a revenue-neutral city-only LVT shift for a PA municipality."""
    c_key = county.lower()
    vendor = "pa_allegheny" if c_key == "allegheny" else None
    norm = normalize_assessment_schema(df, state="PA", vendor=vendor)
    norm["total_value"] = norm["land_value"] + norm["improvement_value"]
    norm["taxable_value"] = norm["assessed_value"].clip(lower=0.0)
    norm = classify_exempt_and_utility(norm)

    val_gates = check_valuation_gates(norm)
    tables, join_gates = join_tax_and_parcels(
        norm,
        norm[["apn_raw"]].copy(),
        tax_apn_col="apn_raw",
        parcel_apn_col="apn_raw",
        segment_mask=PA_COUNTY_MASKS.get(c_key),
    )
    shifted, levy_gates = verify_levy_and_shift(
        norm,
        certified_levy=certified_city_levy,
        split_ratio_k=split_ratio_k,
        current_rate=city_mill_rate,
    )
    report = run_all_gates(f"{municipality} ({county} Co.)", "PA", val_gates + join_gates + levy_gates, raise_on_fail=False)
    shifted.attrs["map_book_diagnostics"] = tables["map_book_diagnostics"]
    return shifted, report
