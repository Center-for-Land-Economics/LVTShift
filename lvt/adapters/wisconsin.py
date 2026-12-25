"""Wisconsin Statewide Parcel (SCO) reference adapter for LVTShift."""
from __future__ import annotations

import pandas as pd
import geopandas as gpd

from lvt.verify_lvt_gate import (
    GateReport,
    check_valuation_gates,
    classify_exempt_and_utility,
    join_tax_and_parcels,
    normalize_assessment_schema,
    run_all_gates,
    verify_levy_and_shift,
)


def load_wi_municipality(
    gdb_or_parquet_path: str,
    placename: str,
    *,
    layer: str | None = None,
    exact: bool = False,
) -> pd.DataFrame:
    """Load a WI municipality from SCO statewide/county GDB or cached parquet (TEXT APNs)."""
    if gdb_or_parquet_path.endswith(".parquet") or gdb_or_parquet_path.endswith(".gpq"):
        df = pd.read_parquet(gdb_or_parquet_path)
        if "PLACENAME" in df.columns and placename:
            target = placename.upper()
            pn = df["PLACENAME"].fillna("").astype(str).str.upper()
            df = df[pn == target] if exact else df[pn.str.contains(target, regex=False)]
    else:
        target = placename.upper().replace("'", "''")
        where = f"PLACENAME = '{target}'" if exact else f"PLACENAME LIKE '%{target}%'"
        kwargs = {"where": where, "read_geometry": False}
        if layer:
            kwargs["layer"] = layer
        gdf = gpd.read_file(gdb_or_parquet_path, engine="pyogrio", **kwargs)
        df = pd.DataFrame(gdf.drop(columns=["geometry"], errors="ignore"))

    for col in ("PARCELID", "STATEID", "SCHOOL", "SCHOOLDIST", "PLACENAME", "PROPCLASS", "OWNERNME1"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    return df


def run_wi_pipeline(
    df: pd.DataFrame,
    municipality: str,
    *,
    certified_city_levy: float,
    city_mill_rate: float,
    split_ratio_k: float = 4.0,
) -> tuple[pd.DataFrame, GateReport]:
    """Normalize, gate, and model a revenue-neutral city-only LVT shift for a WI city."""
    norm = normalize_assessment_schema(df, state="WI", vendor="wi_sco")
    norm["taxable_value"] = norm["assessed_value"].clip(lower=0.0)
    norm["total_value"] = norm["land_value"] + norm["improvement_value"]
    norm = classify_exempt_and_utility(norm)

    val_gates = check_valuation_gates(norm)
    tables, join_gates = join_tax_and_parcels(
        norm, norm[["apn_raw"]].copy(), tax_apn_col="apn_raw", parcel_apn_col="apn_raw"
    )
    shifted, levy_gates = verify_levy_and_shift(
        norm,
        certified_levy=certified_city_levy,
        split_ratio_k=split_ratio_k,
        current_rate=city_mill_rate,
    )
    report = run_all_gates(municipality, "WI", val_gates + join_gates + levy_gates, raise_on_fail=False)
    shifted.attrs["map_book_diagnostics"] = tables["map_book_diagnostics"]
    return shifted, report
