"""Unit tests (positive + negative controls) for lvt.verify_lvt_gate."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lvt.verify_lvt_gate import (
    STATUTORY_ASSESSMENT_PRIORS,
    check_valuation_gates,
    classify_exempt_and_utility,
    fingerprint_cama_vendor,
    join_tax_and_parcels,
    normalize_apn,
    normalize_assessment_schema,
    run_all_gates,
    verify_levy_and_shift,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "PARCELID": ["01-001", "01-002", "01-003", "01-004"],
        "LNDVALUE": [100_000, 150_000, 80_000, 50_000],
        "IMPVALUE": [200_000, 150_000, 220_000, 50_000],
        "CNTASSDVALUE": [300_000, 300_000, 300_000, 100_000],
        "ESTFMKVALUE": [300_000, 300_000, 300_000, 100_000],
        "PROPCLASS": ["G1", "G2", "EXEMPT", "UTILITY"],
        "OWNERNME1": ["JANE DOE", "ACME LLC", "CITY OF GREEN BAY", "WI PUBLIC SERVICE ELECTRIC"],
        "taxable_value": [300_000, 300_000, 0, 100_000],
    })


def test_50_state_priors_present():
    assert len(STATUTORY_ASSESSMENT_PRIORS) == 50
    assert "WI" in STATUTORY_ASSESSMENT_PRIORS
    assert "PA" in STATUTORY_ASSESSMENT_PRIORS


def test_vendor_fingerprint_and_exempt_utility_hygiene():
    df = normalize_assessment_schema(_sample_df(), state="WI")
    assert df.attrs["cama_vendor"] == "wi_sco"
    out = classify_exempt_and_utility(df)
    assert bool(out.loc[2, "is_exempt"]) is True
    assert bool(out.loc[3, "is_utility"]) is True
    assert bool(out.loc[3, "is_exempt"]) is False


def test_valuation_gates_pass_and_detect_broken_triad():
    df = normalize_assessment_schema(_sample_df(), state="WI")
    gates = check_valuation_gates(df)
    assert all(g.passed for g in gates)

    bad = df.copy()
    bad.loc[0, "total_value"] = 999_999
    bad_gates = check_valuation_gates(bad)
    triad = next(g for g in bad_gates if g.name == "triad_conservation")
    assert triad.passed is False


def test_apn_join_text_only_and_condo_no_fanout():
    tax = pd.DataFrame({
        "apn_raw": ["001-100", "001-100", "002-200"],
        "taxable_value": [100.0, 200.0, 300.0],
    })
    geom = pd.DataFrame({
        "apn_raw": ["001-100", "001-100", "002-200"],
        "area": [10.0, 10.0, 20.0],
    })
    tables, gates = join_tax_and_parcels(tax, geom)
    assert all(g.passed for g in gates)
    assert len(tables["xref"]) == 3

    with pytest.raises(TypeError):
        normalize_apn(pd.Series([1001.0, 1002.0]))


def test_levy_reconciliation_and_shift():
    df = classify_exempt_and_utility(normalize_assessment_schema(_sample_df(), state="WI"))
    # Taxable total = 300k + 300k + 100k = 700k; rate 0.01 -> $7,000
    shifted, gates = verify_levy_and_shift(df, certified_levy=7000.0, split_ratio_k=4.0, current_rate=0.01)
    assert all(g.passed for g in gates)
    assert abs(shifted["new_tax"].sum() - 7000.0) < 0.01

    with pytest.raises(AssertionError):
        _, bad_gates = verify_levy_and_shift(df, certified_levy=8000.0, split_ratio_k=4.0, current_rate=0.01)
        run_all_gates("Test", "WI", bad_gates)
def test_classify_exempt_and_utility_emits_no_user_warnings(recwarn):
    df = normalize_assessment_schema(_sample_df(), state="WI")
    classify_exempt_and_utility(df)
    user_warnings = [w for w in recwarn if issubclass(w.category, UserWarning)]
    assert user_warnings == [], f"Unexpected UserWarnings: {[str(w.message) for w in user_warnings]}"


def test_wi_adapter_exact_municipality_filter(tmp_path):
    from lvt.adapters.wisconsin import load_wi_municipality

    sample = pd.DataFrame({
        "PARCELID": ["1-1", "2-2"],
        "PLACENAME": ["CITY OF GREEN BAY", "TOWN OF GREEN BAY"],
        "LNDVALUE": [50_000, 40_000],
        "IMPVALUE": [150_000, 60_000],
        "CNTASSDVALUE": [200_000, 100_000],
    })
    pq = tmp_path / "brown.parquet"
    sample.to_parquet(pq)

    sub = load_wi_municipality(str(pq), "GREEN BAY", exact=False)
    assert len(sub) == 2

    exact = load_wi_municipality(str(pq), "CITY OF GREEN BAY", exact=True)
    assert len(exact) == 1
    assert exact.iloc[0]["PARCELID"] == "1-1"
