"""Build the Seattle parcel cache from King County Assessor extracts (no GIS layer).

The KCGIS parcel layer was unreachable when the tax-year-2026 model was built, so this
script reproduces the attribute columns the notebook reads from it using the Assessor's
own extracts:

- ``EXTR_Parcel.csv``        -> PIN, PROPTYPE, LEVYCODE, LEVY_JURIS (DistrictName), PresentUse
- ``EXTR_LookUp.csv``        -> PREUSE_DESC (LUType 102 = present use)
- ``EXTR_RPAcct_NoName.csv`` -> TAX_LNDVAL / TAX_IMPR (taxable) and APPRLNDVAL / APPR_IMPR,
                               summed over every account on the parcel

Geometry is left empty, so the census join and parcel map cannot run from this cache.

Usage:
    python3 build_parcels_from_extracts.py <extract_dir> <output_parquet>
"""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

SEATTLE_TCAS = {'0010', '0011', '0013', '0014', '0016', '0025', '0030', '0032'}


def build(extract_dir: Path, out_path: Path) -> gpd.GeoDataFrame:
    """Join parcel, lookup and account extracts into one row per Seattle parcel.

    Parameters
    ----------
    extract_dir : Path
        Folder holding the unzipped Assessor CSV extracts.
    out_path : Path
        Destination GeoParquet path.

    Returns
    -------
    gpd.GeoDataFrame
        Seattle parcels with the column names the notebook expects.
    """
    par = pd.read_csv(extract_dir / 'EXTR_Parcel.csv', encoding='latin-1', dtype=str,
                      usecols=['Major', 'Minor', 'PropType', 'DistrictName', 'LevyCode', 'PresentUse'])
    lu = pd.read_csv(extract_dir / 'EXTR_LookUp.csv', encoding='latin-1', dtype=str)
    acct = pd.read_csv(extract_dir / 'EXTR_RPAcct_NoName.csv', encoding='latin-1', dtype=str,
                       usecols=['Major', 'Minor', 'BillYr', 'ApprLandVal', 'ApprImpsVal',
                                'TaxableLandVal', 'TaxableImpsVal'])

    bill_years = acct['BillYr'].str.strip().unique().tolist()
    assert bill_years == ['2026'], f"Expected bill year 2026 only, got {bill_years}"

    for d in (par, acct):
        d['PIN'] = d['Major'].str.strip().str.zfill(6) + d['Minor'].str.strip().str.zfill(4)
    for c in ['PropType', 'DistrictName', 'LevyCode', 'PresentUse']:
        par[c] = par[c].str.strip()
    par = par[par['LevyCode'].isin(SEATTLE_TCAS)].copy()

    use = lu[lu['LUType'].str.strip() == '102'].copy()
    use['code'] = use['LUItem'].str.strip()
    use_map = dict(zip(use['code'], use['LUDescription'].str.strip()))

    for c in ['ApprLandVal', 'ApprImpsVal', 'TaxableLandVal', 'TaxableImpsVal']:
        acct[c] = pd.to_numeric(acct[c], errors='coerce').fillna(0)
    vals = acct.groupby('PIN')[['ApprLandVal', 'ApprImpsVal', 'TaxableLandVal', 'TaxableImpsVal']].sum()

    out = pd.DataFrame({
        'PIN': par['PIN'].values,
        'PROPTYPE': par['PropType'].values,
        'LEVYCODE': par['LevyCode'].values,
        'LEVY_JURIS': par['DistrictName'].values,
        'PREUSE_DESC': par['PresentUse'].map(use_map).values,
        'ADDR_FULL': None,
    })
    v = vals.reindex(out['PIN']).fillna(0)
    out['TAX_LNDVAL'] = v['TaxableLandVal'].values
    out['TAX_IMPR'] = v['TaxableImpsVal'].values
    out['APPRLNDVAL'] = v['ApprLandVal'].values
    out['APPR_IMPR'] = v['ApprImpsVal'].values

    gdf = gpd.GeoDataFrame(out, geometry=gpd.GeoSeries([None] * len(out)), crs='EPSG:4326')
    gdf.to_parquet(out_path)
    return gdf


if __name__ == '__main__':
    g = build(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Wrote {len(g):,} Seattle parcels to {sys.argv[2]}")
    print(g['LEVY_JURIS'].value_counts().to_dict())
    print(f"Taxable land ${g['TAX_LNDVAL'].sum()/1e9:.2f}B, improvements ${g['TAX_IMPR'].sum()/1e9:.2f}B")
