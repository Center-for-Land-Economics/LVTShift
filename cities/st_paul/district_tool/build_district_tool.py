"""Build the St. Paul district-drawing tool as one self-contained HTML file.

Reads the modeled parcel file written by cities/st_paul/model.ipynb, keeps only
the columns the tool needs (no owner names or addresses), simplifies the parcel
shapes, and embeds the result in district_tool_template.html.

Run from anywhere:
    python cities/st_paul/district_tool/build_district_tool.py
"""

import json
from datetime import date
from pathlib import Path
from typing import Dict, List

import geopandas as gpd
import numpy as np

TOOL_DIR = Path(__file__).resolve().parent
PARCELS = TOOL_DIR.parent / "data" / "st_paul_city_modeled.gpq"
# St. Paul District Councils (17 planning districts), the same file the notebook uses
NEIGHBORHOODS = TOOL_DIR.parents[2] / "examples" / "data" / "st_paul" / "District_Councils_3386664414246726701" / "District_Council.shp"
TEMPLATE = TOOL_DIR / "district_tool_template.html"
OUTPUT = TOOL_DIR / "st_paul_district_tool.html"

SIMPLIFY_METERS = 1.0  # shape tolerance; parcels are ~12 m wide, so 1 m is invisible at city scale
COORD_SCALE = 1_000_000  # store lon/lat as integers at 6 decimals (~0.1 m)

# notebook categories -> shorter labels for the chart; the four vacant classes are pooled
CATEGORY_LABELS: Dict[str, str] = {
    "Single Family Residential": "Single-family homes",
    "Small Multi-Family (2-4 units)": "Small multifamily (2-4 units)",
    "Large Multi-Family (5+ units)": "Apartments (5+ units)",
    "Condominium": "Condominiums",
    "Commercial": "Commercial",
    "Industrial": "Industrial",
    "Mixed-Use": "Mixed-use",
    "Parking": "Parking",
    "Vacant Land": "Vacant land",
    "Vacant Commercial Land": "Vacant land",
    "Vacant Residential Land": "Vacant land",
    "Vacant Other Land": "Vacant land",
    "Institutional / Special Use": "Other",
    "Other": "Other",
}


def encode_parts(geom, origin: np.ndarray) -> List[List[int]]:
    """Encode a parcel shape as delta-coded integer rings.

    Parameters
    ----------
    geom : shapely Polygon or MultiPolygon in EPSG:4326
    origin : integer [x, y] subtracted from the first vertex of each ring

    Returns
    -------
    One flat list per polygon part: first vertex relative to origin, then
    vertex-to-vertex differences. Only outer rings are kept and the closing
    vertex is dropped (the page closes the ring again).
    """
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    parts = []
    for poly in polys:
        xy = np.round(np.asarray(poly.exterior.coords)[:-1, :2] * COORD_SCALE).astype(np.int64)
        if len(xy) < 3:
            continue
        deltas = np.diff(xy, axis=0, prepend=origin.reshape(1, 2))
        parts.append(deltas.ravel().tolist())
    return parts


def main() -> None:
    gdf = gpd.read_parquet(PARCELS)
    print(f"parcels read: {len(gdf):,} from {PARCELS.name}")

    value_cols = {
        "tax": "current_tax",
        "ltc": "TaxCapacity_Land",
        "btc": "TaxCapacity_Improvements",
        "lev": "EMVLand1",
        "bev": "EMVBuilding1",
    }
    # missing values count as zero so a parcel never drops out of a district total
    for col in value_cols.values():
        missing = int(gdf[col].isna().sum())
        if missing:
            print(f"  {col}: {missing} missing set to 0")
        gdf[col] = gdf[col].fillna(0.0)

    unmapped = sorted(set(gdf["PROPERTY_CATEGORY"].dropna()) - set(CATEGORY_LABELS))
    if unmapped:
        print(f"  categories not in CATEGORY_LABELS, sent to Other: {unmapped}")
    labels = gdf["PROPERTY_CATEGORY"].map(CATEGORY_LABELS).fillna("Other")
    cats = list(dict.fromkeys(CATEGORY_LABELS.values()))
    cat_index = labels.map({name: i for i, name in enumerate(cats)}).astype(int)
    print(labels.value_counts().to_string())

    # simplify in UTM 15N so the tolerance is in meters, then back to lon/lat
    utm = gdf.geometry.to_crs(26915)
    simple = utm.simplify(SIMPLIFY_METERS).to_crs(4326)
    emptied = simple.is_empty | simple.isna()
    if emptied.any():
        print(f"  {int(emptied.sum())} shapes emptied by simplify, original kept")
        simple[emptied] = gdf.geometry[emptied]
    centroids = utm.centroid.to_crs(4326)  # centroid decides which district a parcel is in

    # neighborhoods: a parcel belongs to the District Council its centroid falls in
    hoods = gpd.read_file(NEIGHBORHOODS).to_crs(4326).sort_values("planning_1").reset_index(drop=True)
    hoods["name"] = hoods["planning_1"].str.replace(" - ", "-")
    joined = gpd.sjoin(gpd.GeoDataFrame(geometry=centroids), hoods[["geometry"]], predicate="within", how="left")
    joined = joined[~joined.index.duplicated()]
    hood_index = joined["index_right"].reindex(gdf.index).fillna(-1).astype(int)
    print(f"neighborhoods: {len(hoods)}; parcels matched {int((hood_index >= 0).sum()):,} of {len(gdf):,}")
    hood_list = [
        {"name": row["name"], "ring": [[round(x, 6), round(y, 6)] for x, y in list(row.geometry.exterior.coords)[:-1]]}
        for _, row in hoods.iterrows()
    ]

    bounds = simple.total_bounds
    origin = np.round(np.array([bounds[0], bounds[1]]) * COORD_SCALE).astype(np.int64)
    geom = [encode_parts(g, origin) for g in simple]
    holes = int(sum(len(p.interiors) for g in simple for p in ([g] if g.geom_type == "Polygon" else g.geoms)))
    print(f"vertices: {simple.count_coordinates().sum():,} (was {gdf.geometry.count_coordinates().sum():,}); inner rings dropped: {holes}")

    data = {
        "meta": {
            "source": "cities/st_paul/data/" + PARCELS.name,
            "built": date.today().isoformat(),
            "n": int(len(gdf)),
        },
        "bounds": [float(b) for b in bounds],
        "origin": origin.tolist(),
        "scale": COORD_SCALE,
        "cats": cats,
        "cat": cat_index.tolist(),
        "hoods": hood_list,
        "hood": hood_index.tolist(),
        "tax": np.round(gdf["current_tax"].to_numpy(), 2).tolist(),
        "ltc": np.round(gdf["TaxCapacity_Land"].to_numpy(), 2).tolist(),
        "btc": np.round(gdf["TaxCapacity_Improvements"].to_numpy(), 2).tolist(),
        "lev": np.round(gdf["EMVLand1"].to_numpy()).astype(np.int64).tolist(),
        "bev": np.round(gdf["EMVBuilding1"].to_numpy()).astype(np.int64).tolist(),
        "cx": np.round(centroids.x.to_numpy() * COORD_SCALE).astype(np.int64).tolist(),
        "cy": np.round(centroids.y.to_numpy() * COORD_SCALE).astype(np.int64).tolist(),
        "geom": geom,
    }
    print(
        "totals: tax ${:,.0f} | land TC {:,.0f} | bldg TC {:,.0f} | land EMV {:,.0f} | bldg EMV {:,.0f}".format(
            sum(data["tax"]), sum(data["ltc"]), sum(data["btc"]), sum(data["lev"]), sum(data["bev"])
        )
    )

    html = TEMPLATE.read_text(encoding="utf-8")
    marker = "/*__PARCEL_DATA__*/null"
    if html.count(marker) != 1:
        raise ValueError(f"expected one {marker} in {TEMPLATE.name}, found {html.count(marker)}")
    payload = json.dumps(data, separators=(",", ":"))
    OUTPUT.write_text(html.replace(marker, payload), encoding="utf-8")
    print(f"wrote {OUTPUT.name}: {OUTPUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
