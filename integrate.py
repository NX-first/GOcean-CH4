"""Integrate global ensemble members by basin, depth and distance to observations."""

import numpy as np
import pandas as pd

YEAR_DAYS = 365 + 8 / 30  # Average over 1991-2020, including leap days.
MOLAR_MASS = 16.043  # mg CH4 per mmol CH4
INTERFACES = (("SWI", "sediment_mg_m2_yr", 500), ("AIR", "air_mg_m2_yr", 250))


def summarize(grid, members):
    """Integrate before ranking and retain spatially coherent representative fields."""
    ocean = grid.copy()
    np.testing.assert_array_equal(ocean.grid_id, members["grid_id"])
    if len(ocean) != 45949 or not ocean.grid_id.is_unique or (ocean.ocean_area_m2 <= 0).any():
        raise ValueError("A unique, positive wet area is required for all 45,949 grid cells.")
    if (ocean.lon_degE.between(44, 58) & ocean.lat_degN.between(36, 50)).any():
        raise ValueError("The Caspian Sea must be excluded from the R4 domain.")
    area = ocean.ocean_area_m2.to_numpy()
    depth = ocean.mean_depth_m.to_numpy()
    by_basin, by_depth, by_member = [], [], []
    for prefix, key, threshold in INTERFACES:
        values = members[key]
        if values.shape != (24, len(grid)) or np.isinf(values).any():
            raise ValueError(f"Invalid ensemble shape or values for {prefix}.")
        valid = np.isfinite(values).all(axis=0)
        if np.isfinite(values[:, ~valid]).any():
            raise ValueError("All ensemble members must use the same mask.")
        if valid.sum() != {"SWI": 45949, "AIR": 29173}[prefix]:
            raise ValueError(f"The valid {prefix} domain differs from R4.")
        near = ocean[prefix + "_distance_km"].to_numpy() <= threshold
        mass = values * area * 1e-15  # mg to Tg
        annual = mass[:, valid].sum(axis=1)
        order = np.argsort(annual, kind="stable")
        pair = order[11:13]
        rep = values[pair].mean(axis=0)
        cell = rep * area * 1e-15
        np.testing.assert_allclose(cell[valid].sum(), np.median(annual), rtol=1e-11)
        for rank, member in enumerate(order, start=1):
            by_member.append(dict(interface=prefix, member_id=int(member), rank=rank,
                                  annual_Tg_yr=annual[member], selected=member in pair))
        ocean[prefix + "_valid"] = valid.astype(int)
        ocean[prefix + "_near_obs"] = np.where(valid, near.astype(float), np.nan)
        ocean[prefix + "_rep_mg_m2_yr"] = rep
        ocean[prefix + "_rep_mmol_m2_d"] = rep / (YEAR_DAYS * MOLAR_MASS)
        ocean[prefix + "_cell_Tg_yr"] = cell
        for label, q in zip(("p025", "p50", "p975"), (0.025, 0.50, 0.975)):
            ocean[prefix + "_" + label + "_mg_m2_yr"] = np.nan
            ocean.loc[valid, prefix + "_" + label + "_mg_m2_yr"] = np.quantile(
                values[:, valid], q, axis=0
            )

        def stats(mask):
            take = valid & mask
            a = area[take].sum() / 1e12
            f = cell[take].sum()
            totals = mass[:, take].sum(axis=1)
            low, mid, high = np.quantile(totals, [0.025, 0.5, 0.975])
            shares = np.quantile(100 * totals / annual, [0.025, 0.5, 0.975])
            return dict(interface=prefix, n=int(take.sum()), A_million_km2=a,
                        A_pct=100 * a / (area[valid].sum() / 1e12), F_rep_Tg=f,
                        F_rep_pct=100 * f / cell[valid].sum(), q025=low, median=mid,
                        q975=high, share_q025=shares[0], share_median=shares[1],
                        share_q975=shares[2], rep_mmol_m2_d=f * 1e3 / a / MOLAR_MASS / YEAR_DAYS)

        for region in ["All", *sorted(ocean.region.unique())]:
            mask = valid if region == "All" else ocean.region.eq(region).to_numpy()
            by_basin.append(dict(region=region, **stats(mask)))
        strata = {"All": valid, "0-200": depth <= 200,
                  "200-2000": (depth > 200) & (depth <= 2000), ">2000": depth > 2000}
        for label, mask in strata.items():
            for support, coverage in (("both", valid), ("near", near), ("far", ~near)):
                by_depth.append(dict(depth=label, support=support, **stats(mask & coverage)))
    return ocean, pd.DataFrame(by_member), pd.DataFrame(by_basin), pd.DataFrame(by_depth)

