"""Integrate a fixed shelf, slope and background methane-release scenario."""

import gzip
import json

import numpy as np
import pandas as pd
from shapely import intersects_xy, prepare
from shapely.geometry import shape

Tg_PER_MG = 1e-15
MG_M2_YR_PER_MMOL_M2_D = 365 * 16.04


def unique_index(data, key):
    result = data.set_index(key)
    if not result.index.is_unique:
        raise ValueError(f"Repeated model key in {key}")
    return result


def triangular_quantile(u, low, mode, high):
    if low == high:
        return np.full_like(u, low)
    width = high - low
    return np.where(u < (mode - low) / width, low + np.sqrt(u * width * (mode - low)),
                    high - np.sqrt((1 - u) * width * (high - mode)))


def native_scs_budgets(native, grid_ids, shelf_rate, slope_rate):
    """Aggregate 10-minute masses by parent cell after applying the selected rates."""
    native = native.copy()
    native["grid_id"] = ((np.floor(native.latitude).astype(int) + 90) * 360
                         + np.floor(native.longitude).astype(int) + 180)
    if not native.grid_id.isin(grid_ids).all():
        raise ValueError("An SCS native cell falls outside the archived global grid keys")
    wet = native.wet_area_m2
    background = (wet - native.harris_shelf_area_m2 - native.harris_slope_area_m2).clip(lower=0)
    annual_factor = MG_M2_YR_PER_MMOL_M2_D * Tg_PER_MG
    if (native.harris_shelf_area_m2 + native.harris_slope_area_m2 - wet).max() > .01:
        raise ValueError("The native habitat areas exceed the local wet area.")
    native["shelf_seabed_low_Tg_yr"] = shelf_rate * native.harris_shelf_area_m2
    native["slope_seepage_Tg_yr"] = slope_rate * native.harris_slope_area_m2
    native["residual_background_diffusion_Tg_yr"] = (
        native.diffuse_upward_flux_mmol_m2_d.clip(lower=0) * background * annual_factor
    )
    native["annual_cell_release_Tg"] = (
        native.shelf_seabed_low_Tg_yr + native.slope_seepage_Tg_yr
        + native.residual_background_diffusion_Tg_yr
    )
    native["swi_diffusion_upward_Tg_yr"] = native.diffuse_upward_flux_mmol_m2_d * wet * annual_factor
    native["swi_background_low_Tg_yr"] = native.flux_physical_low_mmol_m2_d.clip(lower=0) * background * annual_factor
    native["swi_background_high_Tg_yr"] = native.flux_physical_high_mmol_m2_d.clip(lower=0) * background * annual_factor
    local = pd.DataFrame({
        "grid_id": native.grid_id,
        "scs_wet_area_m2": wet,
        "scs_shelf_area_m2": native.harris_shelf_area_m2,
        "scs_slope_area_m2": native.harris_slope_area_m2,
        "scs_background_area_m2": background,
        "scs_shelf_Tg_yr": native.shelf_seabed_low_Tg_yr,
        "scs_slope_Tg_yr": native.slope_seepage_Tg_yr,
        "scs_background_Tg_yr": native.residual_background_diffusion_Tg_yr,
        "scs_background_low_Tg_yr": native.swi_background_low_Tg_yr,
        "scs_background_high_Tg_yr": native.swi_background_high_Tg_yr,
        "scs_combined_release_Tg_yr": native.annual_cell_release_Tg,
        "scs_diffusion_Tg_yr": native.swi_diffusion_upward_Tg_yr,
        "scs_supported_area_m2": wet.where(~native.support_weak, 0),
    })
    totals = local.groupby("grid_id").sum().reindex(grid_ids, fill_value=0)
    return native, totals


def build_grid(baseline, native, habitats, params):
    """Replace the South China Sea share of each coarse cell exactly once."""
    baseline = unique_index(baseline, "grid_id")
    habitat = unique_index(habitats, "grid_id").reindex(baseline.index)
    keys = ["outside_wet_area_m2", "outside_shelf_area_m2", "outside_slope_area_m2"]
    if habitat[keys].isna().any().any() or (habitat[keys] < 0).any().any():
        raise ValueError("The outside-SCS habitat grid must cover all baseline cells with nonnegative areas")
    habitat = habitat[keys].copy()
    remaining = habitat.outside_wet_area_m2 - habitat.outside_shelf_area_m2 - habitat.outside_slope_area_m2
    if remaining.min() < -0.01:
        raise ValueError("Shelf and slope must partition nonoverlapping wet habitat areas")
    habitat["outside_background_area_m2"] = remaining.clip(lower=0)
    shelf_rate = params["shelf_bounds_Tg_CH4_yr"][0] / (params["shelf_area_km2"] * 1e6)
    slope_rate = params["slope_nominal_Tg_CH4_yr"] / (params["slope_area_km2"] * 1e6)
    native, local = native_scs_budgets(native, baseline.index, shelf_rate, slope_rate)
    grid = baseline.join(habitat).join(local)

    diffusion_rate = grid.SWI_rep_mg_m2_yr.clip(lower=0) * Tg_PER_MG
    if not np.isfinite(diffusion_rate.loc[grid.outside_wet_area_m2.gt(0)]).all():
        raise ValueError("Outside-SCS marine domain contains undefined baseline diffusion")
    grid["outside_shelf_Tg_yr"] = grid.outside_shelf_area_m2 * shelf_rate
    grid["outside_slope_Tg_yr"] = grid.outside_slope_area_m2 * slope_rate
    grid["outside_background_Tg_yr"] = grid.outside_background_area_m2 * diffusion_rate
    grid["outside_diffusion_Tg_yr"] = grid.outside_wet_area_m2 * diffusion_rate
    grid["outside_combined_release_Tg_yr"] = grid[[
        "outside_shelf_Tg_yr", "outside_slope_Tg_yr", "outside_background_Tg_yr"
    ]].sum(axis=1)
    grid["atlas_wet_area_m2"] = grid.outside_wet_area_m2 + grid.scs_wet_area_m2
    grid["atlas_combined_release_Tg_yr"] = grid.outside_combined_release_Tg_yr + grid.scs_combined_release_Tg_yr
    grid["atlas_diffusion_Tg_yr"] = grid.outside_diffusion_Tg_yr + grid.scs_diffusion_Tg_yr
    grid["atlas_combined_release_mmol_m2_d"] = grid.atlas_combined_release_Tg_yr.div(
        grid.atlas_wet_area_m2.where(grid.atlas_wet_area_m2.gt(0)) * Tg_PER_MG * MG_M2_YR_PER_MMOL_M2_D
    )
    grid["atlas_diffusion_mmol_m2_d"] = grid.atlas_diffusion_Tg_yr.div(
        grid.atlas_wet_area_m2.where(grid.atlas_wet_area_m2.gt(0)) * Tg_PER_MG * MG_M2_YR_PER_MMOL_M2_D
    )
    np.testing.assert_allclose(
        grid.atlas_combined_release_Tg_yr,
        grid.outside_shelf_Tg_yr + grid.outside_slope_Tg_yr + grid.outside_background_Tg_yr
        + grid.scs_shelf_Tg_yr + grid.scs_slope_Tg_yr + grid.scs_background_Tg_yr,
        rtol=1e-11, atol=1e-15,
    )
    return grid, native


def hotspot_decile(area, annual_release):
    """Rank by release per wet area and split the cutoff cell to cover exactly 10%."""
    valid = area > 0
    wet = area[valid]
    if not len(wet):
        return (0.0, 0.0, np.nan)
    release = annual_release[valid]
    density = release / wet
    order = np.argsort(-density, kind="stable")
    wet, density = wet[order], density[order]
    decile_area = wet.sum() / 10
    already_covered = np.cumsum(wet) - wet
    area_used = np.minimum(wet, np.maximum(0, decile_area - already_covered))
    return decile_area, float(area_used @ density), float(density[area_used > 0][-1])


def make_scenario_draws(assumptions, n_members):
    """Use matched random ranks for the log-uniform and uniform shelf scenarios."""
    rng = np.random.default_rng(assumptions["seed"])
    n = assumptions["draws_per_scenario"]
    q_shelf, q_slope, q_scs_diffusion, q_global_background = rng.random((4, n))
    shelf_floor, shelf_ceiling = assumptions["shelf_bounds_Tg_CH4_yr"]
    log_shelf = np.exp(np.log(shelf_floor) + q_shelf * np.log(shelf_ceiling / shelf_floor))
    linear_shelf = shelf_floor + q_shelf * (shelf_ceiling - shelf_floor)
    slope = np.exp(triangular_quantile(q_slope, *np.log(assumptions["slope_multiplier_min_mode_max"])))
    member = np.minimum((q_global_background * n_members).astype(int), n_members - 1)
    return {"shelf_low": shelf_floor, "shelf_log": log_shelf, "shelf_uniform": linear_shelf,
            "slope": slope, "scs_quantile": q_scs_diffusion, "archive_member": member}


def region_budget(region_id, name, grid, native_scs, exterior, full, include_scs, ensembles, draws, points):
    """Combine exterior weights with the native regional contribution, where applicable."""
    outside = {
        name: float(grid[f"outside_{name}"].to_numpy() @ exterior)
        for name in ("wet_area_m2", "shelf_area_m2", "slope_area_m2", "background_area_m2",
                     "shelf_Tg_yr", "slope_Tg_yr", "background_Tg_yr", "diffusion_Tg_yr", "combined_release_Tg_yr")
    }
    if include_scs:
        scs = {
            name: float(grid[f"scs_{name}"].sum())
            for name in (*outside, "background_low_Tg_yr", "background_high_Tg_yr", "supported_area_m2")
        }
    else:
        scs = dict.fromkeys((*outside, "background_low_Tg_yr", "background_high_Tg_yr", "supported_area_m2"), 0.0)
    amounts = {key: outside[key] + scs[key] for key in outside}
    wet_area = amounts["wet_area_m2"]
    area_km2 = wet_area / 1e6
    combined = amounts["combined_release_Tg_yr"]

    background_area = grid.outside_background_area_m2.to_numpy() * exterior
    background_members = ensembles["sediment_mg_m2_yr"].clip(min=0) @ background_area * Tg_PER_MG
    background = background_members[draws["archive_member"]]
    if include_scs:
        background = background + triangular_quantile(
            draws["scs_quantile"], scs["background_low_Tg_yr"], scs["background_Tg_yr"],
            scs["background_high_Tg_yr"],
        )
    base = amounts["slope_Tg_yr"] * draws["slope"] + background
    quantiles = np.quantile(base + amounts["shelf_Tg_yr"] / draws["shelf_low"] * draws["shelf_log"], [.05, .5, .95])
    uniform = np.quantile(base + amounts["shelf_Tg_yr"] / draws["shelf_low"] * draws["shelf_uniform"], [.05, .5, .95])

    areas = grid.outside_wet_area_m2.to_numpy() * exterior
    release = grid.outside_combined_release_Tg_yr.to_numpy() * exterior
    if include_scs:
        areas = np.concatenate([areas, native_scs.wet_area_m2.to_numpy()])
        release = np.concatenate([release, native_scs.annual_cell_release_Tg.to_numpy()])
    hot_area, hot_flux, hot_density = hotspot_decile(areas, release)
    air_weights = full * grid.AIR_valid.to_numpy()
    air_area = float(grid.ocean_area_m2.to_numpy() @ air_weights / 1e6)
    air = float(np.nan_to_num(grid.AIR_cell_Tg_yr.to_numpy()) @ air_weights) if air_area > 0 else np.nan
    archive_diffusion = float(grid.SWI_cell_Tg_yr.to_numpy() @ full)
    outside_near = exterior * grid.SWI_near_obs.to_numpy()
    support_name = {
        "south_china_sea": "SCS stronger regional diffusion support",
        "global": "SCS regional support and within 500 km of an archived sediment constraint elsewhere",
    }.get(region_id, "Within 500 km of an archived sediment constraint")
    support_area = (float(grid.outside_wet_area_m2.to_numpy() @ outside_near) + scs["supported_area_m2"]) / 1e6
    return {
        "region_id": region_id, "region": name,
        "wet_area_km2": area_km2, "shelf_area_km2": amounts["shelf_area_m2"] / 1e6,
        "slope_area_km2": amounts["slope_area_m2"] / 1e6,
        "background_area_km2": amounts["background_area_m2"] / 1e6,
        "shallow_sediment_coordinates": points, "modeled_grid_cells": int(np.count_nonzero(areas > 0)),
        "combined_release_Tg_yr": combined, "diffusion_Tg_yr": amounts["diffusion_Tg_yr"],
        "baseline_diffusion_Tg_yr": archive_diffusion,
        "shelf_Tg_yr": amounts["shelf_Tg_yr"], "slope_Tg_yr": amounts["slope_Tg_yr"],
        "background_diffusion_Tg_yr": amounts["background_Tg_yr"],
        "conditional_median_Tg_yr": float(quantiles[1]), "conditional_p05_Tg_yr": float(quantiles[0]),
        "conditional_p95_Tg_yr": float(quantiles[2]),
        "uniform_median_Tg_yr": float(uniform[1]), "uniform_p05_Tg_yr": float(uniform[0]),
        "uniform_p95_Tg_yr": float(uniform[2]),
        "combined_release_kg_km2_yr": combined * 1e9 / area_km2 if area_km2 else np.nan,
        "combined_release_mmol_m2_day": combined / (wet_area * Tg_PER_MG * MG_M2_YR_PER_MMOL_M2_D) if wet_area else np.nan,
        "analysis_support_km2": support_area, "analysis_support_rule": support_name,
        "top_decile_area_km2": float(hot_area), "top_decile_area_share": hot_area / wet_area if wet_area else np.nan,
        "top_decile_release_Tg_yr": hot_flux, "top_decile_release_share": hot_flux / combined if combined else np.nan,
        "top_decile_threshold_mmol_m2_day": hot_density / (Tg_PER_MG * MG_M2_YR_PER_MMOL_M2_D),
        "sea_air_Tg_yr": air, "sea_air_valid_km2": air_area,
    }


def regional_summaries(grid, native, inputs, ensembles, params):
    """Integrate the full model and each IHO-based named sea independently."""
    regions = inputs / "regions"
    weights = pd.read_csv(regions / "region_weights.csv.gz")
    descriptions = unique_index(pd.read_csv(regions / "region_metadata.csv"), "region_id")
    sediment_sites = pd.read_csv(inputs / "global_shallow_sediment_sites.csv")
    draws = make_scenario_draws(params, len(ensembles["sediment_mg_m2_yr"]))
    with gzip.open(regions / "regions.geojson.gz", "rt", encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    geometries = {feature["properties"]["region_id"]: shape(feature["geometry"]) for feature in features}
    whole = np.ones(len(grid))
    results = [region_budget("global", "Global", grid, native, whole, whole, True,
                             ensembles, draws, len(sediment_sites))]
    for region_id, region_weights in weights.groupby("region_id", sort=False):
        appearance = unique_index(region_weights, "grid_id")
        full = appearance.cell_fraction.reindex(grid.index, fill_value=0).clip(0, 1).to_numpy()
        exterior = appearance.outside_scs_cell_fraction.reindex(grid.index, fill_value=0).clip(0, 1).to_numpy()
        include_scs = region_id == "south_china_sea"
        if include_scs:
            exterior = np.zeros(len(grid))
        geometry = geometries[region_id]
        prepare(geometry)
        points = int(intersects_xy(geometry, sediment_sites.longitude, sediment_sites.latitude).sum())
        results.append(region_budget(region_id, descriptions.loc[region_id, "region"], grid, native,
                                     exterior, full, include_scs, ensembles, draws, points))
    regional = pd.DataFrame(results).set_index("region_id")
    order = ["global", "south_china_sea"]
    order.extend(region for region in descriptions.index if region in regional.index and region not in order)
    order.extend(region for region in regional.index if region not in order)
    return regional.loc[order].reset_index()
