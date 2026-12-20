"""Area-weighted annual methane release in mutually exclusive habitats."""

import numpy as np


DAYS_PER_YEAR = 365
CH4_MOLAR_MASS_G = 16.04
CARBON_MOLAR_MASS_G = 12.01
ANNUAL_TG_PER_DAILY_MMOL = DAYS_PER_YEAR * CH4_MOLAR_MASS_G / 1e15
GLOBAL_SLOPE_SEEP_TG_C_YR = 20.0
GLOBAL_SLOPE_SEEP_TG_CH4_YR = GLOBAL_SLOPE_SEEP_TG_C_YR * CH4_MOLAR_MASS_G / CARBON_MOLAR_MASS_G
HARRIS_GLOBAL_SLOPE_KM2 = 19_693_306.92104635
HARRIS_GLOBAL_SHELF_KM2 = 32_242_544.708
GLOBAL_SHELF_BUDGET_RANGE_TG_CH4_YR = (8.0, 65.0)
# 15-arcsecond GEBCO 2025 pixel areas with the same depth rules used in native_areas.
GLOBAL_DEPTH_BAND_KM2 = {"depth_200_2000": 31_745_142.8, "depth_200_3000": 62_685_349.3}
SOURCE_DOIS = {
    "slope_seep_budget": "10.1038/ngeo1926",
    "geomorphic_slope": "10.1016/j.margeo.2014.01.011",
    "shelf_budget": "10.1016/0045-6535(93)90442-8",
}


def diffuse_release(grid, outside_area, flux_column="diffuse_upward_flux_mmol_m2_d"):
    flux = np.maximum(grid[flux_column].to_numpy(dtype=float), 0)
    if not np.isfinite(flux).all():
        raise ValueError(f"Missing background flux in {flux_column}")
    return flux * outside_area * ANNUAL_TG_PER_DAILY_MMOL


def budget(grid, habitat_area, global_habitat_km2):
    seep_tg_per_m2 = GLOBAL_SLOPE_SEEP_TG_CH4_YR / (global_habitat_km2 * 1e6)
    slope_release = habitat_area * seep_tg_per_m2
    outside_area = grid.wet_area_m2.to_numpy() - habitat_area
    background_release = diffuse_release(grid, outside_area)
    physical_range = [float(slope_release.sum() + diffuse_release(grid, outside_area, col).sum())
                      for col in ("flux_physical_low_mmol_m2_d", "flux_physical_high_mmol_m2_d")]
    return slope_release, background_release, physical_range


def habitat_fraction(denominator, numerator):
    fraction = np.divide(numerator, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    if not np.all((fraction >= 0) & (fraction <= 1 + 1e-12)):
        raise ValueError("Mapped habitat area must lie inside wet area")
    return np.clip(fraction, 0, 1)


def calculate(grid, areas):
    rows, cols = grid.row.to_numpy(), grid.column.to_numpy()
    native_wet = areas["wet"][rows, cols]
    wet = grid.wet_area_m2.to_numpy()
    if abs(native_wet.sum() - wet.sum()) / wet.sum() > 1e-5:
        raise ValueError("Native wet area disagrees with the audited GEBCO wet area")
    global_areas = {"harris_slope": HARRIS_GLOBAL_SLOPE_KM2, **GLOBAL_DEPTH_BAND_KM2}
    results = {}
    for habitat, global_habitat in global_areas.items():
        fraction = habitat_fraction(native_wet, areas[habitat][rows, cols])
        slope_area = fraction * wet
        slope_release, background_release, physical_range = budget(grid, slope_area, global_habitat)
        annual = slope_release + background_release
        results[habitat] = {
            "south_china_sea_area_km2": float(slope_area.sum() / 1e6),
            "global_area_km2": global_habitat,
            "slope_area_fraction_of_global_habitat": float(slope_area.sum() / (global_habitat * 1e6)),
            "slope_area_fraction_of_south_china_sea": float(slope_area.sum() / wet.sum()),
            "slope_release_Tg_yr": float(slope_release.sum()),
            "outside_slope_diffusion_Tg_yr": float(background_release.sum()),
            "slope_share_of_scenario_release": float(slope_release.sum() / annual.sum()),
            "combined_Tg_yr": float(annual.sum()),
            "diffusion_parameter_sensitivity_Tg_yr": physical_range,
        }
        if habitat == "harris_slope":
            grid["harris_slope_area_m2"] = slope_area
            grid["harris_slope_fraction"] = fraction
            grid["slope_seepage_Tg_yr"] = slope_release
            grid["slope_only_scenario_cell_release_Tg_yr"] = annual

    shelf_fraction = habitat_fraction(native_wet, areas["harris_shelf"][rows, cols])
    shelf_area = shelf_fraction * wet
    slope_area = grid.harris_slope_area_m2.to_numpy()
    residual_area = wet - shelf_area - slope_area
    if np.any(residual_area < -1e-6):
        raise ValueError("Shelf and slope area allocations overlap")
    residual_area = np.maximum(residual_area, 0)
    grid["harris_shelf_area_m2"] = shelf_area
    grid["harris_shelf_fraction"] = shelf_fraction
    grid["residual_background_diffusion_Tg_yr"] = diffuse_release(grid, residual_area)
    shelf_global_area = HARRIS_GLOBAL_SHELF_KM2 * 1e6
    for label, global_shelf_flux in zip(("low", "high"), GLOBAL_SHELF_BUDGET_RANGE_TG_CH4_YR):
        grid[f"shelf_seabed_{label}_Tg_yr"] = shelf_area * global_shelf_flux / shelf_global_area
        grid[f"shelf_{label}_scenario_cell_release_Tg_yr"] = (
            grid[f"shelf_seabed_{label}_Tg_yr"] + grid.slope_seepage_Tg_yr
            + grid.residual_background_diffusion_Tg_yr
        )
    grid["annual_cell_release_Tg"] = grid.shelf_low_scenario_cell_release_Tg_yr
    grid["flux_mmol_m2_d"] = grid.annual_cell_release_Tg / (wet * ANNUAL_TG_PER_DAILY_MMOL)
    shelf_and_slope = {
        "shelf_area_south_china_sea_km2": float(shelf_area.sum() / 1e6),
        "shelf_area_global_km2": HARRIS_GLOBAL_SHELF_KM2,
        "shelf_area_fraction_of_global_shelf": float(shelf_area.sum() / shelf_global_area),
        "shelf_fraction_of_south_china_sea_area": float(shelf_area.sum() / wet.sum()),
        "global_shelf_benthic_budget_Tg_yr": GLOBAL_SHELF_BUDGET_RANGE_TG_CH4_YR,
        "shelf_release_low_Tg_yr": float(grid.shelf_seabed_low_Tg_yr.sum()),
        "shelf_release_high_Tg_yr": float(grid.shelf_seabed_high_Tg_yr.sum()),
        "slope_release_Tg_yr": float(grid.slope_seepage_Tg_yr.sum()),
        "residual_background_release_Tg_yr": float(grid.residual_background_diffusion_Tg_yr.sum()),
        "combined_low_Tg_yr": float(grid.shelf_low_scenario_cell_release_Tg_yr.sum()),
        "combined_high_Tg_yr": float(grid.shelf_high_scenario_cell_release_Tg_yr.sum()),
        "diffusion_parameter_sensitivity_at_low_shelf_Tg_yr": [
            float(grid.shelf_seabed_low_Tg_yr.sum() + grid.slope_seepage_Tg_yr.sum()
                  + diffuse_release(grid, residual_area, column).sum())
            for column in ("flux_physical_low_mmol_m2_d", "flux_physical_high_mmol_m2_d")
        ],
    }
    return results, shelf_and_slope
