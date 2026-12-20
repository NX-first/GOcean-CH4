"""Reconstruct the 10 arcmin South China Sea contribution to the global atlas."""

import argparse
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from regional_diffusion import estimate_regional_flux
from regional_release import calculate, diffuse_release
from regional_water import Environment, refit_water


HERE = Path(__file__).resolve().parent
ATLAS_FIELDS = [
    "longitude", "latitude", "row", "column", "wet_fraction", "wet_area_m2", "water_depth_m",
    "bottom_ch4_nmol_l", "diffuse_upward_flux_mmol_m2_d", "support_weak",
    "flux_physical_low_mmol_m2_d", "flux_physical_high_mmol_m2_d",
]


def run(inputs, output):
    """Fit both components and return the cell-level atlas."""
    grid = pd.read_csv(inputs / "wet_grid_10min.csv")
    units = pd.read_csv(inputs / "water_units.csv")
    stations = pd.read_csv(inputs / "monitoring.csv")
    samples = pd.read_csv(inputs / "pore_water.csv")
    environment = Environment(inputs / "environment.npz")
    if grid.duplicated(["row", "column"]).any() or not grid.wet_area_m2.gt(0).all():
        raise ValueError("The target grid requires unique cells with positive wet area.")
    print(f"Fitting near-bottom concentrations for {len(grid):,} wet cells.", flush=True)
    used = refit_water(grid, units, stations, environment)
    print("Selecting regional cores and fitting gradients.", flush=True)
    fit, cores = estimate_regional_flux(grid, samples, environment=environment)
    profiles = pd.DataFrame(fit.attrs.pop("regional_profile_bins"))
    fit["diffuse_upward_flux_mmol_m2_d"] = fit.flux_mmol_m2_d.clip(lower=0)
    fit["support_weak"] = (
        fit.water_support_weak | ~fit.sediment_source_tier.isin(["local", "regional"])
        | fit.sediment_setting_extrapolated
    )
    # The archived workflow used a CSV handoff between fitting and mapping.
    # Preserve the same parser rounding in memory for cell-wise comparison.
    native = pd.read_csv(StringIO(fit[ATLAS_FIELDS].to_csv(index=False)))
    with np.load(inputs / "habitats.npz", allow_pickle=False) as areas:
        sensitivity, combined = calculate(native, areas)
    diffusion = diffuse_release(native, native.wet_area_m2.to_numpy()).sum()
    total = native.annual_cell_release_Tg.sum()
    summary = {
        "marine_cells": len(native),
        "marine_area_km2": float(native.wet_area_m2.sum() / 1e6),
        "compilation_units": len(units),
        "monitoring_stations": len(used),
        "donor_cores": len(cores),
        "profiles": int(profiles.profile_id.nunique()),
        "full_domain_diffusion_only_Tg_yr": float(diffusion),
        "combined_release_Tg_yr": float(total),
        "shelf_and_slope_scenario": combined,
        "slope_with_background_scenarios": sensitivity,
    }
    output.mkdir(parents=True, exist_ok=True)
    native.to_parquet(output / "scs_native_10min.parquet", index=False)
    diagnostics = [
        "row", "column", "bottom_ch4_nmol_l", "water_support_km", "water_support_weak",
        "sediment_profile_id", "sediment_source_tier", "sediment_profile_horizon_m",
        "sediment_support_km", "sediment_setting_extrapolated", "sediment_porosity",
        "gradient_mol_m4", "flux_mmol_m2_d", "support_weak",
    ]
    fit[diagnostics].rename(columns={"flux_mmol_m2_d": "signed_diffusion_mmol_m2_d"}).to_csv(
        output / "cell_diagnostics.csv", index=False
    )
    profiles.to_csv(output / "profile_bins.csv", index=False)
    cores.to_csv(output / "donor_cores.csv", index=False)
    (output / "regional_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"South China Sea diffusion only: {diffusion:.9f} Tg CH4 per year")
    print(f"South China Sea combined release: {total:.9f} Tg CH4 per year")
    return native


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "data", help="Regional data directory.")
    parser.add_argument("--output", type=Path, default=HERE / "results", help="Output directory.")
    args = parser.parse_args()
    run(args.inputs, args.output)
