"""Reproduce R4 global methane exchange and the combined seafloor release scenario."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from integrate import summarize
from release import build_grid, regional_summaries

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="ascii")


def check_params(params):
    low, high = params["shelf_bounds_Tg_CH4_yr"]
    a, mode, b = params["slope_multiplier_min_mode_max"]
    if not (0 < low <= high and 0 < a <= mode <= b):
        raise ValueError("Check the shelf bounds and slope multiplier order.")
    for key in ("shelf_area_km2", "slope_area_km2", "slope_nominal_Tg_CH4_yr"):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"Expected a finite positive value for {key}.")
    if not isinstance(params["draws_per_scenario"], int) or params["draws_per_scenario"] < 1:
        raise ValueError("The draw count must be a positive integer.")


def read_members(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in ("grid_id", "sediment_mg_m2_yr", "air_mg_m2_yr")}


def get_fields(args):
    if not args.refit:
        print("Reading the archived R4 fields.", flush=True)
        return read_members(INPUTS / "annual_members.npz"), pd.read_parquet(INPUTS / "scs_native_10min.parquet")
    folder = args.output
    annual = folder / "annual_members.npz"
    command = [sys.executable, "-B", str(ROOT / "baseline/refit.py"),
               "--out", str(annual), "--jobs", str(args.jobs)]
    if args.diagnostics:
        command += ["--diagnostics", str(folder / "baseline_diagnostics")]
    subprocess.run(command, check=True)
    subprocess.run([sys.executable, "-B", str(ROOT / "regional/run_regional.py"),
                    "--output", str(folder / "regional")], check=True)
    members = read_members(annual)
    native = pd.read_parquet(folder / "regional/scs_native_10min.parquet")
    if args.verify:
        archived = read_members(INPUTS / "annual_members.npz")
        np.testing.assert_array_equal(members["grid_id"], archived["grid_id"])
        for key in ("sediment_mg_m2_yr", "air_mg_m2_yr"):
            np.testing.assert_allclose(members[key], archived[key], rtol=1e-7, atol=1e-9, err_msg=key)
            print(f"Maximum absolute difference in {key}: {np.nanmax(abs(members[key]-archived[key])):.4g}")
        prior = pd.read_parquet(INPUTS / "scs_native_10min.parquet")
        pd.testing.assert_frame_equal(native, prior, check_dtype=False, check_exact=False,
                                      rtol=1e-8, atol=1e-11)
        print("All 25 native South China Sea fields passed comparison.")
    return members, native


def update_distances(ocean, verify_distances):
    """Recompute support distances from the two training coordinate sets."""
    from sklearn.neighbors import BallTree

    cells = np.deg2rad(ocean[["lat_degN", "lon_degE"]].to_numpy())
    for prefix, filename, label in (
        ("SWI", "sediment_regions.csv", "hotspot"),
        ("AIR", "surface_training_units.csv", "row_id"),
    ):
        observations = pd.read_csv(ROOT / "baseline/data" / filename, float_precision="round_trip")
        points = np.deg2rad(observations[["latitude", "longitude"]].to_numpy())
        angles, indices = BallTree(points, metric="haversine").query(cells, k=1)
        distance = 6371 * angles[:, 0]
        if verify_distances:
            np.testing.assert_allclose(distance, ocean[prefix + "_distance_km"], rtol=0, atol=1e-7)
        ocean[prefix + "_distance_km"] = distance
        ocean[prefix + "_nearest_" + label] = observations[label].to_numpy()[indices[:, 0]]


def hotspot_table(regions):
    """Select the eight highest combined totals and include the global aggregate."""
    world = regions.loc[regions.region_id == "global"]
    seas = regions.loc[regions.region_id != "global"].nlargest(8, "combined_release_Tg_yr")
    t = pd.concat([world, seas], ignore_index=True)
    return pd.DataFrame({
        "Region": t.region,
        "Sites": t.shallow_sediment_coordinates,
        "Area (million km2)": (t.wet_area_km2 / 1e6).round(3),
        "Diffusive flux (Tg CH4 yr-1)": t.diffusion_Tg_yr.round(3),
        "Combined release (Tg CH4 yr-1)": t.combined_release_Tg_yr.round(3),
        "Density (kg CH4 km-2 yr-1)": t.combined_release_kg_km2_yr.round(1),
        "Top 10% share (%)": (t.top_decile_release_share * 100).round(1),
    })


def verify(output):
    """Check scientific outputs against independent R4 tables after serialization."""
    for name in ("regional_budgets", "basin_budgets", "depth_support"):
        expected = pd.read_csv(ROOT / "expected" / (name + ".csv"), float_precision="round_trip")
        result = pd.read_csv(output / (name + ".csv"), float_precision="round_trip")
        pd.testing.assert_frame_equal(result[expected.columns], expected, check_dtype=False,
                                      check_exact=False, rtol=1e-8, atol=1e-10)
        print(f"Passed {name}: {len(expected)} rows, {len(expected.columns)} columns.")
    expected_table = pd.read_csv(ROOT / "expected/table1.csv")
    pd.testing.assert_frame_equal(pd.read_csv(output / "table1.csv"), expected_table, check_dtype=False)
    print("Passed the global row and all eight named seas in Table 1.")


def run(args):
    params = json.loads(args.scenario.read_text(encoding="utf-8-sig"))
    check_params(params)
    args.output.mkdir(exist_ok=True, parents=True)
    out = args.output
    members, native = get_fields(args)
    ocean = pd.read_parquet(INPUTS / "ocean_grid.parquet")
    update_distances(ocean, args.verify)
    baseline, ranked, basins, coverage = summarize(ocean, members)
    print("Combining regional and global fields and sampling the release scenarios.", flush=True)
    habitats = pd.read_parquet(INPUTS / "outside_areas.parquet")
    grid, native = build_grid(baseline, native, habitats, params)
    regions = regional_summaries(grid, native, INPUTS, members, params)
    world = regions.set_index("region_id").loc["global"]
    scs = regions.set_index("region_id").loc["south_china_sea"]
    np.testing.assert_allclose(
        [world.combined_release_Tg_yr, world.diffusion_Tg_yr, world.combined_release_Tg_yr],
        [grid.atlas_combined_release_Tg_yr.sum(), grid.atlas_diffusion_Tg_yr.sum(),
         world.shelf_Tg_yr + world.slope_Tg_yr + world.background_diffusion_Tg_yr], rtol=1e-11,
    )
    grid.reset_index().to_parquet(out / "global_flux_1deg.parquet", index=False)
    fields = ["grid_id", "row", "column", "longitude", "latitude", "wet_area_m2",
              "bottom_ch4_nmol_l", "support_weak", "swi_diffusion_upward_Tg_yr",
              "shelf_seabed_low_Tg_yr", "slope_seepage_Tg_yr",
              "residual_background_diffusion_Tg_yr", "annual_cell_release_Tg"]
    native[fields].rename(columns={"annual_cell_release_Tg": "combined_release_Tg_yr"}).to_csv(
        out / "south_china_sea.csv", index=False
    )
    for name, table in [("annual_totals", ranked), ("basin_budgets", basins),
                        ("depth_support", coverage), ("regional_budgets", regions),
                        ("table1", hotspot_table(regions))]:
        table.to_csv(out / (name + ".csv"), index=False)
    save_json(out / "scenario_used.json", params)
    summary = {
        "mode": "refit" if args.refit else "archived fields",
        "global_wet_cells": len(grid), "sea_air_valid_cells": int(grid.AIR_valid.sum()),
        "south_china_sea_cells": len(native),
        "annual_Tg_CH4": {
            "sediment_water_baseline": float(world.baseline_diffusion_Tg_yr),
            "sea_air_baseline": float(world.sea_air_Tg_yr),
            "global_diffusion_with_native_south_china_sea": float(world.diffusion_Tg_yr),
            "global_combined_release": float(world.combined_release_Tg_yr),
            "south_china_sea_diffusion": float(scs.diffusion_Tg_yr),
            "south_china_sea_combined_release": float(scs.combined_release_Tg_yr),
        },
    }
    if args.verify:
        verify(out)
    summary["verification"] = "passed" if args.verify else "not requested"
    save_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="Result directory")
    parser.add_argument("--refit", action="store_true", help="Refit global and regional models before integration")
    parser.add_argument("--jobs", type=int, default=2, help="Number of parallel workers for global forests")
    parser.add_argument("--diagnostics", action="store_true", help="Save intermediate global fields during refitting")
    parser.add_argument("--scenario", type=Path, default=INPUTS / "scenario.json", help="Release parameters in JSON")
    parser.add_argument("--verify", action="store_true", help="Compare the default configuration against R4")
    options = parser.parse_args()
    options.output = options.output.resolve()
    if options.jobs < 1 or (options.diagnostics and not options.refit):
        parser.error("Use a positive worker count. Diagnostics require --refit.")
    if options.output == ROOT or any(p in (options.output, *options.output.parents)
                                     for p in (INPUTS, ROOT / "expected", ROOT / "baseline", ROOT / "regional")):
        parser.error("Use a separate results directory.")
    run(options)

