"""Refit the R4 random forests and integrate annual methane fluxes on the ocean grid."""

import argparse
import calendar
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline


DATA = Path(__file__).resolve().parent / "data"
XYZ = ["x", "y", "z"]
FEATURES = XYZ + ["log_bathy", "temp", "salt"]
SEED = 927
N = 24
DAYS = np.array([
    np.mean([calendar.monthrange(y, month)[1] for y in range(1991, 2021)])
    for month in range(1, 13)
])
MASS = 16.043  # mg CH4 per mmol
B = [0.201, 0.251, 0.301]
GAMMA = [1.0, 1.25, 1.5]
PHI = [0.5, 0.7, 0.9]
D0 = [v * 1e-9 for v in (0.77, 0.87, 0.97)]


def read_table(filename):
    frame = pd.read_csv(DATA / filename, float_precision="round_trip")
    # Recover the original grid precision before environmental matching and fitting.
    for field in ("area", "bathy", "log_bathy", "salt", "temp"):
        if field in frame:
            frame[field] = frame[field].astype("float32")
    return frame


def forest(i, jobs):
    """Train-only imputation and a fixed-seed random forest."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestRegressor(
            n_estimators=100, min_samples_leaf=3, max_features=0.8,
            random_state=SEED + i, n_jobs=jobs,
        ),
    )


def water_ensemble(kind, grid, jobs):
    """Refit one forest per spatial block bootstrap. Units are nmol CH4 per L."""
    water = read_table(kind + "_training_units.csv")
    blocks = water.hotspot.unique()
    expected = {"bottom": 8738, "surface": 4145}
    if len(water) != expected[kind] or len(blocks) != 32:
        raise ValueError("Unexpected water training units or block count for " + kind)
    grouped = {key: water.loc[water.hotspot == key] for key in blocks}
    rng = np.random.default_rng(SEED)
    predictions = []
    for i in range(N):
        chosen = rng.choice(blocks, len(blocks), replace=True)
        boot = pd.concat([grouped[key] for key in chosen], ignore_index=True)
        log_y = np.log1p(boot.target.to_numpy())
        model = forest(i, jobs).fit(boot[FEATURES], log_y)
        # Correct retransformation using the in-bag training residuals.
        smear = np.exp(log_y - model.predict(boot[FEATURES])).mean()
        predictions.append(np.maximum(np.exp(model.predict(grid[FEATURES])) * smear - 1, 0))
        if (i + 1) % 6 == 0:
            print(f"{kind.capitalize()} water: fitted {i + 1}/{N}", flush=True)
    return np.asarray(predictions, dtype="float32")


def regional_labels(grid, bottom):
    """Match bottom boundaries and derive signed upward flux in mmol CH4 m-2 d-1."""
    regions = read_table("sediment_regions.csv")
    bins = read_table("sediment_regional_profiles.csv")
    matching = XYZ + ["bathy", "target"]
    # Boundary matching uses all bottom microcells, including eight outside
    # the 150 km environmental predictor screen used for model training.
    pool = pd.concat([
        read_table("bottom_training_units.csv")[matching],
        read_table("extra_boundary_units.csv")[matching],
    ], ignore_index=True)
    labels, concentrations, counts = [], [], []
    for row in regions.itertuples():
        center = np.array([row.x, row.y, row.z])
        chord = np.linalg.norm(pool[XYZ].to_numpy() - center, axis=1)
        km = 2 * np.arcsin(np.minimum(chord / 2, 1)) * 6371
        log_depth_gap = np.abs(np.log1p(pool.bathy) - np.log1p(row.matching_depth_m))
        near = pool[(km <= 500) & (log_depth_gap <= np.log(4))]
        if len(near):
            boundary = float(near.target.median()) * 1e-6
        else:
            j = np.argmin(np.linalg.norm(grid[XYZ].to_numpy() - center, axis=1))
            boundary = float(np.median(bottom[:, j])) * 1e-6
        counts.append(len(near))
        concentrations.append(boundary)

        group = bins.loc[(bins.hotspot == row.hotspot) & (bins.depth_m > 0)]
        z = group.depth_m.to_numpy()
        offset = group.concentration_mol_m3.to_numpy() - boundary
        slope = float(np.sum(z * offset) / np.sum(z**2))
        coefficient = row.phi * 0.87e-9 / (1 + 3 * (1 - row.phi)) * 86400 * 1000
        labels.append(slope * coefficient)
    if len(regions) != 41 or counts.count(0) != 9:
        raise ValueError("Unexpected sediment training regions or boundary matches")
    return regions.assign(
        n_bottom=counts, bottom_c_mol_m3=concentrations, flux_mmol_m2_d=labels,
    )


def sediment_ensemble(grid, regions, jobs):
    """Predict signed sediment-water flux with spatial resampling and parameter cycling."""
    rng = np.random.default_rng(SEED)
    predictions = []
    for i in range(N):
        boot = regions.iloc[rng.choice(len(regions), len(regions), replace=True)]
        model = forest(i, jobs).fit(boot[FEATURES], np.arcsinh(boot.flux_mmol_m2_d / 0.01))
        flux = np.sinh(model.predict(grid[FEATURES])) * 0.01
        phi, d = PHI[i % 3], D0[(i // 3) % 3]
        transport = phi * d / (1 + 3 * (1 - phi))
        flux *= transport / (0.7 * 0.87e-9 / (1 + 3 * (1 - 0.7)))
        predictions.append(flux)
    print(f"Sediment: fitted {N}/{N}", flush=True)
    return np.asarray(predictions, dtype="float32")


def gas_flux(forcing, surface):
    """Calculate monthly sea-air fluxes with positive sign toward the atmosphere."""
    t, s = forcing["T_degC"], forcing["salinity"]
    wind, pressure = forcing["wind_m_s"], forcing["pressure_Pa"]
    ice, xair = forcing["ice_fraction"], forcing["air_ppb"] * 1e-9
    valid = np.all(
        (t >= 0) & (t <= 30) & (s >= 0) & (s <= 40) & np.isfinite(wind)
        & np.isfinite(ice) & np.isfinite(pressure) & np.isfinite(xair), axis=0,
    )
    T = (t + 273.15) / 100
    k0 = np.exp(
        -68.8862 + 101.4956 / T + 28.7314 * np.log(T)
        + s * (-0.076146 + 0.043970 * T - 0.006872 * T * T)
    ) / (8.205736608e-5 * 273.15)
    vapor = np.exp(24.4543 - 67.4509 / T - 4.8489 * np.log(T) - 0.000544 * s)
    ceq = k0 * xair * (pressure / 101325 - vapor)
    sc = 2101.2 - 131.54 * t + 4.4931 * t * t - 0.08676 * t**3 + 0.00070663 * t**4
    cs = surface * 1e-6  # nmol/L to mol/m3
    monthly = np.empty((N, 12, len(valid)), dtype="float32")
    for i in range(N):
        transfer = 0.24 * B[(i // 3) % 3] * wind**2 * GAMMA[i % 3] * (sc / 660)**(-0.5)
        monthly[i] = 1000 * transfer * (cs[i][None, :] - ceq) * (1 - ice)
    monthly[:, :, ~valid] = np.nan
    return monthly, valid


def refit(out, jobs=2, diagnostics=None):
    """Write one annual field per ensemble member in the R4 grid order."""
    grid = read_table("grid.csv.gz")
    ids = grid.grid_id.to_numpy()
    excluded = grid.longitude.between(44, 58) & grid.latitude.between(36, 50)
    if not grid.grid_id.is_unique or len(grid) != 45949 or excluded.any():
        raise ValueError("Unexpected R4 domain or grid IDs")
    bottom = water_ensemble("bottom", grid, jobs)
    regions = regional_labels(grid, bottom)
    sediment = sediment_ensemble(grid, regions, jobs)
    surface = water_ensemble("surface", grid, jobs)
    with np.load(DATA / "forcing.npz", allow_pickle=False) as forcing:
        np.testing.assert_array_equal(forcing["grid_id"], ids)
        monthly, valid = gas_flux(forcing, surface)
    if valid.sum() != 29173:
        raise ValueError("Unexpected number of valid sea-air cells")
    annual_s = sediment.astype(float) * (DAYS.sum() * MASS)
    annual_a = np.einsum("m,imn->in", DAYS, monthly) * MASS
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as stream:
        np.savez_compressed(stream, grid_id=ids, sediment_mg_m2_yr=annual_s, air_mg_m2_yr=annual_a)
    area = grid.area.to_numpy(dtype=float)
    totals_s = annual_s @ area * 1e-15
    totals_a = annual_a[:, valid] @ area[valid] * 1e-15
    print(f"Median sediment-water budget: {np.median(totals_s):.6f} Tg CH4/yr")
    print(f"Median sea-air budget: {np.median(totals_a):.6f} Tg CH4/yr")
    if diagnostics:
        folder = Path(diagnostics)
        folder.mkdir(parents=True, exist_ok=True)
        regions.to_csv(folder / "fitted_sediment_regions.csv", index=False)
        pd.DataFrame({
            "member": np.arange(N), "sediment_Tg_yr": totals_s, "air_Tg_yr": totals_a,
        }).to_csv(folder / "annual_totals.csv", index=False)
        np.savez_compressed(
            folder / "intermediate_fields.npz", grid_id=ids, bottom_nmol_L=bottom,
            surface_nmol_L=surface, sediment_mmol_m2_d=sediment,
            air_monthly_mmol_m2_d=monthly, month_days=DAYS,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Output annual members NPZ file")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel tree workers")
    parser.add_argument("--diagnostics", type=Path, help="Optional intermediate output folder")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be a positive integer")
    refit(args.out, args.jobs, args.diagnostics)


if __name__ == "__main__":
    main()
