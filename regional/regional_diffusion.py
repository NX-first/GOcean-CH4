"""Regional, bottom-water-constrained diffusive CH4 flux on a native SCS grid.

Compatible dissolved pore-water cores receive equal weights within 5 cm depth
bins, as in the manuscript's regional-profile method. Each binned profile is
anchored to its target cell's reconstructed bottom-water concentration. Weak
support flags distinguish profile depth, water depth and spatial extrapolation.
"""

from functools import lru_cache

import numpy as np
import pandas as pd


# Iversen & Jorgensen (1993), https://doi.org/10.1016/0016-7037(93)90368-7.
# Reference free-water diffusivity at 4 degC and salinity 20, with their clay/silt
# tortuosity correction. The scenario bounds do not include concentration error.
DIFFUSIVITY_M2_S = 0.87e-9
DIFFUSIVITY_RANGE_M2_S = (0.77e-9, 0.97e-9)
DEFAULT_POROSITY = 0.70
POROSITY_RANGE = (0.50, 0.90)
NMOL_L_TO_MOL_M3 = 1e-6
MOL_S_TO_MMOL_DAY = 1000.0 * 86400.0

SMARP_DOI = "10.5281/zenodo.10060904"
# Chuang et al. (2013) Tables 1-2, https://doi.org/10.1002/ggge.20168.
# Match network names to SMaRP IDs by coordinate and water depth in Table 1.
TAIWAN_SURFACE_POROSITY = {
    "coring:281": ("MD05-2911", 0.86),
    "coring:282": ("ORI-860-1", 0.56),
    "coring:283": ("ORI-860-21", 0.67),
}

CORE_COLUMNS = (
    "doi", "core_candidate", "longitude", "latitude", "water_depth_m",
    "sediment_depth_m", "concentration_mol_m3",
)


def distances_km(lon, lat, cores):
    """Great-circle distances from each grid cell to each core."""
    dlon = np.deg2rad(lon[:, None] - cores.longitude.to_numpy())
    dlat = np.deg2rad(lat[:, None] - cores.latitude.to_numpy())
    cos_lat = np.cos(np.deg2rad(lat[:, None])) * np.cos(np.deg2rad(cores.latitude.to_numpy()))
    haversine = np.sin(dlat / 2)**2 + cos_lat * np.sin(dlon / 2)**2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))


def flux_coefficient(porosity, diffusivity):
    tortuosity_squared = 1 + 3 * (1 - porosity)
    return porosity * diffusivity / tortuosity_squared * MOL_S_TO_MMOL_DAY


BIN_M = 0.05
HORIZONS_M = (0.20, 0.50, 1.0)
LOCAL_KM = 125.0
REGIONAL_KM = 500.0
LOCAL_DEPTH_FACTOR = 2.0
REGIONAL_DEPTH_FACTOR = 4.0
ESTUARY_LIMIT_M = 5.0
ESTUARY_LOCAL_KM = 15.0
MAX_CORES = 12
MIN_CORES = 3
MIN_BINS = 2
CORE_KEYS = CORE_COLUMNS[:5]
GRID_KEYS = ("water_depth_m", "wet_area_m2", "bottom_ch4_nmol_l", "water_support_km")
CORE_DIAGNOSTICS = (*CORE_KEYS, "site_id", "bottom_temperature_c", "porosity", "porosity_basis",
                    "n_rows_top_1m", "n_shallow_rows", "n_shallow_depths", "n_bins_top_20cm",
                    "n_bins_top_50cm", "n_bins_top_1m", "min_sediment_depth_m", "max_sediment_depth_m")


def _positive_pore_water(sediment):
    missing = set(CORE_COLUMNS).difference(sediment.columns)
    if missing:
        raise ValueError(f"Missing dissolved pore-water fields: {', '.join(sorted(missing))}")
    records = sediment.copy()
    records["doi"] = records.doi.fillna("").str.strip().str.lower()
    records["core_candidate"] = records.core_candidate.fillna("").astype(str).str.strip()
    if "porosity" not in records:
        records["porosity"] = np.nan
    for col in (*CORE_COLUMNS[2:], "porosity"):
        records[col] = pd.to_numeric(records[col], errors="coerce")

    # The original PANGAEA metadata and their SMaRP copies disagree. Only a
    # provenance-reviewed input that resolves the conflict may restore them.
    if "source_conflict_resolved" in records:
        resolved = records.source_conflict_resolved.astype("boolean").fillna(False)
    else:
        resolved = pd.Series(False, index=records.index)
    conflict = records.doi.eq("10.1594/pangaea.873871") | (
        records.doi.eq(SMARP_DOI) & records.core_candidate.isin(["coring:208", "coring:209"])
    )
    records = records.loc[
        records.core_candidate.ne("") & (~conflict | resolved)
        & records.longitude.between(-180, 180) & records.latitude.between(-90, 90)
        & np.isfinite(records.water_depth_m) & records.water_depth_m.gt(0)
        & records.sediment_depth_m.gt(0) & records.sediment_depth_m.le(HORIZONS_M[-1])
        & np.isfinite(records.concentration_mol_m3) & records.concentration_mol_m3.ge(0)
    ].copy()
    depth_roundoff = 1e-10
    records["depth_bin"] = np.ceil((records.sediment_depth_m - depth_roundoff) / BIN_M).clip(lower=1).astype(int)
    return records


def _core_porosity(rows, doi, core):
    measured = rows.loc[rows.porosity.between(0.2, 0.95), "porosity"]
    if len(measured):
        return float(measured.median()), "archive"
    if doi == SMARP_DOI and core in TAIWAN_SURFACE_POROSITY:
        return TAIWAN_SURFACE_POROSITY[core][1], "published_surface_estimate"
    return DEFAULT_POROSITY, "reference_scenario"


def prepare_regional_cores(sediment, environment=None):
    """Return one core row and two depth-bin arrays per independent core."""
    records = _positive_pore_water(sediment)
    metadata, depths, concentrations = [], [], []
    n_bins = int(round(HORIZONS_M[-1] / BIN_M))
    for identity, rows in records.groupby(list(CORE_KEYS), sort=True):
        doi, core, lon, lat, _ = identity
        means = rows.groupby("depth_bin")[["sediment_depth_m", "concentration_mol_m3"]].mean()
        means = means.reindex(range(1, n_bins + 1))
        depths.append(means.sediment_depth_m.to_numpy())
        concentrations.append(means.concentration_mol_m3.to_numpy())
        porosity, porosity_basis = _core_porosity(rows, doi, core)
        metadata.append({
            **dict(zip(CORE_KEYS, identity)),
            "site_id": f"{lon:.2f},{lat:.2f}",
            "bottom_temperature_c": np.nan,
            "porosity": porosity,
            "porosity_basis": porosity_basis,
            "n_rows_top_1m": len(rows),
            "n_shallow_rows": int(rows.sediment_depth_m.le(HORIZONS_M[0]).sum()),
            "n_shallow_depths": int(rows.loc[rows.sediment_depth_m.le(HORIZONS_M[0]), "sediment_depth_m"].nunique()),
            "n_bins_top_20cm": int(means.sediment_depth_m.iloc[:4].notna().sum()),
            "n_bins_top_50cm": int(means.sediment_depth_m.iloc[:10].notna().sum()),
            "n_bins_top_1m": int(means.sediment_depth_m.notna().sum()),
            "min_sediment_depth_m": float(rows.sediment_depth_m.min()),
            "max_sediment_depth_m": float(rows.sediment_depth_m.max()),
        })
    cores = pd.DataFrame(metadata, columns=CORE_DIAGNOSTICS)
    if len(cores) and environment is not None and "bottom_temperature_c" in environment.predictors:
        values = environment.sample(cores.longitude, cores.latitude)
        cores["bottom_temperature_c"] = values.bottom_temperature_c.to_numpy()
    return cores, np.asarray(depths).reshape(-1, n_bins), np.asarray(concentrations).reshape(-1, n_bins)


def _binned_profile(depths, concentrations):
    finite = np.isfinite(depths)
    n = finite.sum(axis=0)
    z = np.full(n.shape, np.nan)
    c = np.full(n.shape, np.nan)
    np.divide(np.nansum(depths, axis=0), n, out=z, where=n > 0)
    np.divide(np.nansum(concentrations, axis=0), n, out=c, where=n > 0)
    return z, c, n


def _gradient(z, c, boundary):
    """Effective slope in mol m^-4 with z positive downward."""
    return float(np.dot(z, c - boundary) / np.dot(z, z))


def _select_profile(rank, distances, ratios, same_setting, radius, binned, profile):
    """Find the highest available support tier with a multi-bin profile."""
    valid_local = same_setting & (distances <= radius) & (ratios <= LOCAL_DEPTH_FACTOR)
    valid_near = same_setting & (distances <= REGIONAL_KM) & (ratios <= REGIONAL_DEPTH_FACTOR)
    valid_depth = same_setting & (ratios <= REGIONAL_DEPTH_FACTOR)
    tiers = (
        ("local", valid_local, MIN_CORES),
        ("regional", valid_near, MIN_CORES),
        ("basin_depth_matched", valid_depth, MIN_CORES),
        ("basin_same_setting", same_setting, MIN_CORES),
        ("basin_any_setting", np.ones_like(same_setting), MIN_CORES),
        ("sparse_depth_matched", valid_depth, 1),
        ("sparse_same_setting", same_setting, 1),
        ("sparse_any_setting", np.ones_like(same_setting), 1),
    )
    # At the same profile horizon, prefer the geographically closest tier.
    # Seek wider local horizons before assuming an entirely different setting.
    for tier_slice in (tiers[:2], tiers[2:4], tiers[4:]):
        for horizon, has_window in zip(HORIZONS_M, binned):
            for tier, valid, min_cores in tier_slice:
                candidates = rank[valid[rank] & has_window[rank]]
                if len(candidates) < min_cores:
                    continue
                ids = tuple(sorted(candidates[:MAX_CORES]))
                z, _, _ = profile(ids, horizon)
                if len(z) >= MIN_BINS:
                    return tier, ids, horizon
                for candidate in candidates[MAX_CORES:]:
                    expanded = tuple(sorted((*candidates[:MAX_CORES - 1], candidate)))
                    z, _, _ = profile(expanded, horizon)
                    if len(z) >= MIN_BINS:
                        return tier, expanded, horizon

    # No multibin group exists. A single regional bin gives only a secant.
    for tier, valid, _ in tiers:
        ids = rank[valid[rank]][:MAX_CORES]
        if len(ids):
            return f"secant_{tier}", tuple(sorted(ids)), HORIZONS_M[-1]
    return None


def _model_fields(grid):
    numeric = (
        "gradient_mol_m4", "flux_mmol_m2_d", "flux_physical_low_mmol_m2_d",
        "flux_physical_high_mmol_m2_d", "flux_core_jackknife_low_mmol_m2_d",
        "flux_core_jackknife_high_mmol_m2_d", "flux_20cm_mmol_m2_d",
        "flux_50cm_mmol_m2_d", "flux_100cm_mmol_m2_d", "flux_shallowest_bin_mmol_m2_d",
        "flux_equal_site_mmol_m2_d",
        "nearest_sediment_km", "sediment_support_km", "sediment_farthest_donor_km",
        "sediment_depth_ratio", "sediment_farthest_donor_depth_ratio",
        "sediment_water_depth_min_m", "sediment_water_depth_max_m",
        "sediment_profile_horizon_m", "sediment_profile_shallowest_m",
        "sediment_profile_deepest_m", "sediment_porosity_fraction_reported",
        "sediment_porosity", "sediment_profile_rmse_mol_m3",
    )
    n = len(grid)
    outputs = {col: np.full(n, np.nan) for col in numeric}
    for name in ("sediment_matched_core_count", "sediment_matched_site_count", "sediment_profile_bin_count",
                 "sediment_min_cores_per_bin", "sediment_multiple_bin_core_count"):
        outputs[name] = np.zeros(n, dtype=int)
    for name in ("sediment_support_class", "sediment_source_tier", "sediment_profile_id"):
        outputs[name] = np.full(n, "unsupported", dtype=object)
    boundary_weak = ~np.isfinite(grid.water_support_km) | grid.water_support_km.gt(LOCAL_KM)
    if "water_support_weak" in grid:
        boundary_weak |= grid.water_support_weak.fillna(True).astype(bool)
    outputs["water_support_weak"] = boundary_weak.to_numpy()
    for name in ("flux_support_weak", "sediment_spatial_extrapolated", "sediment_bathymetry_extrapolated",
                 "sediment_outside_selected_depth_range", "sediment_horizon_extended",
                 "sediment_setting_extrapolated", "sediment_near_surface_gap"):
        outputs[name] = np.ones(n, dtype=bool)
    return outputs


def estimate_regional_flux(grid, sediment, *, environment=None):
    """Return a regional signed flux field and a diagnostic table for donor cores.

    A local, multi-core profile in the upper 20 cm offers the strongest
    sediment support. Wider spatial or depth windows are flagged independently;
    every fitted field uses the target grid cell's water-side boundary.
    """
    lon_col = "lon" if "lon" in grid else "longitude"
    lat_col = "lat" if "lat" in grid else "latitude"
    missing = set((*GRID_KEYS, lon_col, lat_col)).difference(grid.columns)
    if missing:
        raise ValueError(f"Missing target-grid fields: {', '.join(sorted(missing))}")
    cores, depths, concentrations = prepare_regional_cores(sediment, environment)
    outputs = _model_fields(grid)
    if cores.empty:
        return grid.assign(**outputs), cores

    @lru_cache(maxsize=8192)
    def profile(ids, horizon):
        z, c, count = _binned_profile(depths[list(ids)], concentrations[list(ids)])
        valid = np.isfinite(z) & (z <= horizon)
        return z[valid], c[valid], count[valid]

    arrays = grid.loc[:, list(GRID_KEYS)].to_numpy(dtype=float)
    cell_depth, area, water_nmol, _ = arrays.T
    water_c = water_nmol * NMOL_L_TO_MOL_M3
    cell_lon, cell_lat = grid[lon_col].to_numpy(dtype=float), grid[lat_col].to_numpy(dtype=float)
    distances = distances_km(cell_lon, cell_lat, cores)
    outputs["nearest_sediment_km"] = distances.min(axis=1)
    core_depth = cores.water_depth_m.to_numpy()
    core_temp = cores.bottom_temperature_c.to_numpy()
    target_temp = grid.get("bottom_temperature_c", pd.Series(np.nan, index=grid.index)).to_numpy()
    core_phi = cores.porosity.to_numpy()
    core_phi_known = cores.porosity_basis.ne("reference_scenario").to_numpy()
    core_site = cores.site_id.to_numpy()
    core_estuary = core_depth <= ESTUARY_LIMIT_M
    binned = [np.any(depths <= horizon, axis=1) for horizon in HORIZONS_M]
    profile_ids = {}
    bin_records = []
    eligible = np.flatnonzero(
        np.isfinite(cell_depth) & (cell_depth > 0) & np.isfinite(area) & (area > 0)
        & np.isfinite(water_c) & (water_c >= 0) & np.isfinite(cell_lon) & np.isfinite(cell_lat)
    )

    @lru_cache(maxsize=4096)
    def equal_site_profile(ids, horizon):
        groups = []
        selected_ids = np.asarray(ids)
        for site in np.unique(core_site[selected_ids]):
            site_ids = selected_ids[core_site[selected_ids] == site]
            groups.append(_binned_profile(depths[site_ids], concentrations[site_ids])[:2])
        site_depths, site_concentrations = zip(*groups)
        z, c, _ = _binned_profile(np.asarray(site_depths), np.asarray(site_concentrations))
        valid = np.isfinite(z) & (z <= horizon)
        return z[valid], c[valid]

    for i in eligible:
        ratio = np.maximum(cell_depth[i] / core_depth, core_depth / cell_depth[i])
        is_estuary = cell_depth[i] <= ESTUARY_LIMIT_M
        same_setting = is_estuary == core_estuary
        radius = ESTUARY_LOCAL_KM if is_estuary else LOCAL_KM
        temp_penalty = np.where(np.isfinite(target_temp[i] - core_temp), ((target_temp[i] - core_temp) / 10)**2, 0)
        metric = (distances[i] / LOCAL_KM)**2 + np.log2(ratio)**2 + temp_penalty
        rank = np.argsort(metric, kind="stable")
        selected = _select_profile(rank, distances[i], ratio, same_setting, radius, binned, profile)
        if selected is None:
            continue
        tier, ids, horizon = selected
        donor_ids = np.asarray(ids)
        z, c, n_bin = profile(ids, horizon)
        boundary = water_c[i]
        gradient = _gradient(z, c, boundary)
        phi = float(np.mean(core_phi[donor_ids]))
        factor = flux_coefficient(phi, DIFFUSIVITY_M2_S)
        flux = gradient * factor
        nearest = donor_ids[distances[i, donor_ids].argmin()]
        n_sites = len(np.unique(core_site[donor_ids]))
        min_depth, max_depth = core_depth[donor_ids].min(), core_depth[donor_ids].max()
        spatial_gap = bool((distances[i, donor_ids] > radius).any())
        bathymetric_gap = bool((ratio[donor_ids] > LOCAL_DEPTH_FACTOR).any())
        setting_gap = bool((~same_setting[donor_ids]).any())
        longer_horizon = bool(horizon > HORIZONS_M[0])
        surface_gap = bool(z[0] > BIN_M)
        secant = len(z) < MIN_BINS
        strict_sediment = not (spatial_gap or bathymetric_gap or setting_gap or longer_horizon or surface_gap
                               or secant or len(ids) < MIN_CORES or n_sites < 2)

        profile_key = ids, horizon
        if profile_key not in profile_ids:
            profile_id = f"SCS-P{len(profile_ids) + 1:04d}"
            profile_ids[profile_key] = profile_id
            core_ids = " | ".join(f"{cores.iloc[j].doi}#{cores.iloc[j].core_candidate}" for j in ids)
            for bin_depth, bin_c, bin_count in zip(z, c, n_bin):
                bin_records.append({"profile_id": profile_id, "horizon_m": horizon,
                                    "sediment_depth_m": float(bin_depth), "concentration_mol_m3": float(bin_c),
                                    "n_cores_in_bin": int(bin_count), "n_cores": len(ids),
                                    "n_sites": n_sites, "cores": core_ids})
        sensitivities = [gradient * flux_coefficient(
            np.mean(np.where(core_phi_known[donor_ids], core_phi[donor_ids], scenario_phi)), d0,
        ) for scenario_phi in POROSITY_RANGE for d0 in DIFFUSIVITY_RANGE_M2_S]
        values = {
            "sediment_profile_id": profile_ids[profile_key],
            "sediment_support_class": ("single_bin_secant" if secant else
                                       "local_multibin" if strict_sediment else "regional_multibin_extrapolated"),
            "sediment_source_tier": tier,
            "sediment_matched_core_count": len(ids),
            "sediment_matched_site_count": n_sites,
            "sediment_profile_bin_count": len(z),
            "sediment_min_cores_per_bin": int(n_bin.min()),
            "sediment_multiple_bin_core_count": int(((depths[donor_ids] <= horizon).sum(axis=1) >= 2).sum()),
            "sediment_support_km": distances[i, nearest],
            "sediment_farthest_donor_km": distances[i, donor_ids].max(),
            "sediment_depth_ratio": ratio[nearest],
            "sediment_farthest_donor_depth_ratio": ratio[donor_ids].max(),
            "sediment_water_depth_min_m": min_depth,
            "sediment_water_depth_max_m": max_depth,
            "sediment_profile_horizon_m": horizon,
            "sediment_profile_shallowest_m": z[0],
            "sediment_profile_deepest_m": z[-1],
            "sediment_porosity_fraction_reported": core_phi_known[donor_ids].mean(),
            "sediment_porosity": phi,
            "sediment_profile_rmse_mol_m3": np.sqrt(np.mean((c - boundary - gradient * z)**2)),
            "sediment_spatial_extrapolated": spatial_gap,
            "sediment_bathymetry_extrapolated": bathymetric_gap,
            "sediment_outside_selected_depth_range": not min_depth <= cell_depth[i] <= max_depth,
            "sediment_horizon_extended": longer_horizon,
            "sediment_setting_extrapolated": setting_gap,
            "sediment_near_surface_gap": surface_gap,
            "flux_support_weak": not strict_sediment or outputs["water_support_weak"][i],
            "gradient_mol_m4": gradient,
            "flux_mmol_m2_d": flux,
            "flux_physical_low_mmol_m2_d": min(flux, *sensitivities),
            "flux_physical_high_mmol_m2_d": max(flux, *sensitivities),
            "flux_shallowest_bin_mmol_m2_d": (c[0] - boundary) / z[0] * factor,
        }
        site_z, site_c = equal_site_profile(ids, horizon)
        if len(site_z) >= MIN_BINS:
            values["flux_equal_site_mmol_m2_d"] = _gradient(site_z, site_c, boundary) * factor
        for sensitivity_horizon, name in zip(HORIZONS_M, ("flux_20cm_mmol_m2_d", "flux_50cm_mmol_m2_d", "flux_100cm_mmol_m2_d")):
            sz, sc, _ = profile(ids, sensitivity_horizon)
            if len(sz) >= MIN_BINS:
                values[name] = _gradient(sz, sc, boundary) * factor
        if len(ids) >= MIN_CORES:
            jackknife = []
            for omitted in ids:
                retained = tuple(j for j in ids if j != omitted)
                jz, jc, _ = profile(retained, horizon)
                if len(jz) >= MIN_BINS:
                    jf = flux_coefficient(np.mean(core_phi[list(retained)]), DIFFUSIVITY_M2_S)
                    jackknife.append(_gradient(jz, jc, boundary) * jf)
            if len(jackknife) >= 2:
                values["flux_core_jackknife_low_mmol_m2_d"] = min(jackknife)
                values["flux_core_jackknife_high_mmol_m2_d"] = max(jackknife)
        for col, value in values.items():
            outputs[col][i] = value

    result = grid.assign(**outputs)
    result.attrs["regional_profile_bins"] = bin_records
    return result, cores
