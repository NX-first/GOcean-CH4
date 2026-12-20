"""Estimate bottom-water methane from depth-resolved regional training units."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor


EARTH_KM = 6371.0088
SUPPORT_KM = 125.0


class Environment:
    """Look up bottom temperature in the cached 10 arcmin wet grid."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as fields:
            self.x = fields["longitude_edges"]
            self.y = fields["latitude_edges"]
            self.wet = fields["wet_area_m2"] > 0
            self.predictors = {"bottom_temperature_c": fields["predictor_bottom_temperature_c"]}

    def sample(self, longitude, latitude):
        col = np.searchsorted(self.x, longitude, side="right") - 1
        row = np.searchsorted(self.y, latitude, side="right") - 1
        ny, nx = self.wet.shape
        valid = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
        wet = valid.copy()
        wet[valid] = self.wet[row[valid], col[valid]]
        temp = np.full(len(row), np.nan)
        temp[wet] = self.predictors["bottom_temperature_c"][row[wet], col[wet]]
        return pd.DataFrame({"column": np.where(valid, col, -1), "row": np.where(valid, row, -1),
                             "bottom_temperature_c": temp})


def xyz(longitude, latitude):
    lon, lat = np.deg2rad(longitude), np.deg2rad(latitude)
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def arc_km(chord):
    return 2 * EARTH_KM * np.arcsin(np.minimum(chord / 2, 1))


def assign_grid_temperature(points, grid, environment):
    """Attach the target-cell covariate, with a short wet-cell coastal fallback."""
    lookup = environment.sample(points.longitude, points.latitude)
    wet_temperature = grid.set_index(["row", "column"]).bottom_temperature_c
    keys = pd.MultiIndex.from_frame(lookup[["row", "column"]])
    values = wet_temperature.reindex(keys).to_numpy().copy()
    missing = ~np.isfinite(values)
    if missing.any():
        tree = cKDTree(xyz(grid.longitude, grid.latitude))
        distance, nearest = tree.query(xyz(points.longitude[missing], points.latitude[missing]))
        values[missing] = np.where(arc_km(distance) <= 20, grid.bottom_temperature_c.to_numpy()[nearest], np.nan)
    return values


def predictor_matrix(frame):
    position = xyz(frame.longitude, frame.latitude)
    return np.column_stack((position, np.log1p(frame.water_depth_m), np.log1p(frame.sample_depth_m),
                            frame.depth_fraction, frame.bottom_temperature_c))


def estimate(training, target):
    """Predict typical concentrations from median trees in log(1 + CH4) space."""
    estimator = RandomForestRegressor(n_estimators=240, min_samples_leaf=3, max_features=0.85,
                                      criterion="absolute_error", random_state=927, n_jobs=1)
    x = predictor_matrix(training)
    y = np.log1p(training.concentration_nmol_l.to_numpy())
    weights = training.sample_weight.to_numpy()
    estimator.fit(x, y, sample_weight=weights)
    return np.maximum(0, np.expm1(estimator.predict(predictor_matrix(target))))


def water_support(units, cells):
    """Use near-bed constraints and a factor-of-two depth match to flag weak areas."""
    sites = units.loc[units.near_bed].drop_duplicates(["longitude", "latitude", "water_depth_m"])
    if sites.empty:
        return np.full(len(cells), np.inf)
    coordinates = xyz(cells.longitude, cells.latitude)
    site_positions = xyz(sites.longitude, sites.latitude)
    reference_depth = np.log2(sites.water_depth_m.to_numpy() + 20)
    match = np.abs(np.log2(cells.water_depth_m.to_numpy() + 20)[:, None] - reference_depth) <= 1
    chord = np.linalg.norm(coordinates[:, None, :] - site_positions[None, :, :], axis=2)
    return np.min(np.where(match, arc_km(chord), np.inf), axis=1)


def refit_water(grid, units, stations, environment):
    stations = stations.loc[stations.eligible].copy()
    stations["bottom_temperature_c"] = assign_grid_temperature(stations, grid, environment)
    stations = stations.dropna(subset=["bottom_temperature_c"])
    stations["sample_depth_m"] = stations.sample_depth_m.fillna(stations.water_depth_m)
    stations["depth_fraction"] = (stations.sample_depth_m / stations.water_depth_m).clip(0, 1)
    stations["sample_weight"] = 1.0
    stations["near_bed"] = stations.strict_near_bottom_eligible

    target = grid.assign(sample_depth_m=grid.water_depth_m, depth_fraction=1.0)
    training = pd.concat([units, stations], ignore_index=True)
    grid["bottom_ch4_nmol_l"] = estimate(training, target)
    grid["water_support_km"] = water_support(training, grid)
    grid["water_support_weak"] = grid.water_support_km.gt(SUPPORT_KM) | ~np.isfinite(grid.water_support_km)


    return stations
