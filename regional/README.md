# South China Sea regional reconstruction

This module rebuilds the native 10 arcmin South China Sea grid used in the global combined-release calculation. It starts from quality-controlled training tables and cached environmental data. It does not require the original workbooks, raw time series or a network connection after installation.

## Run

Install the requirements in the package root. The regional component uses NumPy, pandas, SciPy, scikit-learn and PyArrow. Run this command from the package root.

```bash
python regional/run_regional.py --output results/regional
```

Use `--inputs path/to/data` to specify an alternative directory with the same input schema. The default is `regional/data`. Running this script alone writes regional products and leaves the packaged global inputs untouched.

## Input files

| File | Contents |
| --- | --- |
| `water_units.csv` | 527 compiled water-column training units grouped by source, 0.05 degree cell and relative depth layer. Concentrations are in nmol/L. Sample weights normalize the influence of multiple layers per site. |
| `monitoring.csv` | Three eligible station summaries with concentrations, coordinates, deployment times, sampling depths and eligibility flags. Where sample depth is missing, the model uses the assigned site depth. |
| `pore_water.csv` | 751 sediment sample records before the regional depth and validity filters. Dissolved methane is in mol/m^3. Depths are in metres and porosity is a fraction. Empty porosity fields trigger published core estimates or the default value. |
| `wet_grid_10min.csv` | 10,561 wet grid cells with centre coordinates, wet area in m^2, water depth and bottom temperature in degrees Celsius. |
| `environment.npz` | Regional grid edges, wet area and bottom temperatures used to match covariates to observations. |
| `habitats.npz` | Wet, shelf, slope and depth-band areas in m^2 derived on the native bathymetric grid and aggregated to 10 arcmin cells. |

The grid uses longitude in degrees east and latitude in degrees north. Array indices `row` and `column` start at zero. Source DOIs and core identifiers remain in the training tables where available.

## Calculation

1. `regional_water.py` fits a weighted 240-tree random forest to log-transformed dissolved methane with seed 927. It predicts at the seafloor using geographic position, water depth, sample depth, relative depth and bottom temperature. Strict near-bed units determine water support. This is a full-data prediction fit.
2. `regional_diffusion.py` filters pore-water measurements to 0 < depth <= 1 m. It combines cores in 5 cm depth bins and selects compatible profiles using distance, bathymetry and temperature. The gradient fit uses the predicted bottom concentration as its intercept. Positive flux denotes upward transfer. Widened depth windows and spatial extrapolation are recorded separately.
3. `regional_release.py` integrates upward diffusion over the full domain for the diffusion-only estimate. For combined release it instead assigns area-scaled rates to the mapped shelf and slope and retains upward diffusion on the remaining wet area. The shelf uses the lower endpoint of 8 to 65 Tg CH4 per year. The slope uses 20 Tg C per year converted by 16.04 / 12.01. The scenario uses 365 days per year. These are conditional inputs, as distinct from measurements of regional release.

## Output and reproducibility

`scs_native_10min.parquet` supplies the cell-level regional contribution to the global atlas. The field `annual_cell_release_Tg` holds combined release in Tg CH4 per year for each cell. The field `flux_mmol_m2_d` holds the corresponding areal rate and `diffuse_upward_flux_mmol_m2_d` holds the positive diffusion-only rate.

`regional_summary.json` reports the integrated estimates. `cell_diagnostics.csv` gives support metrics, signed diffusion and profile IDs. Join it to `profile_bins.csv` using `sediment_profile_id` and `profile_id`. `donor_cores.csv` lists the screened cores. The archived inputs give 38 candidate cores and 116 fitted profile combinations.

| Check | Expected value |
| --- | ---: |
| Wet area (km^2) | 3,318,666.494 |
| Diffusion only (Tg CH4 per year) | 0.108203623 |
| Shelf contribution (Tg CH4 per year) | 0.403069618 |
| Slope contribution (Tg CH4 per year) | 0.535834384 |
| Residual diffusion (Tg CH4 per year) | 0.067301568 |
| Combined release (Tg CH4 per year) | 1.006205571 |

The serial forest fit minimizes differences in summation order. During verification, all flux fields matched the archived grid exactly. The largest absolute difference in predicted bottom concentration was below 4e-13 nmol/L. Differences across software versions or operating systems can be larger. The regional release is already included in the combined global total.

## Source notes

The geospatial inputs use the IHO South China Sea boundary, GEBCO 2025 bathymetry and the Harris et al. geomorphic classification. Key sources are [Marine Regions IHO Sea Areas v3](https://doi.org/10.14284/323), [shelf and slope geometry](https://doi.org/10.1016/j.margeo.2014.01.011), [shelf release scenarios](https://doi.org/10.1016/0045-6535(93)90442-8), [slope release scenario](https://doi.org/10.1038/ngeo1926) and [sediment diffusivity](https://doi.org/10.1016/0016-7037(93)90368-7).
