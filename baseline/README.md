# Global baseline model

Run this optional step from the package root after installing the root requirements.

```sh
python baseline/refit.py --out output/refitted_members.npz --jobs 2 --diagnostics output/diagnostics
```

Omit `--diagnostics` to save only the annual ensemble. The model reads its inputs relative to this script. Relative output paths refer to the current working directory. No network access or pre-trained forest files are required.

## Scope

This step fits 72 random forests from the quality-controlled GOcean regional training units. It preserves the original spatial groups, pooled profiles, matched environmental predictors, wet grid and gridded monthly climatology. Raw observation screening, clustering and forcing interpolation precede this step. The South China Sea substitution and the shelf and slope release assumptions belong to the separate regional budget calculation.

## Inputs

All files are in `baseline/data/`.

| File | Contents |
| --- | --- |
| `grid.csv.gz` | 45,949 one-degree ocean cells in grid ID order, excluding the Caspian Sea. Wet area is in square metres. Observation distances are in km. |
| `bottom_training_units.csv` | 8,738 bottom-water training units in 32 spatial blocks. |
| `surface_training_units.csv` | 4,145 surface-water training units in 32 spatial blocks. |
| `extra_boundary_units.csv` | Eight bottom-water units outside the 150 km environmental matching screen, retained only in the pool for matching sediment boundaries. |
| `sediment_regions.csv` | 41 regional centroids, measured or assumed porosity, regional median core-site water depth for matching and environmental predictors for mapping. |
| `sediment_regional_profiles.csv` | 165 pooled regional depth bins. Burial depth is in metres and pore-water methane is in mol/m3. |
| `forcing.npz` | Twelve monthly fields for 1991-2020 in grid ID order. The keys give temperature in degrees Celsius, salinity, wind speed in m/s, air pressure in Pa, fractional ice cover and atmospheric methane in ppb. |

Water units are grouped by source and 0.05-degree microcell. The target is methane concentration in nmol/L. The field `hotspot` identifies a spatial sampling block within each water table or a sediment region within the sediment tables. Labels are local to each model. Longitude and latitude use decimal degrees. Predictors are unit sphere coordinates (x, y, z), log(1 + water depth in metres), surface temperature and salinity.

## Calculation

1. Resample spatial blocks with replacement for each water ensemble. Estimate missing predictors from the training medians. Fit 100 trees per forest to log(1 + concentration), then apply the mean exponential training residual when returning to concentration units.
2. Match bottom water within 500 km of each sediment region. The ratio of the larger to the smaller of the two depths after adding one metre must be at most four. Use the observed median for 32 regions and the nearest grid cell's bottom ensemble median for the other nine.
3. Anchor regional pore-water gradients to these boundaries and fit the upper 20 cm using equal bin weights. Convert gradients to signed upward diffusion, bootstrap the 41 regions and fit the inverse hyperbolic sine of flux divided by 0.01. Cycle porosity and diffusivity across members.
4. Hold surface methane fixed across the twelve climatological months within each member. Calculate equilibrium concentration, wind-driven exchange, Schmidt number correction and the open-water fraction. Retain the 29,173 cells meeting the conditions in all twelve months. Use the average calendar days per month over 1991-2020 and 16.043 mg CH4 per mmol for both interfaces.
5. Integrate each complete member over its valid wet area. The median of the 24 annual totals is approximately 99.3804 Tg CH4/yr for sediment-water exchange and 8.2655 Tg CH4/yr for sea-air exchange. These are separate interfaces with different valid areas. Neither an oxidation loss nor an atmospheric escape fraction can be inferred from their difference or ratio.

## Output conventions

The NPZ archive contains `grid_id` (45,949 entries) and two matrices of shape (24, 45,949), `sediment_mg_m2_yr` and `air_mg_m2_yr`. Both matrices use mg CH4 per square metre per year. Positive values indicate release into water or into air, respectively. Missing sea-air estimates are NaN. Multiply each valid cell value by its wet area in square metres and divide the sum by 1e15 to obtain Tg CH4/yr.

The optional diagnostics directory contains fitted regional boundary concentrations and fluxes, annual member totals and an NPZ with predicted bottom and surface concentrations, daily sediment fluxes, monthly sea-air fluxes and climatological month lengths. Seed 927 fixes the resampling sequence. Each forest uses 927 plus the zero-based member index. Package versions and floating-point implementations can influence the last digits.
