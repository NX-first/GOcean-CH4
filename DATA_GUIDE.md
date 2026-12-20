# Data guide

All coordinates use decimal degrees east and north. Areas are wet areas. Concentrations refer to dissolved methane unless the variable describes atmospheric methane. A blank or NaN denotes an unavailable value. Keep missing sea-air fluxes masked during integration.

## Global inputs and codes

| Path under `inputs/` | Contents |
| --- | --- |
| `ocean_grid.parquet` | Ocean cell IDs, centres, basin labels, wet areas, mean depths and archived support distances |
| `annual_members.npz` | One grid ID vector and two 24 by 45,949 matrices in mg CH4 per square metre per year |
| `scs_native_10min.parquet` | Native South China Sea reconstruction, physical sensitivity fields and geomorphic areas |
| `outside_areas.parquet` | Wet, shelf and slope areas outside the regional substitution, in square metres |
| `global_shallow_sediment_sites.csv` | 787 distinct coordinate pairs in the global upper-metre screen. These are observation sites, not a seep inventory. |
| `regions/region_metadata.csv` | Named seas, original IDs, grouped source names, geometry licence and aggregation information |
| `regions/regions.geojson.gz` | Compressed geographic boundaries for assigning sediment sites |
| `regions/region_weights.csv.gz` | Fraction of each cell in each named sea, with a separate fraction for the exterior of the South China Sea |
| `scenario.json` | Shelf and slope area denominators, annual inputs, sampling limits, draw count and seed |
| `provenance.json` | Source hashes, original geographic processing rules and details of the Caspian exclusion |

The one-degree grid uses `grid_id = (floor(latitude) + 90) * 360 + floor(longitude) + 180`. IDs are retained from the full 180 by 360 grid. They are not consecutive row numbers. Join files by ID. The 128-cell Caspian component was identified by four-neighbour connectivity and removed before integration. The wet grid uses GEBCO 2025 negative elevations with a nonzero type identifier. Removal of this component does not certify the connectivity of every other coastal pixel.

Training tables, spatial predictors and monthly forcing are described in the [global training guide](baseline/README.md) and the [regional training guide](regional/README.md). The regional estimate and global site count use different observation screens.

## Global grid output

- `SWI` means sediment-water exchange. `AIR` means sea-air exchange. A positive SWI flux enters bottom water. A positive AIR flux enters the atmosphere. Negative AIR values represent net uptake.
- `*_valid` marks the interface-specific calculation domain. An annual AIR value requires 12 complete months of forcing, temperature from 0 to 30 degrees Celsius and salinity from 0 to 40. The concentration estimate is a mixed-year product held constant through the climatological months.
- `*_distance_km` is the great-circle distance to the nearest sediment region centre or surface training unit, evaluated with a 6,371 km Earth radius. `*_near_obs` is one within 500 km for SWI and 250 km for AIR. Missing support flags outside the AIR domain are intentional. These indicators describe proximity, not predictive accuracy.
- `*_rep_mg_m2_yr` is a representative areal rate. `*_cell_Tg_yr` is its integrated annual cell mass. Sum the latter directly without another area multiplier. The `p025`, `p50` and `p975` fields are pointwise ensemble quantiles and are unsuitable for constructing an interval on the global total.
- `outside_*` covers the exterior of the regional mask. `scs_*` sums native South China Sea masses by parent cell. `atlas_*` combines both components. Use `atlas_wet_area_m2` with the substituted estimates and `ocean_area_m2` with the baseline.
- The conversion from mg to Tg is a factor of 1e-15. One mg per square metre equals one kg per square kilometre. The concentration and flux units in the NPZ diagnostics are encoded in their keys.

## Tables

In `basin_budgets.csv` and `depth_support.csv`, `n` counts cells, `A` denotes area, and `F_rep_Tg` is the annual mass in the representative field. A percentage uses the corresponding valid interface as denominator. The `q025`, `median` and `q975` columns summarize member totals in Tg CH4 per year. The `share_*` columns summarize percentages calculated within each member. A basin's share in the representative field can differ from its median member share. The water-depth classes in metres are at most 200, above 200 through 2,000, and above 2,000. The support class `both` combines near and far cells.

In `regional_budgets.csv`, `baseline_diffusion_Tg_yr` is the signed global-model estimate before substitution. `diffusion_Tg_yr` is upward-only diffusion after substitution. `combined_release_Tg_yr` combines three disjoint habitat contributions. `conditional_*` uses log-uniform shelf sampling and `uniform_*` uses linear uniform sampling. Top-decile shares are fractions in this file and percentages in `table1.csv`. Sea-air estimates retain their independent calculation mask.

## Reading model data in Python

Run these examples from the package root after the quick calculation.

```python
import numpy as np
import pandas as pd

grid = pd.read_parquet("results/global_flux_1deg.parquet")
print(grid[["SWI_cell_Tg_yr", "AIR_cell_Tg_yr", "atlas_combined_release_Tg_yr"]].sum())
seas = pd.read_csv("results/regional_budgets.csv").set_index("region_id")
print(seas.loc["south_china_sea", ["diffusion_Tg_yr", "combined_release_Tg_yr"]])

with np.load("inputs/annual_members.npz", allow_pickle=False) as archive:
    np.testing.assert_array_equal(archive["grid_id"], grid.grid_id)
    mass = archive["air_mg_m2_yr"] * grid.ocean_area_m2.to_numpy() * 1e-15
    print(np.quantile(np.nansum(mass, axis=1), [0.025, 0.5, 0.975]))
```

## Provenance and reuse

The inputs derive from the GOcean CH4 observation compilation, the archived global reconstruction and the South China Sea regional model. The package retains source identifiers for regional water and pore-water data where present. External hashes in `inputs/provenance.json` refer to upstream files. Checksums of files distributed here are in `SHA256SUMS.txt`.

- [IHO Sea Areas v3, Marine Regions](https://doi.org/10.14284/323) provides the source boundaries. The derived boundary and regional weight data retain the [CC BY-NC-SA 4.0 licence](https://creativecommons.org/licenses/by-nc-sa/4.0/). The metadata lists source IDs, groupings and simplifications.
- [Harris et al. (2014)](https://doi.org/10.1016/j.margeo.2014.01.011) provides shelf and slope geography. Habitat areas use 15 arcsecond GEBCO 2025 wet pixels, with slope taking priority where habitats overlap.
- [Hovland et al. (1993)](https://doi.org/10.1016/0045-6535(93)90442-8) supplies the shelf scenario range. The slope scenario uses [Boetius and Wenzhoefer (2013)](https://doi.org/10.1038/ngeo1926) and converts 20 Tg C per year to 26.711074 Tg CH4 per year by multiplying by 16.04 / 12.01. The effective mapped totals depend on the wet areas actually covered.

The geometry licence applies to the indicated derived data. Other upstream materials retain their individual terms.
