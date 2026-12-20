# GOcean CH4 | Global methane extrapolation model, R4

This package reproduces the R4 sediment-water and sea-air methane budgets and the combined seafloor release estimates in Table 1. It includes the Python source, prepared training observations, monthly forcing, habitat areas, spatial weights, archived model fields and numerical checks. The Caspian Sea is excluded.

**For Table 1**, open [expected/table1.csv](expected/table1.csv) or run the quick calculation below. **To train the models**, run the full refit. Both routes recompute the budgets, spatial support, hotspot ranking and uncertainty estimates.

## 1. Install

Extract the entire ZIP. Open a terminal in the folder containing this README and `run_model.py`. The tested environment uses 64-bit Python 3.13.14 on Windows. The pinned packages are listed in [requirements.txt](requirements.txt). Installation needs access to the package index or a local wheel archive. The model runs offline after installation.

Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_model.py --verify --output results
```

macOS or Linux with Python 3.13

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_model.py --verify --output results
```

The commands below assume an active environment. In PowerShell you can replace `python` with `.\.venv\Scripts\python.exe` throughout. Use a separate output directory for each experiment. A repeated run overwrites files of the same name in that directory.

## 2. Choose a run

### Quick calculation from the archived ensemble

```bash
python run_model.py --verify --output results
```

This reads the 24 annual fields for each interface and the native South China Sea reconstruction. It recomputes the area integrals, representative fields, distance classes, seafloor scenario, named-sea estimates and 100,000 uncertainty draws per shelf distribution. No models are trained in this mode.

### Full refit from prepared observations

```bash
python run_model.py --refit --jobs 2 --verify --output refitted
```

This trains 24 forests each for bottom water, sediment-water diffusion and surface water, computes monthly sea-air transfer, then rebuilds the native South China Sea model. It passes the newly computed fields through the same integration code. Add `--diagnostics` to save the global intermediate concentration and flux arrays. Use `--jobs 1` to run the global tree fits serially.

Both commands write `summary.json`. With `--verify`, the last field should read `"verification": "passed"`. A failed comparison raises an error. A successful comparison establishes numerical reproducibility against the R4 archive. It does not measure accuracy against independent observations.

The starting point is quality-controlled training units, pooled sediment profiles, prepared environmental fields and fixed spatial masks. The original literature collection, raw sensor processing, observation screening, spatial clustering, bathymetry processing and forcing interpolation are upstream of this package. No original drive paths, spreadsheet files, pretrained forests or web services are needed.

## 3. Key numerical checks

All rates below are Tg CH4 per year. One Tg equals one million metric tonnes. Positive flux points from sediment into water or from the ocean into air.

| Quantity | R4 result | Meaning |
| --- | ---: | --- |
| Global sediment-water diffusion | 99.380437 | Median of 24 complete annual integrals across 45,949 wet cells |
| Global sea-air exchange | 8.265486 | Median of 24 integrals over the 29,173 cells valid in all 12 months |
| Diffusive flux in Table 1 | 97.987770 | Upward diffusion after the 10 arcmin South China Sea substitution |
| Combined release in Table 1 | 119.713678 | Prescribed shelf and slope inputs plus upward diffusion elsewhere |
| South China Sea diffusion | 0.108204 | Upward diffusion across 10,561 regional cells |
| South China Sea combined release | 1.006206 | Regional component already included in the global total |

The two global interfaces have different domains and were reconstructed independently. Their difference or ratio cannot estimate methane oxidation or the fraction reaching the atmosphere.

## 4. How to read the outputs

| Output | Contents |
| --- | --- |
| `table1.csv` | Global row and eight named seas with the largest combined release, rounded for the manuscript |
| `regional_budgets.csv` | Global and 26 named-sea rows with habitat areas, mass contributions, conditional intervals and top-decile shares |
| `global_flux_1deg.parquet` | One row per ocean cell with coordinates, areas, support distances, flux quantiles, representative fields and seafloor components |
| `south_china_sea.csv` | Native 10 arcmin contributions, containing 1-degree cell IDs, bottom concentrations and support flags |
| `annual_totals.csv` | Complete member integrals ranked separately by interface, with the two central members flagged |
| `basin_budgets.csv` | Global and five ocean-sector budgets for both interfaces |
| `depth_support.csv` | Wet areas and fluxes by water depth and proximity to observations |
| `scenario_used.json`, `summary.json` | Applied parameters, run mode, annual totals and verification status |
| `annual_members.npz`, `regional/` | Refit-only annual ensemble, regional fields, fitted profiles, source cores and support diagnostics |

See [DATA_GUIDE.md](DATA_GUIDE.md) for variables, units, sources and limits. The [global module](baseline/README.md) and [regional module](regional/README.md) give their training methods and standalone commands.

## 5. Model design and interpretation

- **Global baseline.** Multiply the annual areal flux of each member by its valid wet area and sum across cells. Rank the 24 totals separately by interface. The mean of the complete fields at ranks 12 and 13 preserves the global median. Integrating a field of local medians generally yields a different value. The baseline uses 1991-2020 month lengths and 16.043 mg CH4 per mmol.
- **Regional substitution.** Subtract the South China Sea share of each coarse wet cell and insert the mass from the regional 10 arcmin cells. The global sediment-water baseline covers 361.174409 million km2. Substitution gives 361.175809 million km2. Regional daily rates use 365 days and 16.04 mg CH4 per mmol. The sea-air domain remains unchanged.
- **Combined release.** Assign rates per mapped shelf and slope area. Retain upward diffusion on the remaining seafloor only. This avoids counting diffusion twice. The default mapped contributions are 7.853754, 26.524369 and 85.335555 Tg CH4 per year, respectively. These are conditional estimates. Table 1 uses the lower shelf input with the nominal slope and background, distinct from the simulation median.
- **Uncertainty.** Global baseline intervals use percentiles 2.5 and 97.5 of complete member totals. The combined-release scenarios report percentiles 5, 50 and 95 from conditional draws. They sample a log-uniform or uniform shelf budget from 8 to 65 Tg CH4 per year, a log-triangular slope multiplier from 0.5 to 2 with mode 1, a coherent global background member and a regional triangular diffusion term. Seed 927 fixes the draws.
- **Hotspots.** Within each region, rank by combined release per unit wet area. Include exactly one tenth of the wet area by splitting the last cell if necessary. Named seas are subsets of the global row and should never be added to it.

## 6. Change a scenario

Copy [inputs/scenario.json](inputs/scenario.json) to `experiment.json` in the package root. Edit the shelf limits, global slope input, multiplier bounds, area denominators, draw count or seed. The first shelf bound also defines the fixed mapped release.

```bash
python run_model.py --scenario experiment.json --output experiment
```

The integration step applies the chosen rates both inside and outside the South China Sea. The independent regional refit diagnostics describe the original regional configuration. Use the top-level `south_china_sea.csv` for a changed scenario. Omit `--verify` for intentional departures from R4. Changes to training code or training data require `--refit`.

## 7. Package map and verification

- `run_model.py` runs both modes, calculates great-circle distances and checks the numerical outputs.
- `baseline/refit.py` and `regional/run_regional.py` contain the global and regional prediction workflows.
- `integrate.py` calculates member integrals, representative fields and support summaries.
- `release.py` combines the native and exterior areas, integrates named seas and propagates scenario uncertainty.
- `inputs/` contains the archived annual ensembles, regional grid, supporting geography and assumptions.
- `expected/` contains R4 benchmarks used only by the verification step.
- `SHA256SUMS.txt` lists the SHA-256 checksum of each supplied file except the checksum list itself.

The full verification checks annual arrays, all native regional fields, support distances, 27 regional rows, 12 basin rows, 24 depth and support rows and the manuscript Table 1 values. Small floating-point differences can arise across machines. For a discrepancy, first check the installed package versions and rerun with one worker and the original inputs.
