# Spatial Tail Dependence in U.S. Flood Insurance Pools

**Reinsurance Layer Pricing, Solvency, and Household Equity Trade-offs under Decentralization**

Qinzheng Wang — School of Insurance and Actuarial Science, University of International Business and Economics (UIBE)

[`paper/NFIP_tail.pdf`](paper/NFIP_tail.pdf) — working paper (December 2026)

## Overview

What does it cost to split the National Flood Insurance Program's national risk pool
into state-level pools? This paper answers the question with realized NFIP claim data
rather than simulated catalogs. We build a county-year panel of 16 years of NFIP
claims and policies (2009–2024, CPI-deflated), estimate spatial tail dependence across
U.S. counties, and price excess-of-loss reinsurance layers under three pool structures:
the federal pool, state pools, and data-driven regional compacts.

Three testable hypotheses structure the analysis:

- **H1 (aggregation dilution):** annual aggregation dilutes event-level cross-state
  dependence, so annual Gaussian copulas systematically underprice tail layers.
- **H2 (corridor overpricing):** decentralization inflates reinsurance loads on
  strong-dependence corridors (LA–MS, NJ–NY); regional compacts compress the mispricing.
- **H3 (exposure concentration):** decentralization shifts premium surcharges onto
  high-social-vulnerability (SVI) counties through the exposure channel, not the loss
  channel.

## Headline results

- The event engine prices the 2024 NFIP ILS placement at $80M versus the actual
  $85.7M first-year premium (7% error) **without fitting to market data** — an
  external validation of the benchmark.
- Out-of-sample backtests (2018–2024) are unbiased (rank tests 0.26–0.89).
- At the 0.90–0.95 attachment grid, the exchangeable *t*-copula still misses $67M/yr of
  LA–MS layer premium and $49M/yr of NJ–NY, while overpricing inland Iowa by 3.5× —
  annual copulas misprice in *both* directions, and the integrated mispricing area
  (IMA) quantifies exactly how much.
- The solvency–cost–equity frontier shows which regional compacts are Pareto-superior
  to state pools.

## Data

All public, all downloadable (see `data/README` note in the replication guide below):

| Source | Files | Use |
|---|---|---|
| FEMA OpenFEMA | `FimaNfipClaimsV3.parquet`, `FimaNfipPoliciesV3.parquet` | paid claims, policy counts, county TIV |
| CDC/ATSDR | `svi2020_us_county.csv` | social vulnerability (SVI) |
| BLS CPI-U | `cpi.csv` | deflation to 2024 dollars |
| PublicaMundi | `us_states.json` (via `9x_dl_states.sh`) | map base layer |

## Reproduction

```bash
python -m venv venv && source venv/bin/activate
pip install pandas numpy scipy matplotlib duckdb pyarrow statsmodels

mkdir -p data/raw data/intermediate data/clean
# download OpenFEMA NFIP Claims v3 / Policies v3 parquets into data/raw/
# (https://www.fema.gov/openfema-data-page/fima-nfip-redacted-claims-v2)
# download CDC SVI 2020 county CSV into data/raw/svi2020_us_county.csv
# CPI-U table into data/raw/cpi.csv

python code/1a_CleanClaims.py        # claims cleaning
python code/1c_CleanPolicies.py      # policies cleaning (FIPS fixes in 9f--9n)
python code/2a_MergePanel.py         # county-year master panel
python code/3a_TailDependence.py     # spatial tail dependence estimation
python code/3c_PoolSimulation.py     # pool solvency simulations (N=50000, seed 20261211)
python code/7b_AnnualCopulaBenchmark.py  # exchangeable Gaussian / t-copula benchmarks
python code/6s_PricingAccuracy.py    # equilibrium premium IMA / mispricing areas
python code/8a_MasterResults.py      # all headline numbers -> results/tables/results_master.json
python code/5d_FigFixes.py           # figures 1--5 -> results/figures/
python code/9o_SVITable.py           # Table 4 (SVI quartiles)
```

All random numbers use seed `20261211`. Every number in the paper traces to
`results/tables/results_master.json` or `results/tables/pricing_accuracy.json`.

## Repository structure

```
paper/            LaTeX source, compiled PDF, BibTeX
code/             full analysis pipeline (numbered by stage)
results/tables/   all paper tables and headline-number JSONs
results/figures/  Figures 1--5 (PDF + PNG)
```

## Citation

```bibtex
@unpublished{wang2026nfip,
  author = {Wang, Qinzheng},
  title  = {Spatial Tail Dependence in U.S. Flood Insurance Pools:
            Reinsurance Layer Pricing, Solvency, and Household Equity
            Trade-offs under Decentralization},
  note   = {Working paper, University of International Business and Economics},
  year   = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE). All data are public-domain government releases
(FEMA, CDC, BLS); see the sources above for their terms.
