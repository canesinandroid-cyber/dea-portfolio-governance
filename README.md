# dea-portfolio-governance

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25135483.svg)](https://doi.org/10.5281/zenodo.25135483)

Python tools for assessing the efficiency of research and development (R&D) portfolios with data
envelopment analysis (DEA) in a form that a portfolio steering committee can rely on. The package
treats data reconciliation, the check of the number of units against the numbers of inputs and
outputs, returns-to-scale testing, bootstrap inference and influence analysis as parts of the
estimation, not as optional extras.

**Version 1.0.0** · **License:** MIT · **DOI:** [10.5281/zenodo.25135483](https://doi.org/10.5281/zenodo.25135483)

A protocol for managers, in Portuguese, describes the procedure step by step:
[10.5281/zenodo.25135485](https://doi.org/10.5281/zenodo.25135485).

## What it does

| Step | Function | Method |
|---|---|---|
| Reconcile reported totals with the records behind them | `diagnostics.reconcile` | sum of records by unit and variable; match, mismatch or no records |
| Check the number of units | `diagnostics.dimensionality` | n ≥ 2(m + s), n ≥ 2ms and n ≥ max{ms, 3(m + s)} |
| Input-oriented scores (CRS, VRS, NIRS) and super-efficiency | `core.farrell` | Charnes, Cooper and Rhodes (1978); Banker, Charnes and Cooper (1984); Andersen and Petersen (1993) |
| Returns-to-scale class of each unit and test of constant returns | `diagnostics.rts_class`, `core.rts_test` | Färe, Grosskopf and Lovell (1985); Simar and Wilson (2002) |
| Slacks, peers and input excess | `core.slacks`, `diagnostics.peers`, `diagnostics.input_excess` | two-phase envelopment model |
| Units efficient by construction under VRS | `diagnostics.efficient_by_construction` | smallest input or largest output |
| Influence of each efficient unit | `diagnostics.leave_one_out` | re-estimation without the unit (Wilson, 1995) |
| Bias-corrected scores and confidence intervals | `core.sw98_bootstrap` | smoothed bootstrap with reflection (Simar and Wilson, 1998), bandwidth for many scores at one (Simar and Wilson, 2008) |
| Ordinal restrictions on output weights | `core.multiplier_ar` | assurance regions (Thompson et al., 1990; Allen et al., 1997) |

All models are linear programs solved with the HiGHS solver through SciPy. The bootstrap uses one
seed per replication, so results do not depend on the number of worker processes.

## Installation

Python 3.9 or later with NumPy, SciPy and pandas.

```bash
git clone https://github.com/canesinandroid-cyber/dea-portfolio-governance.git
cd dea-portfolio-governance
pip install .            # or: pip install -r requirements.txt
```

## Quick start with simulated data

The repository holds no real data. `examples/make_example_data.py` simulates 30 portfolios with three
inputs (funding, researchers, partnerships) and five outputs (results by type and technology readiness
level), together with the records behind the totals. The reported funding of one portfolio leaves out
one of its records, so the reconciliation step finds it.

```bash
python examples/make_example_data.py
python -m dea_portfolio examples/portfolios.csv --id portfolio \
    --inputs FUND RESEARCHERS PARTNERSHIPS \
    --outputs SUPPORT PRE_TECH TRL_3_4 TRL_5_6 TRL_7_8 \
    --records examples/records.csv --out results --boot 2000 --workers 2
```

Result files in `results/`:

| File | Content |
|---|---|
| `reconciliation.csv`, `corrected_data.csv` | each unit and variable compared with its records; data with the corrected totals |
| `scores.csv` | CRS, VRS and NIRS scores, scale efficiency, returns to scale, efficient units, units efficient by construction, peer counts, bias-corrected scores, 95 % intervals, bootstrap standard deviation and bias ratio |
| `peers.csv` | benchmarks of each inefficient unit with their intensity weights |
| `input_excess_by_unit.csv`, `input_excess_total.csv` | radial and slack excess of each input |
| `leave_one_out.csv` | largest rise in other units' scores and status changes when each efficient unit is removed |
| `summary.json` | dimensionality rules, counts, test of returns to scale, bootstrap settings and flagged units |

From Python:

```python
import pandas as pd
from dea_portfolio import assess

data = pd.read_csv("examples/portfolios.csv")
res = assess(data, ["FUND", "RESEARCHERS", "PARTNERSHIPS"],
             ["SUPPORT", "PRE_TECH", "TRL_3_4", "TRL_5_6", "TRL_7_8"], id_col="portfolio", boot=2000)
print(res["summary"]["dimensionality"])
print(res["scores"][["unit", "vrs", "bias_corrected", "ci_low", "ci_high"]])
```

Options of the command line: `--rts vrs|crs` (main model), `--boot` and `--rts-boot` (replications;
0 skips), `--bw ucv|nrr` (bandwidth by cross-validation or by the robust normal-reference rule),
`--seed`, `--workers` (processes; Linux and macOS) and `--key` (column linking records to units).

## Reading the results

A DEA score is a starting point for inquiry, not a verdict. Before using a score, check whether the
unit is efficient by construction, whether its status depends on one influential benchmark, whether
its interval overlaps those of the units it is compared with, and whether its data were reconciled.
Bootstrap intervals usually separate broad groups of units rather than ranks. Report the
bias-corrected score together with its interval and bootstrap standard deviation; the column
`bias_ratio` (absolute bias divided by the standard deviation) shows whether the bias is large
relative to the sampling noise.

## Replication of the Embrapa study

`replication/reproduce_v1.py` reproduces the assessment of the thematic R&D portfolios of the
Brazilian Agricultural Research Corporation (Embrapa) that started in the authors' MBA final project
(Santos et al., 2024). Its input files are Embrapa records, deposited in Zenodo with restricted access
([10.5281/zenodo.25135773](https://doi.org/10.5281/zenodo.25135773)); access is granted upon reasonable
request, subject to authorization by Embrapa.

```bash
python replication/reproduce_v1.py DATA_DIR OUT_DIR --boot 2000 --workers 2
```

## Tests

```bash
pip install pytest
python -m pytest tests
```

The tests check scores with known values, the returns-to-scale classes, the diagnostics, the
bootstrap's independence from the number of workers and a full run of the command line on simulated data.

## How to cite

Canesin, C. H., Santos, A. S., Corrêa, F. T. B. S., Lovato, I., Souza, J. D. F., & Noronha Júnior, N. C.
(2026). *dea-portfolio-governance: Data envelopment analysis for R&D portfolio governance* (Version 1.0.0)
[Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25135483

The file `CITATION.cff` holds the same information in machine-readable form.

## Authors

- Carlos Henrique Canesin ([ORCID 0000-0001-6956-7548](https://orcid.org/0000-0001-6956-7548)), Universidade Católica de Brasília (UCB) and Brazilian Agricultural Research Corporation (Embrapa)
- Aline Silva Santos, Embrapa
- Filipe Toscano de Brito Simões Corrêa, Embrapa Beef Cattle
- Iriana Lovato, Embrapa Agrosilvopastoral
- Juan Diego Ferelli de Souza ([ORCID 0000-0001-8945-580X](https://orcid.org/0000-0001-8945-580X)), Embrapa Territorial
- Newton Cavalcanti de Noronha Júnior, Embrapa Rice and Beans

The code was written with the assistance of Claude (Anthropic), an artificial intelligence system,
under the supervision of the first author.

## References

- Allen, R., Athanassopoulos, A., Dyson, R. G., & Thanassoulis, E. (1997). Weights restrictions and value judgements in data envelopment analysis. *Annals of Operations Research, 73*, 13–34. https://doi.org/10.1023/A:1018968909638
- Andersen, P., & Petersen, N. C. (1993). A procedure for ranking efficient units in data envelopment analysis. *Management Science, 39*(10), 1261–1264. https://doi.org/10.1287/mnsc.39.10.1261
- Banker, R. D., Charnes, A., & Cooper, W. W. (1984). Some models for estimating technical and scale inefficiencies in data envelopment analysis. *Management Science, 30*(9), 1078–1092. https://doi.org/10.1287/mnsc.30.9.1078
- Charnes, A., Cooper, W. W., & Rhodes, E. (1978). Measuring the efficiency of decision making units. *European Journal of Operational Research, 2*(6), 429–444. https://doi.org/10.1016/0377-2217(78)90138-8
- Cooper, W. W., Seiford, L. M., & Tone, K. (2007). *Data envelopment analysis* (2nd ed.). Springer. https://doi.org/10.1007/978-0-387-45283-8
- Dyson, R. G., Allen, R., Camanho, A. S., Podinovski, V. V., Sarrico, C. S., & Shale, E. A. (2001). Pitfalls and protocols in DEA. *European Journal of Operational Research, 132*(2), 245–259. https://doi.org/10.1016/S0377-2217(00)00149-1
- Färe, R., Grosskopf, S., & Lovell, C. A. K. (1985). *The measurement of efficiency of production*. Kluwer-Nijhoff. https://doi.org/10.1007/978-94-015-7721-2
- Golany, B., & Roll, Y. (1989). An application procedure for DEA. *Omega, 17*(3), 237–250. https://doi.org/10.1016/0305-0483(89)90029-7
- Huangfu, Q., & Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. *Mathematical Programming Computation, 10*(1), 119–142. https://doi.org/10.1007/s12532-017-0130-5
- Santos, A. S., Canesin, C. H., Corrêa, F. T. B. S., Lovato, I., Souza, J. D. F., & Noronha Júnior, N. C. (2024). *Aferição quantitativa da dimensão eficiência do portfólio de projetos de PD&I da Embrapa utilizando análise envoltória de dados (DEA)* [MBA final project, Fundação Getulio Vargas]. http://www.alice.cnptia.embrapa.br/alice/handle/doc/1166882
- Simar, L., & Wilson, P. W. (1998). Sensitivity analysis of efficiency scores: How to bootstrap in nonparametric frontier models. *Management Science, 44*(1), 49–61. https://doi.org/10.1287/mnsc.44.1.49
- Simar, L., & Wilson, P. W. (2002). Non-parametric tests of returns to scale. *European Journal of Operational Research, 139*(1), 115–132. https://doi.org/10.1016/S0377-2217(01)00167-9
- Simar, L., & Wilson, P. W. (2008). Statistical inference in nonparametric frontier models: Recent developments and perspectives. In H. O. Fried, C. A. K. Lovell, & S. S. Schmidt (Eds.), *The measurement of productive efficiency and productivity change* (pp. 421–521). Oxford University Press. https://doi.org/10.1093/acprof:oso/9780195183528.003.0004
- Thompson, R. G., Langemeier, L. N., Lee, C.-T., Lee, E., & Thrall, R. M. (1990). The role of multiplier bounds in efficiency analysis with application to Kansas farming. *Journal of Econometrics, 46*(1–2), 93–108. https://doi.org/10.1016/0304-4076(90)90049-Y
- Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*(3), 261–272. https://doi.org/10.1038/s41592-019-0686-2
- Wilson, P. W. (1995). Detecting influential observations in data envelopment analysis. *Journal of Productivity Analysis, 6*(1), 27–45. https://doi.org/10.1007/BF01073493
