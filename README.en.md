# RQuant

[中文](README.md) | English

RQuant is a daily-frequency quantitative research framework for China A-shares, for personal and non-commercial use.
It downloads data from Tushare, computes factors, trains models on a yearly rolling window, and tests the predictions
in a long-only backtest that applies A-share trading rules.

| Part | Tool |
| --- | --- |
| Market data | Tushare, the only data source |
| Datasets, models, experiment records, and backtests | [Qlib](https://github.com/microsoft/qlib) 0.9.7 |
| Factor computation | [KunQuant](https://github.com/Menooker/KunQuant) 0.1.11, which compiles formulas to C++ |
| Default model | LightGBM. DoubleEnsemble and Qlib's PyTorch models are also available |

For the current state of the project and the backtest findings, see the [project status](docs/PROJECT_STATUS.md)
(in Chinese).

## Workflow

```text
rquant doctor                       check the environment and Tushare permissions
  → rquant data sync                download raw data
  → rquant data build-qlib          build canonical daily bars, reference data, and the Qlib provider
  → rquant factors build / validate build and validate factors
  → rquant walk-forward             train year by year and write out-of-sample predictions
  → rquant report                   run the portfolio backtest and write the report
```

Each main workflow command records its arguments, configuration, input fingerprints, and status in
`runs/<command>/<run-id>/run.json`. A run succeeded only if its `status` is `complete`.

## Install

You need Python 3.11, Conda, a C++ compiler, and a Tushare token. The compiler is `clang++` on macOS and Linux, and
`cl.exe` from Visual Studio Build Tools on Windows.

```bash
conda env create --name rquant --file environment.yml
conda activate rquant
export TUSHARE_TOKEN='your token'
rquant doctor
```

`export` is bash syntax. In PowerShell, use `$env:TUSHARE_TOKEN = 'your token'`.
Keep the token in the environment variable only. Do not write it to source code, configuration, or logs.

## Run the default workflow

These commands use the default stock universe (the Shanghai and Shenzhen main boards) and the default factor set,
`jq240`. A full download, build, and training run takes a long time. Check `run.json` after each step before you start
the next one.

```bash
rquant data sync --through 2026-12-08
rquant data build-qlib
rquant data sync-fundamentals --through 2026-12-08
rquant data build-reference
rquant factors build --factor-set jq240
rquant factors validate --factor-set jq240
rquant walk-forward --model lgb --horizon 1d --factor-set jq240 --first-year 2015 --through 2026-12-08
rquant report RUN_ID --topk 50 --n-drop 5 --rebalance-days 1
```

`RUN_ID` is the `run_id` that `walk-forward` prints. `factors build` replaces the whole factor store of the same name,
and `report` overwrites the existing backtest results of that run. For the options, the extra data commands that other
factor sets need, and troubleshooting, see the [user guide](docs/user-guide.md) (in Chinese).

## Default research settings

| Item | Default |
| --- | --- |
| Universe | Shanghai and Shenzhen main boards (codes that start with 60, 000, 001, 002, or 003). ST stocks and stocks listed for fewer than 60 trading days are removed day by day |
| Label | Return from the next open to the open after it |
| Rolling training | Train on the previous 3 full calendar years and predict the next year, starting in 2015. Conclusions rest mainly on 2020 and later |
| Portfolio | 50 stocks at equal weight, with at most 5 replaced per day |
| Execution | Fills at the next open, buys in lots of 100 shares, T+1 settlement, and handling of suspensions and price limits |
| Costs | Commission, minimum commission, and stamp duty. Market impact is 0 by default |

The defaults are in [`config/default.yaml`](config/default.yaml). The universe, industries, ST status, and financial
statements use only the information that was known at the time.

## Factor sets

All formula factors are implemented in KunQuant. They include Alpha158, Alpha101, Guotai Junan 191, Barra CNE6 style
descriptors, Open Source Asset Pricing signals, minute-bar statistics, and factors from research papers. For the list,
column counts, sources, and backtest results, see [factor sets](docs/factor-sets.md). To add a set, read the
[guide to adding factor sets](docs/adding-factor-sets.md). To decide whether a set helps, follow the
[group test](docs/group-test.md). All three documents are in Chinese.

## Directories

| Directory | Contents |
| --- | --- |
| `src/rquant/` | Product code: data, factors, models, backtests, and the command line |
| `tests/` | Tests that use small fixtures and no network |
| `config/` | Default configuration |
| `scripts/` | Analysis of finished runs, factor selection, and the job queue |
| `trading/` | Live strategies to paste into the broker's client, and their build scripts. Not part of the `rquant` package |
| `docs/` | User guide, factor documentation, and research notes |
| `data/`, `runs/`, `live/`, `reports/` | Local data, run records, live files, and notes. Not in git |

## Documentation

| Goal | Document |
| --- | --- |
| Use the command line step by step | [User guide](docs/user-guide.md) |
| See the current state and findings | [Project status](docs/PROJECT_STATUS.md) |
| Look up a factor set | [Factor sets](docs/factor-sets.md) |
| Use neural network models | [Neural network models](docs/nn-models.md) |
| Mine factors with RD-Agent | [RD-Agent](docs/rdagent.md) |
| Queue long jobs | [Job queue](docs/job-queue.md) |
| Decide where a file goes | [File layout](docs/file-layout.md) |
| Read about the live trading code | [Live trading code](trading/README.md) |
| Change this repository with Claude Code, Codex, or another agent | [AGENTS.md](AGENTS.md), the only rules file |

Every document except this README is in Chinese.

## Development

```bash
python -m pip install -e ".[dev]"
python -m ruff check src tests scripts .claude
python -m pytest -q
```

Passing tests show that the code works on small fixtures. They do not validate real data, training, or backtests.

## Limits

- Backtests are research simulations. They are not live returns and are not investment advice.
- Backtests ignore market impact by default and have no order-book queue or capacity model.
- Daily bars cannot show the order of fills in the opening call auction.

## License and sources

This project has no open-source license and is for personal, non-commercial use only. For the sources, changes, and
licenses of third-party formulas and code, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[`licenses/`](licenses).
