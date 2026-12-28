# Perishable-goods replenishment: ML demand scenarios + NSGA-II

CM4607 Computational Intelligence, Part A. A hybrid system: a gradient-boosting forecaster (ML) predicts demand
ranges, a scenario generator turns them into many possible futures, and a multi-objective genetic algorithm
(NSGA-II) chooses how many cases of 40 food items to deliver to 10 stores for 14 days (5,600 integer decisions),
trading off expected profit, waste cost and risk (CVaR) under depot, truck and budget limits.

## Data
M5 Forecasting - Accuracy (Walmart), from Kaggle. Put `calendar.csv`, `sell_prices.csv` and
`sales_train_evaluation.csv` in `data/raw/`. Data and trained models are not committed; the scripts recreate them.

## Setup
```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install numpy pandas scipy scikit-learn matplotlib joblib
```

## Modules (run from the project root, in this order)
| Step | Command | Output |
|---|---|---|
| 1 Data preparation | `python src/data_prep.py` | `data/processed/m5_subset.csv` |
| 2 Probabilistic forecaster (ML) | `python src/forecaster.py` | `models/quantile_models.joblib`, `data/processed/forecasts_test.csv` |
| 3 Scenario generator | `python src/scenarios.py` | `models/scenario_params.json` |
| 4 Simulator | `python src/simulator.py` | baseline plan report |
| 5 NSGA-II optimiser | `python src/optimiser.py` | `results/pareto_*.csv`, plots |
| 6 Experiments | `python src/experiments.py prepare`, `run`, `runnoml`, `analyse` | `results/experiments*` |
| 7 End-to-end prototype | `python src/pipeline.py --window 0` (preference: upgrade, balanced, profit, waste or risk) | `results/recommended_*` |

`python src/pipeline.py` runs steps 1-3 (skipping any already done), then step 5 for one window and writes the
recommended order plan.

## Tests
```
python tests/test_forecaster.py
python tests/test_scenarios.py
python tests/test_simulator.py
python tests/test_optimiser.py
python tests/test_experiments.py
python tests/test_pipeline.py
```

## Key assumptions (M5 has no costs, shelf lives or capacities, so these are assumed)
Shelf life 3 days; unit cost 70% of price; lost-sale penalty 25% of price; transport 5% of price; cases of 6 units;
truck capacity 1.25x a store's typical daily demand; depot supply 1.15x an item's typical chain-wide daily demand;
budget 1.1x the cost of ordering the median forecast. All are in `Economics` in `src/simulator.py`.
Reproducible demo: `python src/pipeline.py --window 0 --pop 60 --gens 100 --preference profit` reuses the saved search and reproduces the report's prototype numbers in seconds. `--gens 30 --pop 40` is only a quick smoke test and gives a weaker plan.
