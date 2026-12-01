# California Housing: Nonlinear Modeling with GAMs

**A simulation study and California housing application** comparing generalized additive models (GAMs) with OLS, Random Forest, and XGBoost.

This project pairs a controlled simulation, where the true signal is known, with an empirical housing prediction task. The goal is to see when smooth, interpretable GAM effects work well—and when more flexible ensemble models predict better.

## In plain language

Each row in the California Housing data describes a small area in California, not one individual house. The data include details such as local income, house age, and location, along with the area's median house value.

The project compares several ways to predict that value. A standard linear model looks for straight-line relationships. A GAM can learn smoother curved relationships and lets us plot them, which helps explain what the model learned. Random Forest and XGBoost are included as stronger prediction benchmarks.

The simulation is a separate practice setting where we choose the true patterns ourselves. That lets us check whether the GAM can recover those patterns when we change the amount of data, noise, and feature relationships.

## What the study finds

| Analysis | Result |
|---|---|
| California Housing test set | The spatial GAM achieved RMSE **0.5281**, improving on the additive GAM (**0.6048**) and OLS (**0.6726**). |
| Best predictive model | XGBoost achieved the lowest RMSE (**0.4394**), followed by Random Forest (**0.4992**). |
| Simulation: sample size | GAM function-recovery RMSE fell from **1.600** at *n* = 100 to **0.112** at *n* = 5,000. |
| Simulation: feature correlation | With noise calibrated for each setting, GAM RMSE changed from **0.210** at ρ = 0.0 to **0.182** at ρ = 0.9; OLS RMSE increased from **0.705** to **0.850**. |

RMSE is measured in the dataset's target units; the California Housing target is expressed in units of $100,000. The simulation results apply to the specified data-generating process.

## Project files

| File | Purpose |
|---|---|
| [`California_Housing_.ipynb`](California_Housing_.ipynb) | Data exploration, leakage-free preprocessing, model tuning, test-set comparison, diagnostics, and interpretation. |
| [`GAM_Simulation_Colab.ipynb`](GAM_Simulation_Colab.ipynb) | Controlled experiments varying sample size, feature count, signal-to-noise ratio, and feature correlation. |
| [`Nonlinear Modelling of California Housing Values.pdf`](Nonlinear%20Modelling%20of%20California%20Housing%20Values.pdf) | Full project report (PDF). |
| [`requirements.txt`](requirements.txt) | Pinned Python package versions for reproducibility. |

## Methods at a glance

- **Empirical models:** OLS, additive GAM, spatial GAM with a joint latitude–longitude smooth, Random Forest, and XGBoost.
- **Evaluation:** a 60/20/20 train/validation/test split with random seed 42; hyperparameter tuning uses validation data, and final comparisons use the held-out test set.
- **Simulation:** a known nonlinear signal with sinusoidal, quadratic, and exponential effects, plus noise and irrelevant features. Performance is measured by RMSE against the true signal.
- **Interpretability:** GAM smooth-effect plots are compared with ensemble-based diagnostics and partial-dependence plots.

## Data

The empirical notebook loads the California Housing dataset through scikit-learn's `fetch_california_housing(as_frame=True)`. The dataset has 20,640 census block-group observations, eight numeric predictors, and a median house-value target. It is downloaded by the notebook when needed, so a separate dataset file is not required.

## Run the notebooks

1. Create a Python environment compatible with the pinned packages.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```
3. Open either notebook in Jupyter or Google Colab and run its cells from top to bottom.

The simulation notebook includes a `QUICK` option for a faster exploratory run; use the full configuration to reproduce the reported simulation results.

## Main takeaway

The spatial GAM improves on the additive GAM and OLS while providing smooth effects that are easier to interpret. XGBoost and Random Forest achieve better test-set accuracy in this application. The simulation complements that result by showing how GAM recovery changes when sample size, dimension, noise, and correlation vary.

## Data source

California Housing dataset documentation: [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html).

