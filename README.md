# Media BO Recommender

Recommending the next batch of cell culture media formulations to test, using Bayesian optimisation (sequential
experimental design under uncertainty) on the **Cosenza et al. (2022)** multi information source dataset. This
is framed as a recommendation of experiments, not a pure prediction task.

The objective is single objective (grow more cells) plus cost. Note: the dataset's second output column is the
per recipe measurement variance, verified from the paper's solver code, and it is used as the model's known
noise, not as a second objective.

## Repo layout

```
media-bo-recommender/
├── README.md
├── requirements.txt
├── data/                       # Cosenza 2022 DBO dataset (14 components, 4 assays)
│   ├── BO_data.txt
│   └── BO_outputs.txt
├── media_opt.py                # Part 1 functions (loading, summaries, EDA and noise plots)
├── bo_models.py                # Part 2 functions (cost, models with measured noise, score, recommender, plots)
├── 01_eda_and_problem.ipynb    # Part 1: dataset choice, EDA, problem definition
├── 02_modelling_and_recommendations.ipynb   # Part 2: models, comparison, benchmark, recommended batch
├── MEMO.md                     # 3 page technical memo (the main written deliverable)

```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook 01_eda_and_problem.ipynb
```

## What the work does, in short

1. **EDA.** Confirms the multi fidelity structure, the cheap and expensive assays agreeing about 88 percent of
   the time, FBS as the dominant lever with an interior optimum, and a known, uneven measurement noise.
2. **Models.** A Gaussian process and a multi information source version (which fuses cheap and expensive data
   and uses each recipe's measured noise), compared against a random forest and a mean baseline by leave one
   out cross validation. The Gaussian process models are most accurate.
3. **Search.** Bayesian optimisation with an Expected Improvement acquisition function. An in silico benchmark
   shows it reaches random picking's final result in about half the experiments.
4. **Recommendation.** A blended score of growth and cost, with feasibility limits, yields a batch of 5: three
   safe bets and two gambles, shown on a growth versus cost map.

