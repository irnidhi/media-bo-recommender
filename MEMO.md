# Technical Memo: Batch Selection for the Next Round of Culture Media Experiments

---

## 1. Problem Statement

The objective is to improve media performance while reducing cost, under a small budget of slow, noisy, and
expensive assays. Fitting a global predictor of the full response surface is infeasible with so few
observations, so we do not treat this as a prediction task. 

Concretely, we fit a **probabilistic surrogate model** (a stand in that predicts a recipe's result and how
unsure it is) to the existing data, define an **acquisition function** (a rule that scores how worth testing
each candidate is), and use it to select the next **batch** (group of experiments run together).

## 2. Assumptions and constraints

- **Data.** We use the open dataset from Cosenza et al. (2022), the brief's primary reference. It shows the
  defining features of the task: a **multi information source / multi fidelity** structure (a mix of cheap,
  rough assays and expensive, reliable ones), explicit cost relevance, and a small, noisy, high dimensional
  design.
- **The two output columns.** Verified from the paper's solver code: column 0 is the **mean response** of a
  recipe (the standardized cell number), and column 1 is the **variance of that response across replicate
  wells**, that is, the per recipe measurement noise.
- **Design space.** Each formulation is a 14 dimensional vector of component concentrations, scaled to the
  unit cube. Recommendations obey these **box constraints** (each ingredient stays within its allowed range).
- **Feasibility constraints** A candidate is admissible only if predicted growth
  exceeds a lower bound and cost stays under a ceiling, that is, **constrained** BO.
- **Approximations (declared).** Component identities are inferred from the paper's table; costs are
  approximate proxies (FBS dominant).
- **Batch budget.** Acquisition is **batch constrained** to q from 3 to 5 experiments per round.

## 3. Objective definition

We **scalarise** into a single **desirability function** D(x) in [0, 1]
(a 0 to 1 score that rewards good outcomes and penalises bad ones): D rises with
predicted growth and falls with cost; a formulation breaking either feasibility rule scores 0. This is the
brief's desirability option and matches the reference paper.

We present results as the brief's **Pareto optimal trade off set** (the best compromises, where you cannot
improve one goal without sacrificing the other): a growth versus cost problem with the selected batch
overlaid.

We treat **cost as a feasibility constraint** inside the score. With a
small **effective sample size** (few genuinely informative points), a multi goal trade off becomes unstable;
constraining cost keeps it central while improving reliability and interpretability.

## 4. Exploratory data analysis (key findings)

1. **Low effective sample size, high dimensionality.** About 25 high fidelity (reliable) formulations across
   14 factors. Point estimates are weak; **calibrated predictive uncertainty** (honest confidence) is essential.
2. **High cross fidelity correlation.** On measured formulations the cheap and expensive assays correlate
   about 0.88 with a small, near constant bias, which justifies **multi fidelity data fusion**.
3. **Known, heteroscedastic noise** (the noise level is not constant). Each recipe carries its own measurement
   variance, and the expensive passage assays are noisier per measurement than the cheap dyes. This separates
   accuracy (closeness to the true count) from precision (repeatability), and we feed this per point noise to
   the model.
4. **Dominant FBS effect, with an interior optimum.** FBS is most linked to growth, yet the best formulations
   use a mid range FBS level, not the maximum. As FBS is also the cost driver, growth and cost are coupled.
5. **No low dimensional shortcut.** Principal component analysis needs 10 of 14 components for 90 percent of
   the variance, so the surrogate must work in the full space under data scarcity.

## 5. Modelling approach and algorithm selection rationale

**Surrogate.** We use a **Gaussian process, GP** (predicts a value and a confidence range) with an **ARD
kernel** (automatic relevance determination, which learns which ingredients matter). The deployed growth model
is a **multi information source GP** that fuses the cheap and expensive assays and uses each recipe's measured
variance as its known noise. Calibrated uncertainty is the decisive property: it makes exploration
possible under scarce data.

**Model comparison** via **leave one out cross validation** (hide one reliable result, predict it, repeat),
reported as **RMSE** (average error, lower is better), with each model using its natural noise handling for a
fair comparison:

| Surrogate | LOO RMSE |
|---|---|
| GP (expensive only) | about 0.83 |
| Multi information source GP | about 0.84 |
| Random forest | about 0.99 |
| Mean baseline (predict the average) | about 1.20 |

The two GP models are essentially tied (their order flips with minor settings), and both beat the random
forest and the baseline. We rejected **regularised linear regression** (the response is nonmonotonic) and the
**random forest** (adequate point accuracy but poorly calibrated uncertainty, which breaks acquisition).

**Acquisition and policy.** We select experiments with an **Expected Improvement** acquisition function (scores
how much a candidate might beat the current best), balancing **exploitation** (pick what looks best now) and
**exploration** (pick what we are unsure about, to learn), under the feasibility constraints, with a diversity
penalty for the batch. To validate the policy we ran an **in silico benchmark** against a **random search baseline**: BO reaches the baseline's final result by about experiment 9 of 18, roughly **half the experiments**. This is the quantitative justification for the method.

## 6. Uncertainty handling

- The GP yields a full **posterior predictive distribution** (a prediction plus its uncertainty), and it uses
  each recipe's measured variance as known noise, so noisy recipes count for less.
- The batch spans the **exploration and exploitation** trade off: three exploitation picks (high desirability,
  low uncertainty) and two exploration picks (admissible but higher **epistemic uncertainty**, the uncertainty
  from not having enough data).
- Feasibility constraints block formulations expected to fail or to exceed the cost ceiling.
- Given the small sample, epistemic uncertainty is high; the batch is a prioritised shortlist, not a guarantee.

## 7. Recommended next experiments

We recommend a **batch of 5**: three exploitation and two exploration candidates. All satisfy the feasibility
constraints and are sensible growth versus cost compromises.

| Recipe | Acquisition role | Posterior mean (growth) | Posterior SD (uncertainty) | Cost | Desirability |
|---|---|---|---|---|---|
| 1 | exploitation (safe bet) | 0.57 | 0.57 | 10.1 | 0.567 |
| 2 | exploitation (safe bet) | 1.09 | 0.40 | 14.8 | 0.530 |
| 3 | exploitation (safe bet) | 1.36 | 0.28 | 15.9 | 0.527 |
| 4 | exploration (gamble) | 0.37 | 0.90 | 14.6 | 0.458 |
| 5 | exploration (gamble) | 0.26 | 0.99 | 14.9 | 0.441 |

(Full 14 component vectors are generated in the notebook.) The top scoring safe bet is also the cheapest, which
is exactly what a cost aware single objective score should surface. The split is deliberate: with one round of
five, we allocate three to high expected value formulations and two to high information candidates.

## 8. How the strategy changes under the brief's scenarios (Task 6)

The two references are complementary here. Cosenza informs the fidelity and cost scenarios; Narayanan informs
the categorical, parallel batch, and limited data scenarios.

- **Only 10 to 20 experiments.** Start from a space filling design, widen exploration, and use **transfer
  learning** (warm start the model from related historical data) so the search does not begin cold. From
  Narayanan.
- **Cheap noisy assays.** Model them as a biased, noisy information source and let their known noise count for
  less; run many to scout. From Cosenza.
- **Expensive reliable assays.** Spend them sparingly with a **cost aware acquisition** that trades information
  gained against assay cost, pairing each with cheap measurements. From Cosenza.
- **Incomplete cost data.** Run a **cost sensitivity analysis** (perturb the costs and keep recipes whose
  ranking does not flip). Our own step.
- **Categorical or constrained components.** Extend the candidate set to the categorical choices and score them
  all with the acquisition function (Narayanan's brute force over a mixed space), or use a mixed kernel;
  restrict to feasible levels for constraints. From Narayanan.
- **Parallel batches.** Use the **constant liar** batch method (pick the best point, pretend its result equals
  the model mean, condition, and pick the next, until the batch is full). From Narayanan.

## 9. Risks, limitations, and validation plan

**Limitations.**
- Small n relative to dimensionality means wide **epistemic uncertainty**; treat outputs as a ranked shortlist.
- The sample efficiency result is an **in silico benchmark**, evidence the policy is sound, not a guaranteed
  wet lab figure.

**Validation plan (closed loop: measure, update, repeat).**
1. Execute the recommended batch; measure growth.
2. Compare observations to the **posterior predictive** intervals (a calibration check on the exploitation
   picks, an information check on the exploration picks).
3. Perform a **Bayesian update** (refit the surrogate on the enlarged data) and generate the next batch.
4. Confirm a stabilised optimum in an extended passage assay, and replace proxy costs with real quotes.

**Bottom line.** The data supports a constrained, multi fidelity Bayesian optimisation policy that returns a
focused, affordable batch of five experiments, maximising expected near term gains while systematically
reducing model uncertainty.
