"""
media_opt.py
------------
Reusable functions for the cell culture media optimisation task (Part 1: EDA).

The notebook imports from this module so the narrative stays clean and every
piece of logic is reusable downstream.

Dataset: Cosenza et al. (2022), "Multi information source Bayesian optimization
of culture media for cellular agriculture." Data archived at
https://github.com/ZacharyCosenza/GradStuff_Cosenza (DBO_Data).

Note on the two output columns (verified from the paper's DBO_Solver.py):
  column 0 = mean response per recipe (the standardized cell number metric)
  column 1 = variance of that response across replicate wells, i.e. the per
             recipe measurement noise. It is NOT a second biological objective;
             the solver feeds it to the model as heteroscedastic noise.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

# ----------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------
# Component column order is inferred from Table 1 of the paper. The inference
# is corroborated by EDA: column 7 (FBS) shows by far the strongest association
# with the outcome, matching the paper's finding that FBS is the dominant lever.
COMPONENT_NAMES = [
    "Transferrin", "Insulin", "Na_selenite", "Ascorbic_acid", "Glucose",
    "Glutamine", "Albumin", "FBS", "Hydrocortisone", "Dexamethasone",
    "Progesterone", "Estradiol", "Ethanolamine", "Glutathione",
]

# Information source (assay) index to a human readable label and fidelity tier.
# The fidelity tier is well supported by the experiment counts (the expensive
# passage assays were run far fewer times than the cheap dye assays).
SOURCE_INFO = {
    0: ("Passage 2 assay", "high"),
    1: ("Passage 1 assay", "high"),
    2: ("AlamarBlue dye",  "low"),
    3: ("LIVE stain dye",  "low"),
}

PRIMARY_OUTCOME = "y_primary"     # mean response per recipe (standardized cell number)
MEAS_VARIANCE = "y_variance"      # replicate variance per recipe (measurement noise)
SECONDARY_OUTCOME = MEAS_VARIANCE  # backward compatible alias (deprecated name)

# Consistent palette
C_HI, C_LO = "#1D9E75", "#D85A30"
PALETTE = {"high": C_HI, "low": C_LO}


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def load_dataset(data_dir: str = "data") -> pd.DataFrame:
    """Load the DBO dataset into a tidy DataFrame.

    Returns one row per (recipe, assay) measurement with:
      - 14 component columns (normalised to the unit interval)
      - 'source'     : information source index (0 to 3)
      - 'assay'      : human readable assay label
      - 'fidelity'   : 'high' or 'low'
      - 'y_primary'  : mean response (the target)
      - 'y_variance' : measurement variance (per point noise)
    """
    X = np.genfromtxt(f"{data_dir}/BO_data.txt", delimiter="\t")
    Y = np.genfromtxt(f"{data_dir}/BO_outputs.txt", delimiter="\t")

    df = pd.DataFrame(X[:, :14], columns=COMPONENT_NAMES)
    df["source"] = X[:, 14].astype(int)
    df["assay"] = df["source"].map(lambda s: SOURCE_INFO[s][0])
    df["fidelity"] = df["source"].map(lambda s: SOURCE_INFO[s][1])
    df[PRIMARY_OUTCOME] = Y[:, 0]
    df[MEAS_VARIANCE] = Y[:, 1]
    return df


def schema_table() -> pd.DataFrame:
    """Return a tidy schema description for the notebook."""
    rows = [(i, n, "component (input)", "normalised concentration in [0, 1]")
            for i, n in enumerate(COMPONENT_NAMES)]
    rows += [
        (14, "source", "information source (assay id)", "0 to 3"),
        ("y0", PRIMARY_OUTCOME, "target: mean response", "standardized cell number"),
        ("y1", MEAS_VARIANCE, "measurement noise (variance)", "replicate variance, used as model noise"),
    ]
    return pd.DataFrame(rows, columns=["col", "name", "role", "range / meaning"])


# ----------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """High level dataset summary used in the EDA section."""
    n_recipes = df[COMPONENT_NAMES].drop_duplicates().shape[0]
    out = {
        "total measurements (rows)": len(df),
        "unique recipes": n_recipes,
        "components (input dims)": len(COMPONENT_NAMES),
        "information sources": df["source"].nunique(),
        "high fidelity measurements": int((df.fidelity == "high").sum()),
        "low fidelity measurements": int((df.fidelity == "low").sum()),
        f"{PRIMARY_OUTCOME} range": f"[{df[PRIMARY_OUTCOME].min():.2f}, {df[PRIMARY_OUTCOME].max():.2f}]",
        "measurement noise (median variance)": round(float(df[MEAS_VARIANCE].median()), 3),
    }
    return pd.DataFrame(out.items(), columns=["property", "value"])


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    return miss[miss > 0].rename("n_missing").to_frame() if miss.any() \
        else pd.DataFrame({"n_missing": []})


def source_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    g = (df.groupby(["source", "assay", "fidelity"])
           .agg(n=(PRIMARY_OUTCOME, "size"),
                y_mean=(PRIMARY_OUTCOME, "mean"),
                y_std=(PRIMARY_OUTCOME, "std"),
                noise_median=(MEAS_VARIANCE, "median"))
           .round(3).reset_index())
    return g


def component_outcome_corr(df: pd.DataFrame, fidelity: str | None = None) -> pd.Series:
    """Pearson correlation of each component with the mean response.

    Screening signal only (linear, marginal).
    """
    d = df if fidelity is None else df[df.fidelity == fidelity]
    cors = {c: np.corrcoef(d[c], d[PRIMARY_OUTCOME])[0, 1] for c in COMPONENT_NAMES}
    return pd.Series(cors).sort_values(key=np.abs, ascending=False)


# ----------------------------------------------------------------------
# Plots  (each returns a Matplotlib Figure)
# ----------------------------------------------------------------------
def plot_source_counts(df: pd.DataFrame):
    g = source_breakdown(df)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    colors = [PALETTE[f] for f in g.fidelity]
    ax.bar(g.assay, g.n, color=colors)
    ax.set_ylabel("experiments")
    ax.set_title("Measurements per information source (cheap assays run far more often)")
    for x, n in zip(g.assay, g.n):
        ax.text(x, n + 1, str(n), ha="center", fontsize=9)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return fig


def plot_outcome_by_source(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    order = [SOURCE_INFO[s][0] for s in sorted(SOURCE_INFO)]
    sns.boxplot(data=df, x="assay", y=PRIMARY_OUTCOME, hue="fidelity",
                order=order, palette=PALETTE, ax=ax, dodge=False)
    ax.set_title("Response by assay (assays disagree, a bias the model must learn)")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return fig


def plot_component_distributions(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 7, figsize=(14, 4.5), sharey=True)
    for ax, c in zip(axes.ravel(), COMPONENT_NAMES):
        ax.hist(df[c], bins=15, color="#6c7a89", alpha=0.85)
        ax.set_title(c, fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle("Component value distributions (normalised 0 to 1): the design space sampled so far", y=1.02)
    fig.tight_layout()
    return fig


def plot_component_outcome_corr(df: pd.DataFrame):
    s = component_outcome_corr(df).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = [C_HI if v >= 0 else C_LO for v in s.values]
    ax.barh(s.index, s.values, color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Pearson r with mean response")
    ax.set_title("Which components move the outcome (screening signal, not causal)")
    fig.tight_layout()
    return fig


def plot_corr_heatmap(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    corr = df[COMPONENT_NAMES].corr()
    sns.heatmap(corr, cmap="vlag", center=0, square=True,
                cbar_kws={"shrink": .7}, ax=ax, annot=False)
    ax.set_title("Component to component correlation (spots redundancy and coupling)")
    fig.tight_layout()
    return fig


def plot_key_driver(df: pd.DataFrame, component: str = "FBS"):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for fid, sub in df.groupby("fidelity"):
        ax.scatter(sub[component], sub[PRIMARY_OUTCOME], s=18,
                   alpha=0.6, label=f"{fid} fidelity", color=PALETTE[fid])
    ax.set_xlabel(f"{component} (normalised)")
    ax.set_ylabel("mean response")
    ax.set_title(f"Response vs {component}: the dominant lever")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_pca(df: pd.DataFrame):
    from sklearn.decomposition import PCA
    p = PCA(n_components=2).fit(df[COMPONENT_NAMES])
    Z = p.transform(df[COMPONENT_NAMES])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=df[PRIMARY_OUTCOME], cmap="viridis", s=22)
    ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]*100:.0f}% var)")
    ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]*100:.0f}% var)")
    ax.set_title("Recipes in 2D (PCA), coloured by response: is there exploitable structure?")
    fig.colorbar(sc, label="mean response")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Measurement noise plots (the corrected second column)
# ----------------------------------------------------------------------
def plot_noise_by_source(df: pd.DataFrame):
    """Median measurement noise per assay. Shows the noise is heteroscedastic
    and that the expensive (passage) assays are noisier than the cheap dyes."""
    g = source_breakdown(df).sort_values("noise_median")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    colors = [PALETTE[f] for f in g.fidelity]
    ax.bar(g.assay, g.noise_median, color=colors)
    ax.set_ylabel("median measurement variance")
    ax.set_title("Measurement noise differs by assay (accuracy is not the same as precision)")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return fig


def plot_noise_vs_response(df: pd.DataFrame):
    """Measurement noise against response level: a mild signal dependence."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for fid, sub in df.groupby("fidelity"):
        ax.scatter(sub[PRIMARY_OUTCOME], sub[MEAS_VARIANCE], s=18,
                   alpha=0.6, label=f"{fid} fidelity", color=PALETTE[fid])
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_xlabel("mean response")
    ax.set_ylabel("measurement variance (noise)")
    ax.set_title("Noise rises mildly with response (mild signal dependence)")
    ax.legend()
    fig.tight_layout()
    return fig
