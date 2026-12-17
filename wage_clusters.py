import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

INPUT_CSV = "soc_level_analysis.csv"
NON_SKILL = ["Job Zone", "median_wage", "BLS Title", "log_wage"]
FINAL_K = 5
K_SWEEP = range(2, 16)
TEST_SIZE = 0.25
RANDOM_STATE = 42


CLUSTER_LABELS = {
    0: "Manual labor & material handling",
    1: "Professional, teaching & care",
    2: "Machine operation & process control",
    3: "Technical & engineering",
    4: "Service & administrative support",
}

POSITIVE = "#257de0"
NEGATIVE = "#ec4647"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
CONTEXT = "#d9d9d9"


def style_axis(axis):
    axis.set_axisbelow(True)
    axis.grid(True, color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)
    axis.tick_params(colors=MUTED, labelsize=9)


def load_data():
    frame = pd.read_csv(INPUT_CSV, index_col=0)
    skills = [c for c in frame.columns if c not in NON_SKILL]
    print(f"Loaded {len(frame)} occupations, {len(skills)} skills")
    return frame, skills


def plot_elbow(scaled, path="fig4_elbow.png"):
    inertias = []
    for k in K_SWEEP:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        model.fit(scaled)
        inertias.append(model.inertia_)

    figure, axis = plt.subplots(figsize=(7, 4.2))
    axis.plot(list(K_SWEEP), inertias, marker="o", markersize=5,
              color=POSITIVE, linewidth=2)
    axis.axvline(FINAL_K, color=MUTED, linestyle="--", linewidth=1)
    axis.annotate(f"k = {FINAL_K}", xy=(FINAL_K, inertias[FINAL_K - 2]),
                  xytext=(10, 16), textcoords="offset points", color=MUTED)
    axis.set_xlabel("number of clusters (k)", color=MUTED)
    axis.set_ylabel("inertia", color=MUTED)
    axis.set_title("Choosing k on the joined wage data", color=INK)
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"  saved {path}")


def fit_clusters(frame, scaled, skills):
    model = KMeans(n_clusters=FINAL_K, random_state=RANDOM_STATE, n_init=10)
    frame["cluster"] = model.fit_predict(scaled)

    centroids = pd.DataFrame(model.cluster_centers_, columns=skills)
    print(f"\nClusters (k = {FINAL_K})")
    for cluster in range(FINAL_K):
        members = frame[frame["cluster"] == cluster]
        top = centroids.loc[cluster].sort_values(ascending=False).head(4)
        examples = members.nlargest(2, "median_wage")["BLS Title"].tolist()
        print(f"\n  Cluster {cluster}: {len(members)} occupations")
        print(f"    median wage  ${members['median_wage'].median():,.0f}")
        print(f"    mean Job Zone {members['Job Zone'].mean():.1f}")
        print(f"    top skills   {', '.join(top.index[:4])}")
        print(f"    examples     {'; '.join(examples)}")
    return frame, centroids


def fit_wage_model(frame, skills):
    # same split as wage_models.py and then predict every occupation
    x_train, x_test, y_train, _ = train_test_split(
        frame[skills], frame["log_wage"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )
    scaler = StandardScaler().fit(x_train)
    model = LinearRegression().fit(scaler.transform(x_train), y_train)

    frame["predicted"] = model.predict(scaler.transform(frame[skills]))
    frame["residual"] = frame["log_wage"] - frame["predicted"]
    frame["in_test"] = frame.index.isin(x_test.index)
    print(f"\nFitted on {len(x_train)} training occupations, "
          f"residuals for all {len(frame)}")
    return frame, model, skills


def cluster_residuals(frame):
    rows = []
    for cluster in range(FINAL_K):
        members = frame[frame["cluster"] == cluster]
        held_out = members[members["in_test"]]
        rows.append(
            {
                "cluster": cluster,
                "n": len(members),
                "median_wage": members["median_wage"].median(),
                "mean_residual": members["residual"].mean(),
                "median_residual": members["residual"].median(),
                "test_mean_residual": held_out["residual"].mean(),
                "n_test": len(held_out),
            }
        )
    table = pd.DataFrame(rows)
    table["pct_vs_predicted"] = (np.exp(table["mean_residual"]) - 1) * 100

    print("\nResidual by cluster (negative = paid less than skills predict)")
    print(f"  {'cl':>2} {'n':>4} {'mean':>8} {'median':>8} "
          f"{'pct':>7} {'test':>8} {'n_test':>6}")
    for _, row in table.iterrows():
        print(f"  {int(row['cluster']):>2} {int(row['n']):>4} "
              f"{row['mean_residual']:>+8.4f} {row['median_residual']:>+8.4f} "
              f"{row['pct_vs_predicted']:>+6.1f}% {row['test_mean_residual']:>+8.4f} "
              f"{int(row['n_test']):>6}")

    # this is if a handful of outliers drive a cluster, mean and median pull apart
    agree = ((table["mean_residual"] > 0) == (table["median_residual"] > 0)).all()
    print(f"\n  mean and median agree on sign for every cluster: {agree}")
    same_order = (
        table.sort_values("mean_residual")["cluster"].tolist()
        == table.sort_values("test_mean_residual")["cluster"].tolist()
    )
    print(f"  full-data and held-out orderings match: {same_order}")
    return table


def name_outliers(frame, count=5):
    ordered = frame.sort_values("residual")
    print(f"\nPaid least relative to skills (bottom {count})")
    for code, row in ordered.head(count).iterrows():
        pct = (np.exp(row["residual"]) - 1) * 100
        print(f"  {row['BLS Title'][:46]:<46} ${row['median_wage']:>8,.0f} "
              f"{pct:>+6.1f}%  cl{int(row['cluster'])}")
    print(f"\nPaid most relative to skills (top {count})")
    for code, row in ordered.tail(count).iloc[::-1].iterrows():
        pct = (np.exp(row["residual"]) - 1) * 100
        print(f"  {row['BLS Title'][:46]:<46} ${row['median_wage']:>8,.0f} "
              f"{pct:>+6.1f}%  cl{int(row['cluster'])}")


def plot_coefficients(model, skills, path="fig1_coefficients.png"):
    table = pd.DataFrame({"skill": skills, "coef": model.coef_})
    table = table.sort_values("coef")
    colors = [NEGATIVE if v < 0 else POSITIVE for v in table["coef"]]

    figure, axis = plt.subplots(figsize=(8, 9))
    axis.barh(table["skill"], table["coef"], color=colors, height=0.72)
    axis.axvline(0, color=AXIS, linewidth=1)
    for _, row in pd.concat([table.head(3), table.tail(3)]).iterrows():
        offset = 6 if row["coef"] > 0 else -6
        align = "left" if row["coef"] > 0 else "right"
        axis.annotate(f"{row['coef']:+.3f}", xy=(row["coef"], row["skill"]),
                      xytext=(offset, 0), textcoords="offset points",
                      va="center", ha=align, fontsize=8, color=MUTED)
    span = table["coef"].abs().max()
    axis.set_xlim(-span * 1.35, span * 1.35)
    axis.set_xlabel("change in log wage per 1 SD of skill importance", color=MUTED)
    axis.set_title("Which skills carry a wage premium", color=INK, pad=12)
    style_axis(axis)
    axis.grid(axis="y", visible=False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"  saved {path}")


def plot_cluster_residuals(table, labels, path="fig2_cluster_residuals.png"):
    ordered = table.sort_values("mean_residual")
    names = [labels[int(c)] for c in ordered["cluster"]]
    colors = [NEGATIVE if v < 0 else POSITIVE for v in ordered["mean_residual"]]

    figure, axis = plt.subplots(figsize=(8.5, 4.6))
    axis.barh(names, ordered["mean_residual"], color=colors, height=0.6)
    axis.plot(ordered["median_residual"], names, linestyle="none",
              marker="|", markersize=18, markeredgewidth=2,
              color=INK, label="median")
    axis.axvline(0, color=AXIS, linewidth=1)
    for name, row in zip(names, ordered.itertuples()):
        pct = (np.exp(row.mean_residual) - 1) * 100
        positive = row.mean_residual > 0
        edge = (max(row.mean_residual, row.median_residual) if positive
                else min(row.mean_residual, row.median_residual))
        axis.annotate(f"{pct:+.1f}%", xy=(edge, name),
                      xytext=(12 if positive else -12, 0),
                      textcoords="offset points", va="center",
                      ha="left" if positive else "right",
                      fontsize=9, color=MUTED)
    span = ordered["mean_residual"].abs().max()
    axis.set_xlim(-span * 1.45, span * 1.45)
    axis.set_xlabel("mean residual in log wage  "
                    "(left = paid less than skills predict)", color=MUTED)
    axis.set_title("Which skill families are paid below their skill level",
                   color=INK, pad=22)
    axis.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                fontsize=9)
    style_axis(axis)
    axis.grid(axis="y", visible=False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"  saved {path}")


def plot_cluster_fit(frame, labels, path="fig3_cluster_fit.png"):
    figure, axes = plt.subplots(1, FINAL_K, figsize=(15, 3.4), sharex=True,
                                sharey=True)
    low = frame["predicted"].min() - 0.15
    high = frame["predicted"].max() + 0.15

    for cluster, axis in enumerate(axes):
        members = frame[frame["cluster"] == cluster]
        # grey for occupation and blue for family
        axis.scatter(frame["predicted"], frame["log_wage"], s=7,
                     color=CONTEXT, linewidths=0)
        axis.scatter(members["predicted"], members["log_wage"], s=9,
                     color=POSITIVE, linewidths=0)
        axis.plot([low, high], [low, high], color=INK, linewidth=1,
                  linestyle="--")
        mean_residual = members["residual"].mean()
        axis.set_title(f"{labels[cluster]}\nn = {len(members)}  "
                       f"mean {mean_residual:+.3f}", fontsize=9, color=INK)
        axis.set_xlabel("predicted log wage", color=MUTED, fontsize=9)
        style_axis(axis)
    axes[0].set_ylabel("actual log wage", color=MUTED, fontsize=9)
    figure.suptitle("Points below the dashed line earn less than their skills predict",
                    color=INK, y=1.04)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"  saved {path}")


def main():
    frame, skills = load_data()
    scaled = StandardScaler().fit_transform(frame[skills])

    print("\nChoosing k")
    plot_elbow(scaled)
    frame, _ = fit_clusters(frame, scaled, skills)

    frame, model, skills = fit_wage_model(frame, skills)
    table = cluster_residuals(frame)
    name_outliers(frame)

    labels = CLUSTER_LABELS

    print("\nFigures")
    plot_coefficients(model, skills)
    plot_cluster_residuals(table, labels)
    plot_cluster_fit(frame, labels)

    table.to_csv("cluster_summary.csv", index=False)
    keep = ["BLS Title", "cluster", "Job Zone", "median_wage",
            "log_wage", "predicted", "residual", "in_test"]
    frame[keep].to_csv("occupation_residuals.csv")
    print("\nWrote cluster_summary.csv and occupation_residuals.csv")


if __name__ == "__main__":
    main()