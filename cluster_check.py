# Checks on the per-cluster residuals 
#   1. What occupations actually typify each cluster
#   2. Whether the residual tracks wage level rather than skill family
#   3. How far mean and median pull apart within a cluster
#   4. What happens with healthcare practitioners removed
#   5. Whether cluster membership predicts anything the skills do not

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

INPUT_CSV = "soc_level_analysis.csv"
NON_SKILL = ["Job Zone", "median_wage", "BLS Title", "log_wage"]
FINAL_K = 5
TEST_SIZE = 0.25
RANDOM_STATE = 42
HEALTHCARE_PREFIX = "29-"


def rmse(actual, predicted):
    sq_err = (np.asarray(actual) - np.asarray(predicted)) ** 2
    return float(sq_err.mean() ** 0.5)


def setup():
    frame = pd.read_csv(INPUT_CSV, index_col=0)
    skills = [c for c in frame.columns if c not in NON_SKILL]
    scaled = StandardScaler().fit_transform(frame[skills])

    model = KMeans(n_clusters=FINAL_K, random_state=RANDOM_STATE, n_init=10)
    frame["cluster"] = model.fit_predict(scaled)

    x_train, x_test, y_train, y_test = train_test_split(
        frame[skills], frame["log_wage"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )
    scaler = StandardScaler().fit(x_train)
    wage_model = LinearRegression().fit(scaler.transform(x_train), y_train)
    frame["predicted"] = wage_model.predict(scaler.transform(frame[skills]))
    frame["residual"] = frame["log_wage"] - frame["predicted"]
    frame["in_test"] = frame.index.isin(x_test.index)

    return frame, skills, scaled, model, (x_train, x_test, y_train, y_test)


def representative_examples(frame, scaled, model, count=4):
    # nearest the centre
    print("=" * 70)
    print("1. REPRESENTATIVE OCCUPATIONS (nearest the cluster centre)")
    print("=" * 70)
    for cluster in range(FINAL_K):
        mask = frame["cluster"].to_numpy() == cluster
        members = frame[mask]
        distances = np.linalg.norm(
            scaled[mask] - model.cluster_centers_[cluster], axis=1
        )
        nearest = members.iloc[np.argsort(distances)[:count]]
        print(f"\n  Cluster {cluster}  (n={len(members)}, "
              f"median ${members['median_wage'].median():,.0f}, "
              f"Job Zone {members['Job Zone'].mean():.1f})")
        for _, row in nearest.iterrows():
            print(f"    {row['BLS Title'][:58]:<58} ${row['median_wage']:>8,.0f}")


def compression_check(frame):
    print("\n" + "=" * 70)
    print("2. IS THE RESIDUAL DRIVEN BY WAGE LEVEL? (compression check)")
    print("=" * 70)

    frame = frame.copy()
    frame["decile"] = pd.qcut(frame["predicted"], 10, labels=False)
    print("\n  predicted-wage decile -> mean residual")
    for decile, group in frame.groupby("decile"):
        bar_len = int(abs(group["residual"].mean()) * 200)
        bar = ("+" if group["residual"].mean() > 0 else "-") * min(bar_len, 40)
        print(f"    {int(decile) + 1:>2}  n={len(group):>3}  "
              f"{group['residual'].mean():>+7.4f}  {bar}")

    spread = (frame.groupby("decile")["residual"].mean().max()
              - frame.groupby("decile")["residual"].mean().min())
    cluster_spread = (frame.groupby("cluster")["residual"].mean().max()
                      - frame.groupby("cluster")["residual"].mean().min())
    print(f"\n  spread across wage deciles : {spread:.4f}")
    print(f"  spread across clusters     : {cluster_spread:.4f}")
    if spread > cluster_spread:
        print("  WARNING: wage level explains a wider spread than cluster does.")
        print("  Cluster residuals are confounded with where a family sits")
        print("  in the wage distribution; report them with that caveat.")
    else:
        print("  OK: cluster separates residuals more than wage level does.")


def mean_median_gap(frame):
    print("\n" + "=" * 70)
    print("3. HOW FAR APART ARE MEAN AND MEDIAN? (outlier influence)")
    print("=" * 70)
    print(f"\n  {'cl':>2} {'mean':>8} {'median':>8} {'ratio':>7}  verdict")
    for cluster in range(FINAL_K):
        members = frame[frame["cluster"] == cluster]
        mean = members["residual"].mean()
        median = members["residual"].median()
        ratio = abs(mean / median) if median else float("inf")
        if (mean > 0) != (median > 0):
            verdict = "SIGN DISAGREES - no finding"
        elif ratio > 2 or ratio < 0.5:
            verdict = "outlier-driven"
        else:
            verdict = "stable"
        print(f"  {cluster:>2} {mean:>+8.4f} {median:>+8.4f} {ratio:>7.2f}  {verdict}")


def without_healthcare(frame):
    print("\n" + "=" * 70)
    print("4. CLUSTER RESIDUALS WITHOUT HEALTHCARE PRACTITIONERS (29-xxxx)")
    print("=" * 70)
    trimmed = frame[~frame.index.str.startswith(HEALTHCARE_PREFIX)]
    removed = len(frame) - len(trimmed)
    print(f"\n  removed {removed} healthcare occupations, {len(trimmed)} remain")
    print(f"\n  {'cl':>2} {'all':>9} {'no health':>10} {'shift':>8}")
    for cluster in range(FINAL_K):
        full = frame[frame["cluster"] == cluster]["residual"].mean()
        cut = trimmed[trimmed["cluster"] == cluster]["residual"].mean()
        print(f"  {cluster:>2} {full:>+9.4f} {cut:>+10.4f} {cut - full:>+8.4f}")


def cluster_adds_value(frame, skills, split):
    print("\n" + "=" * 70)
    print("5. DOES CLUSTER MEMBERSHIP ADD PREDICTIVE VALUE?")
    print("=" * 70)
    x_train, x_test, y_train, y_test = split

    scaler = StandardScaler().fit(x_train)
    base = LinearRegression().fit(scaler.transform(x_train), y_train)
    base_rmse = rmse(y_test, base.predict(scaler.transform(x_test)))

    dummies = pd.get_dummies(frame["cluster"], prefix="cl", drop_first=True)
    train_plus = np.hstack([scaler.transform(x_train),
                            dummies.loc[x_train.index].to_numpy(dtype=float)])
    test_plus = np.hstack([scaler.transform(x_test),
                           dummies.loc[x_test.index].to_numpy(dtype=float)])
    plus = LinearRegression().fit(train_plus, y_train)
    plus_rmse = rmse(y_test, plus.predict(test_plus))

    print(f"\n  skills only          test RMSE {base_rmse:.4f}")
    print(f"  skills + cluster     test RMSE {plus_rmse:.4f}")
    print(f"  change               {plus_rmse - base_rmse:+.4f}")
    if plus_rmse < base_rmse - 0.002:
        print("\n  Cluster carries real information beyond the skills.")
        print("  The family-level pay gap is a finding you can report.")
    else:
        print("\n  Cluster adds nothing the skills did not already carry.")
        print("  Report the per-cluster residuals descriptively only.")


def main():
    frame, skills, scaled, model, split = setup()
    representative_examples(frame, scaled, model)
    compression_check(frame)
    mean_median_gap(frame)
    without_healthcare(frame)
    cluster_adds_value(frame, skills, split)


if __name__ == "__main__":
    main()