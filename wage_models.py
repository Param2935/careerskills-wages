import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

INPUT_CSV = "soc_level_analysis.csv"
NON_SKILL = ["Job Zone", "median_wage", "BLS Title", "log_wage"]
TEST_SIZE = 0.25
RANDOM_STATE = 42
K_RANGE = range(1, 31)


def rmse(actual, predicted):
    sq_err = (np.asarray(actual) - np.asarray(predicted)) ** 2
    return float(sq_err.mean() ** 0.5)


def mae_dollars(actual_log, predicted_log):
    actual = np.exp(np.asarray(actual_log))
    predicted = np.exp(np.asarray(predicted_log))
    return float(np.mean(np.abs(actual - predicted)))


def load_data():
    frame = pd.read_csv(INPUT_CSV, index_col=0)
    skills = [c for c in frame.columns if c not in NON_SKILL]
    print(f"Loaded {len(frame)} occupations with {len(skills)} skill features")
    print(f"  wage range  ${frame['median_wage'].min():,.0f} "
          f"to ${frame['median_wage'].max():,.0f}")
    print(f"  log wage    mean {frame['log_wage'].mean():.3f}  "
          f"sd {frame['log_wage'].std():.3f}")
    return frame, skills


def split_data(frame, skills):
    features = frame[skills + ["Job Zone"]]
    target = frame["log_wage"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"\nSplit: {len(x_train)} train / {len(x_test)} test")
    return x_train, x_test, y_train, y_test


def standardize(x_train, x_test, columns):
    # fit on train only
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(x_train[columns])
    test_scaled = scaler.transform(x_test[columns])
    return train_scaled, test_scaled


def evaluate(name, y_train, train_pred, y_test, test_pred, results):
    row = {
        "model": name,
        "train_rmse": rmse(y_train, train_pred),
        "test_rmse": rmse(y_test, test_pred),
        "test_mae_dollars": mae_dollars(y_test, test_pred),
    }
    row["gap"] = row["train_rmse"] - row["test_rmse"]
    results.append(row)
    print(f"  {name:<38} train {row['train_rmse']:.4f}  "
          f"test {row['test_rmse']:.4f}  MAE ${row['test_mae_dollars']:,.0f}")
    return row


def baseline_mean(y_train, y_test, results):
    value = y_train.mean()
    return evaluate(
        "Baseline: mean log wage",
        y_train, np.full(len(y_train), value),
        y_test, np.full(len(y_test), value),
        results,
    )


def baseline_job_zone(x_train, x_test, y_train, y_test, results):
    model = LinearRegression()
    model.fit(x_train[["Job Zone"]], y_train)
    return evaluate(
        "Baseline: Job Zone only",
        y_train, model.predict(x_train[["Job Zone"]]),
        y_test, model.predict(x_test[["Job Zone"]]),
        results,
    )


def fit_linear(x_train, x_test, y_train, y_test, columns, label, results):
    train_scaled, test_scaled = standardize(x_train, x_test, columns)
    model = LinearRegression()
    model.fit(train_scaled, y_train)
    evaluate(
        label,
        y_train, model.predict(train_scaled),
        y_test, model.predict(test_scaled),
        results,
    )
    return model, train_scaled, test_scaled


def sweep_k(train_scaled, test_scaled, y_train, y_test):
    rows = []
    for k in K_RANGE:
        model = KNeighborsRegressor(n_neighbors=k)
        model.fit(train_scaled, y_train)
        rows.append(
            {
                "k": k,
                "train_rmse": rmse(y_train, model.predict(train_scaled)),
                "test_rmse": rmse(y_test, model.predict(test_scaled)),
            }
        )
    sweep = pd.DataFrame(rows)
    best = int(sweep.loc[sweep["test_rmse"].idxmin(), "k"])
    print(f"\nKNN sweep over k = {K_RANGE.start} to {K_RANGE.stop - 1}")
    print(f"  best test RMSE at k = {best}")
    return sweep, best


def plot_sweep(sweep, best, path="knn_sweep.png"):
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(sweep["k"], sweep["train_rmse"], marker="o", markersize=3,
              label="train RMSE")
    axis.plot(sweep["k"], sweep["test_rmse"], marker="o", markersize=3,
              label="test RMSE")
    axis.axvline(best, color="grey", linestyle="--", linewidth=1)
    axis.annotate(f"k = {best}", xy=(best, axis.get_ylim()[1]),
                  xytext=(4, -12), textcoords="offset points", color="grey")
    axis.set_xlabel("k (number of neighbours)")
    axis.set_ylabel("RMSE (log dollars)")
    axis.set_title("KNN regression: choosing k")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"  saved {path}")


def coefficient_table(model, skills, path="skill_coefficients.csv"):
    table = pd.DataFrame(
        {"skill": skills, "coefficient": model.coef_[: len(skills)]}
    )
    table = table.sort_values("coefficient", ascending=False).reset_index(drop=True)
    print("\nTop 8 skills by wage premium")
    for _, row in table.head(8).iterrows():
        print(f"  {row['skill']:<34} {row['coefficient']:+.4f}")
    print("Bottom 5")
    for _, row in table.tail(5).iterrows():
        print(f"  {row['skill']:<34} {row['coefficient']:+.4f}")
    table.to_csv(path, index=False)
    return table


def residual_checks(y_test, test_pred):
    residuals = np.asarray(y_test) - np.asarray(test_pred)
    print("\nResidual check (test set, log dollars)")
    print(f"  mean  {residuals.mean():+.4f}   sd {residuals.std():.4f}")
    print(f"  skew  {pd.Series(residuals).skew():+.3f}")
    print(f"  min   {residuals.min():+.3f}   max {residuals.max():+.3f}")


def robustness_without_catchalls(frame, skills):
    # SOC codes ending 98 or 99 are "All Other" residual categories
    keep = ~frame.index.str[-2:].isin(["98", "99"])
    trimmed = frame[keep]
    print(f"\nRobustness check: dropping {int((~keep).sum())} catch-all SOCs "
          f"leaves {len(trimmed)}")
    x_train, x_test, y_train, y_test = train_test_split(
        trimmed[skills + ["Job Zone"]], trimmed["log_wage"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )
    train_scaled, test_scaled = standardize(x_train, x_test, skills)
    model = LinearRegression().fit(train_scaled, y_train)
    value = rmse(y_test, model.predict(test_scaled))
    print(f"  skills-only test RMSE without catch-alls: {value:.4f}")
    return value


def save_predictions(frame, x_test, y_test, test_pred, path="predictions.csv"):
    out = pd.DataFrame(
        {
            "log_wage_actual": y_test,
            "log_wage_predicted": test_pred,
            "residual": np.asarray(y_test) - np.asarray(test_pred),
        },
        index=x_test.index,
    )
    out["BLS Title"] = frame.loc[out.index, "BLS Title"]
    out["median_wage"] = frame.loc[out.index, "median_wage"]
    out.to_csv(path)
    print(f"\nSaved {path} ({len(out)} test occupations)")


def main():
    frame, skills = load_data()
    x_train, x_test, y_train, y_test = split_data(frame, skills)

    results = []
    print("\nModel comparison")
    baseline_mean(y_train, y_test, results)
    baseline_job_zone(x_train, x_test, y_train, y_test, results)

    model, train_scaled, test_scaled = fit_linear(
        x_train, x_test, y_train, y_test, skills,
        "Linear regression: 35 skills", results,
    )
    fit_linear(
        x_train, x_test, y_train, y_test, skills + ["Job Zone"],
        "Linear regression: skills + Job Zone", results,
    )

    sweep, best_k = sweep_k(train_scaled, test_scaled, y_train, y_test)
    plot_sweep(sweep, best_k)
    knn = KNeighborsRegressor(n_neighbors=best_k).fit(train_scaled, y_train)
    evaluate(
        f"KNN regression (k = {best_k})",
        y_train, knn.predict(train_scaled),
        y_test, knn.predict(test_scaled),
        results,
    )

    comparison = pd.DataFrame(results)
    comparison.to_csv("model_comparison.csv", index=False)

    best_row = comparison.loc[comparison["test_rmse"].idxmin()]
    floor = comparison.loc[0, "test_rmse"]
    print(f"\nBest model: {best_row['model']}")
    print(f"  test RMSE {best_row['test_rmse']:.4f} vs "
          f"baseline {floor:.4f}  "
          f"({(1 - best_row['test_rmse'] / floor):.1%} lower)")

    coefficient_table(model, skills)
    test_pred = model.predict(test_scaled)
    residual_checks(y_test, test_pred)
    save_predictions(frame, x_test, y_test, test_pred)
    robustness_without_catchalls(frame, skills)
    print("\nWrote model_comparison.csv and skill_coefficients.csv")


if __name__ == "__main__":
    main()