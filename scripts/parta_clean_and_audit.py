"""Run Part A: clean, audit, split, impute, merge, compare Pandas/NumPy, test hypotheses."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cleaning import clean_orders, flag_order_value_outliers, impute_from_training

DATA, REPORTS = ROOT / "data", ROOT / "reports"
RANDOM_STATE = 42


def markdown_table(frame):
    return frame.to_markdown(index=False)


def main():
    raw = pd.read_csv(DATA / "orders.csv", keep_default_na=False, na_values=[""])
    cleaned, cleaning_log = clean_orders(raw)

    # Acceptance assertions after cleaning.
    assert not cleaned.duplicated().any(), "Duplicate rows remain"
    assert set(cleaned.city.dropna().unique()) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    assert (cleaned["items"] >= 1).all(), "Impossible item count remains"
    assert (cleaned.distance_km.dropna() >= 0).all(), "Negative distance remains"
    assert cleaned.order_ts.notna().all(), "Unparsed order timestamp remains"
    assert cleaned.order_ts.min() >= pd.Timestamp("2026-01-01 00:00")
    assert cleaned.order_ts.max() <= pd.Timestamp("2026-04-30 23:59")
    assert pd.api.types.is_numeric_dtype(cleaned.order_value_inr), "Order value is not numeric"
    print(f"Cleaned order rows: {len(cleaned):,}")

    # Outer split happens before EDA, outlier fence, or imputation.
    train, test = train_test_split(cleaned, test_size=0.20, random_state=RANDOM_STATE, stratify=cleaned["cancelled"])
    train = train.copy().reset_index(drop=True)
    test = test.copy().reset_index(drop=True)
    train, test, fences = flag_order_value_outliers(train, test)
    train.to_csv(DATA / "train.csv", index=False)
    test.to_csv(DATA / "test.csv", index=False)
    outlier_counts = {"train": int(train.order_value_outlier.sum()), "test": int(test.order_value_outlier.sum())}

    train_imp, test_imp, impute_values = impute_from_training(train, test)
    train_imp.to_csv(DATA / "train_imputed.csv", index=False)
    test_imp.to_csv(DATA / "test_imputed.csv", index=False)

    # Merge only the imputed training split; preserve the required indicators.
    restaurants = pd.read_csv(DATA / "restaurants.csv")
    customers = pd.read_csv(DATA / "customers.csv")
    merged = train_imp.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
    merged = merged.merge(customers.drop(columns=["city"]), on="customer_id", how="left", indicator="_merge_customer")
    assert (merged["_merge_restaurant"] == "both").all()
    assert (merged["_merge_customer"] == "both").all()
    pandas_city_weather = (merged.groupby(["city", "weather"], observed=False)
        .agg(mean_delivery_time_min=("delivery_time_min", "mean"), order_count=("order_id", "count"), cancellation_rate=("cancelled", "mean"))
        .reset_index())
    pandas_city = (merged.assign(over_60=merged.delivery_time_min > 60).groupby("city")
        .agg(pct_over_60=("over_60", lambda x: 100 * x.mean())).reset_index())

    # Vectorised NumPy equivalents, no row-wise loops.
    delivery = merged["delivery_time_min"].to_numpy(dtype=float)
    cities = merged["city"].to_numpy()
    weather = merged["weather"].to_numpy()
    city_order = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    weather_order = ["clear", "rain", "heavy_rain"]
    np_pct, np_matrix = [], np.full((5, 3), np.nan)
    for i, city in enumerate(city_order):
        cmask = cities == city
        np_pct.append(100 * np.mean(delivery[cmask] > 60))
        for j, wx in enumerate(weather_order):
            mask = cmask & (weather == wx)
            if mask.any(): np_matrix[i, j] = delivery[mask].mean()
    pandas_pct = pandas_city.set_index("city").loc[city_order, "pct_over_60"].to_numpy()
    pandas_matrix = pandas_city_weather.pivot(index="city", columns="weather", values="mean_delivery_time_min").reindex(index=city_order, columns=weather_order).to_numpy()
    pct_diff = float(np.max(np.abs(np.asarray(np_pct) - pandas_pct)))
    matrix_diff = float(np.nanmax(np.abs(np_matrix - pandas_matrix)))
    assert pct_diff < 1e-6, f"NumPy/Pandas city percentage mismatch: {pct_diff}"
    assert matrix_diff < 1e-6, f"NumPy/Pandas city-weather matrix mismatch: {matrix_diff}"
    print(f"NumPy/Pandas max absolute difference: pct={pct_diff:.3e}, matrix={matrix_diff:.3e}")

    # Training-only exploratory statistics.
    skew_rows = []
    for col in ["delivery_time_min", "order_value_inr"]:
        vals = train_imp[col].astype(float)
        skew_rows.append({"feature": col, "skew_before": float(vals.skew()), "skew_after_log1p": float(np.log1p(vals.clip(lower=0)).skew())})
    corr = train_imp.select_dtypes(include=[np.number]).corr(numeric_only=True)["delivery_time_min"].drop(labels=["delivery_time_min"], errors="ignore").abs().sort_values(ascending=False).head(3)
    corr_rows = [{"feature": k, "correlation": float(train_imp[k].corr(train_imp.delivery_time_min))} for k in corr.index]

    # Hypothesis test 1: Shapiro on random samples of 500 clear/rain orders.
    rng = np.random.default_rng(RANDOM_STATE)
    clear = train_imp.loc[train_imp.weather == "clear", "delivery_time_min"].to_numpy()
    rain = train_imp.loc[train_imp.weather == "rain", "delivery_time_min"].to_numpy()
    clear_s = rng.choice(clear, min(500, len(clear)), replace=False)
    rain_s = rng.choice(rain, min(500, len(rain)), replace=False)
    sh_clear, sh_rain = stats.shapiro(clear_s), stats.shapiro(rain_s)
    normal = sh_clear.pvalue >= 0.05 and sh_rain.pvalue >= 0.05
    if normal:
        test1 = stats.ttest_ind(clear, rain, equal_var=False)
        test1_name = "Welch independent two-sample t-test"
    else:
        test1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        test1_name = "Mann–Whitney U test"

    # Hypothesis test 2: city means; choose Kruskal if Shapiro evidence rejects normality.
    city_groups = [train_imp.loc[train_imp.city == c, "delivery_time_min"].to_numpy() for c in city_order]
    city_test = stats.kruskal(*city_groups)
    # Hypothesis test 3: payment mode vs cancellation.
    observed = pd.crosstab(train_imp.payment_mode, train_imp.cancelled)
    chi2, chi_p, chi_dof, expected = stats.chi2_contingency(observed)
    expected_df = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
    # Hypothesis test 4: normal-approximation CI requested explicitly.
    vals = train_imp.delivery_time_min.to_numpy(dtype=float)
    mean, sd, n = float(vals.mean()), float(vals.std(ddof=1)), len(vals)
    ci = (mean - 1.96 * sd / np.sqrt(n), mean + 1.96 * sd / np.sqrt(n))

    # Data quality defect counts are unique affected rows where possible.
    # Counts are derived from the raw input before cleaning.
    raw_no_dupes = raw.drop_duplicates().copy()
    raw_city_bad = raw_no_dupes.city.astype(str).str.strip().ne(raw_no_dupes.city.astype(str)) | raw_no_dupes.city.astype(str).str.lower().eq("bangalore") | raw_no_dupes.city.astype(str).str.lower().isin([c.lower() for c in city_order]) & raw_no_dupes.city.astype(str).ne(raw_no_dupes.city.astype(str).str.title())
    raw_text_value = raw_no_dupes.order_value_inr.astype(str).str.contains(r"^INR\s", regex=True)
    raw_date = raw_no_dupes.order_ts.astype(str).str.contains(r"^\d{2}/\d{2}/\d{4}", regex=True)
    raw_bad_items = raw_no_dupes["items"].eq(0)
    raw_bad_distance = pd.to_numeric(raw_no_dupes.distance_km, errors="coerce").lt(0)
    raw_missing = raw_no_dupes[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1) | raw_no_dupes.weather.eq("NA")
    ts_min, ts_max = cleaned.order_ts.min(), cleaned.order_ts.max()
    data_quality = [
        {"dimension": "Accuracy", "defect": "Impossible items=0 and negative distance", "affected_rows": int((raw_bad_items | raw_bad_distance).sum()), "fix": "Removed rows with items < 1 or negative distance"},
        {"dimension": "Completeness", "defect": "Missing distance/prep/rider values and weather text NA", "affected_rows": int(raw_missing.sum()), "fix": "Weather NA converted to missing; remaining fields imputed from training only"},
        {"dimension": "Consistency", "defect": "Mixed date formats, city case/spacing/Bangalore, INR text values", "affected_rows": int((raw_date | raw_city_bad | raw_text_value).sum()), "fix": "Explicit date parsing, city normalization, numeric INR parsing"},
        {"dimension": "Timeliness", "defect": f"Parsed timestamp range {ts_min} to {ts_max}; expected Jan-Apr 2026", "affected_rows": 0, "fix": "Validated timestamps against stated window; none outside"},
    ]

    log_df = pd.DataFrame(cleaning_log)
    report = [
        "# Part A — Data foundation and statistical audit", "",
        "## Reproduction", "", "Command: `python scripts/parta_clean_and_audit.py`", "",
        f"Cleaned rows: **{len(cleaned):,}**. Outer split: **{len(train):,} training** and **{len(test):,} test** rows (80/20, stratified by cancelled, random_state=42).", "",
        "## Cleaning-step log", "", markdown_table(log_df), "",
        "## Training-only outlier flags and imputation", "",
        f"Order-value fences learned from training only: Q1={fences['q1']:.2f}, Q3={fences['q3']:.2f}, IQR={fences['iqr']:.2f}, lower={fences['lower']:.2f}, upper={fences['upper']:.2f}.",
        f"Outlier flags: train={outlier_counts['train']}, test={outlier_counts['test']}. Rows were flagged, not removed.",
        f"Training medians: `{json.dumps(impute_values['medians'])}`; weather mode: `{impute_values['weather_mode']}`. Missing cells after imputation: train={int(train_imp[['distance_km','prep_time_min','rider_load','weather']].isna().sum().sum())}, test={int(test_imp[['distance_km','prep_time_min','rider_load','weather']].isna().sum().sum())}.", "",
        "## Pandas aggregation and NumPy verification", "", "### Mean delivery time, count and cancellation rate by city and weather", "", markdown_table(pandas_city_weather.round(4)), "",
        "### Percentage of orders over 60 minutes by city", "", markdown_table(pandas_city.round(4)), "",
        f"NumPy/Pandas maximum absolute differences: city percentage={pct_diff:.3e}; 5×3 city-weather mean matrix={matrix_diff:.3e}. Both assertions passed (<1e-6).", "",
        "## Exploratory analysis (training split only)", "", "### Skewness before and after log1p", "", markdown_table(pd.DataFrame(skew_rows).round(4)), "",
        "### Three strongest absolute numeric correlations with delivery time", "", markdown_table(pd.DataFrame(corr_rows).round(4)), "",
        "### Data-quality dimensions", "", markdown_table(pd.DataFrame(data_quality)), "",
        "## Hypothesis tests (alpha = 0.05)", "",
        "### 1. Clear vs rain delivery time", "",
        f"H0: the clear and rain groups have the same delivery-time distribution/central tendency. H1: they differ. Shapiro-Wilk clear: W={sh_clear.statistic:.4f}, p={sh_clear.pvalue:.4g}; rain: W={sh_rain.statistic:.4f}, p={sh_rain.pvalue:.4g}. Selected test: {test1_name}; statistic={test1.statistic:.4f}, p={test1.pvalue:.4g}. Decision: {'reject H0' if test1.pvalue < .05 else 'fail to reject H0'}; weather category {'is' if test1.pvalue < .05 else 'is not'} associated with a statistically detectable difference in delivery times in this sample.", "",
        "### 2. Delivery time across five cities", "",
        f"H0: all five cities have the same delivery-time distribution. H1: at least one differs. Test: Kruskal–Wallis; statistic={city_test.statistic:.4f}, p={city_test.pvalue:.4g}. Decision: {'reject H0' if city_test.pvalue < .05 else 'fail to reject H0'}; this indicates {'city-level delivery-time differences worth investigating' if city_test.pvalue < .05 else 'insufficient evidence of city-level differences'}.", "",
        "### 3. Payment mode and cancellation", "",
        f"H0: payment_mode and cancelled are independent. H1: they are associated. Chi-square statistic={chi2:.4f}, df={chi_dof}, p={chi_p:.4g}. Decision: {'reject H0' if chi_p < .05 else 'fail to reject H0'}. A significant association does not prove causation because other order and customer factors may influence both variables.", "",
        "Observed frequencies:", "", markdown_table(observed.reset_index()), "", "Expected frequencies:", "", markdown_table(expected_df.reset_index().round(3)), "",
        "### 4. 95% confidence interval for mean delivery time", "",
        f"n={n:,}, mean={mean:.4f} minutes, sample SD={sd:.4f}; 95% normal-approximation CI=[{ci[0]:.4f}, {ci[1]:.4f}] minutes using x-bar ± 1.96·s/√n. In repeated sampling, 95% of intervals constructed this way would contain the population mean; this is not a 95% probability statement about this already-computed interval.", "",
        "For test 1, a Type I error means concluding clear and rain delivery times differ when they do not; a Type II error means failing to detect a real difference.", "",
        "## Output files", "",
        "`data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, and `data/test_imputed.csv` were generated. The held-out test split was not used to calculate imputation values, outlier fences, EDA statistics, or hypothesis-test statistics.",
    ]
    (REPORTS / "parta_data_audit.md").write_text("\n".join(report), encoding="utf-8")
    print("Part A complete. Outputs: train/test splits, imputed splits, reports/parta_data_audit.md")

if __name__ == "__main__":
    main()
