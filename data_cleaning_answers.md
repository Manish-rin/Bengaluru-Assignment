# Bengaluru House Data Cleaning — Answers and Explanations

This document answers 51 data-cleaning questions based on `data_cleaning.ipynb`. Code snippets are written for the raw CSV and use pandas. The notebook has 13,320 rows and 9 columns before cleaning. Results below refer to `Bengaluru_House_Data.csv` as supplied.

## Section A — Dataset Understanding

### 1. How many rows and columns are present?

There are **13,320 rows and 9 columns** (`data.shape == (13320, 9)`). Use `data.shape` for a live check.

### 2. Identify numerical and categorical columns.

Stored as numeric: `bath`, `balcony`, and `price` (all floating-point; the count columns contain whole numbers but allow missing values). Stored as categorical/text: `area_type`, `availability`, `location`, `size`, `society`, and `total_sqft`. `total_sqft` is numeric in meaning but stored as text because it includes ranges and unit names. `size` is also text and needs parsing before use as a numeric bedroom count.

```python
numeric_columns = data.select_dtypes(include="number").columns.tolist()
categorical_columns = data.select_dtypes(exclude="number").columns.tolist()
```

### 3. Identify columns containing missing values.

`location` (1), `size` (16), `society` (5,502), `bath` (73), and `balcony` (609) contain missing values.

```python
data.isna().sum().loc[lambda counts: counts.gt(0)]
```

### 4. Calculate the percentage of missing values in each column.

| Column | Missing | Missing % |
|---|---:|---:|
| area_type | 0 | 0.00% |
| availability | 0 | 0.00% |
| location | 1 | 0.01% |
| size | 16 | 0.12% |
| society | 5,502 | 41.31% |
| total_sqft | 0 | 0.00% |
| bath | 73 | 0.55% |
| balcony | 609 | 4.57% |
| price | 0 | 0.00% |

```python
(data.isna().mean() * 100).round(2).sort_values(ascending=False)
```

### 5. Identify columns where missingness may itself carry information.

`society` is missing for 41.31% of records. Missingness may indicate an independent property, an unregistered/unknown society, or simply that the society was not recorded; these explanations cannot be distinguished from this dataset alone. Preserve that distinction with a missingness flag if society is useful, or drop the column if it is not. Missing `balcony` may similarly mean “not recorded” rather than zero balconies, so do not silently treat missing as zero.

```python
data["society_missing"] = data["society"].isna().astype("int8")
```

## Section B — Missing Value Handling

### 6. Drop rows where the price column is missing.

There are **no missing prices** in this source data, but this is the safe explicit check before modeling:

```python
data = data.dropna(subset=["price"]).copy()
```

### 7. Fill missing bath values using the median.

The raw `bath` median is **2**. Median imputation is less affected by unusually high bathroom counts than mean imputation and returns a plausible integer count.

```python
bath_median = data["bath"].median()
data["bath"] = data["bath"].fillna(bath_median).astype("int8")
```

### 8. Fill missing balcony values using the mode.

The most frequent balcony count is **2**. Use the mode because balcony count is discrete and the mode is an observed category. (The mode should be calculated from the training data only in a predictive workflow.)

```python
balcony_mode = data["balcony"].mode().iat[0]
data["balcony"] = data["balcony"].fillna(balcony_mode).astype("int8")
```

### 9. Why is median preferred over mean for some columns?

Counts such as `bath` are discrete and skewed, with some unusually large values. The mean can be pulled toward those extremes and may be fractional. The median is robust to outliers and remains a representative whole-number count after rounding/conversion. For categorical or discrete `balcony`, mode is more interpretable than either mean or median.

### 10. Create a binary column indicating whether a value was originally missing.

Create flags **before imputation** so they preserve the original missingness information:

```python
for column in ["bath", "balcony", "society"]:
    data[f"{column}_was_missing"] = data[column].isna().astype("int8")
```

### 11. When is it statistically unsafe to fill missing values?

Imputation can bias results when missingness depends on the unobserved value (MNAR), when missingness is associated with the outcome, when large gaps are filled with a single constant, or when statistics are calculated using validation/test rows. Investigate the missingness mechanism, retain missingness indicators when informative, and fit imputers on training data only. For a large or systematically missing field, dropping it or using a model that handles missing values may be more defensible.

### 12. Impute bath using group-wise statistics based on size.

Group by a normalized bedroom count and use the within-group median, falling back to the overall median for groups with no observed bathroom values. Extract the count defensively; malformed size strings remain missing and use the fallback.

```python
bedrooms = pd.to_numeric(data["size"].str.extract(r"(\d+)")[0], errors="coerce")
group_medians = data.groupby(bedrooms)["bath"].transform("median")
data["bath"] = data["bath"].fillna(group_medians).fillna(data["bath"].median())
```

In a model evaluation pipeline, calculate group medians using the training fold only to avoid leakage.

### 13. Compare dropna vs model-based imputation.

`dropna` is simple and avoids inventing values, but discards rows and can bias the sample if missingness is systematic. Model-based imputation can use correlated predictors and preserve more records, but adds assumptions, complexity, and uncertainty; it can also overfit or leak information if fitted before splitting. Here `bath` is only 0.55% missing and `balcony` 4.57% missing, so median/mode or size-group imputation with missingness flags is a practical baseline. Compare strategies using cross-validation on training data and an evaluation metric relevant to the price model.

## Section C — Data Cleaning & Consistency

### 14. Remove duplicate rows.

There are **529 exact duplicate rows** in the raw data. Remove exact duplicates and reset the index:

```python
data = data.drop_duplicates().reset_index(drop=True)
```

### 15. Detect inconsistent text patterns in location (case, spacing, spelling).

Whitespace and case can be normalized automatically. Spellings need review: inspect frequent values and likely near-duplicates; avoid blindly merging names based only on fuzzy similarity.

```python
locations = data["location"].dropna().astype("string")
normalized = locations.str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
print("Raw unique:", locations.nunique(), "after case/space normalization:", normalized.nunique())
print(locations[locations.ne(locations.str.strip())].unique()[:20])
print(locations.value_counts().head(30))
```

### 16. How would you standardize location names automatically?

First trim/collapse whitespace and standardize case. Then apply a reviewed alias dictionary for known spellings, and manually inspect low-frequency names or fuzzy-match candidates before merging. A geocoding/reference table is preferable when available because similar strings can refer to different places.

```python
data["location"] = (data["location"].astype("string").str.strip()
                    .str.replace(r"\s+", " ", regex=True).str.upper())
aliases = {"WHITEFILED": "WHITEFIELD", "WHIETFIELD": "WHITEFIELD"}
data["location"] = data["location"].replace(aliases)
```

### 17. Detect malformed entries in size that do not follow BHK/Bedroom patterns.

Accept positive integer labels ending in `BHK`, `Bedroom`, or `RK` (case-insensitive), after trimming. Report everything else for review rather than silently coercing it.

```python
valid_size = data["size"].astype("string").str.strip().str.fullmatch(
    r"\d+\s*(?:BHK|Bedroom|RK)", case=False, na=False
)
malformed_size = data.loc[~valid_size, "size"].value_counts(dropna=False)
```

### 18. Identify rows where balcony count exceeds bath count. What should be done?

There are **552 rows** with `balcony > bath` in the raw data. This is not necessarily impossible: a home can have more balconies than bathrooms. Flag and inspect these records for data-entry issues; do not automatically delete or change them based on this relationship alone.

```python
balcony_exceeds_bath = data.loc[data["balcony"] > data["bath"]]
```

### 19. Write a check to ensure bath values are logically consistent with bedrooms.

After deriving a total room/bedroom count, flag implausible or suspicious bathroom counts for review. A flexible rule such as bathrooms exceeding bedrooms by more than one is a screening heuristic, not a universal fact; studio/RK listings and unusual homes may need separate treatment.

```python
room_count = data["BHK"].fillna(0) + data["Bedroom"].fillna(0) + data["RK"].fillna(0)
inconsistent_bath = data.loc[(room_count > 0) & (data["bath"] > room_count + 1)]
```

### 20. How would you programmatically verify that price has no negative or zero values?

Check for any value less than or equal to zero and report offending rows. The minimum source price is **8**, so the raw data has no non-positive price values.

```python
invalid_price = data["price"].le(0) | data["price"].isna()
assert not invalid_price.any(), data.loc[invalid_price, ["price"]]
```

## Section D — Feature Engineering

### 21. Convert size into a numerical number of bedrooms.

Extract the leading integer and retain a separate label/category if needed to distinguish BHK, Bedroom, and RK. This handles the supplied size formats without creating three sparse count columns.

```python
data["bedroom_count"] = pd.to_numeric(
    data["size"].astype("string").str.extract(r"^\s*(\d+)")[0], errors="coerce"
)
```

### 22. Extract numerical values from total_sqft where ranges are given.

Use the midpoint of a valid two-ended range as a consistent approximation; retain a flag if the range itself matters for uncertainty.

```python
def range_midpoint(value):
    parts = str(value).strip().split("-")
    if len(parts) == 2:
        try:
            return (float(parts[0].strip()) + float(parts[1].strip())) / 2
        except ValueError:
            return np.nan
    return np.nan
```

Apply this only to range strings; the general parser in question 25 handles other entries.

### 23. Handle non-numeric values in total_sqft.

Separate supported unit labels and ranges from genuinely unparseable text. Convert known units to square feet, mark unsupported/malformed entries as missing, then inspect those rows. Do not use `errors="coerce"` without checking what was lost.

### 24. Drop rows where total_sqft cannot be converted to a valid number.

After conversion, keep only finite, positive areas and count excluded records:

```python
data["total_sqft"] = pd.to_numeric(data["total_sqft"], errors="coerce")
valid_area = data["total_sqft"].notna() & np.isfinite(data["total_sqft"]) & data["total_sqft"].gt(0)
data = data.loc[valid_area].copy()
```

Run this after using the unit-aware parser below; direct conversion alone would discard valid unit strings and ranges.

### 25. Extract numerical area values from strings like `34.46Sq. Meter`.

Parse the numeric portion and unit, convert to square feet (1 square metre = 10.7639 sq ft), and return missing for unsupported formats. The same helper also handles common units in this dataset and range midpoints.

```python
UNIT_TO_SQFT = {
    "sq meter": 10.7639, "sq meters": 10.7639, "sqm": 10.7639,
    "sq yards": 9.0, "sq yard": 9.0, "sqyd": 9.0,
    "acres": 43560.0, "acre": 43560.0,
    "perch": 272.25, "cents": 435.6,
    "guntha": 1089.0, "grounds": 2400.0,
}

def to_sqft(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if "-" in text:
        parts = text.split("-")
        if len(parts) == 2:
            try:
                return (float(parts[0].strip()) + float(parts[1].strip())) / 2
            except ValueError:
                return np.nan
    match = re.fullmatch(r"\s*([\d,]+(?:\.\d+)?)\s*(.*?)\s*", text)
    if not match:
        return np.nan
    amount = float(match.group(1).replace(",", ""))
    unit = re.sub(r"\s+", " ", match.group(2).replace(".", " ").strip().lower())
    unit = re.sub(r"\s+", " ", unit)
    if not unit:
        return amount
    factor = UNIT_TO_SQFT.get(unit)
    return amount * factor if factor is not None else np.nan

data["total_sqft"] = data["total_sqft"].map(to_sqft)
```

### 26. Convert all area units to square feet.

Use one documented conversion table and apply it consistently. The factors used above include square metres × 10.7639, square yards × 9, acres × 43,560, perch × 272.25, cents × 435.6, guntha × 1,089, and grounds × 2,400. Verify factors against the expected unit definitions if source data may use local conventions.

### 27. Create a new column `price_per_sqft`.

The source `price` is in lakh rupees, so multiply by 100,000 to get rupees before dividing by square feet. Ensure area is positive and finite first.

```python
data["price_per_sqft"] = (data["price"] * 100_000) / data["total_sqft"]
```

### 28. Create a feature representing price per bedroom.

Divide total price by the bedroom count, after ensuring it is positive. To express the result in rupees, convert lakh to rupees as above. Studio/RK homes should be handled separately or assigned an explicitly defined room-equivalent; do not divide by zero.

```python
data["price_per_bedroom"] = np.where(
    data["bedroom_count"].gt(0).fillna(False),
    data["price"] * 100_000 / data["bedroom_count"],
    np.nan,
)
```

### 29. Reduce high-cardinality locations by grouping rare locations as `Other`.

Count locations after standardizing spelling. Replace locations with at most 10 training records with `OTHER`. In predictive modeling, learn this frequency mapping on the training split only and apply the same mapping to validation/test data; otherwise the test set influences feature preparation.

```python
counts = data["location"].value_counts()
rare_locations = counts[counts <= 10].index
data["location_model"] = data["location"].where(~data["location"].isin(rare_locations), "OTHER")
```

## Recommended workflow notes

- Preserve the raw columns or work from a copy so that cleaning decisions can be audited.
- Make missingness flags before imputation and fit all learned preprocessing (imputers, rare-category cutoffs, encoders) on the training split only.
- The notebook's current parser uses exact unit strings and can fail on unsupported text; the parser above returns `NaN` for malformed input so those rows can be reviewed explicitly.
- Treat physical plausibility checks as review flags unless the data definition makes the rule certain.


## Section E — Outlier Detection & Treatment

The examples below assume `data` has been cleaned through the feature-engineering steps and contains numeric `price_per_sqft`, `total_sqft`, and `bedroom_count` columns. Outlier thresholds are review rules; check results against domain knowledge before removing records.

### 30. Identify outliers in `price_per_sqft` using the IQR method.

The IQR is the 75th percentile minus the 25th percentile. Values below Q1 − 1.5×IQR or above Q3 + 1.5×IQR are flagged as potential outliers. This common screening rule can flag valid luxury or low-cost properties too.

```python
q1 = data["price_per_sqft"].quantile(0.25)
q3 = data["price_per_sqft"].quantile(0.75)
iqr = q3 - q1
lower_iqr = q1 - 1.5 * iqr
upper_iqr = q3 + 1.5 * iqr
price_ppsf_outliers = data.loc[
    ~data["price_per_sqft"].between(lower_iqr, upper_iqr)
]
```

### 31. Remove properties where `total_sqft / bedrooms < 300`.

Treat this as a conservative plausibility filter and only apply it when bedroom count is positive and area is valid. It excludes studio/RK or missing bedroom-count records from this particular ratio rule; consider handling them separately.

```python
area_per_bedroom = data["total_sqft"] / data["bedroom_count"].where(data["bedroom_count"].gt(0))
data_area_filtered = data.loc[area_per_bedroom.ge(300)].copy()
```

### 32. Visualize outliers using box plots.

A box plot shows the median, quartiles, and potential points beyond the whiskers. A log scale is useful when price per square foot is strongly right-skewed; keep the original values for calculations.

```python
import matplotlib.pyplot as plt

ax = data.boxplot(column="price_per_sqft", figsize=(8, 4))
ax.set_title("Price per square foot: potential outliers")
ax.set_ylabel("Rupees per square foot")
plt.tight_layout()
plt.show()
```

### 33. Explain the impact of outliers on machine-learning models.

Outliers can pull mean-based summaries and least-squares regression toward extreme observations, distort feature scales, and increase prediction error for typical listings. Tree-based models are often less sensitive to feature scaling but can still learn splits from erroneous extremes. Genuine high-end homes may be important signal, so investigate them and compare robust, transformed, capped, and unfiltered approaches using validation data.

### 34. Identify properties where `total_sqft` is unrealistically low for the bedroom count.

Use area per bedroom as a screening signal. The 300 sq ft threshold is a practical rule of thumb for this assignment, not a universal housing standard; inspect flagged records before deciding to exclude them.

```python
low_area_per_bedroom = data.loc[
    data["bedroom_count"].gt(0)
    & (data["total_sqft"] / data["bedroom_count"] < 300)
]
```

### 35. Define domain rules to validate real-estate data.

Useful validation rules include positive finite price and area; positive bedroom counts where applicable; nonnegative integer bathroom and balcony counts; recognized area units; valid size labels; and reasonable area-per-bedroom and price-per-square-foot ranges for the relevant locality. These rules should produce review flags first. Set hard bounds only after confirming they fit the local market and the source's definitions.

### 36. Remove logically impossible property listings.

Remove records only when a definite validity rule fails (for example, nonpositive price or area, or an unparseable required target). Keep heuristic anomalies as review flags unless confirmed erroneous. This example removes invalid essential values and leaves the threshold-based area rule separately inspectable.

```python
valid_listing = (
    data["price"].gt(0)
    & data["total_sqft"].gt(0)
    & np.isfinite(data["price"])
    & np.isfinite(data["total_sqft"])
)
data_valid = data.loc[valid_listing].copy()
```

### 37. How would you cap extreme values instead of deleting them?

Winsorization caps values at chosen quantiles, retaining each row while limiting the influence of extremes. Choose bounds from training data only, and compare with robust models and unmodified values.

```python
lower_cap, upper_cap = data["price_per_sqft"].quantile([0.01, 0.99])
data["price_per_sqft_capped"] = data["price_per_sqft"].clip(lower_cap, upper_cap)
```

### 38. Apply winsorization to `price_per_sqft`.

The code above applies 1st/99th percentile capping. The quantiles are illustrative choices; tune them with training data and validation performance. Keep the uncapped feature for traceability.

## Section F — Encoding & Scaling

### 39. Encode the location column using label encoding.

Label encoding maps each category to an integer. It is useful when a tool requires integer category codes, but the numbers create a false order and distance between locations for many models. Fit the encoder on training data and handle unseen test categories explicitly.

```python
from sklearn.preprocessing import LabelEncoder

location_encoder = LabelEncoder()
data["location_label"] = location_encoder.fit_transform(
    data["location"].fillna("UNKNOWN").astype(str)
)
```

For model evaluation, fit `location_encoder` on training rows only; this simple demonstration fits on all rows and must not be used as an evaluation pipeline.

### 40. Apply one-hot encoding to the location column.

One-hot encoding creates a binary indicator for each location, avoiding an artificial numeric order. `OneHotEncoder(handle_unknown="ignore")` is convenient in a scikit-learn pipeline because it learns categories from training data and handles new locations.

```python
from sklearn.preprocessing import OneHotEncoder

location_ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
location_matrix = location_ohe.fit_transform(data[["location"]].fillna("UNKNOWN"))
```

### 41. Compare frequency encoding vs one-hot encoding for location.

One-hot encoding keeps each neighborhood distinct but can create many sparse columns when there are many locations. Frequency encoding replaces each name with its occurrence count or proportion, which is compact but merges the representation of locations with equal frequency and carries no direct price meaning. Learn either mapping on training data only and map unseen categories to a fallback value.

```python
location_frequency = data["location"].value_counts(normalize=True)
data["location_frequency"] = data["location"].map(location_frequency).fillna(0)
```

### 42. Implement target encoding and explain data leakage risks.

Target encoding replaces a location with a smoothed training-set mean price. Computing it on the full dataset leaks each validation row's target into its feature, inflating validation scores. Use out-of-fold encodings for training rows and a mapping learned from each training fold for validation/test rows; a library encoder or carefully built pipeline is safer.

```python
# Demonstration of the mapping on training data only (not out-of-fold training encoding).
train = data_train.copy()  # define this after splitting data into train and validation sets
global_mean = train["price"].mean()
stats = train.groupby("location")["price"].agg(["mean", "count"])
smoothing = 20
smoothed_mean = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
train["location_target_mean"] = train["location"].map(smoothed_mean).fillna(global_mean)
validation["location_target_mean"] = validation["location"].map(smoothed_mean).fillna(global_mean)
```

The variables `data_train` and `validation` must come from a split made before calculating the target statistics. For training features, use out-of-fold target means rather than the direct in-sample mapping shown above.

### 43. How do you prevent the dummy-variable trap?

With an intercept in a linear model, drop one one-hot category as the reference level (`drop="first"`) or omit the intercept. This avoids perfect linear dependence among the indicators. Regularized models can tolerate redundant columns numerically, but a reference category still makes linear coefficients easier to interpret.

```python
location_ohe_reference = OneHotEncoder(
    drop="first", handle_unknown="ignore", sparse_output=False
)
```

### 44. Normalize numerical columns such as `total_sqft`, `bath`, and `price`.

Min-max normalization maps values into a fixed interval, usually [0, 1]. Fit it on training features only. In supervised price prediction, `price` is the target and must not be included among the input features; scale it only if the chosen modeling method requires target transformation.

```python
from sklearn.preprocessing import MinMaxScaler

numeric_features = ["total_sqft", "bath", "balcony", "bedroom_count"]
minmax = MinMaxScaler()
X_train_scaled = minmax.fit_transform(X_train[numeric_features])
X_valid_scaled = minmax.transform(X_valid[numeric_features])
```

### 45. Scale numerical features using `StandardScaler`.

Standardization subtracts the training mean and divides by the training standard deviation. It produces zero-centered, unit-variance features (where variance is nonzero). Fit on training data and reuse the fitted scaler for validation/test data.

```python
from sklearn.preprocessing import StandardScaler

standard_scaler = StandardScaler()
X_train_standard = standard_scaler.fit_transform(X_train[numeric_features])
X_valid_standard = standard_scaler.transform(X_valid[numeric_features])
```

### 46. Compare Min-Max scaling vs Standard scaling for this dataset.

Min-max scaling bounds training values to [0, 1], but a single extreme house can compress most observations into a narrow interval, and future values can fall outside that range. Standard scaling centers the data and handles varying units, but is also sensitive to outliers and does not bound values. Compare with robust scaling or log-transforming highly skewed positive features when appropriate. Tree models generally do not need feature scaling.

### 47. Identify columns that should NOT be scaled and justify.

Do not scale identifiers, raw category labels, one-hot indicator columns, or binary missingness flags: scaling makes categories harder to interpret and usually offers no benefit. Do not scale `price` when it is the prediction target as though it were an input feature; if target scaling is intentionally used, apply an invertible target transformer and report predictions in original units. Scale only numeric input features for models that benefit from it.

### 48. How does feature scaling affect distance-based algorithms?

Distance-based methods such as k-nearest neighbors and many clustering algorithms compare feature distances directly. A feature measured in large units (such as square feet) can dominate a smaller-range count (such as bathrooms) unless features are scaled. Scaling gives input dimensions more comparable influence, though the choice of scaler and treatment of outliers still affect the resulting neighborhoods.

## Section G — Transformation & Distribution

### 49. Analyze skewness of price before and after log transformation.

Housing prices are commonly right-skewed: many listings are relatively affordable, with fewer very expensive homes forming a long upper tail. Compare numeric skewness before and after applying `log1p`, which is defined for zero and positive values. Since this dataset's prices are positive, `log(price)` is also valid; `log1p` is a safe general choice. A smaller absolute skew after transformation indicates a more symmetric distribution, but does not prove the data is normally distributed.

```python
price = data["price"].dropna()
price_log = np.log1p(price)
print("Price skewness:", price.skew())
print("log1p(price) skewness:", price_log.skew())
```

### 50. Why is log transformation suitable for housing prices?

Prices are positive and often span a wide range with a long right tail. A logarithm compresses large values more than small ones, which can reduce skew and the influence of extreme prices. For some models it can make relationships more nearly linear and errors more evenly spread. It changes the scale from additive price differences to relative differences, so interpret coefficients accordingly and transform predictions back with `expm1` when using `log1p(price)` as the target. A log transform does not automatically remove outliers or guarantee normal residuals.

```python
data["log_price"] = np.log1p(data["price"].clip(lower=0))
# If a model predicts log_price, return predictions to lakh rupees with:
# predicted_price = np.expm1(predicted_log_price)
```

### 51. Identify multimodal distributions in `price_per_sqft`.

Inspect a histogram/KDE and consider whether multiple peaks persist under reasonable bin widths or bandwidths. Multiple peaks can reflect different location markets, property types, or segments rather than data errors. The plot is exploratory; confirm candidate modes using subgroup plots (for example, by location or area type) and avoid assuming a single Gaussian distribution.

```python
import matplotlib.pyplot as plt

values = data["price_per_sqft"].replace([np.inf, -np.inf], np.nan).dropna()
ax = values.plot(kind="hist", bins=60, density=True, alpha=0.35, figsize=(9, 4))
values.plot(kind="kde", ax=ax, linewidth=2)
ax.set_title("Distribution of price per square foot")
ax.set_xlabel("Price per square foot (rupees)")
plt.tight_layout()
plt.show()
```
