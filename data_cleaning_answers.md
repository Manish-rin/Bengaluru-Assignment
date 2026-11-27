# Bengaluru House Data Cleaning — Answers and Explanations

This document answers the 29 questions in `data_cleaning.ipynb`. Code snippets are written for the raw CSV and use pandas. The notebook has 13,320 rows and 9 columns before cleaning. Results below refer to `Bengaluru_House_Data.csv` as supplied.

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
    data["bedroom_count"].gt(0),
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
