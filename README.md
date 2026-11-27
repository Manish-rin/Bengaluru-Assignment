# Bengaluru House Price Data Cleaning

This project explores and cleans a dataset of Bengaluru home listings, prepares useful property features, and demonstrates how the cleaned data can be used for house-price analysis. It is organized as Jupyter notebooks, a CSV source file, and written answers to the data-cleaning questions.

## Getting started

### Requirements

- Python 3
- Jupyter Notebook or JupyterLab
- pandas
- NumPy
- scikit-learn (for the model-comparison section in the analysis notebook)

Install the packages in an environment of your choice:

```bash
python -m pip install pandas numpy scikit-learn jupyter
```

### Run the notebook

Open a terminal in this project directory and start Jupyter:

```bash
jupyter notebook
```

Open `data_cleaning.ipynb` and run the cells from top to bottom. The notebook reads `Bengaluru_House_Data.csv` by a relative path, so keep the CSV in the project directory or update the read path if you move it. `assignment_answers.ipynb` contains the written responses and explanatory code examples.

## Project files

| File or directory | Contents and purpose |
|---|---|
| `Bengaluru_House_Data.csv` | Source dataset of Bengaluru property listings. This is the input used by the notebook. |
| `data_cleaning.ipynb` | Main exploratory and cleaning notebook. It examines the data, handles missing values and duplicates, cleans location and area fields, engineers features such as price per square foot, and includes a regression-model comparison. |
| `assignment_answers.ipynb` | Jupyter notebook with the 51 assignment answers, explanations, and runnable solution cells. |
| `data_cleaning_answers.md` | Plain Markdown version of the question-by-question answers, including code examples. Convenient to read without launching Jupyter. |
| `data_cleaning_backup.ipynb` | Backup copy of the original cleaning notebook. Use it for reference if comparing notebook changes. |
| `data_cleaning.pdf` | PDF export of the data-cleaning material for reading or printing. |
| `.gitignore` | Git ignore rules. It currently excludes `tokens.txt`. |
| `ml_env/` | Local Python environment and installed packages, if present. It is machine-specific and is not needed to understand the project; create your own environment using the requirements above. |

## Notebook workflow

The main notebook follows this general sequence:

1. Load the CSV and inspect its size, types, summary statistics, and missing values.
2. Remove or impute incomplete records where appropriate and remove duplicate rows.
3. Normalize location labels and group infrequent locations into `OTHER`.
4. Parse bedroom counts and convert mixed area values and units to square feet.
5. Create price-per-square-foot features and apply basic outlier filters.
6. Encode locations and compare regression models using a train/test split.

The written answers explain the reasoning behind these choices and include safer patterns for validation, missingness indicators, data conversion, outlier treatment, categorical encoding, feature scaling, and distribution analysis. Some cleaning thresholds are heuristics; review the resulting records and assumptions before using the data for a real pricing decision.

## Data notes

The source contains **13,320 rows and 9 columns**. `total_sqft` and `size` are stored as text even though they represent measurements and room counts. `society`, `balcony`, `bath`, `size`, and `location` have missing entries. The answers document the observed counts and discuss options for handling these gaps.

