# House Price Prediction with Machine Learning

A machine learning project that predicts house sale prices using the [Kaggle House Prices dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques). The project performs exploratory data analysis (EDA), data cleaning, feature engineering, and trains three regression models to compare their performance.

## Project Overview

The notebook (`main.ipynb`) walks through a complete regression workflow:

1. **Exploratory Data Analysis (EDA)**
   - Dataset shape and data type overview
   - Duplicate and missing value analysis
   - Target variable (`SalePrice`) distribution
   - Correlation analysis with top features
   - Outlier identification (`GrLivArea` vs `SalePrice`)

2. **Data Cleaning & Preprocessing**
   - Drop columns with >40% missing values
   - Remove outliers (large living area with low sale price)
   - Impute missing values (median for numeric, most frequent for categorical)
   - One-hot encode categorical features
   - Standardize numeric features

3. **Model Training & Evaluation**
   - **Linear Regression**
   - **Decision Tree Regressor** (`max_depth=6`)
   - **Random Forest Regressor** (`n_estimators=100`)

4. **Model Comparison**
   - Evaluated using MAE, RMSE, and R² Score

## Project Structure

```
house_price_ml/
├── main.ipynb                    # Main Jupyter notebook with full workflow
├── requirements.txt              # Python dependencies
├── .python-version               # Python environment name (house_price_ml)
├── .gitignore                    # Git ignore rules
├── README.md                     # This file
├── house-prices-dataset/         # Raw Kaggle dataset
│   ├── train.csv                 # Training data (with SalePrice target)
│   ├── test.csv                  # Test data (no target)
│   ├── sample_submission.csv     # Submission format reference
│   └── data_description.txt      # Column descriptions
├── movie_ticket_dataset/         # Additional dataset (unrelated to this project)
│   ├── cinemas_dataset.csv
│   └── task1.docx
├── cleaned_house_prices.csv      # Generated: cleaned dataset output
├── eda_saleprice_distribution.png # Generated: target distribution plot
├── eda_correlation_heatmap.png    # Generated: correlation heatmap
└── eda_outliers.png               # Generated: outlier scatter plot
```

## Getting Started

### Prerequisites

- Python 3.12+
- [conda](https://docs.conda.io/) or [venv](https://docs.python.org/3/library/venv.html) for environment management

### Installation

1. Clone the repository:

   ```bash
   git clone <repository-url>
   cd house_price_ml
   ```

2. Create and activate a virtual environment:

   ```bash
   # Using conda
   conda create -n house_price_ml python=3.12
   conda activate house_price_ml

   # Or using venv
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open and run `main.ipynb` cell by cell.

## Dataset

The dataset comes from the [Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques). It contains **79 explanatory variables** describing various aspects of residential homes in Ames, Iowa, with the target variable being the sale price.

- **Training set:** 1,460 rows × 81 columns
- **Test set:** 1,459 rows × 80 columns

## Results

The notebook compares three regression models on the test set (20% holdout):

| Metric | Linear Regression | Decision Tree | Random Forest |
|--------|------------------|---------------|---------------|
| MAE ($) | — | — | — |
| RMSE ($) | — | — | — |
| R² Score | — | — | — |

> Run the notebook to populate the results table with the actual metric values.

## Dependencies

Key libraries used:

- `pandas` — data manipulation
- `numpy` — numerical computing
- `matplotlib` / `seaborn` — visualization
- `scikit-learn` — machine learning models and preprocessing

See `requirements.txt` for the full list of pinned dependencies.

## License

This project is for educational/training purposes. The dataset is provided by Kaggle under the [House Prices competition terms](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules).