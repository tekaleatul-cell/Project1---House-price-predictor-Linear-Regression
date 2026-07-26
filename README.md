# House Price Predictor

A simple machine learning project that predicts house prices based on features like
area, number of bedrooms/bathrooms, amenities, and location preferences. It uses the
`Housing.csv` dataset and compares two regression models: **Linear Regression** and
**Random Forest**.

🔗 **Live app**: [project1---house-price-predictor-linear-regression-j7vmtsm6aih.streamlit.app](https://project1---house-price-predictor-linear-regression-j7vmtsm6aih.streamlit.app/)

## What it does

1. Loads and cleans the housing dataset (encodes yes/no and furnishing columns as numbers).
2. Visualizes relationships between features (area, bedrooms, mainroad access) and price.
3. Splits the data into training (70%) and testing (30%) sets.
4. Trains a Linear Regression model and a Random Forest model.
5. Evaluates both models using Mean Squared Error (MSE) and R² score.
6. Predicts the price of a new, hypothetical house.

## Project files

| File | Purpose |
|---|---|
| `Housing.csv` | The dataset (545 houses with price and features). |
| `House_Price_Predictor.ipynb` | Jupyter notebook with the full analysis, step by step. Works in both VS Code and Google Colab. |
| `app.py` | Streamlit web app — an interactive UI to get price predictions without touching code. |
| `requirements.txt` | Python packages needed to run the app/notebook. |

## How to use it

### Option 1: Streamlit app (recommended for most users)

This gives you a simple web form to enter house details and get an instant predicted price.

1. Open a terminal in this project folder.
2. Create/activate a virtual environment and install dependencies (first time only):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Launch the app:
   ```bash
   streamlit run app.py
   ```
4. Your browser will open `http://localhost:8501`. From there:
   - Choose a model (Linear Regression or Random Forest) from the sidebar.
   - Fill in the house details (area, bedrooms, bathrooms, amenities, etc.).
   - Click **Predict Price** to see the estimated price.
   - Expand **View raw dataset** to browse the underlying data.

### Option 2: Jupyter notebook (for viewing the analysis/code)

Open `House_Price_Predictor.ipynb` in VS Code or Google Colab and run the cells in order
(top to bottom) to see the data exploration, model training, and evaluation charts.

- **In VS Code**: select the `.venv` Python kernel and run all cells.
- **In Google Colab**: just run all cells — the upload cell will prompt you to pick
  `Housing.csv` from your computer.

#### Using in Google Colab (step by step)

1. Go to [colab.research.google.com](https://colab.research.google.com) and sign in with
   your Google account.
2. Click **File > Upload notebook** and select `House_Price_Predictor.ipynb` from this
   project folder (or drag-and-drop it onto the Colab window).
3. Run the cells from top to bottom, either one at a time (▶️ next to each cell) or via
   **Runtime > Run all**.
4. When you reach the **Uploading Dataset** cell, Colab will show a file picker
   (this is because the notebook detects it's running in Colab and prompts for the upload
   automatically). Select `Housing.csv` from this project folder on your computer.
5. Continue running the remaining cells — no other changes are needed. You'll see the
   same data preview, charts, model evaluation metrics, and the sample price prediction
   at the end.

> Note: In Colab, uploaded files only last for the current session. If your Colab runtime
> disconnects or restarts, you'll need to re-upload `Housing.csv` and rerun the cells.

## Understanding the results

- **MSE (Mean Squared Error)**: how far off the predictions are, on average (lower is better).
- **R² (R-squared)**: how well the model explains price variation, from 0 to 1 (higher is better).

In testing, Linear Regression achieved a higher R² (~0.64) than Random Forest (~0.57) on
this dataset, so it's a reasonable default choice, though both are available in the app
for comparison.

## Project summary (context for future development / AI agents)

This section is a condensed technical reference for anyone (human or AI) picking up this
project later.

- **Domain**: Supervised regression — predicting a continuous target (`price`) from
  tabular housing features.
- **Dataset**: `Housing.csv`, 545 rows, 13 columns, no missing values.
  - Target: `price` (numeric, INR).
  - Numeric features: `area`, `bedrooms`, `bathrooms`, `stories`, `parking`.
  - Binary categorical features (originally `yes`/`no`, encoded to `1`/`0`):
    `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`.
  - Ordinal categorical feature: `furnishingstatus` (`unfurnished`=0, `semi-furnished`=1,
    `furnished`=2).
- **Preprocessing**: simple mapping of categorical strings to integers; no scaling,
  normalization, outlier removal, or feature engineering has been applied yet.
- **Train/test split**: 70/30, `random_state=42` (fixed seed, used consistently in both
  the notebook and `app.py` so results are reproducible/comparable).
- **Models trained**:
  - `sklearn.linear_model.LinearRegression` (default params) → R² ≈ 0.64, MSE ≈ 1.53e12.
  - `sklearn.ensemble.RandomForestRegressor(n_estimators=100, random_state=42)` →
    R² ≈ 0.57, MSE ≈ 1.84e12.
  - No hyperparameter tuning, cross-validation, or regularization has been done yet —
    a natural next step for improving accuracy.
- **Artifacts**:
  - `House_Price_Predictor.ipynb` — exploratory/training notebook, dual-compatible with
    VS Code (`.venv` kernel) and Google Colab (auto-detects environment via
    `try: import google.colab` in the upload cell).
  - `app.py` — Streamlit UI that re-trains both models in-memory on load (cached via
    `@st.cache_data` / `@st.cache_resource`), lets the user pick a model, enter feature
    values through a form, and get a live prediction. It does not persist trained models
    to disk (no `.pkl`/`joblib` files exist yet).
  - `requirements.txt` — `streamlit`, `pandas`, `scikit-learn`.
- **Known gaps / possible next steps**:
  - Add model persistence (e.g. `joblib.dump`) so the Streamlit app doesn't retrain on
    every cold start.
  - Add input validation/bounds checking in `app.py` beyond the `number_input` min/max.
  - Try feature scaling, log-transforming `price`, or additional models (e.g. Gradient
    Boosting, XGBoost) to improve R².
  - Add automated tests for the preprocessing and prediction logic.
  - Consider adding a `train_model.py` script to decouple training from the Streamlit
    app for faster startup and versioned model artifacts.
