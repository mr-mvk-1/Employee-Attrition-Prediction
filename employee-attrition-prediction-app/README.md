# Universal Employee Attrition Prediction

A production-ready, **schema-agnostic** HR analytics and machine learning web application built with **Streamlit**, **scikit-learn**, **imbalanced-learn (SMOTE)**, **XGBoost**, and **Plotly**.

Upload **any company's employee CSV or Excel (`.xlsx` / `.xls`) dataset**—no hardcoded column names, sample schemas, or technical background required. The app automatically inspects the data, cleans missing values, skips irrelevant identifiers, trains and compares three machine learning models, explains why employees leave in plain English, and delivers real-time **"What-If"** retention risk predictions.

---

## Key Features

- **Works with any dataset:** Accepts `.csv` (with automatic encoding and delimiter detection), `.xlsx`, and `.xls` files. Compatible with both **pandas 2.x and 3.x** nullable/string dtypes.
- **Automatic target detection:** Smartly suggests the column showing who stayed or left and which value represents *"Left"*, with one-click sidebar overrides.
- **Automatic data hygiene:** Median imputation for numbers, most-frequent imputation for categories, and automatic removal of empty, constant, email, phone, URL, name, unique ID, and high-cardinality free-text columns—plus gentle warnings for possible data-leakage columns (like `termination_date` or `exit_reason`).
- **Leak-free AutoML pipeline:** `ColumnTransformer` + conditional `SMOTE` inside `imblearn.pipeline.Pipeline` (applied strictly to training data only when the minority class has enough rows).
- **3-Model benchmarking:** Compares **Logistic Regression**, **Random Forest**, and **XGBoost**, automatically selecting the winner by **ROC-AUC** and reporting Accuracy, Precision, Recall (*"Caught Leavers"*), F1-Score, ROC curves, and a plain-English confusion matrix.
- **Plain-English Top Factors:** Aggregates one-hot encoded importances back to the exact original column names as percentages summing to **100%** (safe even when column names contain underscores or spaces).
- **Real-Time What-If Risk Simulator & Retention List:** Interactive controls generated dynamically from the uploaded file's schema, employee preloading for side-by-side retention scenarios, live risk gauge, and downloadable CSV of at-risk employees.
- **Model persistence:** Save and reload trained model bundles as `.joblib` files.

---

## Architecture

```mermaid
flowchart LR
    A["Upload CSV / Excel"] --> B["load_dataset()"]
    B --> C["analyze_dataset()\nDetect target, types, IDs, leakage"]
    C --> D["User Confirms Target\n& 'Left' Value"]
    D --> E["train_models()\nColumnTransformer + Optional SMOTE"]
    E --> F["Logistic Regression"]
    E --> G["Random Forest"]
    E --> H["XGBoost"]
    F & G & H --> I["Select Winner by ROC-AUC\nAggregate Feature Importances = 100%"]
    I --> J["Plain-English Dashboard (app.py)\nOverview | Drivers | Trust | What-If"]
    I --> K["save_bundle() / load_bundle()\n(.joblib)"]
```

---

## Project Structure

```text
universal-attrition-app/
├── app.py                # Interactive Streamlit dashboard (UI, CSS, Plotly, What-If)
├── ml_engine.py          # Reusable, dataset-agnostic AutoML pipeline
├── requirements.txt      # Compatible Python dependencies
├── .gitignore            # Git ignore rules ready for GitHub
├── README.md             # Project documentation & deployment guide
└── tests/
    └── test_engine.py    # Automated pytest suite across distinct synthetic companies
```

---

## Local Setup & Run

### 1. Create and activate a virtual environment
```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the web application
```bash
streamlit run app.py
```
The dashboard opens automatically in your browser at `http://localhost:8501`.

### 4. Run the automated test suite
```bash
pytest -v
```

---

