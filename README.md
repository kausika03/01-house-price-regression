# 01 · House Price Regression

## Problem
Predict residential house sale prices (`SalePrice`) from core structural features (`GrLivArea`, `BedroomAbvGr`, `FullBath`).

## Dataset / Inputs
- **Original:** Ames / Kaggle House Prices tabular dataset.
- **Fallback:** Synthetic Ames-schema generator in `src/model.py` (1,460 samples).

## Architecture
```mermaid
flowchart LR
    A["Inputs: GrLivArea, Bedrooms, FullBath"] --> B["StandardScaler"]
    B --> C["LinearRegression"]
    C --> D["Predicted SalePrice ($)"]
```

## Tech Stack
`scikit-learn`, `pandas`, `numpy`, `joblib`, `streamlit`

## Metrics / Evaluation
- **R² Score:** `0.8862` (`88.62%`)
- **RMSE:** `\$19,673.53`
- **MAE:** `\$15,786.39`

## Limitations
- Uses only 3 linear features; ignores neighborhood, lot size, year built, and non-linear interactions.

## Local Run
```bash
python src/model.py
streamlit run app.py
```
