# HouseVue: ML Property Estimator

HouseVue is a Streamlit app that predicts house prices from property details such as area, bedrooms, bathrooms, floors, condition, year built, and location.

## What is included

- Automated model benchmarking across Ridge, Random Forest, Gradient Boosting, and HistGradientBoosting
- Hyperparameter tuning for the selected best model
- A deployment-friendly `model.pkl` artifact already present in the repository
- Streamlit configuration in `.streamlit/config.toml`
- `requirements.txt` and `packages.txt` for Streamlit Community Cloud deployment
- Synthetic data fallback if Kaggle download is unavailable

## Local run

```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Deployment readiness

This project is structured for Streamlit Community Cloud:

- App entrypoint: `app.py`
- Python dependencies: `requirements.txt`
- Optional Linux packages: `packages.txt`
- Streamlit config: `.streamlit/config.toml`
- Model artifact: `model.pkl`

The app will try to train a fresh model automatically if `model.pkl` is missing, but for faster and more reliable deployment you should keep `model.pkl` committed in the repository.

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create a new app from that repository.
3. Set the main file path to `app.py`.
4. In Advanced settings, choose Python `3.11` to match local development.
5. Deploy.

## Suggested next improvements

1. Add screenshots to the README for the deployed app.
2. Add a simple smoke test for `model.pkl` loading and prediction.
3. Add GitHub Actions for linting and deployment checks.
