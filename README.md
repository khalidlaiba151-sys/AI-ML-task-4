# ❤️ Heart Disease Risk Prediction System (Task 04)

End-to-end ML app: data cleaning → feature engineering → 5 models → tuning → Joblib → Streamlit.

## Run locally
```bash
pip install -r requirements.txt
python train.py          # trains, tunes, saves model to models/
streamlit run app.py     # opens the web app
```

## Deploy (free) on Streamlit Community Cloud
1. `git init && git add . && git commit -m "ML app"`
2. Create a GitHub repo and push.
3. Go to share.streamlit.io → New app → select repo → main file `app.py` → Deploy.

## Structure
- `data/` raw + cleaned dataset
- `train.py` full pipeline (cleaning, outliers, encoding, scaling, FE, 5 models, GridSearchCV/RandomizedSearchCV)
- `models/` final_model.joblib, per-model files, all_results.json
- `app.py` Streamlit app: Prediction (with probability + feature importance + multi-model select), Data Visualization, Model Performance
