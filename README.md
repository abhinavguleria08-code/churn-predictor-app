# Customer Churn Predictor

An interactive Streamlit app that predicts whether a customer may leave, using a Random Forest model trained from `customer_churn.csv`.

## Files

- `app.py` — Streamlit app and model training logic
- `customer_churn.csv` — dataset used to train the model
- `requirements.txt` — Python packages required by the app

Keep these files in the same folder.

## Requirements

Install Python 3.9 or newer. Then open PowerShell in this folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will show a local URL in the terminal; open it in your browser. To stop the app, press `Ctrl+C` in PowerShell.

If PowerShell blocks environment activation, you can skip activation and run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Using the app

Enter the customer's age, tenure, contract, monthly charges, support calls, and internet type. Select **Predict churn** to see the model's prediction and estimated churn probability.

The app repeats the preprocessing and Random Forest training setup from the notebook when it starts. The CSV must stay beside `app.py`.
