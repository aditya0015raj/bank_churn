# Bank Customer Churn Prediction

A Streamlit app that uses a trained artificial neural network to estimate whether a bank customer is likely to leave. Enter a customer profile to get a churn probability and a classification at a 0.5 threshold.

## Run locally

Use Python 3.11 with the versions listed in `requirements.txt`.

```bash
git clone https://github.com/aditya0015raj/bank_churn.git
cd bank_churn
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows Command Prompt, `.\.venv\Scripts\Activate.ps1` on PowerShell, or `source .venv/bin/activate` on macOS and Linux. Then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL Streamlit prints and select **Predict Churn**. The app loads the bundled model and preprocessing artifacts, so inference works without the training CSV.

## Try an example

Select France and Female, then enter age 40, credit score 650, balance 60,000, estimated salary 50,000, tenure 5, and 2 products. Set the credit card and active membership flags to 1.

## How it works

1. The app takes 10 inputs, including credit score, geography, gender, age, tenure, balance, product count, credit card status, active membership, and estimated salary.
2. A fitted label encoder encodes gender. A fitted one-hot encoder converts geography into France, Germany, and Spain columns.
3. The app orders the resulting 12 features to match training and applies the fitted standard scaler.
4. The Keras model passes the features through dense layers of 64 and 32 ReLU units and a sigmoid output. Streamlit displays the output as a percentage and flags churn when it exceeds 50%.

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface and prediction workflow |
| `model.h5` | Trained TensorFlow/Keras model |
| `label_encoder_gender.pkl` | Fitted gender label encoder |
| `onehot_encoder_geo.pkl` | Fitted geography one-hot encoder |
| `scaler.pkl` | Fitted standard scaler and feature order |
| `requirements.txt` | Application dependencies |

## Project scope

This repository contains the inference app and its trained artifacts. The original CSV and local TensorBoard logs are excluded. The app is an educational demonstration, and its score should not be used to make decisions about actual bank customers.
