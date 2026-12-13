# Fraud Detector (Streamlit app)

A small web app that flags fraud using the rule from the notebook, the trained LightGBM model, or both.

## Files
- `app.py`: the Streamlit app
- `detector.py`: the rule, the feature builder and the model scoring
- `fraud_best_model.joblib`: the trained model (optional; without it the app uses the rule only)
- `requirements.txt`: the Python packages needed

## How to run

1. Install Python 3.9 or newer from python.org (tick "Add Python to PATH" on Windows).
2. Open a terminal (Command Prompt or PowerShell on Windows) and go into this folder:
   ```
   cd path/to/streamlit_app
   ```
3. (Recommended) create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Mac / Linux
   ```
4. Install the packages:
   ```
   pip install -r requirements.txt
   ```
5. Start the app:
   ```
   streamlit run app.py
   ```
6. Your browser opens at http://localhost:8501. If it does not, open that address yourself. Press `Ctrl + C` in the terminal to stop the app.

## Using your own model from Colab
The notebook saves `fraud_best_model.joblib` in Colab. To use that file instead of the one included here, download it in Colab:
```python
from google.colab import files
files.download('fraud_best_model.joblib')
```
then put it in this folder, replacing the existing file. If the app cannot load the model (for example a library version mismatch), it shows a warning in the sidebar and keeps working with the rule only.

## What the app does
- **Check one transaction:** fill in the form (or load an example) and see the verdict, the four rule checks and the model's fraud probability.
- **Check a CSV file:** upload a CSV with the columns `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`. The rule alone needs only the first four. The app lists the flagged rows and lets you download the full results. If the file has an `isFraud` column it also reports how many fraud cases were caught.
- **About:** how the rule and model work, with the test results.

## Put it online (optional)
Push this folder to a GitHub repository, then deploy it for free on Streamlit Community Cloud (share.streamlit.io) by choosing the repository and `app.py`.
