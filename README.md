
# Energy Time-Series Analysis & Forecasting Project

This project performs EDA, forecasting (next-hour Global_active_power), anomaly detection, clustering of daily profiles,
and a simple rule-based consumption category generator. It is designed to run end-to-end as a single script.

## Files
- `main.py` : Main executable script. Loads data (or generates sample), runs EDA, builds models, and saves plots and outputs.
- `utils.py` : Helper functions used by `main.py`.
- `requirements.txt` : Python package requirements.
- `sample_data.csv` : A small synthetic sample dataset (created automatically if you don't provide your own CSV).

## How to run
1. (Optional) Create a virtual environment and install requirements:
   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Place your dataset CSV in the same folder and name it `household_power_consumption.csv` (or let the script use the included `sample_data.csv`).
   The CSV should contain columns (case-sensitive):
   Date,Time,Global_active_power,Global_reactive_power,Voltage,Global_intensity,Sub_metering_1,Sub_metering_2,Sub_metering_3
   Date format expected: YYYY-MM-DD or dd/mm/YYYY; Time format: HH:MM:SS
3. Run:
   ```bash
   python main.py
   ```
4. Outputs (plots and model metrics) will be saved in the `outputs/` subfolder.

## Notes
- The forecasting model used is a simple tree-based regressor on windowed lag features (can be replaced with more advanced models).
- The script is defensive: if your CSV is missing, it will run with the synthetic sample so you can verify everything runs without error.
