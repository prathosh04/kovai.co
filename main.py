
#!/usr/bin/env python3
\"\"\"End-to-end script for EDA, forecasting, anomaly detection, clustering, and simple rule-based AI categorization.\"\"\"
import os, sys
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from datetime import timedelta
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from utils import combine_datetime, create_lag_features, evaluate_regression

OUTDIR = 'outputs'
os.makedirs(OUTDIR, exist_ok=True)

CSV_NAME = 'household_power_consumption.csv'  # user-provided file (optional). If missing, sample_data.csv is used.
if not os.path.exists(CSV_NAME):
    print(f'Warning: {CSV_NAME} not found in working dir. Using bundled sample_data.csv.')
    CSV_NAME = 'sample_data.csv'

# 1) Load data
df = pd.read_csv(CSV_NAME)
print('Loaded rows:', len(df))
# combine date and time
df['timestamp'] = combine_datetime(df, 'Date', 'Time')
df = df.dropna(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)

# Ensure numeric columns
num_cols = ['Global_active_power','Global_reactive_power','Voltage','Global_intensity','Sub_metering_1','Sub_metering_2','Sub_metering_3']
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    else:
        df[c] = np.nan

# Identify missing / abnormal readings for Global_active_power
gap = df[['timestamp','Global_active_power']].copy()
gap['is_missing'] = gap['Global_active_power'].isna()
# abnormal rule: negative or extremely large > 20 kW (electric household unlikely)
gap['is_abnormal'] = (gap['Global_active_power'] < 0) | (gap['Global_active_power'] > 20)
gap.to_csv(os.path.join(OUTDIR,'missing_and_abnormal_report.csv'), index=False)

# Plot time-series trend of Global_active_power (save plot)
plt.figure(figsize=(14,4))
plt.plot(df['timestamp'], df['Global_active_power'], linewidth=0.6)
plt.title('Global_active_power over time')
plt.xlabel('Timestamp')
plt.ylabel('Global_active_power (kW)')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR,'global_active_power_timeseries.png'))
plt.close()

# Impute missing values (linear interpolation)
df['Global_active_power_interpolated'] = df['Global_active_power'].interpolate(method='time').fillna(method='bfill').fillna(method='ffill')

# Analyze hourly and daily patterns
df['hour'] = df['timestamp'].dt.hour
hourly = df.groupby('hour')['Global_active_power_interpolated'].agg(['mean','median','count']).reset_index()
hourly.to_csv(os.path.join(OUTDIR,'hourly_profile.csv'), index=False)

plt.figure(figsize=(8,4))
plt.plot(hourly['hour'], hourly['mean'], marker='o')
plt.title('Average hourly Global_active_power')
plt.xlabel('Hour of day')
plt.ylabel('Mean Global_active_power (kW)')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR,'hourly_avg.png'))
plt.close()

df['date_only'] = df['timestamp'].dt.date
daily = df.groupby('date_only')['Global_active_power_interpolated'].sum().reset_index(name='daily_kwh_sum')
daily.to_csv(os.path.join(OUTDIR,'daily_consumption.csv'), index=False)
plt.figure(figsize=(12,4))
plt.plot(pd.to_datetime(daily['date_only']), daily['daily_kwh_sum'], linewidth=0.8)
plt.title('Daily consumption (sum of Global_active_power readings per day)')
plt.xlabel('Date')
plt.ylabel('Daily sum (kW·readings)')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR,'daily_consumption.png'))
plt.close()

# ------------------ Forecasting (next-hour Global_active_power) ------------------
# We'll create lag features (previous 24 readings) to predict the next reading ~ next hour.
series = df.set_index('timestamp')['Global_active_power_interpolated']
# If data has sub-hourly frequency, windowing still works but we predict 1-step ahead.
n_lags = 24
lagged = create_lag_features(series, n_lags=n_lags)
# target is current y, features are lag_1..lag_n
X = lagged[[f'lag_{i}' for i in range(1,n_lags+1)]].values
y = lagged['y'].values

# train-test split by time: last 20% for test
split_idx = int(len(X)*0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
metrics = evaluate_regression(y_test, y_pred)
with open(os.path.join(OUTDIR,'forecast_metrics.json'),'w') as f:
    import json
    json.dump(metrics, f, indent=2)
print('Forecast metrics:', metrics)

# Plot predicted vs actual (for test portion)
plt.figure(figsize=(12,4))
plt.plot(range(len(y_test)), y_test, label='actual', linewidth=0.8)
plt.plot(range(len(y_pred)), y_pred, label='predicted', linewidth=0.8)
plt.legend()
plt.title('Predicted vs Actual Global_active_power (test set)')
plt.xlabel('Sample index (test)')
plt.ylabel('Global_active_power (kW)')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR,'predicted_vs_actual.png'))
plt.close()

# ------------------ Anomaly detection ------------------
# Use IsolationForest on a small feature set: global active power and its short rolling stats
feat_df = df[['timestamp','Global_active_power_interpolated']].copy().set_index('timestamp')
feat_df['rolling_mean_3'] = feat_df['Global_active_power_interpolated'].rolling(window=3, min_periods=1).mean()
feat_df['rolling_std_3'] = feat_df['Global_active_power_interpolated'].rolling(window=3, min_periods=1).std().fillna(0)
iso = IsolationForest(contamination=0.01, random_state=42)
isofeat = feat_df[['Global_active_power_interpolated','rolling_mean_3','rolling_std_3']].fillna(0).values
iso.fit(isofeat)
anom_scores = iso.decision_function(isofeat)
anom_labels = iso.predict(isofeat)  # -1 anomaly, 1 normal
feat_df['anomaly'] = (anom_labels == -1)
feat_df.reset_index().to_csv(os.path.join(OUTDIR,'anomaly_detection_results.csv'), index=False)

# Save a small plot showing anomalies
plt.figure(figsize=(14,4))
t = feat_df.index
plt.plot(t, feat_df['Global_active_power_interpolated'], linewidth=0.6, label='power')
plt.scatter(t[feat_df['anomaly']], feat_df['Global_active_power_interpolated'][feat_df['anomaly']], color='red', s=10, label='anomaly')
plt.title('Anomaly detection on Global_active_power')
plt.xlabel('Timestamp')
plt.ylabel('Global_active_power')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR,'anomalies.png'))
plt.close()

# ------------------ Clustering on daily consumption profiles ------------------
# Build daily profiles: for each day, vector of 24 hourly means (if data available hourly) or resample to hourly
df_hourly = df.set_index('timestamp').resample('1H')['Global_active_power_interpolated'].mean().reset_index()
df_hourly['date_only'] = df_hourly['timestamp'].dt.date
pivot = df_hourly.pivot_table(index='date_only', columns=df_hourly['timestamp'].dt.hour, values='Global_active_power_interpolated', aggfunc='mean').fillna(0)
scaler = StandardScaler()
Xc = scaler.fit_transform(pivot.values)
# choose k=3 clusters
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = kmeans.fit_predict(Xc)
pivot['cluster'] = labels
pivot.to_csv(os.path.join(OUTDIR,'daily_profiles_with_clusters.csv'))

# Plot cluster centers
centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.figure(figsize=(8,4))
for i,c in enumerate(centers):
    plt.plot(range(24), c, label=f'cluster_{i}')
plt.title('Cluster centers (hourly profile)')
plt.xlabel('Hour of day')
plt.ylabel('Mean Global_active_power')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR,'cluster_centers.png'))
plt.close()

# Describe clusters
cluster_desc = []
for i in range(3):
    idx = pivot[pivot['cluster']==i].index
    mean_daily = df[df['date_only'].isin(idx)]['Global_active_power_interpolated'].groupby(df['date_only']).sum().mean()
    cluster_desc.append({'cluster': i, 'days_in_cluster': len(idx), 'avg_daily_sum': float(mean_daily if not np.isnan(mean_daily) else 0.0)})
import json
open(os.path.join(OUTDIR,'cluster_summary.json'),'w').write(json.dumps(cluster_desc, indent=2))

# ------------------ Simple Rule-Based AI: Consumption Category ------------------
# Based on predicted next-hour values, assign Low/Medium/High using quantiles on training data
q_low = np.nanpercentile(y_train, 33)
q_high = np.nanpercentile(y_train, 66)
def categorize(value):
    if value <= q_low:
        return 'Low Usage'
    elif value <= q_high:
        return 'Medium Usage'
    else:
        return 'High Usage'

# generate example output for latest timestamp in dataset
latest_val = df['Global_active_power_interpolated'].iloc[-1]
example_pred = model.predict([list(df['Global_active_power_interpolated'].iloc[-n_lags:].values)])[0] if len(df)>=n_lags else latest_val
category = categorize(example_pred)
suggestion = {
    'Low Usage': 'System is underutilized. Consider scheduling heavy-appliance tasks now or reduce off-peak incentives.',
    'Medium Usage': 'Normal operating range. Monitor usage and avoid adding heavy loads this hour.',
    'High Usage': 'High consumption detected. Delay non-essential appliances or investigate high loads.'
}[category]

example = {
    'timestamp': str(df['timestamp'].iloc[-1]),
    'predicted_next': float(example_pred),
    'category': category,
    'suggestion': suggestion
}
open(os.path.join(OUTDIR,'rule_based_example.json'),'w').write(json.dumps(example, indent=2))
print('Example rule-based output:', example)

print('All outputs have been saved to the outputs/ folder.')
