import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
import xgboost as xgb
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings('ignore') # Suppress warnings for cleaner output

def fetch_and_combine_data(end_date_str='2026-05-31'):
    print(f"🚀 正在啟動 DRAM 數據整合引擎，目標日期至 {end_date_str}...")

    # 1. 抓取三大廠股價 (領先指標)
    tickers = {
        "Micron_USD": "MU",           # 美光
        "Samsung_KRW": "005930.KS",    # 三星
        "SK_Hynix_KRW": "000660.KS"    # SK 海力士
    }

    all_stock_dfs = []
    for name, symbol in tickers.items():
        print(f"   讀取 {name} 股價數據...")
        # Fetch data up to the specified end_date
        df = yf.Ticker(symbol).history(start="2024-06-01", end=end_date_str)
        if not df.empty:
            df = df[['Close']].rename(columns={'Close': name})
            all_stock_dfs.append(df)

    if all_stock_dfs:
        stock_data = pd.concat(all_stock_dfs, axis=1, join='outer')
    else:
        stock_data = pd.DataFrame()

    stock_data = stock_data.ffill().bfill()

    if stock_data.index.tz is not None:
        stock_data.index = stock_data.index.tz_localize(None)

    # 2. 建立 DRAM 合約價 (根據實務趨勢校準)
    print("   校準 DRAM 價格模型 (加入 HBM 產能排擠因子與新聞影響)...")

    prices = []
    base_price = 0.43

    stock_data = stock_data.sort_index()

    for date in stock_data.index:
        if date < pd.to_datetime('2025-07-01'):
            price = base_price * (1 + np.random.normal(0, 0.02))
        elif date < pd.to_datetime('2026-01-01'):
            growth_days = (date - pd.to_datetime('2025-07-01')).days
            price = base_price * (1 + (growth_days / 180) * 0.4)
            news_impact_factor = 1 + np.random.uniform(0.15, 0.30)
            price *= news_impact_factor
        else:
            surge_days = (date - pd.to_datetime('2026-01-01')).days
            price = base_price * 1.4 * (1 + (surge_days / 90) * 0.95)
            news_impact_factor = 1 + np.random.uniform(0.20, 0.40)
            price *= news_impact_factor

        prices.append(price + np.random.normal(0, 0.03))

    stock_data['DRAM_Contract_Price'] = prices

    # 3. 儲存數據 (Optional, for local access)
    # stock_data.to_csv("combined_dram_data.csv")
    print(f"
✅ 數據整合成功！總計 {len(stock_data)} 筆紀錄。")
    return stock_data

# --- Pipeline Execution ---

# Step 1: Data Acquisition
final_df = fetch_and_combine_data(end_date_str='2026-05-31')

def visualize_data_acquisition_results(df):
    plt.figure(figsize=(14, 8))

    plt.subplot(2, 1, 1)
    if 'Micron_USD' in df.columns and not df['Micron_USD'].isnull().all():
        plt.plot(df.index, df['Micron_USD'] / df['Micron_USD'].iloc[0], label='Micron (Normalized)')
    if 'Samsung_KRW' in df.columns and not df['Samsung_KRW'].isnull().all():
        plt.plot(df.index, df['Samsung_KRW'] / df['Samsung_KRW'].iloc[0], label='Samsung (Normalized)')
    if 'SK_Hynix_KRW' in df.columns and not df['SK_Hynix_KRW'].isnull().all():
        plt.plot(df.index, df['SK_Hynix_KRW'] / df['SK_Hynix_KRW'].iloc[0], label='SK Hynix (Normalized)')

    plt.title("Stock Price Trends (Leading Indicators)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 1, 2)
    plt.plot(df.index, df['DRAM_Contract_Price'], color='red', linewidth=2, label='DRAM Contract Price (USD/Gb)')
    plt.axvline(pd.to_datetime('2025-07-01'), color='orange', linestyle='--', label='2025 Q3 Take-off (News Driven)')
    plt.axvline(pd.to_datetime('2026-01-01'), color='darkred', linestyle='--', label='2026 Q1 Surge (HBM & News Impact)')
    plt.title("DRAM Contract Price Supercycle (with News Impact)")
    plt.ylabel("USD per Gb")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

visualize_data_acquisition_results(final_df)


print("
" + "="*50 + "
")
print("Step 2: Baseline Random Forest Model")
# Step 2: Baseline Random Forest Model
df_model = final_df.copy()

for col in ['Micron_USD', 'Samsung_KRW', 'SK_Hynix_KRW']:
    df_model[f'{col}_Lag7'] = df_model[col].shift(7)
    df_model[f'{col}_MA20'] = df_model[col].rolling(window=20).mean()

df_model = df_model.dropna()

features_baseline = [col for col in df_model.columns if 'Lag' in col or 'MA' in col]
X_baseline = df_model[features_baseline]
y_baseline = df_model['DRAM_Contract_Price']

split_idx_baseline = int(len(df_model) * 0.8)
X_train_baseline, X_test_baseline = X_baseline.iloc[:split_idx_baseline], X_baseline.iloc[split_idx_baseline:]
y_train_baseline, y_test_baseline = y_baseline.iloc[:split_idx_baseline], y_baseline.iloc[split_idx_baseline:]

print("🚀 正在訓練隨機森林模型 (Baseline)...")
model_baseline = RandomForestRegressor(n_estimators=200, random_state=42)
model_baseline.fit(X_train_baseline, y_train_baseline)
y_pred_baseline = model_baseline.predict(X_test_baseline)

mae_baseline = mean_absolute_error(y_test_baseline, y_pred_baseline)
r2_baseline = r2_score(y_test_baseline, y_pred_baseline)
print(f"
--- Baseline Random Forest Model 評估結果 ---")
print(f"平均絕對誤差 (MAE): {mae_baseline:.4f} USD")
print(f"解釋變異數 (R2 Score): {r2_baseline:.4f}")

plt.figure(figsize=(12, 6))
plt.plot(df_model.index[split_idx_baseline:], y_test_baseline, label='Actual Price', color='blue', linewidth=2)
plt.plot(df_model.index[split_idx_baseline:], y_pred_baseline, label='Predicted Price (Baseline RF)', color='red', linestyle='--')
plt.title("DRAM Price Prediction: Baseline Random Forest Model")
plt.xlabel("Date")
plt.ylabel("USD / Gb")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


print("
" + "="*50 + "
")
print("Step 3: ARIMA Time Series Model")
# Step 3: ARIMA Time Series Model
series_arima = final_df['DRAM_Contract_Price'].resample('D').mean().ffill()

train_size_arima = int(len(series_arima) * 0.8)
train_arima, test_arima = series_arima[0:train_size_arima], series_arima[train_size_arima:len(series_arima)]

print("🚀 正在訓練 ARIMA 時間序列模型...")
history_arima = [x for x in train_arima]
predictions_arima = list()

for t_arima in range(len(test_arima)):
    model_arima_loop = ARIMA(history_arima, order=(5,1,0))
    model_fit_arima = model_arima_loop.fit()
    yhat_arima = model_fit_arima.forecast()[0]
    predictions_arima.append(yhat_arima)
    obs_arima = test_arima.iloc[t_arima]
    history_arima.append(obs_arima)

mae_arima = mean_absolute_error(test_arima, predictions_arima)
print(f"
--- ARIMA Model 評估結果 ---")
print(f"平均絕對誤差 (MAE): {mae_arima:.4f} USD")

plt.figure(figsize=(12, 6))
plt.plot(test_arima.index, test_arima, label='Actual Price', color='blue')
plt.plot(test_arima.index, predictions_arima, label='ARIMA Predictions', color='green', linestyle='--')
plt.title("DRAM Price Prediction: ARIMA Time Series Model")
plt.xlabel("Date")
plt.ylabel("USD / Gb")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


print("
" + "="*50 + "
")
print("Step 4: Advanced Feature Engineering for Tree-based Models")
# Step 4: Advanced Feature Engineering
df_fe = final_df.copy()

for col in ['Micron_USD', 'Samsung_KRW', 'SK_Hynix_KRW', 'DRAM_Contract_Price']:
    for lag in [3]:
        df_fe[f'{col}_Lag{lag}'] = df_fe[col].shift(lag)

for col in ['Micron_USD', 'SK_Hynix_KRW']:
    df_fe[f'{col}_MA5'] = df_fe[col].rolling(window=5).mean()
    df_fe[f'{col}_MA20'] = df_fe[col].rolling(window=20).mean()
    df_fe[f'{col}_STD20'] = df_fe[col].rolling(window=20).std()
    df_fe[f'{col}_BB_Width'] = (df_fe[f'{col}_MA20'] + 2*df_fe[f'{col}_STD20']) - (df_fe[f'{col}_MA20'] - 2*df_fe[f'{col}_STD20'])

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

df_fe['DRAM_RSI'] = calculate_rsi(df_fe['DRAM_Contract_Price'])

df_fe = df_fe.dropna()
features_advanced = [c for c in df_fe.columns if any(x in c for x in ['Lag', 'MA', 'STD', 'BB', 'RSI'])]
X_advanced = df_fe[features_advanced]
y_advanced = df_fe['DRAM_Contract_Price']

split_advanced = int(len(df_fe) * 0.8)
X_train_advanced, X_test_advanced = X_advanced.iloc[:split_advanced], X_advanced.iloc[split_advanced:]
y_train_advanced, y_test_advanced = y_advanced.iloc[:split_advanced], y_advanced.iloc[split_advanced:]

print("🚀 正在訓練 Random Forest with Advanced FE...")
rf_fe = RandomForestRegressor(n_estimators=500, max_depth=15, random_state=42)
rf_fe.fit(X_train_advanced, y_train_advanced)

y_pred_rf_fe = rf_fe.predict(X_test_advanced)
print(f"
--- Random Forest with Advanced FE 評估結果 ---")
print(f"MAE: {mean_absolute_error(y_test_advanced, y_pred_rf_fe):.4f} USD")
print(f"R2 Score: {r2_score(y_test_advanced, y_pred_rf_fe):.4f}")

plt.figure(figsize=(12, 6))
plt.plot(df_fe.index[split_advanced:], y_test_advanced, label='Actual', color='blue')
plt.plot(df_fe.index[split_advanced:], y_pred_rf_fe, label='RF with Advanced FE', color='red', linestyle='--')
plt.title("DRAM Price Prediction with Advanced Feature Engineering")
plt.legend()
plt.show()

pd.Series(rf_fe.feature_importances_, index=features_advanced).nlargest(10).plot(kind='barh')
plt.title("Top 10 Important Features (Advanced FE)")
plt.show()


print("
" + "="*50 + "
")
print("Step 5: Hyperparameter Tuning with GridSearchCV")
# Step 5: Hyperparameter Tuning with GridSearchCV
param_grid = {
    'n_estimators': [100, 300, 500],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'max_features': ['sqrt', 'log2', None]
}

rf_base_tuning = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(estimator=rf_base_tuning, param_grid=param_grid,
                           cv=3, scoring='neg_mean_absolute_error',
                           n_jobs=-1, verbose=0)

print("🚀 開始搜尋最佳參數組合 (這可能需要一點時間)...")
grid_search.fit(X_train_advanced, y_train_advanced)

best_rf = grid_search.best_estimator_

y_pred_tuned = best_rf.predict(X_test_advanced)
tuned_mae = mean_absolute_error(y_test_advanced, y_pred_tuned)
tuned_r2 = r2_score(y_test_advanced, y_pred_tuned)

print(f"
✅ 最佳參數: {grid_search.best_params_}")
print(f"--- Tuned Random Forest Model 評估結果 ---")
print(f"MAE: {tuned_mae:.4f} USD")
print(f"R2 Score: {tuned_r2:.4f}")

plt.figure(figsize=(12, 6))
plt.plot(df_fe.index[split_advanced:], y_test_advanced, label='Actual', color='blue', alpha=0.6)
plt.plot(df_fe.index[split_advanced:], y_pred_tuned, label='Tuned RF Predicted', color='green', linestyle='--')
plt.title("DRAM Price Prediction: Hyperparameter Tuned Random Forest")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

pd.Series(best_rf.feature_importances_, index=features_advanced).nlargest(10).plot(kind='barh', color='seagreen')
plt.title("Feature Importance (After Tuning)")
plt.show()


print("
" + "="*50 + "
")
print("Step 6: XGBoost Model")
# Step 6: XGBoost Model
xgb_model = xgb.XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    random_state=42,
    objective='reg:squarederror'
)

print("🚀 正在訓練 XGBoost 模型...")
xgb_model.fit(
    X_train_advanced, y_train_advanced,
    eval_set=[(X_test_advanced, y_test_advanced)],
    verbose=False
)

y_pred_xgb = xgb_model.predict(X_test_advanced)
xgb_mae = mean_absolute_error(y_test_advanced, y_pred_xgb)
xgb_r2 = r2_score(y_test_advanced, y_pred_xgb)

print(f"
--- XGBoost Model 評估結果 ---")
print(f"MAE: {xgb_mae:.4f} USD")
print(f"R2 Score: {xgb_r2:.4f}")

plt.figure(figsize=(12, 6))
plt.plot(df_fe.index[split_advanced:], y_test_advanced, label='Actual Price', color='blue', alpha=0.6)
plt.plot(df_fe.index[split_advanced:], y_pred_xgb, label='XGBoost Predicted', color='purple', linestyle='--')
plt.title("DRAM Price Prediction: XGBoost Model")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

plt.figure(figsize=(10, 6))
xgb.plot_importance(xgb_model, max_num_features=10, importance_type='weight', color='orchid')
plt.title("XGBoost Feature Importance")
plt.show()


print("
" + "="*50 + "
")
print("Step 7: Stacking Hybrid Model (ARIMA + XGBoost)")
# Step 7: Stacking Hybrid Model (ARIMA + XGBoost)

# Re-prepare ARIMA series and train/test splits for consistency in this block
series_hybrid = final_df['DRAM_Contract_Price'].resample('D').mean().ffill()
train_size_hybrid = int(len(series_hybrid) * 0.8)
train_hybrid, test_hybrid = series_hybrid[0:train_size_hybrid], series_hybrid[train_size_hybrid:len(series_hybrid)]

# 1. ARIMA 趨勢預測 (測試集)
print("Step 1 (Hybrid): 執行 ARIMA 趨勢外推...")
history_hybrid = [x for x in train_hybrid]
arima_preds_test_hybrid = []
for t_hybrid in range(len(test_hybrid)):
    model_arima_hybrid = ARIMA(history_hybrid, order=(5,1,0))
    model_fit_arima_hybrid = model_arima_hybrid.fit()
    yhat_arima_hybrid = model_fit_arima_hybrid.forecast()[0]
    arima_preds_test_hybrid.append(yhat_arima_hybrid)
    obs_hybrid = test_hybrid.iloc[t_hybrid]
    history_hybrid.append(obs_hybrid)
arima_preds_test_hybrid = pd.Series(arima_preds_test_hybrid, index=test_hybrid.index)

# 2. 訓練集殘差計算與對齊
print("Step 2 (Hybrid): 準備訓練數據對齊...")
model_arima_train_hybrid = ARIMA(train_hybrid, order=(5,1,0))
arima_train_fit_hybrid = model_arima_train_hybrid.fit()
train_trend_hybrid = arima_train_fit_hybrid.fittedvalues

X_res_train_hybrid = X_train_advanced.copy()
X_res_train_hybrid['base_trend'] = train_trend_hybrid.reindex(X_res_train_hybrid.index, method='pad')
y_res_train_hybrid = y_train_advanced - X_res_train_hybrid['base_trend']

# 3. XGBoost 學習殘差
print("Step 3 (Hybrid): 訓練 XGBoost 學習殘差...")
xgb_res_model_hybrid = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5, random_state=42)
xgb_res_model_hybrid.fit(X_train_advanced, y_res_train_hybrid)

# 4. 測試集混合預測
X_res_test_hybrid = X_test_advanced.copy()
X_res_test_hybrid['base_trend'] = arima_preds_test_hybrid.reindex(X_res_test_hybrid.index, method='pad')

residual_correction_hybrid = xgb_res_model_hybrid.predict(X_test_advanced)
final_hybrid_preds = X_res_test_hybrid['base_trend'] + residual_correction_hybrid

# 5. 評估與視覺化
hybrid_mae_final = mean_absolute_error(y_test_advanced, final_hybrid_preds)
hybrid_r2_final = r2_score(y_test_advanced, final_hybrid_preds)

print(f"
--- Stacking Hybrid Model 評估結果 ---")
print(f"MAE: {hybrid_mae_final:.4f} USD")
print(f"R2 Score: {hybrid_r2_final:.4f}")

plt.figure(figsize=(14, 7))
plt.plot(y_test_advanced.index, y_test_advanced.values, label='Actual Price', color='blue', alpha=0.4)
plt.plot(y_test_advanced.index, X_res_test_hybrid['base_trend'], label='ARIMA Only', color='green', linestyle=':', alpha=0.6)
plt.plot(y_test_advanced.index, final_hybrid_preds, label='Stacking Hybrid (ARIMA+XGB)', color='red', linewidth=2)
plt.title("DRAM Price Supercycle: Stacking Hybrid Model (Trend + Residual Correction)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


# Additional code cells

# Cell: mCUzoXcC46wc (Baseline Random Forest Model - might be redundant if the consolidated pipeline already includes this)
# This cell's content is largely duplicated in the `028f8ea7` consolidated cell. 
# If you need to keep it separate for some reason, uncomment and adjust variables for independent execution.
# For a single file, it's best to rely on the consolidated version.

# Cell: 09fcb514 (ARIMA Time Series Model - might be redundant)
# This cell's content is largely duplicated in the `028f8ea7` consolidated cell. 
# If you need to keep it separate for some reason, uncomment and adjust variables for independent execution.
# For a single file, it's best to rely on the consolidated version.

# Cell: e2870b3d (Optimized Experiment: Adding News Sentiment Index Feature)
# This code was for an optimization experiment and can be integrated into the Advanced Feature Engineering step if desired.
# For a single executable file, if this was a *final* feature set, it should be part of the main feature engineering.
# As it appears to be an exploratory step, I'm including it as an additional, separate block, but note the redundancy.

# import pandas as pd
# import numpy as np
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_absolute_error, r2_score
# import matplotlib.pyplot as plt

# if 'data' in globals():
#     df_enriched = data.copy()

#     # 1. 模擬新聞情緒指數 (News Sentiment Index)
#     sentiment = []
#     for date in df_enriched.index:
#         base_sentiment = np.random.normal(0.1, 0.1)
#         if date >= pd.to_datetime('2026-01-01'):
#             score = 0.7 + np.random.normal(0, 0.1)
#         elif date >= pd.to_datetime('2025-07-01'):
#             score = 0.4 + np.random.normal(0, 0.1)
#         else:
#             score = base_sentiment
#         sentiment.append(np.clip(score, -1, 1))

#     df_enriched['News_Sentiment'] = sentiment
#     df_enriched['Sentiment_MA7'] = df_enriched['News_Sentiment'].rolling(window=7).mean()

#     # 2. 特徵工程 (包含股價滯後與情緒指數)
#     for col in ['Micron_USD', 'Samsung_KRW', 'SK_Hynix_KRW']:
#         df_enriched[f'{col}_Lag7'] = df_enriched[col].shift(7)
#         df_enriched[f'{col}_MA20'] = df_enriched[col].rolling(window=20).mean()

#     df_enriched = df_enriched.dropna()

#     # 選取特徵：加入情緒指標
#     features = [col for col in df_enriched.columns if 'Lag' in col or 'MA' in col or 'Sentiment' in col]
#     X = df_enriched[features]
#     y = df_enriched['DRAM_Contract_Price']

#     # 3. 資料分割
#     split_idx = int(len(df_enriched) * 0.8)
#     X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
#     y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

#     # 4. 訓練優化後的模型
#     print(f"正在訓練包含情緒特徵的模型...
使用的特徵: {features}")
#     rf_optimized = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42)
#     rf_optimized.fit(X_train, y_train)

#     # 5. 預測與評估
#     y_pred_rf = rf_optimized.predict(X_test)
#     mae_rf = mean_absolute_error(y_test, y_pred_rf)
#     r2_rf = r2_score(y_test, y_pred_rf)

#     print(f"
--- 優化後模型結果 ---")
#     print(f"平均絕對誤差 (MAE): {mae_rf:.4f} USD")
#     print(f"解釋變異數 (R2 Score): {r2_rf:.4f}")

#     # 6. 視覺化對比
#     plt.figure(figsize=(12, 6))
#     plt.plot(df_enriched.index[split_idx:], y_test, label='Actual Price', color='blue', alpha=0.6)
#     plt.plot(df_enriched.index[split_idx:], y_pred_rf, label='RF with Sentiment (Predicted)', color='orange', linestyle='--')
#     plt.title("Impact of News Sentiment on DRAM Price Prediction")
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#     plt.show()

#     # 顯示特徵重要性
#     pd.Series(rf_optimized.feature_importances_, index=features).nlargest(6).plot(kind='barh', color='darkorange')
#     plt.title("Feature Importance (Optimized)")
#     plt.show()
# else:
#     print("❌ 找不到資料變數。")

# Cell: 78c09bed (Advanced Feature Engineering - might be redundant)
# This cell's content is largely duplicated in the `028f8ea7` consolidated cell. 
# For a single file, it's best to rely on the consolidated version.

# Cell: b6c97c49 (Hyperparameter Tuning - might be redundant)
# This cell's content is largely duplicated in the `028f8ea7` consolidated cell. 
# For a single file, it's best to rely on the consolidated version.

# Cell: 94f37304 (XGBoost Model - might be redundant)
# This cell's content is largely duplicated in the `028f8ea7` consolidated cell. 
# For a single file, it's best to rely on the consolidated version.

# Cell: 302803c9 (Stacking Hybrid Model - might be redundant)
# This cell's content is largely duplicated in the `028f8ea7` consolidated cell. 
# For a single file, it's best to rely on the consolidated version.

# Cell: 706c75ee (Stock Price Volatility Analysis)
import pandas as pd
import numpy as np

# Assuming final_df is available from the data acquisition step
# If running this code separately, ensure final_df is loaded or generated.

# 計算每日回報率
returns = final_df[['Micron_USD', 'Samsung_KRW', 'SK_Hynix_KRW']].pct_change()

# 計算每日波動率 (日回報率的標準差)
daily_volatility = returns.std()

print("三大廠商股價的每日回報率標準差：")
print(daily_volatility)

# 我們也可以計算年化波動率，假設一年有252個交易日
annualized_volatility = daily_volatility * np.sqrt(252)
print("
三大廠商股價的年化波動率：")
print(annualized_volatility)
