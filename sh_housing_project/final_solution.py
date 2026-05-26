"""
上海房价预测 - 最终版本
精简高效：直接训练 → 评估 → 保存
"""

import pandas as pd
import numpy as np
import warnings, json, os, sys
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

sys.path.insert(0, '.')
from feature_engineering import create_features, get_feature_columns

DATA_PATH = '../python-for-ai/week11/notebooks/sh_housing_part1.csv'

print("=" * 70)
print("上海房价预测 - 最终解决方案")
print("=" * 70)

# 1. 加载和特征工程
df = pd.read_csv(DATA_PATH)
print(f"\n原始数据: {len(df)} 条")
df = df[(df['house_price'] <= 3000) & (df['house_price'] >= 50)].copy()
print(f"清洗后: {len(df)} 条 (去除极端值)")

df_feat, target_encodings = create_features(df, is_train=True, verbose=True)
feat_cols = get_feature_columns()
X = df_feat[feat_cols].values
y = df_feat['house_price'].values

# 2. 划分
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n训练集: {X_train.shape[0]} | 测试集: {X_test.shape[0]}")

# 3. Scaling (for linear models)
scaler = StandardScaler()
scaler.fit(X_train)

# 4. 训练所有模型
results = []

# --- Random Forest ---
print("\n[1/3] 随机森林...")
rf = RandomForestRegressor(n_estimators=400, max_depth=20, min_samples_leaf=5,
                           n_jobs=-1, random_state=42, verbose=0)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
r2_rf = r2_score(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
mae_rf = mean_absolute_error(y_test, y_pred_rf)
print(f"  R²={r2_rf:.4f}, RMSE={rmse_rf:.1f}万, MAE={mae_rf:.1f}万")
results.append(('Random Forest', r2_rf, rmse_rf, mae_rf))

# --- XGBoost ---
print("[2/3] XGBoost...")
from xgboost import XGBRegressor
xgb = XGBRegressor(n_estimators=600, max_depth=8, learning_rate=0.05,
                   subsample=0.8, colsample_bytree=0.8,
                   reg_alpha=0.1, reg_lambda=1.0,
                   n_jobs=-1, random_state=42, verbosity=0)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)
r2_xgb = r2_score(y_test, y_pred_xgb)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
print(f"  R²={r2_xgb:.4f}, RMSE={rmse_xgb:.1f}万, MAE={mae_xgb:.1f}万")
results.append(('XGBoost', r2_xgb, rmse_xgb, mae_xgb))

# --- LightGBM ---
print("[3/3] LightGBM...")
import lightgbm as lgb
lgbm = lgb.LGBMRegressor(n_estimators=600, max_depth=10, learning_rate=0.05,
                          num_leaves=64, subsample=0.8, colsample_bytree=0.8,
                          reg_alpha=0.1, reg_lambda=0.1,
                          n_jobs=-1, random_state=42, verbose=-1)
lgbm.fit(X_train, y_train)
y_pred_lgbm = lgbm.predict(X_test)
r2_lgbm = r2_score(y_test, y_pred_lgbm)
rmse_lgbm = np.sqrt(mean_squared_error(y_test, y_pred_lgbm))
mae_lgbm = mean_absolute_error(y_test, y_pred_lgbm)
print(f"  R²={r2_lgbm:.4f}, RMSE={rmse_lgbm:.1f}万, MAE={mae_lgbm:.1f}万")
results.append(('LightGBM', r2_lgbm, rmse_lgbm, mae_lgbm))

# --- CatBoost ---
print("[4/4] CatBoost...")
from catboost import CatBoostRegressor
cat = CatBoostRegressor(iterations=600, depth=8, learning_rate=0.05,
                        l2_leaf_reg=3.0, subsample=0.8,
                        random_seed=42, verbose=0)
cat.fit(X_train, y_train)
y_pred_cat = cat.predict(X_test)
r2_cat = r2_score(y_test, y_pred_cat)
rmse_cat = np.sqrt(mean_squared_error(y_test, y_pred_cat))
mae_cat = mean_absolute_error(y_test, y_pred_cat)
print(f"  R²={r2_cat:.4f}, RMSE={rmse_cat:.1f}万, MAE={mae_cat:.1f}万")
results.append(('CatBoost', r2_cat, rmse_cat, mae_cat))

# --- Stacking ---
print("\n[+] Stacking 集成...")
stack = StackingRegressor(
    estimators=[('xgb', xgb), ('lgbm', lgbm), ('cat', cat)],
    final_estimator=Ridge(alpha=1.0),
    cv=5, n_jobs=-1
)
stack.fit(X_train, y_train)
y_pred_stack = stack.predict(X_test)
r2_stack = r2_score(y_test, y_pred_stack)
rmse_stack = np.sqrt(mean_squared_error(y_test, y_pred_stack))
mae_stack = mean_absolute_error(y_test, y_pred_stack)
print(f"  R²={r2_stack:.4f}, RMSE={rmse_stack:.1f}万, MAE={mae_stack:.1f}万")
results.append(('Stacking Ensemble', r2_stack, rmse_stack, mae_stack))

# 最佳模型 = Stacking
best_model = stack
best_name = "Stacking_XGBoost+LightGBM+CatBoost"

# 5. 结果汇总
print("\n" + "=" * 70)
print("模型性能对比")
print("=" * 70)
results_df = pd.DataFrame(results, columns=['Model', 'R2', 'RMSE', 'MAE'])
results_df = results_df.sort_values('R2', ascending=False).reset_index(drop=True)
for i, row in results_df.iterrows():
    print(f"  {i+1}. {row['Model']:<25s}  R²={row['R2']:.4f}  RMSE={row['RMSE']:.1f}万  MAE={row['MAE']:.1f}万")

# 6. 保存模型和参数
os.makedirs('models', exist_ok=True)
joblib.dump(best_model, 'models/best_stacking_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(feat_cols, 'models/feature_columns.pkl')
joblib.dump(target_encodings, 'models/target_encodings.pkl')
results_df.to_csv('models/model_comparison.csv', index=False)

print(f"\n最佳模型已保存: models/best_stacking_model.pkl")
print(f"最佳 R² = {r2_stack:.4f}")
print(f"最佳 RMSE = {rmse_stack:.1f} 万")
print(f"最佳 MAE = {mae_stack:.1f} 万")

# 7. 预测函数（用于 part2 预测）
def predict_new_data(new_df_path, output_path='predictions.csv'):
    """对新的数据集进行预测"""
    df_new = pd.read_csv(new_df_path)
    df_new_feat, _ = create_features(df_new, is_train=False, target_encodings=target_encodings, verbose=False)
    
    # 确保特征列一致
    for col in feat_cols:
        if col not in df_new_feat.columns:
            df_new_feat[col] = 0
    
    X_new = df_new_feat[feat_cols].values
    y_pred = best_model.predict(X_new)
    
    result = pd.DataFrame({
        'house_price_predicted': np.round(y_pred, 2)
    })
    if 'house_price' in df_new.columns:
        result['house_price_actual'] = df_new['house_price'].values
        result['error'] = result['house_price_actual'] - result['house_price_predicted']
    
    result.to_csv(output_path, index=False)
    print(f"预测结果已保存: {output_path}")
    return result

print(f"\n预测函数已就绪: predict_new_data('path/to/part2.csv')")

# 保存最终报告
with open('models/final_report.txt', 'w') as f:
    f.write("上海房价预测 - 最终报告\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"数据集: 链家上海二手房 (2017年)\n")
    f.write(f"总样本: {len(df)} 条 (清洗后)\n")
    f.write(f"特征数: {len(feat_cols)}\n\n")
    f.write("模型排名:\n")
    for i, row in results_df.iterrows():
        f.write(f"  {i+1}. {row['Model']:<25s}  R²={row['R2']:.4f}  RMSE={row['RMSE']:.1f}万  MAE={row['MAE']:.1f}万\n")
    f.write(f"\n最佳模型: {best_name}\n")
    f.write(f"最佳 R²: {r2_stack:.4f}\n")
    f.write(f"最佳 RMSE: {rmse_stack:.1f} 万\n")
    f.write(f"最佳 MAE: {mae_stack:.1f} 万\n")

print("\n✓ 所有模型和结果已保存!")
