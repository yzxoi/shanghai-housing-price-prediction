"""
上海房价预测 - 数据融合训练
方案: 本数据20%做验证集，剩余80% + tz28去重后数据做训练集
"""

import pandas as pd
import numpy as np
import re
import warnings, os, sys
warnings.filterwarnings('ignore')

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
import joblib

sys.path.insert(0, '.')
from feature_engineering import create_features, get_feature_columns

RANDOM_SEED = 42
DATA_PATH = '../python-for-ai/week11/notebooks/sh_housing_part1.csv'
TZ28_PATH = '/tmp/tz28_data.txt'

print("=" * 70)
print("上海房价预测 - 数据融合训练")
print("=" * 70)

# ========== 1. 加载我们的数据 ==========
print("\n[1/6] 加载我们的数据...")
df_ours = pd.read_csv(DATA_PATH)
df_ours = df_ours[(df_ours['house_price'] <= 3000) & (df_ours['house_price'] >= 50)].copy()
print(f"  清洗后: {len(df_ours)} 条")

# 解析我们的 house_desc
def parse_our_desc(desc):
    r = {}
    m = re.search(r'(\d+)室', desc)
    if m: r['br'] = int(m.group(1))
    m = re.search(r'([\d.]+)平', desc)
    if m: r['area'] = float(m.group(1))
    return r
our_parsed = df_ours['house_desc'].apply(parse_our_desc)
df_ours['bedrooms_key'] = our_parsed.apply(lambda x: x.get('br'))
df_ours['area_key'] = our_parsed.apply(lambda x: x.get('area'))

# ========== 2. 加载和统一 tz28 数据 ==========
print("[2/6] 加载和统一 tz28 数据...")
df_tz28 = pd.read_csv(TZ28_PATH)

# 字段映射
df_tz28 = df_tz28.rename(columns={
    '小区名字': 'house_detail',
    '地区': 's_cate',
    '总价': 'house_price',
})

# 解析户型
def parse_layout(layout):
    r = {}
    m = re.search(r'(\d+)室', layout)
    if m: r['br'] = int(m.group(1))
    m = re.search(r'(\d+)厅', layout)
    if m: r['lr'] = int(m.group(1))
    m = re.search(r'(\d+)卫', layout)
    if m: r['bath'] = int(m.group(1))
    return r

tz28_layout = df_tz28['户型'].apply(parse_layout)
df_tz28['bedrooms_key'] = tz28_layout.apply(lambda x: x.get('br'))
df_tz28['area_key'] = df_tz28['面积'].astype(float)
df_tz28['livingrooms_tmp'] = tz28_layout.apply(lambda x: x.get('lr'))
df_tz28['bathrooms_tmp'] = tz28_layout.apply(lambda x: x.get('bath'))

# 楼层
def parse_floor(fl):
    r = {}
    for k in ['低区', '中区', '高区']:
        if k in fl: r['level'] = k; break
    m = re.search(r'/(\d+)层', fl)
    if m: r['total'] = int(m.group(1))
    return r

fl_parsed = df_tz28['楼层'].apply(parse_floor)
df_tz28['floor_level_tmp'] = fl_parsed.apply(lambda x: x.get('level'))
df_tz28['total_floors_tmp'] = fl_parsed.apply(lambda x: x.get('total'))
df_tz28['orientation_tmp'] = df_tz28['朝向']

# 单价
df_tz28['singel_price_tmp'] = df_tz28['单价'].apply(
    lambda x: f"单价{int(x)}元/平" if pd.notna(x) else None
)

# 建筑年份
df_tz28['house_time_tmp'] = df_tz28['建成时间'].apply(
    lambda x: f"{int(x)}年建" if pd.notna(x) else None
)

# house_desc 字段
def build_house_desc(row):
    """从结构化字段重建 house_desc"""
    parts = []
    br = row.get('bedrooms_key')
    lr = row.get('livingrooms_tmp')
    if pd.notna(br) and pd.notna(lr):
        parts.append(f"{int(br)}室{int(lr)}厅")
    elif pd.notna(br):
        parts.append(f"{int(br)}室")
    
    area = row.get('area_key')
    if pd.notna(area):
        parts.append(f"{area}平")
    
    fl = row.get('floor_level_tmp')
    tf = row.get('total_floors_tmp')
    if pd.notna(fl) and pd.notna(tf):
        parts.append(f"{fl}/{int(tf)}层")
    elif pd.notna(tf):
        parts.append(f"/{int(tf)}层")
    elif pd.notna(fl):
        parts.append(f"{fl}")
    
    orient = row.get('orientation_tmp')
    if pd.notna(orient) and orient:
        parts.append(f"朝{orient}")
    
    return '|'.join(parts)

df_tz28['house_desc'] = df_tz28.apply(build_house_desc, axis=1)

# 去掉极端值
df_tz28 = df_tz28[(df_tz28['house_price'] <= 3000) & (df_tz28['house_price'] >= 50)].copy()
print(f"  清洗后: {len(df_tz28)} 条")

# ========== 3. 去重 ==========
print("[3/6] 去重...")

def dedup_key_fn(row):
    return (str(row['house_detail']).strip(),
            int(row['house_price']),
            int(row.get('bedrooms_key', -1)) if pd.notna(row.get('bedrooms_key', -1)) else -1,
            round(float(row.get('area_key', 0)), 1) if pd.notna(row.get('area_key', 0)) else -1)

# 构建我们的key集合
our_dedup_keys = set()
for _, row in df_ours.iterrows():
    our_dedup_keys.add(dedup_key_fn(row))

# 筛选 tz28 中新增的
is_new = df_tz28.apply(lambda r: dedup_key_fn(r) not in our_dedup_keys, axis=1)
df_tz28_new = df_tz28[is_new].copy()
print(f"  tz28 新增无重复数据: {len(df_tz28_new)} 条")

# ========== 4. 划分和融合 ==========
print("[4/6] 划分和融合...")

# 从我们的数据中切出验证集
X_our_all = df_ours  # 我们的全量数据
X_val = df_ours.sample(frac=0.2, random_state=RANDOM_SEED)
X_train_our = df_ours.drop(X_val.index)

print(f"  验证集(我们的20%): {len(X_val)} 条")
print(f"  训练集(我们的80%): {len(X_train_our)} 条")
print(f"  训练集(tz28新增): {len(df_tz28_new)} 条")

# ===== 构建 s_cate → district 映射 =====
df_ours['district_short'] = df_ours['district'].str.replace('二手房', '')
s_cate_to_district = df_ours.groupby('s_cate')['district'].agg(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0]
)
print(f"  构建板块→区映射: {len(s_cate_to_district)} 个映射")

# 融合训练集
# 需要统一字段：tz28 没有 house_title/house_img/s_cate_href/zone_href/house_href
tz28_train = df_tz28_new.copy()
tz28_train['house_title'] = ''
tz28_train['house_img'] = None
tz28_train['s_cate_href'] = ''
tz28_train['zone_href'] = ''
tz28_train['house_href'] = ''
tz28_train['district'] = tz28_train['s_cate'].map(s_cate_to_district).fillna('其他二手房')

df_train_merged = pd.concat([X_train_our, tz28_train], ignore_index=True)
print(f"\n  总训练集: {len(df_train_merged)} 条")

# ========== 5. 特征工程 ==========
print("[5/6] 特征工程...")

# 训练集
df_train_feat, target_encodings = create_features(
    df_train_merged, is_train=True, verbose=False)

# 验证集
df_val_feat, _ = create_features(
    X_val, is_train=False, target_encodings=target_encodings, verbose=False)

feat_cols = get_feature_columns()

# 确保特征列一致
for df_f in [df_train_feat, df_val_feat]:
    for col in feat_cols:
        if col not in df_f.columns:
            df_f[col] = 0

X_train = df_train_feat[feat_cols].values
y_train = df_train_feat['house_price'].values
X_val = df_val_feat[feat_cols].values
y_val = df_val_feat['house_price'].values

print(f"  训练特征矩阵: {X_train.shape}")
print(f"  验证特征矩阵: {X_val.shape}")

# ========== 6. 训练模型 ==========
print("[6/6] 训练模型...")

results = []
models = {}

# --- Random Forest ---
print("  → Random Forest...")
rf = RandomForestRegressor(n_estimators=400, max_depth=20, min_samples_leaf=5,
                           n_jobs=-1, random_state=RANDOM_SEED, verbose=0)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_val)
results.append(('Random Forest', r2_score(y_val, y_pred),
                np.sqrt(mean_squared_error(y_val, y_pred)),
                mean_absolute_error(y_val, y_pred)))
print(f"    R²={results[-1][1]:.4f}, RMSE={results[-1][2]:.1f}万, MAE={results[-1][3]:.1f}万")

# --- XGBoost ---
print("  → XGBoost...")
from xgboost import XGBRegressor
xgb = XGBRegressor(n_estimators=600, max_depth=8, learning_rate=0.05,
                   subsample=0.8, colsample_bytree=0.8,
                   reg_alpha=0.1, reg_lambda=1.0,
                   n_jobs=-1, random_state=RANDOM_SEED, verbosity=0)
xgb.fit(X_train, y_train)
y_pred = xgb.predict(X_val)
results.append(('XGBoost', r2_score(y_val, y_pred),
                np.sqrt(mean_squared_error(y_val, y_pred)),
                mean_absolute_error(y_val, y_pred)))
print(f"    R²={results[-1][1]:.4f}, RMSE={results[-1][2]:.1f}万, MAE={results[-1][3]:.1f}万")
models['XGBoost'] = xgb

# --- LightGBM ---
print("  → LightGBM...")
import lightgbm as lgb
lgbm = lgb.LGBMRegressor(n_estimators=600, max_depth=10, learning_rate=0.05,
                          num_leaves=64, subsample=0.8, colsample_bytree=0.8,
                          reg_alpha=0.1, reg_lambda=0.1,
                          n_jobs=-1, random_state=RANDOM_SEED, verbose=-1)
lgbm.fit(X_train, y_train)
y_pred = lgbm.predict(X_val)
results.append(('LightGBM', r2_score(y_val, y_pred),
                np.sqrt(mean_squared_error(y_val, y_pred)),
                mean_absolute_error(y_val, y_pred)))
print(f"    R²={results[-1][1]:.4f}, RMSE={results[-1][2]:.1f}万, MAE={results[-1][3]:.1f}万")
models['LightGBM'] = lgbm

# --- CatBoost ---
print("  → CatBoost...")
from catboost import CatBoostRegressor
cat = CatBoostRegressor(iterations=600, depth=8, learning_rate=0.05,
                        l2_leaf_reg=3.0, subsample=0.8,
                        random_seed=RANDOM_SEED, verbose=0)
cat.fit(X_train, y_train)
y_pred = cat.predict(X_val)
results.append(('CatBoost', r2_score(y_val, y_pred),
                np.sqrt(mean_squared_error(y_val, y_pred)),
                mean_absolute_error(y_val, y_pred)))
print(f"    R²={results[-1][1]:.4f}, RMSE={results[-1][2]:.1f}万, MAE={results[-1][3]:.1f}万")
models['CatBoost'] = cat

# --- Stacking ---
print("  → Stacking Ensemble...")
stack = StackingRegressor(
    estimators=[('xgb', xgb), ('lgbm', lgbm), ('cat', cat)],
    final_estimator=Ridge(alpha=1.0),
    cv=5, n_jobs=-1
)
stack.fit(X_train, y_train)
y_pred = stack.predict(X_val)
r2_stack = r2_score(y_val, y_pred)
rmse_stack = np.sqrt(mean_squared_error(y_val, y_pred))
mae_stack = mean_absolute_error(y_val, y_pred)
results.append(('Stacking Ensemble', r2_stack, rmse_stack, mae_stack))
print(f"    R²={r2_stack:.4f}, RMSE={rmse_stack:.1f}万, MAE={mae_stack:.1f}万")

# ========== 结果汇总 ==========
print("\n" + "=" * 70)
print("模型性能对比 (验证集)")
print("=" * 70)
results_df = pd.DataFrame(results, columns=['Model', 'R2', 'RMSE', 'MAE'])
results_df = results_df.sort_values('R2', ascending=False).reset_index(drop=True)
for i, row in results_df.iterrows():
    print(f"  {i+1}. {row['Model']:<25s}  R²={row['R2']:.4f}  RMSE={row['RMSE']:.1f}万  MAE={row['MAE']:.1f}万")

# ========== 保存 ==========
os.makedirs('models', exist_ok=True)
joblib.dump(stack, 'models/merged_best_model.pkl')
joblib.dump(target_encodings, 'models/merged_target_encodings.pkl')
joblib.dump(feat_cols, 'models/feature_columns.pkl')
results_df.to_csv('models/merged_model_comparison.csv', index=False)

# 报告
with open('models/merged_report.txt', 'w') as f:
    f.write("上海房价预测 - 数据融合训练报告\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"训练集: 我们的80% ({len(X_train_our)}条) + tz28新增({len(df_tz28_new)}条) = {len(df_train_merged)}条\n")
    f.write(f"验证集: 我们的20% ({len(X_val)}条)\n")
    f.write(f"特征数: {len(feat_cols)}\n\n")
    f.write("模型排名:\n")
    for i, row in results_df.iterrows():
        f.write(f"  {i+1}. {row['Model']:<25s}  R²={row['R2']:.4f}  RMSE={row['RMSE']:.1f}万  MAE={row['MAE']:.1f}万\n")
    f.write(f"\n最佳模型: Stacking (XGBoost+LightGBM+CatBoost)\n")
    f.write(f"最佳 R²: {r2_stack:.4f}\n")

print(f"\n✓ 最佳模型已保存: models/merged_best_model.pkl")
print(f"✓ 验证集 R² = {r2_stack:.4f}")
print(f"✓ 验证集 RMSE = {rmse_stack:.1f} 万")
print(f"✓ 验证集 MAE = {mae_stack:.1f} 万")

# 和之前的对比
print(f"\n📊 融合前后对比:")
print(f"  融合前 R² = 0.8525 (仅有我们的数据, 80/20划分)")
print(f"  融合后 R² = {r2_stack:.4f} (+{r2_stack - 0.8525:+.4f})")

PYEOF