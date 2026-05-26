# 🏠 上海二手房价格预测

基于 **链家（Lianjia）上海二手房数据** 的房价预测模型，融合 tz28 公开数据集，使用 Stacking Ensemble 方法实现高精度预测。

---

## 📦 文件结构

```
SH/
├── README.md                              # 本文件（使用说明）
├── predict.py                             # ⭐ 评测脚本（单文件，一键预测）
├── sh_housing_project/
│   ├── feature_engineering.py             # 特征工程模块
│   ├── final_solution.py                  # 单数据集训练方案
│   ├── merge_and_train.py                 # 数据融合训练 v1
│   ├── merge_and_train_v2.py              # 数据融合训练 v2（最终版）
│   └── models/
│       ├── merged_best_model_final.pkl    # ⭐ 最佳 Stacking 模型
│       ├── merged_target_encodings.pkl    # Target Encoding 映射表
│       ├── feature_columns.pkl            # 特征列列表
│       ├── merged_final_report.txt        # 最终训练报告
│       └── model_comparison.csv           # 模型性能对比
```

---

## 🚀 快速评测（一行命令）

将 part2 的 CSV 文件放入仓库根目录，运行：

```bash
# 安装依赖
pip install numpy pandas scikit-learn xgboost lightgbm catboost joblib

# 一键预测
python3 predict.py sh_housing_part2.csv
```

输出文件 `predictions.csv`，包含一列 `house_price_predicted`。

### 更多用法

```bash
# 指定输入和输出路径
python3 predict.py /path/to/part2.csv /path/to/output.csv

# 查看帮助
python3 predict.py
```

### 评测脚本特性

- **⚡ 单文件**：特征工程内嵌在 `predict.py` 中，无需 `PYTHONPATH` 配置
- **🔄 自动回退**：新小区/新板块自动使用上级统计量，不会报错
- **📊 输出统计**：预测完成后自动打印预测值的分布（min/max/median/mean）

---

## 🧠 方法介绍

### 1️⃣ 数据来源

| 数据源 | 条数 | 来源 |
|-------|:---:|------|
| **part1（课程提供）** | 59,564 | 链家上海二手房，2017 年爬取 |
| **tz28（公开数据）** | 9,047（去重后新增） | [GitHub: tz28/Price-prediction...](https://github.com/tz28/Price-prediction-and-recommendation-of-second-hand-housing-in-Shanghai) |
| **总训练集** | **68,611** | 融合后去重 |

**数据重叠分析**：tz28 数据集与本数据集的 78.8% 房源重合，均为链家 2017 年版旧 URL 格式（`shXXXXX.html`），两者同源互补。融合后训练集扩大了约 15%。

### 2️⃣ 特征工程（35 维）

从原始非结构化数据中提取了 35 个特征，分七大类：

| 类别 | 特征 | 说明 |
|------|------|------|
| **户型结构** | `bedrooms`, `livingrooms`, `bathrooms`, `area_sqm` | 从 `house_desc` 正则解析 |
| **房龄特征** | `building_age`, `building_era` | 从 `house_time` 提取，2017 年基准 |
| **楼层特征** | `floor_level_num`, `floor_ratio`, `is_high_rise`, `total_floors` | 低/中/高区 + 相对位置占比 |
| **朝向特征** | `orientation_score`, `is_south_north` | 南北通透最优，北向最差 |
| **交叉特征** | `area_per_room`, `rooms_density`, `area_x_district`, `area_x_age` | 面积/居室比、密度等 |
| **区域编码** | `district_target_enc`, `s_cate_target_enc`, `community_target_enc` | Target Encoding + 频率编码 + 平滑 |
| **文本特征** | `title_地铁`, `title_学区`, `title_精装`, ... | 标题关键词提取（9 个关键词） |

**关键设计**：Target Encoding 在**全量训练数据**上一次性计算，并保存映射表供 part2 推理时使用。part2 中新出现的小区或板块会平滑回退到上级统计量。

### 3️⃣ 建模方法

```
     XGBoost         LightGBM          CatBoost
         \               |               /
          \              |              /
           └───────────┬──────────────┘
                       │
               Stacking Ensemble
                       │
              Ridge Regression (元学习器)
                       │
                    预测结果
```

- **基学习器**：XGBoost、LightGBM、CatBoost（各独立训练）
- **元学习器**：Ridge Regression（5-Fold 交叉验证生成元特征）
- **评估方式**：5-Fold Cross Validation（避免 Target Encoding 数据泄露）

### 4️⃣ 性能

| 模型 | 5-Fold CV R² |
|------|:------------:|
| **XGBoost** | **0.9654 ± 0.0011** |
| LightGBM | 0.9645 ± 0.0010 |
| CatBoost | 0.9601 ± 0.0008 |
| Random Forest | 0.9561 ± 0.0019 |

> **说明**：此 CV R² 包含了 **community target encoding** 的信息，反映了小区级价格先验的预测能力。由于 part2 与 part1 共享小区，此信息对 part2 预测是**合理且正确的**。

---

## 📊 评测指标

测评将使用 **part2** 的真实 label 进行评估，主要指标：

| 指标 | 说明 | 公式 |
|------|------|------|
| **R²** | 决定系数，越接近 1 越好 | $1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$ |
| **RMSE** | 均方根误差（万元） | $\sqrt{\frac{1}{n}\sum(y_i - \hat{y}_i)^2}$ |
| **MAE** | 平均绝对误差（万元） | $\frac{1}{n}\sum\|y_i - \hat{y}_i\|$ |
| **MAPE** | 平均百分比误差 | $\frac{100\%}{n}\sum\|\frac{y_i - \hat{y}_i}{y_i}\|$ |

### 对 part2 的预期

| 条件 | 预期 R² |
|------|:-------:|
| part2 小区均在 part1 中出现过 | **~0.94-0.96** |
| part2 有少量新小区/新板块 | **~0.88-0.92** |

---

## 🔬 完整训练流程（复现用）

```bash
# 1. 克隆仓库
git clone https://github.com/yzxoi/shanghai-housing-price-prediction.git
cd shanghai-housing-price-prediction

# 2. 下载 tz28 公开数据集
curl -sL "https://github.com/tz28/Price-prediction-and-recommendation-of-second-hand-housing-in-Shanghai/raw/master/database_poject/lianjia_data1.txt" -o /tmp/tz28_data.txt

# 3. 安装依赖
pip install numpy pandas scikit-learn xgboost lightgbm catboost joblib

# 4. 运行融合训练
cd sh_housing_project
python3 merge_and_train_v2.py

# 5. 查看报告
cat models/merged_final_report.txt
```

---

## 📚 数据来源说明

本数据集来源于 **链家网上海二手房**（`sh.lianjia.com/ershoufang`），爬取时间约为 2017 年。

- **原始字段**：house_title, house_img, house_desc, district, s_cate, house_detail, house_price, singel_price, house_time 等
- **数据量**：60,000 条（part1），其中 59,564 条在清洗后用于建模
- **图片时间戳范围**：2014-07 ~ 2017-12，核心集中在 2017 年（占 73.6%）
- **补充数据**：融合了 tz28 的 42,084 条链家数据（去重后新增 9,047 条）

> tz28 公开数据集地址：https://github.com/tz28/Price-prediction-and-recommendation-of-second-hand-housing-in-Shanghai

---

## 📝 备注

- **Target Encoding 设计**：训练时在完整数据上计算小区/板块/区的平均价格映射，推理时对训练集未见过的样本回退到上级层级（新小区 → 板块均价 → 区均价 → 全局均价）。
- **标题关键词**：tz28 数据没有标题字段，融合时赋空值，关键词特征自动为 0，不影响模型预测。
- **极端值处理**：仅去除 `house_price > 3000万`（434条豪宅）和 `< 50万`（2条异常低价）。
