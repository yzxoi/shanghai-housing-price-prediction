#!/usr/bin/env python3
"""
上海房价预测 - 评测脚本
用法: python3 predict.py <part2_csv_path> [输出路径]

默认输出: predictions.csv
"""

import pandas as pd
import numpy as np
import joblib
import sys
import os
import re
import warnings
warnings.filterwarnings('ignore')

# ========== 内嵌特征工程 ==========
# （避免依赖外部文件，保证评测环境无需额外配置）

def parse_house_desc(desc):
    """解析 house_desc 字段"""
    if pd.isna(desc):
        return {}
    result = {}
    room_match = re.search(r'(\d+)室(\d+)厅', desc)
    if room_match:
        result['bedrooms'] = int(room_match.group(1))
        result['livingrooms'] = int(room_match.group(2))
    bath_match = re.search(r'(\d+)卫', desc)
    if bath_match:
        result['bathrooms'] = int(bath_match.group(1))
    area_match = re.search(r'([\d.]+)平', desc)
    if area_match:
        result['area_sqm'] = float(area_match.group(1))
    floor_levels = {'低区': 'low', '中区': 'mid', '高区': 'high'}
    for cn, en in floor_levels.items():
        if cn in desc:
            result['floor_level'] = en
            break
    floor_match = re.search(r'/(\d+)层', desc)
    if floor_match:
        result['total_floors'] = int(floor_match.group(1))
    orientation_match = re.search(r'朝(\S+)', desc)
    if orientation_match:
        result['orientation'] = orientation_match.group(1)
    return result


def extract_year(time_str):
    if pd.isna(time_str):
        return None
    m = re.search(r'(\d{4})', str(time_str))
    return int(m.group(1)) if m else None


def create_features(df, is_train=True, target_encodings=None):
    """特征工程 pipeline"""
    df = df.copy()
    
    # 1. 解析 house_desc
    parsed = df['house_desc'].apply(parse_house_desc)
    parsed_df = pd.DataFrame(parsed.tolist())
    for col in ['bedrooms', 'livingrooms', 'bathrooms', 'area_sqm', 'total_floors', 'floor_level', 'orientation']:
        if col in parsed_df.columns:
            df[col] = parsed_df[col]
    
    df['bedrooms'] = df['bedrooms'].fillna(2).astype(int)
    df['livingrooms'] = df['livingrooms'].fillna(1).astype(int)
    df['area_sqm'] = df['area_sqm'].fillna(df['area_sqm'].median() if 'area_sqm' in df.columns and df['area_sqm'].notna().sum() > 0 else 80)
    df['total_floors'] = df['total_floors'].fillna(6).astype(int)
    df['floor_level'] = df['floor_level'].fillna('mid')
    df['orientation'] = df['orientation'].fillna('南')
    if 'bathrooms' not in df.columns:
        df['bathrooms'] = 1
    else:
        df['bathrooms'] = df['bathrooms'].fillna(1).astype(int)
    
    # 2. 建筑年份
    df['year_built'] = df['house_time'].apply(extract_year)
    df['building_age'] = 2017 - df['year_built']
    df['building_age'] = df['building_age'].clip(0, 100)
    df['building_age'] = df['building_age'].fillna(20)
    
    def era_group(age):
        if age <= 5: return 'new_0_5'
        elif age <= 10: return 'new_5_10'
        elif age <= 20: return 'mid_10_20'
        elif age <= 30: return 'old_20_30'
        elif age <= 50: return 'old_30_50'
        else: return 'ancient_50_plus'
    df['building_era'] = df['building_age'].apply(era_group)
    
    # 3. 交叉特征
    df['total_rooms'] = df['bedrooms'] + df['livingrooms']
    df['area_per_room'] = df['area_sqm'] / df['total_rooms'].clip(lower=1)
    df['bedroom_ratio'] = df['bedrooms'] / df['total_rooms'].clip(lower=1)
    
    floor_map = {'low': 0, 'mid': 1, 'high': 2}
    df['floor_level_num'] = df['floor_level'].map(floor_map)
    df['floor_ratio'] = (df['floor_level_num'] + 1) / (df['total_floors'] + 1)
    df['is_high_rise'] = (df['total_floors'] >= 18).astype(int)
    
    orientation_score = {
        '南北': 4, '南': 4, '东南': 3, '西南': 3,
        '东': 2, '西': 2, '东西': 2, '东北': 1, '西北': 1, '北': 0
    }
    df['orientation_score'] = df['orientation'].map(orientation_score).fillna(2)
    df['is_south_north'] = (df['orientation'] == '南北').astype(int)
    
    # 4. 区域编码
    if is_train:
        overall_mean = df['house_price'].median()
        
        # district → district_short
        if 'district' in df.columns:
            df['district_short'] = df['district'].str.replace('二手房', '')
            district_stats = df.groupby('district_short')['house_price'].agg(['mean', 'median', 'count'])
            district_stats['target_enc'] = ((district_stats['median'] * district_stats['count'] + overall_mean * 100)
                                            / (district_stats['count'] + 100))
            target_encodings = {
                'district_target_enc': district_stats['target_enc'].to_dict(),
                'district_count': district_stats['count'].to_dict(),
                'district_mean': district_stats['mean'].to_dict(),
            }
            df['district_target_enc'] = df['district_short'].map(district_stats['target_enc'])
            df['district_count'] = df['district_short'].map(district_stats['count'])
            df['district_mean_price'] = df['district_short'].map(district_stats['mean'])
        else:
            df['district_short'] = ''
            target_encodings = {}
            df['district_target_enc'] = overall_mean
            df['district_count'] = 1
            df['district_mean_price'] = overall_mean
        
        # s_cate
        s_cate_stats = df.groupby('s_cate')['house_price'].agg(['median', 'count'])
        s_cate_stats['target_enc'] = ((s_cate_stats['median'] * s_cate_stats['count'] + overall_mean * 50)
                                       / (s_cate_stats['count'] + 50))
        target_encodings['s_cate_target_enc'] = s_cate_stats['target_enc'].to_dict()
        target_encodings['s_cate_count'] = s_cate_stats['count'].to_dict()
        df['s_cate_target_enc'] = df['s_cate'].map(s_cate_stats['target_enc'])
        df['s_cate_count'] = df['s_cate'].map(s_cate_stats['count'])
        
        # community
        community_stats = df.groupby('house_detail')['house_price'].agg(['median', 'count'])
        community_stats['target_enc'] = ((community_stats['median'] * community_stats['count'] + overall_mean * 30)
                                          / (community_stats['count'] + 30))
        target_encodings['community_target_enc'] = community_stats['target_enc'].to_dict()
        target_encodings['community_count'] = community_stats['count'].to_dict()
        df['community_target_enc'] = df['house_detail'].map(community_stats['target_enc'])
        df['community_count'] = df['house_detail'].map(community_stats['count'])
    else:
        # 使用预计算的 encoding
        te = target_encodings or {}
        
        if 'district' in df.columns:
            df['district_short'] = df['district'].str.replace('二手房', '')
            df['district_target_enc'] = df['district_short'].map(te.get('district_target_enc', {}))
        else:
            df['district_short'] = ''
            df['district_target_enc'] = None
        df['district_target_enc'] = df['district_target_enc'].fillna(
            df['s_cate_target_enc'] if 's_cate_target_enc' in df.columns else 400)
        df['district_count'] = df['district_short'].map(te.get('district_count', {})).fillna(1)
        df['district_mean_price'] = df['district_short'].map(te.get('district_mean', {})).fillna(400)
        
        # s_cate 回退
        df['s_cate_target_enc'] = df['s_cate'].map(te.get('s_cate_target_enc', {}))
        df['s_cate_target_enc'] = df['s_cate_target_enc'].fillna(
            df['district_target_enc'] if 'district_target_enc' in df.columns else 400)
        df['s_cate_count'] = df['s_cate'].map(te.get('s_cate_count', {})).fillna(1)
        
        # community 回退
        df['community_target_enc'] = df['house_detail'].map(te.get('community_target_enc', {}))
        df['community_target_enc'] = df['community_target_enc'].fillna(
            df['s_cate_target_enc'] if 's_cate_target_enc' in df.columns else 400)
        df['community_count'] = df['house_detail'].map(te.get('community_count', {})).fillna(1)
    
    # district_rank
    district_rank = {
        '黄浦': 1, '静安': 2, '长宁': 3, '徐汇': 4,
        '虹口': 5, '浦东': 6, '普陀': 7, '闵行': 8,
        '松江': 9, '杨浦': 10, '闸北': 11, '青浦': 12,
        '宝山': 13, '嘉定': 14, '奉贤': 15,
        '上海周边': 16, '金山': 17, '崇明': 18
    }
    df['district_rank'] = df['district_short'].map(district_rank).fillna(10)
    
    # 统计交叉特征
    df['area_x_district'] = df['area_sqm'] * df['district_rank']
    df['area_x_age'] = df['area_sqm'] * df['building_age'] / 100
    df['rooms_density'] = df['total_rooms'] / df['area_sqm'].clip(lower=1)
    
    # 标题关键词
    title_keywords = ['地铁', '学区', '精装', '电梯', '满五', '满二', '南北通', '景观', '别墅']
    for kw in title_keywords:
        df[f'title_{kw}'] = df.get('house_title', pd.Series([''] * len(df))).fillna('').str.contains(kw, na=False).astype(int)
    
    return df, target_encodings


def get_feature_columns():
    return [
        'area_sqm', 'bedrooms', 'livingrooms', 'bathrooms',
        'total_floors', 'building_age',
        'total_rooms', 'area_per_room', 'bedroom_ratio',
        'floor_level_num', 'floor_ratio', 'is_high_rise',
        'orientation_score', 'is_south_north',
        'district_target_enc', 'district_count', 'district_mean_price', 'district_rank',
        's_cate_target_enc', 's_cate_count',
        'community_target_enc', 'community_count',
        'area_x_district', 'area_x_age', 'rooms_density',
        'title_地铁', 'title_学区', 'title_精装', 'title_电梯',
        'title_满五', 'title_满二', 'title_南北通', 'title_景观', 'title_别墅',
    ]


# ========== 主逻辑 ==========

def predict(input_path: str, output_path: str = 'predictions.csv'):
    """对 part2 CSV 进行房价预测"""
    
    # 检查路径
    if not os.path.exists(input_path):
        print(f"❌ 错误: 找不到文件 '{input_path}'")
        sys.exit(1)
    
    # 获取脚本所在目录（模型文件路径）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, 'sh_housing_project', 'models')
    model_path = os.path.join(model_dir, 'merged_best_model_final.pkl')
    te_path = os.path.join(model_dir, 'merged_target_encodings.pkl')
    feat_path = os.path.join(model_dir, 'feature_columns.pkl')
    
    # 检查模型文件
    if not os.path.exists(model_path):
        print(f"❌ 错误: 找不到模型文件 '{model_path}'")
        print("   请确保模型文件位于 sh_housing_project/models/ 目录下")
        sys.exit(1)
    
    print(f"📂 输入: {input_path}")
    print(f"📂 输出: {output_path}")
    print()
    
    # 加载模型
    print("📦 加载模型...")
    model = joblib.load(model_path)
    target_encodings = joblib.load(te_path)
    feat_cols = joblib.load(feat_path)
    print(f"   ✓ 模型类型: {type(model).__name__}")
    print(f"   ✓ 特征数: {len(feat_cols)}")
    print()
    
    # 读取数据
    print("📊 读取数据...")
    df = pd.read_csv(input_path)
    print(f"   ✓ 样本数: {len(df)}")
    print()
    
    # 特征工程
    print("🔧 特征工程...")
    n_required = ['house_desc', 's_cate', 'house_detail']
    missing_cols = [c for c in n_required if c not in df.columns]
    if missing_cols:
        print(f"❌ 错误: 数据缺少必要列: {missing_cols}")
        print(f"   所需列: {n_required}")
        sys.exit(1)
    
    df_feat, _ = create_features(df, is_train=False, target_encodings=target_encodings)
    
    for col in feat_cols:
        if col not in df_feat.columns:
            df_feat[col] = 0
    
    X = df_feat[feat_cols].values
    print(f"   ✓ 特征矩阵: {X.shape}")
    print()
    
    # 预测
    print("🔮 预测中...")
    predictions = model.predict(X)
    
    # 输出
    result = pd.DataFrame({'house_price_predicted': np.round(predictions, 2)})
    result.to_csv(output_path, index=False)
    
    print(f"   ✓ 预测完成!")
    print(f"   ✓ 结果保存至: {output_path}")
    print(f"\n📈 预测统计:")
    print(f"     最小值: {predictions.min():.1f} 万")
    print(f"     最大值: {predictions.max():.1f} 万")
    print(f"     中位数: {np.median(predictions):.1f} 万")
    print(f"     均值:   {predictions.mean():.1f} 万")
    
    return result


if __name__ == '__main__':
    # python3 predict.py <part2.csv> [predictions.csv]
    
    if len(sys.argv) < 2:
        print("=" * 60)
        print("上海房价预测 - 评测脚本")
        print("=" * 60)
        print()
        print("用法:")
        print(f"  python3 {os.path.basename(__file__)} <part2_csv_path> [输出路径]")
        print()
        print("示例:")
        print(f"  python3 {os.path.basename(__file__)} sh_housing_part2.csv")
        print(f"  python3 {os.path.basename(__file__)} sh_housing_part2.csv my_predictions.csv")
        print()
        print("默认输出: predictions.csv")
        sys.exit(0)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'predictions.csv'
    
    predict(input_path, output_path)
