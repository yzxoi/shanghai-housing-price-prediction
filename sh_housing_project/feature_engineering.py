"""
上海房价预测 - 特征工程模块
数据集来源: 链家上海二手房 (2017年左右)
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')


def parse_house_desc(desc):
    """
    解析 house_desc 字段，提取结构化特征
    格式如: "2室2厅|103.4平|低区/12层|朝南北"
    """
    if pd.isna(desc):
        return {}
    result = {}
    
    # 户型: 2室2厅 (可能还有卫)
    room_match = re.search(r'(\d+)室(\d+)厅', desc)
    if room_match:
        result['bedrooms'] = int(room_match.group(1))
        result['livingrooms'] = int(room_match.group(2))
    
    # 卫生间（如果有）
    bath_match = re.search(r'(\d+)卫', desc)
    if bath_match:
        result['bathrooms'] = int(bath_match.group(1))
    
    # 面积
    area_match = re.search(r'([\d.]+)平', desc)
    if area_match:
        result['area_sqm'] = float(area_match.group(1))
    
    # 楼层位置: 低区/中区/高区
    floor_levels = {'低区': 'low', '中区': 'mid', '高区': 'high'}
    for cn, en in floor_levels.items():
        if cn in desc:
            result['floor_level'] = en
            break
    
    # 总楼层数
    floor_match = re.search(r'/(\d+)层', desc)
    if floor_match:
        result['total_floors'] = int(floor_match.group(1))
    
    # 朝向
    orientation_match = re.search(r'朝(\S+)', desc)
    if orientation_match:
        result['orientation'] = orientation_match.group(1)
    
    return result


def extract_year(time_str):
    """从 '1995年建' 中提取年份"""
    if pd.isna(time_str):
        return None
    m = re.search(r'(\d{4})', str(time_str))
    return int(m.group(1)) if m else None


def extract_single_price(price_str):
    """从 '单价52030元/平' 中提取单价"""
    if pd.isna(price_str):
        return None
    m = re.search(r'(\d+)', str(price_str))
    return int(m.group(1)) if m else None


def create_features(df, is_train=True, target_encodings=None, verbose=True):
    """
    完整的特征工程 pipeline
    
    Parameters:
    -----------
    df : pd.DataFrame - 原始数据
    is_train : bool - 是否训练集（用于计算 target encoding）
    target_encodings : dict - 预先计算好的 target encoding 映射
    verbose : bool - 是否打印信息
    
    Returns:
    --------
    df_feat : pd.DataFrame - 特征工程后的数据
    target_encodings : dict - (返回训练集的) target encoding 映射
    """
    df = df.copy()
    
    # ========== 1. 解析 house_desc ==========
    if verbose:
        print("[1/8] 解析 house_desc 字段...")
    
    parsed = df['house_desc'].apply(parse_house_desc)
    parsed_df = pd.DataFrame(parsed.tolist())
    
    for col in ['bedrooms', 'livingrooms', 'bathrooms', 'area_sqm', 'total_floors', 'floor_level', 'orientation']:
        if col in parsed_df.columns:
            df[col] = parsed_df[col]
    
    # 填充缺失值
    df['bedrooms'] = df['bedrooms'].fillna(2).astype(int)
    df['livingrooms'] = df['livingrooms'].fillna(1).astype(int)
    df['area_sqm'] = df['area_sqm'].fillna(df['area_sqm'].median())
    df['total_floors'] = df['total_floors'].fillna(6).astype(int)
    df['floor_level'] = df['floor_level'].fillna('mid')
    df['orientation'] = df['orientation'].fillna('南')
    if 'bathrooms' not in df.columns:
        df['bathrooms'] = 1
    else:
        df['bathrooms'] = df['bathrooms'].fillna(1).astype(int)
    
    # ========== 2. 提取建筑年份 ==========
    if verbose:
        print("[2/8] 提取建筑年份和房龄...")
    
    df['year_built'] = df['house_time'].apply(extract_year)
    # 数据采集年份约为2017，用2017作为基准
    current_year = 2017
    df['building_age'] = current_year - df['year_built']
    df['building_age'] = df['building_age'].clip(0, 100)
    # 房龄缺失的用中位数填充
    df['building_age'] = df['building_age'].fillna(df['building_age'].median())
    
    # 建筑年代分组（处理长尾的老房子）
    def era_group(age):
        if age <= 5: return 'new_0_5'
        elif age <= 10: return 'new_5_10'
        elif age <= 20: return 'mid_10_20'
        elif age <= 30: return 'old_20_30'
        elif age <= 50: return 'old_30_50'
        else: return 'ancient_50_plus'
    
    df['building_era'] = df['building_age'].apply(era_group)
    
    # ========== 3. 解析单价 ==========
    if verbose:
        print("[3/8] 解析单价信息...")
    
    df['unit_price'] = df['singel_price'].apply(extract_single_price)
    # 用单价计算面积作为交叉验证
    df['implied_area'] = df['house_price'] * 10000 / df['unit_price']
    
    # ========== 4. 交叉特征 ==========
    if verbose:
        print("[4/8] 构造交叉特征...")
    
    df['total_rooms'] = df['bedrooms'] + df['livingrooms']
    df['area_per_room'] = df['area_sqm'] / df['total_rooms'].clip(lower=1)
    df['bedroom_ratio'] = df['bedrooms'] / df['total_rooms'].clip(lower=1)
    
    # 楼层相对位置: floor_level 的数值化
    floor_map = {'low': 0, 'mid': 1, 'high': 2}
    df['floor_level_num'] = df['floor_level'].map(floor_map)
    df['floor_ratio'] = (df['floor_level_num'] + 1) / (df['total_floors'] + 1)  # 相对位置比例
    df['is_high_rise'] = (df['total_floors'] >= 18).astype(int)
    
    # 朝向编码（朝南/南北最好）
    orientation_score = {
        '南北': 4, '南': 4,
        '东南': 3, '西南': 3,
        '东': 2, '西': 2,
        '东西': 2,
        '东北': 1, '西北': 1,
        '北': 0
    }
    df['orientation_score'] = df['orientation'].map(orientation_score).fillna(2)
    
    # 是否南北通透
    df['is_south_north'] = (df['orientation'] == '南北').astype(int)
    
    # ========== 5. 区域特征 ==========
    if verbose:
        print("[5/8] 编码区域特征...")
    
    # 提取区域简称
    df['district_short'] = df['district'].str.replace('二手房', '')
    
    # district 用 target encoding + frequency encoding
    if is_train:
        # 训练集：计算 target encoding
        overall_mean = df['house_price'].median()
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
        df['district_target_enc'] = df['district_short'].map(
            target_encodings.get('district_target_enc', {})).fillna(df['house_price'].median() if 'house_price' in df.columns else 400)
        df['district_count'] = df['district_short'].map(
            target_encodings.get('district_count', {})).fillna(1)
        df['district_mean_price'] = df['district_short'].map(
            target_encodings.get('district_mean', {})).fillna(400)
    
    # 区域价格等级
    district_rank = {
        '黄浦': 1, '静安': 2, '长宁': 3, '徐汇': 4,
        '虹口': 5, '浦东': 6, '普陀': 7, '闵行': 8,
        '松江': 9, '杨浦': 10, '闸北': 11, '青浦': 12,
        '宝山': 13, '嘉定': 14, '奉贤': 15,
        '上海周边': 16, '金山': 17, '崇明': 18
    }
    df['district_rank'] = df['district_short'].map(district_rank).fillna(10)
    
    # ========== 6. 板块特征（s_cate） ==========
    if verbose:
        print("[6/8] 编码板块特征...")
    
    # s_cate 有 198 个，用 frequency encoding + target encoding
    if is_train:
        s_cate_stats = df.groupby('s_cate')['house_price'].agg(['median', 'count'])
        s_cate_stats['target_enc'] = ((s_cate_stats['median'] * s_cate_stats['count'] + overall_mean * 50) 
                                       / (s_cate_stats['count'] + 50))
        target_encodings['s_cate_target_enc'] = s_cate_stats['target_enc'].to_dict()
        target_encodings['s_cate_count'] = s_cate_stats['count'].to_dict()
        target_encodings['s_cate_median'] = s_cate_stats['median'].to_dict()
        df['s_cate_target_enc'] = df['s_cate'].map(s_cate_stats['target_enc'])
        df['s_cate_count'] = df['s_cate'].map(s_cate_stats['count'])
    else:
        df['s_cate_target_enc'] = df['s_cate'].map(
            target_encodings.get('s_cate_target_enc', {})).fillna(400)
        df['s_cate_count'] = df['s_cate'].map(
            target_encodings.get('s_cate_count', {})).fillna(1)
    
    # ========== 7. 小区特征（house_detail） ==========
    if verbose:
        print("[7/8] 编码小区特征...")
    
    if is_train:
        community_stats = df.groupby('house_detail')['house_price'].agg(['median', 'count'])
        community_stats['target_enc'] = ((community_stats['median'] * community_stats['count'] + overall_mean * 30) 
                                          / (community_stats['count'] + 30))
        target_encodings['community_target_enc'] = community_stats['target_enc'].to_dict()
        target_encodings['community_count'] = community_stats['count'].to_dict()
        df['community_target_enc'] = df['house_detail'].map(community_stats['target_enc'])
        df['community_count'] = df['house_detail'].map(community_stats['count'])
    else:
        df['community_target_enc'] = df['house_detail'].map(
            target_encodings.get('community_target_enc', {})).fillna(
            df['s_cate_target_enc'] if 's_cate_target_enc' in df.columns else 400)
        df['community_count'] = df['house_detail'].map(
            target_encodings.get('community_count', {})).fillna(1)
    
    # ========== 8. 统计特征 ==========
    if verbose:
        print("[8/8] 构造统计特征...")
    
    # 面积 × 区域等级（反映区域面积溢价）
    df['area_x_district'] = df['area_sqm'] * df['district_rank']
    
    # 面积 × 房龄交互
    df['area_x_age'] = df['area_sqm'] * df['building_age'] / 100
    
    # 居室密度
    df['rooms_density'] = df['total_rooms'] / df['area_sqm'].clip(lower=1)
    
    # title 关键词特征
    title_keywords = ['地铁', '学区', '精装', '电梯', '满五', '满二', '南北通', '景观', '别墅']
    for kw in title_keywords:
        df[f'title_{kw}'] = df['house_title'].fillna('').str.contains(kw, na=False).astype(int)
    
    if verbose:
        feature_cols = [c for c in df.columns if c not in [
            'house_title', 'house_img', 's_cate_href', 'house_desc', 'zone_href',
            'district', 'house_detail', 'house_price', 'house_href', 's_cate',
            'singel_price', 'house_time', 'district_short', 'orientation', 'floor_level',
            'building_era', 'year_built'
        ]]
        print(f"\n生成 {len(feature_cols)} 个特征")
    
    return df, target_encodings


def get_feature_columns():
    """返回用于建模的特征列"""
    return [
        # 数值特征
        'area_sqm', 'bedrooms', 'livingrooms', 'bathrooms',
        'total_floors', 'building_age',
        'total_rooms', 'area_per_room', 'bedroom_ratio',
        'floor_level_num', 'floor_ratio', 'is_high_rise',
        'orientation_score', 'is_south_north',
        'area_per_room',
        # 目标编码特征
        'district_target_enc', 'district_count', 'district_mean_price', 'district_rank',
        's_cate_target_enc', 's_cate_count',
        'community_target_enc', 'community_count',
        # 统计交叉特征
        'area_x_district', 'area_x_age', 'rooms_density',
        # 标题关键词
        'title_地铁', 'title_学区', 'title_精装', 'title_电梯',
        'title_满五', 'title_满二', 'title_南北通', 'title_景观', 'title_别墅',
    ]


def get_categorical_features():
    """返回用于CatBoost等模型的分类型特征索引"""
    return []


if __name__ == '__main__':
    # 测试特征工程
    df = pd.read_csv('../python-for-ai/week11/notebooks/sh_housing_part1.csv')
    df_feat, te = create_features(df, is_train=True)
    print(f"\n数据集形状: {df_feat.shape}")
    print(f"\n特征列: {get_feature_columns()}")
    
    # 检查是否有缺失值
    feat_cols = get_feature_columns()
    missing = df_feat[feat_cols].isnull().sum()
    if missing.sum() > 0:
        print(f"\n缺失值: {missing[missing > 0]}")
    else:
        print("\n所有特征无缺失值")
