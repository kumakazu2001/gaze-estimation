#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SHAP値の保存場所と内容を確認するスクリプト
"""

import pandas as pd
import numpy as np
import os

def check_shap_values():
    """SHAP値の保存場所と内容を確認"""
    
    print("=" * 70)
    print("全データで学習したモデルのSHAP値の確認")
    print("=" * 70)
    
    # 1. 保存場所
    shap_file = "integrated_features_optimization_results/shap_analysis_lightgbm/shap_values_loocv/shap_values_full_data.csv"
    
    if not os.path.exists(shap_file):
        print(f"エラー: ファイルが見つかりません: {shap_file}")
        return
    
    print(f"\n1. 保存場所:")
    print(f"   {shap_file}")
    
    # 2. データの読み込み
    df = pd.read_csv(shap_file)
    
    print(f"\n2. データの形状:")
    print(f"   行数（インスタンス数）: {len(df)}")
    print(f"   列数（特徴量数+1）: {len(df.columns)}")
    print(f"   特徴量数: {len(df.columns) - 1}")
    
    # 3. 値の確認
    feature_cols = [col for col in df.columns if col != 'instance_idx']
    shap_values = df[feature_cols].values
    
    print(f"\n3. SHAP値の統計:")
    print(f"   形状: {shap_values.shape}")
    print(f"   最小値: {shap_values.min():.6f}")
    print(f"   最大値: {shap_values.max():.6f}")
    print(f"   平均値: {shap_values.mean():.6f}")
    print(f"   標準偏差: {shap_values.std():.6f}")
    
    # 4. ゼロ値の確認
    zero_count = np.count_nonzero(shap_values == 0)
    total_count = shap_values.size
    zero_ratio = zero_count / total_count * 100
    
    print(f"\n4. ゼロ値の確認:")
    print(f"   ゼロ値の数: {zero_count:,}")
    print(f"   全要素数: {total_count:,}")
    print(f"   ゼロ値の割合: {zero_ratio:.2f}%")
    
    # 5. 各インスタンスの非ゼロ値の数
    print(f"\n5. 各インスタンスの非ゼロ値の数:")
    nonzero_counts = np.count_nonzero(shap_values, axis=1)
    print(f"   平均: {nonzero_counts.mean():.2f}")
    print(f"   最小: {nonzero_counts.min()}")
    print(f"   最大: {nonzero_counts.max()}")
    print(f"   最初の5インスタンスの非ゼロ値数: {nonzero_counts[:5]}")
    
    # 6. 各特徴量の非ゼロ値の数
    print(f"\n6. 各特徴量の非ゼロ値の数（上位10個）:")
    nonzero_per_feature = np.count_nonzero(shap_values, axis=0)
    top_features_idx = np.argsort(nonzero_per_feature)[::-1][:10]
    for idx in top_features_idx:
        print(f"   {feature_cols[idx]}: {nonzero_per_feature[idx]}個")
    
    # 7. 値の分布（サンプル）
    print(f"\n7. 最初の5インスタンス、最初の5特徴量のSHAP値:")
    print(shap_values[:5, :5])
    
    print(f"\n8. 絶対値が大きい特徴量（上位10個）:")
    abs_mean_per_feature = np.abs(shap_values).mean(axis=0)
    top_abs_features_idx = np.argsort(abs_mean_per_feature)[::-1][:10]
    for idx in top_abs_features_idx:
        print(f"   {feature_cols[idx]}: 平均絶対値={abs_mean_per_feature[idx]:.6f}")

if __name__ == "__main__":
    check_shap_values()

