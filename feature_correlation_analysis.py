#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特徴量間の関係分析モジュール
上位特徴量間の相関や関係を計算・可視化する
"""

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 日本語フォントの設定
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")


def calculate_feature_correlation(X, feature_names, top_indices):
    """
    上位特徴量間の相関行列を計算
    
    Parameters:
    -----------
    X : array-like
        特徴量データ
    feature_names : list
        特徴量名のリスト
    top_indices : array-like
        上位特徴量のインデックス
    
    Returns:
    --------
    correlation_matrix : pd.DataFrame
        相関行列
    top_feature_names : list
        上位特徴量名のリスト
    """
    # 上位特徴量のデータを取得
    X_top = X[:, top_indices]
    top_feature_names = [feature_names[i] for i in top_indices]
    
    # DataFrameに変換
    X_top_df = pd.DataFrame(X_top, columns=top_feature_names)
    
    # NaNやInfをチェック・処理
    if X_top_df.isnull().any().any() or np.isinf(X_top_df.values).any():
        X_top_df = X_top_df.fillna(0)
        X_top_df = X_top_df.replace([np.inf, -np.inf], 0)
    
    # 相関行列を計算
    correlation_matrix = X_top_df.corr()
    
    return correlation_matrix, top_feature_names


def visualize_feature_correlation(correlation_matrix, feature_names, output_path, title_suffix=""):
    """
    特徴量間の相関行列をヒートマップで可視化
    
    Parameters:
    -----------
    correlation_matrix : pd.DataFrame
        相関行列
    feature_names : list
        特徴量名のリスト
    output_path : str
        出力ファイルパス
    title_suffix : str
        タイトルのサフィックス（例: "Overfit"）
    """
    n_features = len(feature_names)
    
    # ヒートマップを作成
    fig, ax = plt.subplots(figsize=(max(10, n_features * 0.6), 
                                     max(8, n_features * 0.6)))
    
    # 対角要素と重複を除くため、上三角行列のマスクを作成
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
    
    # ヒートマップを描画
    sns.heatmap(
        correlation_matrix,
        mask=mask,
        annot=True,
        cmap='coolwarm',
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        fmt='.2f',
        cbar_kws={"shrink": 0.8, "label": "相関係数"},
        linewidths=0.5,
        ax=ax,
        xticklabels=feature_names,
        yticklabels=feature_names
    )
    
    title = f'上位{len(feature_names)}特徴量間の相関行列'
    if title_suffix:
        title += f' ({title_suffix})'
    
    plt.title(title, fontsize=14, pad=15)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"相関ヒートマップを保存しました: {output_path}")


def find_high_correlation_pairs(correlation_matrix, threshold=0.7):
    """
    高い相関を持つ特徴量ペアを特定
    
    Parameters:
    -----------
    correlation_matrix : pd.DataFrame
        相関行列
    threshold : float
        相関係数の閾値（デフォルト: 0.7）
    
    Returns:
    --------
    high_corr_pairs : list
        高い相関を持つペアのリスト（各要素は{'feature1', 'feature2', 'correlation'}）
    """
    # 対角要素と重複を除くため、上三角行列のみを取得
    upper_triangle = correlation_matrix.where(
        np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
    )
    
    # 高い相関を持つペアを抽出
    high_corr_pairs = []
    for i in range(len(upper_triangle.columns)):
        for j in range(i+1, len(upper_triangle.columns)):
            corr_value = upper_triangle.iloc[i, j]
            if not np.isnan(corr_value) and abs(corr_value) >= threshold:
                high_corr_pairs.append({
                    'feature1': upper_triangle.columns[i],
                    'feature2': upper_triangle.columns[j],
                    'correlation': corr_value
                })
    
    # 相関係数の絶対値でソート
    high_corr_pairs = sorted(high_corr_pairs, key=lambda x: abs(x['correlation']), reverse=True)
    
    return high_corr_pairs


def save_correlation_matrix_csv(correlation_matrix, output_path):
    """
    相関行列をCSVファイルに保存
    
    Parameters:
    -----------
    correlation_matrix : pd.DataFrame
        相関行列
    output_path : str
        出力ファイルパス
    """
    correlation_matrix.to_csv(output_path, index=True)
    print(f"相関行列をCSVに保存しました: {output_path}")


def analyze_top_features_relationships(X, feature_names, top_indices, output_dir, 
                                     model_name, suffix=""):
    """
    上位特徴量間の関係を分析・可視化
    
    Parameters:
    -----------
    X : array-like
        特徴量データ
    feature_names : list
        特徴量名のリスト
    top_indices : array-like
        上位特徴量のインデックス
    output_dir : str
        出力ディレクトリ
    model_name : str
        モデル名
    suffix : str
        ファイル名のサフィックス（例: "overfit"）
    
    Returns:
    --------
    correlation_matrix : pd.DataFrame
        相関行列
    high_corr_pairs : list
        高い相関を持つペアのリスト
    """
    # 相関行列を計算
    correlation_matrix, top_feature_names = calculate_feature_correlation(
        X, feature_names, top_indices
    )
    
    # 相関ヒートマップを可視化
    suffix_str = f"_{suffix}" if suffix else ""
    heatmap_path = os.path.join(output_dir, f'feature_correlation_top{len(top_indices)}{suffix_str}.png')
    title_suffix = suffix.replace("_", " ").title() if suffix else ""
    visualize_feature_correlation(correlation_matrix, top_feature_names, 
                                 heatmap_path, title_suffix)
    
    # 相関行列をCSVに保存
    csv_path = os.path.join(output_dir, f'feature_correlation_top{len(top_indices)}{suffix_str}.csv')
    save_correlation_matrix_csv(correlation_matrix, csv_path)
    
    # 高い相関を持つペアを特定
    high_corr_pairs_07 = find_high_correlation_pairs(correlation_matrix, threshold=0.7)
    high_corr_pairs_08 = find_high_correlation_pairs(correlation_matrix, threshold=0.8)
    high_corr_pairs_09 = find_high_correlation_pairs(correlation_matrix, threshold=0.9)
    
    # 統計情報を表示
    print(f"\n上位{len(top_indices)}特徴量間の相関分析結果:")
    corr_values = correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)]
    print(f"  相関係数の範囲: [{corr_values.min():.4f}, {corr_values.max():.4f}]")
    print(f"  平均絶対相関係数: {np.abs(corr_values).mean():.4f}")
    print(f"  |相関係数| >= 0.7: {len(high_corr_pairs_07)}ペア")
    print(f"  |相関係数| >= 0.8: {len(high_corr_pairs_08)}ペア")
    print(f"  |相関係数| >= 0.9: {len(high_corr_pairs_09)}ペア")
    
    return correlation_matrix, high_corr_pairs_07

