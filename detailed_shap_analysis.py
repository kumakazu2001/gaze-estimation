#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
詳細なSHAP分析スクリプト
- 依存プロット（上位K=10特徴量）
- クラス別SHAP分布（符号つき・絶対値）
- 分位ビニング×平均SHAP（WOE風）
- 各特徴量別の詳細分析
"""

import numpy as np
import pandas as pd
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import GroupKFold
import warnings
warnings.filterwarnings("ignore")

try:
    import shap
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False
    print("警告: SHAPライブラリが利用できません。")
    exit(1)

# 設定
TOP_K_FEATURES = 10  # 上位K特徴量
N_QUANTILES = 10  # 分位ビニングの数
N_BOOTSTRAP = 1000  # ブートストラップ回数
CONFIDENCE_LEVEL = 0.95  # 信頼区間

def load_shap_values_and_data(shap_dir, data_file="dataset/catch22_merged_with_filename.csv"):
    """
    SHAP値と元データを読み込む
    
    Parameters:
    -----------
    shap_dir : str
        SHAP値が保存されているディレクトリ
    data_file : str
        元のデータファイルパス
    
    Returns:
    --------
    tuple: (shap_values_df, X_df, y, feature_names, file_names)
    """
    # SHAP値を読み込む（全foldのワイド形式）
    shap_wide_file = os.path.join(shap_dir, "shap_values_loocv", "shap_values_all_folds_wide.csv")
    if not os.path.exists(shap_wide_file):
        # 個別ファイルから読み込む
        shap_files = sorted(glob.glob(os.path.join(shap_dir, "shap_values_loocv", "shap_values_fold_*.csv")))
        if len(shap_files) == 0:
            raise FileNotFoundError(f"SHAP値ファイルが見つかりません: {shap_dir}")
        
        shap_dfs = []
        for shap_file in shap_files:
            df = pd.read_csv(shap_file)
            shap_dfs.append(df)
        shap_values_df = pd.concat(shap_dfs, ignore_index=True)
    else:
        shap_values_df = pd.read_csv(shap_wide_file)
    
    # 元データを読み込む
    df_all = pd.read_csv(data_file)
    
    # ラベルを取得
    y = df_all["label"].map({"ASD": 1, "TD": 0}).values
    
    # 特徴量列を取得（SHAP値と一致させる）
    feature_cols = [col for col in shap_values_df.columns 
                   if col not in ['fold_idx', 'instance_idx', 'fold']]
    
    # SHAP値のデータフレームを作成
    X_df = df_all[feature_cols].copy()
    
    # ファイル名を取得
    file_names = df_all["filename"].values
    
    # instance_idxでマッチング
    if 'instance_idx' in shap_values_df.columns:
        instance_indices = shap_values_df['instance_idx'].values
        X_df = X_df.iloc[instance_indices].reset_index(drop=True)
        y = y[instance_indices]
        file_names = file_names[instance_indices]
    
    # SHAP値の特徴量列のみを取得
    shap_values_only = shap_values_df[feature_cols].values
    
    print(f"読み込んだサンプル数: {len(shap_values_only)}")
    print(f"特徴量数: {len(feature_cols)}")
    print(f"ASD: {np.sum(y == 1)}, TD: {np.sum(y == 0)}")
    
    return shap_values_only, X_df, y, feature_cols, file_names

def calculate_directional_consistency(X_feature, shap_feature):
    """
    Directional consistency指標を計算
    値が大きいほど"高値→ASD/低値→TD"の符号一貫性が強い
    
    Parameters:
    -----------
    X_feature : array-like
        特徴量の値
    shap_feature : array-like
        その特徴量のSHAP値
    
    Returns:
    --------
    float
        consistency指標（0-1の範囲）
    """
    X_arr = np.asarray(X_feature)
    shap_arr = np.asarray(shap_feature)
    
    # z-score正規化
    X_zscore = stats.zscore(X_arr)
    shap_arr = shap_arr.flatten()
    
    # 符号の一致を確認
    consistency = np.mean((X_zscore > 0) == (shap_arr > 0))
    
    return consistency

def bootstrap_ci(data, n_bootstrap=N_BOOTSTRAP, confidence_level=CONFIDENCE_LEVEL):
    """
    ブートストラップ信頼区間を計算
    
    Parameters:
    -----------
    data : array-like
        データ
    n_bootstrap : int
        ブートストラップ回数
    confidence_level : float
        信頼水準
    
    Returns:
    --------
    tuple: (lower_bound, upper_bound)
    """
    data = np.asarray(data)
    bootstrap_samples = []
    
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace=True)
        bootstrap_samples.append(np.mean(sample))
    
    alpha = 1 - confidence_level
    lower = np.percentile(bootstrap_samples, 100 * alpha / 2)
    upper = np.percentile(bootstrap_samples, 100 * (1 - alpha / 2))
    
    return lower, upper

def analyze_feature_detailed(shap_values, X_df, y, feature_name, output_dir, top_k_index):
    """
    1つの特徴量について詳細分析を実行
    
    Parameters:
    -----------
    shap_values : array-like
        全特徴量のSHAP値（n_samples × n_features）
    X_df : DataFrame
        特徴量データ
    y : array-like
        ラベル（ASD=1, TD=0）
    feature_name : str
        特徴量名
    output_dir : str
        出力ディレクトリ
    top_k_index : int
        上位K特徴量内のインデックス
    """
    print(f"\n=== {feature_name} の詳細分析 ===")
    
    # 特徴量のインデックスを取得
    if feature_name not in X_df.columns:
        print(f"警告: {feature_name} が見つかりません")
        return
    
    feat_idx = list(X_df.columns).index(feature_name)
    X_feature = X_df[feature_name].values
    shap_feature = shap_values[:, feat_idx]
    
    # 出力用ディレクトリ
    feat_output_dir = os.path.join(output_dir, "feature_analysis", feature_name)
    os.makedirs(feat_output_dir, exist_ok=True)
    
    # ==================== A. 依存プロット ====================
    print("  A. 依存プロットを作成中...")
    print("     説明: x軸=特徴量値, y軸=SHAP値（ASD側=+, TD側=-）")
    print("           傾きが正→値が大きいほどASD方向、負→大きいほどTD方向")
    print("           交互作用が強いと帯が二重化（凡例上位の相互作用相手も確認）")
    
    # 交互作用を自動検出
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # SHAP値と特徴量の値を準備
    X_feature_series = pd.Series(X_feature, name=feature_name)
    shap_feature_series = pd.Series(shap_feature, name=f'SHAP({feature_name})')
    
    # 依存プロット（interaction_index='auto'で自動的に最も強い交互作用を検出）
    try:
        shap.dependence_plot(
            feat_idx,
            shap_values,
            X_df.values,
            feature_names=X_df.columns.tolist(),
            interaction_index='auto',
            show=False,
            ax=ax
        )
    except Exception as e:
        # 交互作用自動検出が失敗した場合はNoneを指定
        print(f"    警告: 交互作用自動検出に失敗。interaction_index=Noneで再試行...")
        try:
            shap.dependence_plot(
                feat_idx,
                shap_values,
                X_df.values,
                feature_names=X_df.columns.tolist(),
                interaction_index=None,
                show=False,
                ax=ax
            )
        except Exception as e2:
            # 依存プロットが失敗した場合は散布図で代替
            print(f"    警告: 依存プロットの作成に失敗。散布図で代替します。")
            ax.scatter(X_feature, shap_feature, alpha=0.5, s=20)
            ax.set_xlabel(f'{feature_name} (Feature Value)', fontsize=10)
            ax.set_ylabel(f'SHAP Value (ASD=+ / TD=-)', fontsize=10)
    
    ax.set_title(f'Dependence Plot: {feature_name}\n(Interaction Index: auto)', fontsize=12)
    ax.set_xlabel(f'{feature_name} (Feature Value)', fontsize=10)
    ax.set_ylabel(f'SHAP Value (ASD=+ / TD=-)', fontsize=10)
    plt.tight_layout()
    
    dep_plot_path = os.path.join(feat_output_dir, f'dependence_plot_{feature_name}.png')
    plt.savefig(dep_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    保存: {dep_plot_path}")
    
    # ==================== B. クラス別SHAP分布 ====================
    print("  B. クラス別SHAP分布を分析中...")
    
    # ASD/TD別にSHAP値を分割
    asd_shap = shap_feature[y == 1]
    td_shap = shap_feature[y == 0]
    
    # 統計量を計算
    asd_stats = {
        'mean': np.mean(asd_shap),
        'median': np.median(asd_shap),
        'std': np.std(asd_shap),
        'q25': np.percentile(asd_shap, 25),
        'q75': np.percentile(asd_shap, 75),
        'iqr': np.percentile(asd_shap, 75) - np.percentile(asd_shap, 25)
    }
    
    td_stats = {
        'mean': np.mean(td_shap),
        'median': np.median(td_shap),
        'std': np.std(td_shap),
        'q25': np.percentile(td_shap, 25),
        'q75': np.percentile(td_shap, 75),
        'iqr': np.percentile(td_shap, 75) - np.percentile(td_shap, 25)
    }
    
    # ブートストラップ信頼区間
    asd_mean_ci = bootstrap_ci(asd_shap)
    td_mean_ci = bootstrap_ci(td_shap)
    
    # Directional consistency
    consistency = calculate_directional_consistency(X_feature, shap_feature)
    
    # 可視化: 符号つきSHAP分布
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. ヒストグラム（符号つき）
    axes[0, 0].hist(asd_shap, bins=30, alpha=0.6, label='ASD', color='red', density=True)
    axes[0, 0].hist(td_shap, bins=30, alpha=0.6, label='TD', color='blue', density=True)
    axes[0, 0].axvline(asd_stats['mean'], color='red', linestyle='--', linewidth=2, label=f"ASD mean: {asd_stats['mean']:.4f}")
    axes[0, 0].axvline(td_stats['mean'], color='blue', linestyle='--', linewidth=2, label=f"TD mean: {td_stats['mean']:.4f}")
    axes[0, 0].set_xlabel('SHAP Value (Signed)', fontsize=10)
    axes[0, 0].set_ylabel('Density', fontsize=10)
    axes[0, 0].set_title(f'SHAP Distribution (Signed): {feature_name}', fontsize=11)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. ボックスプロット（符号つき）
    box_data = [asd_shap, td_shap]
    bp = axes[0, 1].boxplot(box_data, labels=['ASD', 'TD'], patch_artist=True)
    bp['boxes'][0].set_facecolor('red')
    bp['boxes'][1].set_facecolor('blue')
    axes[0, 1].set_ylabel('SHAP Value (Signed)', fontsize=10)
    axes[0, 1].set_title(f'SHAP Box Plot (Signed): {feature_name}', fontsize=11)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. ヒストグラム（絶対値）
    axes[1, 0].hist(np.abs(asd_shap), bins=30, alpha=0.6, label='ASD', color='red', density=True)
    axes[1, 0].hist(np.abs(td_shap), bins=30, alpha=0.6, label='TD', color='blue', density=True)
    axes[1, 0].axvline(np.mean(np.abs(asd_shap)), color='red', linestyle='--', linewidth=2, 
                       label=f"ASD mean: {np.mean(np.abs(asd_shap)):.4f}")
    axes[1, 0].axvline(np.mean(np.abs(td_shap)), color='blue', linestyle='--', linewidth=2,
                       label=f"TD mean: {np.mean(np.abs(td_shap)):.4f}")
    axes[1, 0].set_xlabel('|SHAP Value|', fontsize=10)
    axes[1, 0].set_ylabel('Density', fontsize=10)
    axes[1, 0].set_title(f'SHAP Distribution (Absolute): {feature_name}', fontsize=11)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 統計量の比較
    stats_df = pd.DataFrame({
        'ASD': [asd_stats['mean'], asd_stats['median'], asd_stats['std'], asd_stats['iqr']],
        'TD': [td_stats['mean'], td_stats['median'], td_stats['std'], td_stats['iqr']]
    }, index=['Mean', 'Median', 'Std', 'IQR'])
    
    stats_df.plot(kind='bar', ax=axes[1, 1], color=['red', 'blue'])
    axes[1, 1].set_ylabel('Value', fontsize=10)
    axes[1, 1].set_title(f'Statistics Comparison: {feature_name}', fontsize=11)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.suptitle(f'Class-wise SHAP Analysis: {feature_name}\nDirectional Consistency: {consistency:.4f}', 
                 fontsize=13, y=0.995)
    plt.tight_layout()
    
    class_dist_path = os.path.join(feat_output_dir, f'class_distribution_{feature_name}.png')
    plt.savefig(class_dist_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    保存: {class_dist_path}")
    
    # 統計量をCSVに保存
    stats_summary = {
        'feature_name': feature_name,
        'directional_consistency': consistency,
        'asd_mean': asd_stats['mean'],
        'asd_median': asd_stats['median'],
        'asd_std': asd_stats['std'],
        'asd_iqr': asd_stats['iqr'],
        'asd_mean_ci_lower': asd_mean_ci[0],
        'asd_mean_ci_upper': asd_mean_ci[1],
        'td_mean': td_stats['mean'],
        'td_median': td_stats['median'],
        'td_std': td_stats['std'],
        'td_iqr': td_stats['iqr'],
        'td_mean_ci_lower': td_mean_ci[0],
        'td_mean_ci_upper': td_mean_ci[1],
        'mean_difference': asd_stats['mean'] - td_stats['mean']
    }
    
    stats_csv_path = os.path.join(feat_output_dir, f'statistics_{feature_name}.csv')
    pd.DataFrame([stats_summary]).to_csv(stats_csv_path, index=False)
    print(f"    統計量を保存: {stats_csv_path}")
    
    # ==================== C. 分位ビニング×平均SHAP（WOE風） ====================
    print("  C. 分位ビニング分析を作成中...")
    
    # 特徴量を分位に分割
    quantiles = np.linspace(0, 100, N_QUANTILES + 1)
    quantile_edges = np.percentile(X_feature, quantiles)
    
    # 各ビンの平均SHAP値を計算
    bin_means_shap = []
    bin_means_feature = []
    bin_counts = []
    bin_labels = []
    
    for i in range(len(quantile_edges) - 1):
        mask = (X_feature >= quantile_edges[i]) & (X_feature < quantile_edges[i + 1])
        if i == len(quantile_edges) - 2:  # 最後のビンは右端を含む
            mask = (X_feature >= quantile_edges[i]) & (X_feature <= quantile_edges[i + 1])
        
        if np.sum(mask) > 0:
            bin_shap = shap_feature[mask]
            bin_feature = X_feature[mask]
            bin_means_shap.append(np.mean(bin_shap))
            bin_means_feature.append(np.mean(bin_feature))
            bin_counts.append(np.sum(mask))
            bin_labels.append(f"Q{i+1}\n[{quantile_edges[i]:.2f}, {quantile_edges[i+1]:.2f}]")
    
    # 可視化
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # 1. 平均SHAP値の棒グラフ
    x_pos = np.arange(len(bin_means_shap))
    colors = ['red' if x > 0 else 'blue' for x in bin_means_shap]
    axes[0].bar(x_pos, bin_means_shap, color=colors, alpha=0.7, edgecolor='black')
    axes[0].axhline(0, color='black', linestyle='-', linewidth=0.5)
    axes[0].set_xlabel('Quantile Bin', fontsize=10)
    axes[0].set_ylabel('Mean SHAP Value', fontsize=10)
    axes[0].set_title(f'Mean SHAP by Quantile Bins (WOE-style): {feature_name}', fontsize=11)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([f"Q{i+1}" for i in range(len(bin_means_shap))], rotation=45)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # ビンラベルを追加
    for i, (mean_shap, count) in enumerate(zip(bin_means_shap, bin_counts)):
        axes[0].text(i, mean_shap, f'n={count}', ha='center', va='bottom' if mean_shap > 0 else 'top', fontsize=8)
    
    # 2. 特徴量値の範囲と平均SHAPの関係
    axes[1].scatter(bin_means_feature, bin_means_shap, s=100, alpha=0.7, c=colors, edgecolors='black')
    for i, (feat_mean, shap_mean, count) in enumerate(zip(bin_means_feature, bin_means_shap, bin_counts)):
        axes[1].annotate(f'Q{i+1}\n(n={count})', (feat_mean, shap_mean), 
                        fontsize=8, ha='center', va='bottom' if shap_mean > 0 else 'top')
    axes[1].axhline(0, color='black', linestyle='--', linewidth=0.5)
    axes[1].set_xlabel(f'{feature_name} (Mean Feature Value)', fontsize=10)
    axes[1].set_ylabel('Mean SHAP Value', fontsize=10)
    axes[1].set_title(f'Feature Value vs Mean SHAP: {feature_name}', fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    quantile_path = os.path.join(feat_output_dir, f'quantile_binning_{feature_name}.png')
    plt.savefig(quantile_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    保存: {quantile_path}")
    
    # 分位ビニング結果をCSVに保存
    quantile_df = pd.DataFrame({
        'quantile': [f'Q{i+1}' for i in range(len(bin_means_shap))],
        'feature_range_lower': quantile_edges[:-1],
        'feature_range_upper': quantile_edges[1:],
        'mean_feature_value': bin_means_feature,
        'mean_shap_value': bin_means_shap,
        'sample_count': bin_counts
    })
    
    quantile_csv_path = os.path.join(feat_output_dir, f'quantile_binning_{feature_name}.csv')
    quantile_df.to_csv(quantile_csv_path, index=False)
    print(f"    分位ビニング結果を保存: {quantile_csv_path}")
    
    # ==================== D. 特徴量別SHAP値のASD/TD予測マップ ====================
    print("  D. ASD/TD予測マップを作成中...")
    
    # 特徴量値とSHAP値の2次元マップを作成
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. 特徴量値 vs SHAP値の散布図（クラス別色分け）
    asd_mask = y == 1
    td_mask = y == 0
    
    axes[0, 0].scatter(X_feature[asd_mask], shap_feature[asd_mask], 
                      alpha=0.6, s=30, c='red', label='ASD', edgecolors='black', linewidths=0.5)
    axes[0, 0].scatter(X_feature[td_mask], shap_feature[td_mask], 
                      alpha=0.6, s=30, c='blue', label='TD', edgecolors='black', linewidths=0.5)
    axes[0, 0].axhline(0, color='black', linestyle='--', linewidth=0.5)
    axes[0, 0].set_xlabel(f'{feature_name} (Feature Value)', fontsize=11)
    axes[0, 0].set_ylabel('SHAP Value (ASD=+ / TD=-)', fontsize=11)
    axes[0, 0].set_title(f'Feature Value vs SHAP Value: {feature_name}', fontsize=12)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. ヒートマップ: 特徴量値の範囲×SHAP値の範囲
    # 特徴量値とSHAP値をビンに分割
    n_bins = 20
    feat_bins = np.linspace(X_feature.min(), X_feature.max(), n_bins + 1)
    shap_bins = np.linspace(shap_feature.min(), shap_feature.max(), n_bins + 1)
    
    # 2Dヒストグラムを作成（ASDとTD別）
    hist_asd, xedges, yedges = np.histogram2d(
        X_feature[asd_mask], shap_feature[asd_mask], 
        bins=[feat_bins, shap_bins]
    )
    hist_td, _, _ = np.histogram2d(
        X_feature[td_mask], shap_feature[td_mask], 
        bins=[feat_bins, shap_bins]
    )
    
    # ASDのヒートマップ
    im1 = axes[0, 1].imshow(hist_asd.T, origin='lower', aspect='auto', 
                           extent=[feat_bins[0], feat_bins[-1], shap_bins[0], shap_bins[-1]],
                           cmap='Reds', alpha=0.8)
    axes[0, 1].axhline(0, color='white', linestyle='--', linewidth=1)
    axes[0, 1].set_xlabel(f'{feature_name} (Feature Value)', fontsize=11)
    axes[0, 1].set_ylabel('SHAP Value', fontsize=11)
    axes[0, 1].set_title(f'ASD Prediction Map: {feature_name}', fontsize=12)
    plt.colorbar(im1, ax=axes[0, 1], label='Sample Count')
    
    # TDのヒートマップ
    im2 = axes[1, 0].imshow(hist_td.T, origin='lower', aspect='auto',
                           extent=[feat_bins[0], feat_bins[-1], shap_bins[0], shap_bins[-1]],
                           cmap='Blues', alpha=0.8)
    axes[1, 0].axhline(0, color='white', linestyle='--', linewidth=1)
    axes[1, 0].set_xlabel(f'{feature_name} (Feature Value)', fontsize=11)
    axes[1, 0].set_ylabel('SHAP Value', fontsize=11)
    axes[1, 0].set_title(f'TD Prediction Map: {feature_name}', fontsize=12)
    plt.colorbar(im2, ax=axes[1, 0], label='Sample Count')
    
    # 3. 差分マップ（ASD - TD）
    hist_diff = hist_asd - hist_td
    im3 = axes[1, 1].imshow(hist_diff.T, origin='lower', aspect='auto',
                           extent=[feat_bins[0], feat_bins[-1], shap_bins[0], shap_bins[-1]],
                           cmap='RdBu_r', alpha=0.8)
    axes[1, 1].axhline(0, color='black', linestyle='--', linewidth=1)
    axes[1, 1].set_xlabel(f'{feature_name} (Feature Value)', fontsize=11)
    axes[1, 1].set_ylabel('SHAP Value', fontsize=11)
    axes[1, 1].set_title(f'ASD - TD Difference Map: {feature_name}', fontsize=12)
    plt.colorbar(im3, ax=axes[1, 1], label='Count Difference (ASD - TD)')
    
    plt.suptitle(f'Prediction Map Analysis: {feature_name}', fontsize=14, y=0.995)
    plt.tight_layout()
    
    prediction_map_path = os.path.join(feat_output_dir, f'prediction_map_{feature_name}.png')
    plt.savefig(prediction_map_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    保存: {prediction_map_path}")
    
    # 予測マップの統計情報をCSVに保存
    map_stats = {
        'feature_name': feature_name,
        'asd_max_count': hist_asd.max(),
        'asd_total_count': hist_asd.sum(),
        'td_max_count': hist_td.max(),
        'td_total_count': hist_td.sum(),
        'diff_max': hist_diff.max(),
        'diff_min': hist_diff.min(),
        'diff_mean': hist_diff.mean()
    }
    
    map_stats_csv_path = os.path.join(feat_output_dir, f'prediction_map_stats_{feature_name}.csv')
    pd.DataFrame([map_stats]).to_csv(map_stats_csv_path, index=False)
    print(f"    予測マップ統計を保存: {map_stats_csv_path}")
    
    print(f"  ✓ {feature_name} の分析完了")

def analyze_top_features_detailed(shap_values_list, X_df, y, feature_names, output_dir, model_name, top_k=10):
    """
    上位特徴量の詳細SHAP分析を実行（asd_classification_by_posture.pyから呼び出し用）
    
    Parameters:
    -----------
    shap_values_list : list
        各foldのSHAP値のリスト
    X_df : DataFrame
        特徴量データ
    y : array-like
        ラベル（ASD=1, TD=0）
    feature_names : list
        特徴量名のリスト
    output_dir : str
        出力ディレクトリ
    model_name : str
        モデル名
    top_k : int
        分析する上位特徴量数
    """
    # 全foldのSHAP値を結合
    if len(shap_values_list) == 0:
        print("警告: SHAP値がありません")
        return
    
    # 形状を確認して結合
    all_shap_values = []
    for shap_vals in shap_values_list:
        shap_vals = np.asarray(shap_vals)
        if len(shap_vals.shape) == 1:
            shap_vals = shap_vals.reshape(1, -1)
        all_shap_values.append(shap_vals)
    
    shap_values = np.vstack(all_shap_values)
    
    # インスタンス数の整合性チェック
    min_samples = min(shap_values.shape[0], len(X_df), len(y))
    shap_values = shap_values[:min_samples, :]
    X_df = X_df.iloc[:min_samples].reset_index(drop=True)
    y = y[:min_samples]
    
    print(f"  分析対象: {shap_values.shape[0]}サンプル, {shap_values.shape[1]}特徴量")
    
    # 特徴量重要度を計算
    feature_importance = np.abs(shap_values).mean(axis=0)
    top_k_indices = np.argsort(feature_importance)[::-1][:top_k]
    top_k_features = [feature_names[i] for i in top_k_indices]
    
    print(f"\n  上位{top_k}特徴量:")
    for i, (idx, feat_name) in enumerate(zip(top_k_indices, top_k_features)):
        print(f"    {i+1}. {feat_name}: {feature_importance[idx]:.6f}")
    
    # 詳細分析用のディレクトリ
    detailed_dir = os.path.join(output_dir, "detailed_analysis")
    os.makedirs(detailed_dir, exist_ok=True)
    
    # 各特徴量について詳細分析
    print(f"\n  上位{top_k}特徴量の詳細分析を実行中...")
    for i, (idx, feat_name) in enumerate(zip(top_k_indices, top_k_features)):
        try:
            analyze_feature_detailed(
                shap_values, X_df, y, feat_name, 
                detailed_dir, i
            )
        except Exception as e:
            print(f"    警告: {feat_name} の分析でエラーが発生しました: {e}")
            import traceback
            traceback.print_exc()
    
    # 全特徴量の予測マップをまとめて作成
    create_comprehensive_prediction_map(
        shap_values, X_df, y, feature_names, top_k_features, 
        top_k_indices, detailed_dir
    )
    
    # サマリーレポートを作成
    create_summary_report(
        shap_values, X_df, y, feature_names, top_k_features, 
        top_k_indices, detailed_dir
    )
    
    print(f"  詳細分析結果は {detailed_dir} に保存されました")

def main():
    """
    メイン処理（コマンドライン実行用）
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='詳細なSHAP分析を実行')
    parser.add_argument('--shap_dir', type=str, required=True,
                       help='SHAP値が保存されているディレクトリ（例: posture_optimization_results/shap_analysis_random_forest）')
    parser.add_argument('--data_file', type=str, default='dataset/catch22_merged_with_filename.csv',
                       help='元のデータファイルパス')
    parser.add_argument('--top_k', type=int, default=TOP_K_FEATURES,
                       help=f'分析する上位特徴量数（デフォルト: {TOP_K_FEATURES}）')
    parser.add_argument('--model_name', type=str, default='',
                       help='モデル名（出力ディレクトリ名に使用）')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.shap_dir):
        print(f"エラー: SHAPディレクトリが見つかりません: {args.shap_dir}")
        return
    
    print("=" * 70)
    print("詳細なSHAP分析を開始します")
    print("=" * 70)
    
    # SHAP値とデータを読み込む
    print("\n1. データ読み込み中...")
    shap_values, X_df, y, feature_names, file_names = load_shap_values_and_data(
        args.shap_dir, args.data_file
    )
    
    # 出力ディレクトリ
    if args.model_name:
        output_base_dir = f"detailed_shap_analysis_{args.model_name}"
    else:
        # ディレクトリ名からモデル名を推定
        dir_name = os.path.basename(os.path.dirname(args.shap_dir))
        if 'shap_analysis' in dir_name:
            model_name = dir_name.replace('shap_analysis_', '')
        else:
            model_name = 'unknown'
        output_base_dir = f"detailed_shap_analysis_{model_name}"
    
    os.makedirs(output_base_dir, exist_ok=True)
    
    # 特徴量重要度を計算（平均絶対SHAP値）
    print("\n2. 特徴量重要度を計算中...")
    feature_importance = np.abs(shap_values).mean(axis=0)
    top_k_indices = np.argsort(feature_importance)[::-1][:args.top_k]
    top_k_features = [feature_names[i] for i in top_k_indices]
    
    print(f"\n上位{args.top_k}特徴量:")
    for i, (idx, feat_name) in enumerate(zip(top_k_indices, top_k_features)):
        print(f"  {i+1}. {feat_name}: {feature_importance[idx]:.6f}")
    
    # 重要度をCSVに保存
    importance_df = pd.DataFrame({
        'rank': range(1, len(feature_names) + 1),
        'feature_name': feature_names,
        'mean_abs_shap': feature_importance
    }).sort_values('mean_abs_shap', ascending=False)
    
    importance_csv = os.path.join(output_base_dir, 'feature_importance_all.csv')
    importance_df.to_csv(importance_csv, index=False)
    print(f"\n全特徴量の重要度を保存: {importance_csv}")
    
    # 各特徴量について詳細分析
    print(f"\n3. 上位{args.top_k}特徴量の詳細分析を実行中...")
    print("=" * 70)
    
    for i, (idx, feat_name) in enumerate(zip(top_k_indices, top_k_features)):
        try:
            analyze_feature_detailed(
                shap_values, X_df, y, feat_name, 
                output_base_dir, i
            )
        except Exception as e:
            print(f"警告: {feat_name} の分析でエラーが発生しました: {e}")
            import traceback
            traceback.print_exc()
    
    # 全特徴量の予測マップをまとめて作成
    print("\n4. 全特徴量の予測マップを作成中...")
    create_comprehensive_prediction_map(
        shap_values, X_df, y, feature_names, top_k_features, 
        top_k_indices, output_base_dir
    )
    
    # サマリーレポートを作成
    print("\n5. サマリーレポートを作成中...")
    create_summary_report(
        shap_values, X_df, y, feature_names, top_k_features, 
        top_k_indices, output_base_dir
    )
    
    print("\n" + "=" * 70)
    print("詳細なSHAP分析が完了しました！")
    print(f"結果は {output_base_dir} に保存されました")
    print("=" * 70)

def create_comprehensive_prediction_map(shap_values, X_df, y, feature_names, 
                                       top_k_features, top_k_indices, output_dir):
    """
    全特徴量の予測マップをまとめて作成（上位K特徴量のみ）
    
    Parameters:
    -----------
    shap_values : array-like
        全特徴量のSHAP値（n_samples × n_features）
    X_df : DataFrame
        特徴量データ
    y : array-like
        ラベル（ASD=1, TD=0）
    feature_names : list
        特徴量名のリスト
    top_k_features : list
        上位K特徴量名のリスト
    top_k_indices : array-like
        上位K特徴量のインデックス
    output_dir : str
        出力ディレクトリ
    """
    print(f"\n  全特徴量の予測マップを作成中...")
    
    n_features = len(top_k_features)
    if n_features == 0:
        return
    
    # グリッドサイズを決定（2列×行数）
    n_cols = 2
    n_rows = (n_features + 1) // 2
    
    # 各特徴量の予測マップを1つの図にまとめる
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 6 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    axes = axes.flatten()
    
    for idx, (feat_name, feat_idx) in enumerate(zip(top_k_features, top_k_indices)):
        if idx >= len(axes):
            break
        
        X_feature = X_df[feat_name].values
        shap_feature = shap_values[:, feat_idx]
        
        asd_mask = y == 1
        td_mask = y == 0
        
        # 散布図（クラス別色分け）
        axes[idx].scatter(X_feature[asd_mask], shap_feature[asd_mask], 
                         alpha=0.5, s=20, c='red', label='ASD', edgecolors='black', linewidths=0.3)
        axes[idx].scatter(X_feature[td_mask], shap_feature[td_mask], 
                         alpha=0.5, s=20, c='blue', label='TD', edgecolors='black', linewidths=0.3)
        axes[idx].axhline(0, color='black', linestyle='--', linewidth=0.5)
        axes[idx].set_xlabel(f'{feat_name}', fontsize=9)
        axes[idx].set_ylabel('SHAP Value', fontsize=9)
        axes[idx].set_title(f'[{idx+1}] {feat_name[:30]}', fontsize=10)
        axes[idx].legend(fontsize=8)
        axes[idx].grid(True, alpha=0.3)
    
    # 余ったaxesを非表示
    for idx in range(len(top_k_features), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle(f'Comprehensive Prediction Map: Top {len(top_k_features)} Features', 
                 fontsize=14, y=0.995)
    plt.tight_layout()
    
    comprehensive_map_path = os.path.join(output_dir, 'comprehensive_prediction_map.png')
    plt.savefig(comprehensive_map_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    全特徴量の予測マップを保存: {comprehensive_map_path}")
    
    # 全特徴量のSHAP値×特徴量値のヒートマップ（サンプル×特徴量）
    print(f"  サンプル×特徴量のヒートマップを作成中...")
    
    # サンプルをASD/TDでソート
    sort_indices = np.argsort(y)[::-1]  # ASDが先、TDが後
    shap_sorted = shap_values[sort_indices, :][:, top_k_indices]
    y_sorted = y[sort_indices]
    
    # ヒートマップを作成
    fig, ax = plt.subplots(figsize=(max(12, len(top_k_features) * 0.8), max(8, len(shap_values) * 0.1)))
    
    # SHAP値を正規化（各特徴量ごとに）
    shap_normalized = shap_sorted.copy()
    for i in range(shap_normalized.shape[1]):
        col = shap_normalized[:, i]
        if col.std() > 0:
            shap_normalized[:, i] = (col - col.mean()) / col.std()
    
    im = ax.imshow(shap_normalized, aspect='auto', cmap='RdBu_r', 
                   vmin=-2, vmax=2, interpolation='nearest')
    
    # クラス境界線を追加
    n_asd = np.sum(y_sorted == 1)
    if n_asd > 0:
        ax.axhline(n_asd - 0.5, color='black', linewidth=2, linestyle='--')
        ax.text(len(top_k_features) - 0.5, n_asd / 2, 'ASD', 
               ha='right', va='center', fontsize=12, fontweight='bold', 
               bbox=dict(boxstyle='round', facecolor='red', alpha=0.3))
        ax.text(len(top_k_features) - 0.5, n_asd + (len(y_sorted) - n_asd) / 2, 'TD', 
               ha='right', va='center', fontsize=12, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='blue', alpha=0.3))
    
    ax.set_xticks(range(len(top_k_features)))
    ax.set_xticklabels([f'{i+1}\n{feat[:20]}' for i, feat in enumerate(top_k_features)], 
                      rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Sample Index (sorted by class)', fontsize=11)
    ax.set_title(f'Sample × Feature SHAP Heatmap (Top {len(top_k_features)} Features)\nRed=ASD direction, Blue=TD direction', 
                fontsize=12)
    
    plt.colorbar(im, ax=ax, label='Normalized SHAP Value')
    plt.tight_layout()
    
    heatmap_path = os.path.join(output_dir, 'sample_feature_heatmap.png')
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    サンプル×特徴量ヒートマップを保存: {heatmap_path}")

def create_summary_report(shap_values, X_df, y, feature_names, top_k_features, 
                         top_k_indices, output_dir):
    """
    サマリーレポートを作成
    """
    summary_data = []
    
    for feat_name, idx in zip(top_k_features, top_k_indices):
        X_feature = X_df[feat_name].values
        shap_feature = shap_values[:, idx]
        
        # Directional consistency
        consistency = calculate_directional_consistency(X_feature, shap_feature)
        
        # クラス別統計
        asd_shap = shap_feature[y == 1]
        td_shap = shap_feature[y == 0]
        
        summary_data.append({
            'feature_name': feat_name,
            'rank': list(top_k_features).index(feat_name) + 1,
            'mean_abs_shap': np.abs(shap_feature).mean(),
            'directional_consistency': consistency,
            'asd_mean_shap': np.mean(asd_shap),
            'td_mean_shap': np.mean(td_shap),
            'mean_difference': np.mean(asd_shap) - np.mean(td_shap),
            'asd_median_shap': np.median(asd_shap),
            'td_median_shap': np.median(td_shap),
            'asd_iqr': np.percentile(asd_shap, 75) - np.percentile(asd_shap, 25),
            'td_iqr': np.percentile(td_shap, 75) - np.percentile(td_shap, 25)
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_csv = os.path.join(output_dir, 'summary_report.csv')
    summary_df.to_csv(summary_csv, index=False)
    print(f"  サマリーレポートを保存: {summary_csv}")
    
    # テキストレポートも作成
    report_txt = os.path.join(output_dir, 'summary_report.txt')
    with open(report_txt, 'w', encoding='utf-8') as f:
        f.write("詳細SHAP分析 - サマリーレポート\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"分析対象: 上位{len(top_k_features)}特徴量\n")
        f.write(f"総サンプル数: {len(shap_values)}\n")
        f.write(f"ASD: {np.sum(y == 1)}, TD: {np.sum(y == 0)}\n\n")
        
        f.write("特徴量別サマリー:\n")
        f.write("-" * 70 + "\n")
        for _, row in summary_df.iterrows():
            f.write(f"\n[{row['rank']}] {row['feature_name']}\n")
            f.write(f"  平均絶対SHAP値: {row['mean_abs_shap']:.6f}\n")
            f.write(f"  Directional Consistency: {row['directional_consistency']:.4f}\n")
            f.write(f"  ASD平均SHAP: {row['asd_mean_shap']:.6f} (中央値: {row['asd_median_shap']:.6f}, IQR: {row['asd_iqr']:.6f})\n")
            f.write(f"  TD平均SHAP: {row['td_mean_shap']:.6f} (中央値: {row['td_median_shap']:.6f}, IQR: {row['td_iqr']:.6f})\n")
            f.write(f"  平均差: {row['mean_difference']:.6f}\n")
    
    print(f"  テキストレポートを保存: {report_txt}")

if __name__ == "__main__":
    main()

