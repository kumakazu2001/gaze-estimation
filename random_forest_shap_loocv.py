#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RandomForestの最適化パラメータでLOOCVを使用してSHAP分析を実行するスクリプト
"""

import numpy as np
import pandas as pd
import os
import glob
import re
import csv
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

# 可視化モジュールのインポート
from visualization import perform_shap_analysis
from classify_asd_td_balanced_optimization import load_gaze_features

try:
    import shap
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False
    print("警告: SHAPがインストールされていません。pip install shapでインストールしてください。")
    import sys
    sys.exit(1)


def run_shap_loocv_random_forest():
    """
    RandomForestの最適化パラメータでLOOCVを使用してSHAP分析を実行
    """
    if not _HAS_SHAP:
        print("SHAPが利用できないため、SHAP分析をスキップします。")
        return
    
    print("=" * 80)
    print("RandomForest LOOCV SHAP分析")
    print("=" * 80)
    
    # データを読み込み
    print("\n特徴量データを読み込み中...")
    X, y, file_names = load_gaze_features()
    
    if len(X) == 0:
        print("エラー: 特徴量データが見つかりませんでした")
        return
    
    print(f"読み込まれたファイル数: {len(X)}")
    print(f"特徴量数: {X.shape[1]}")
    
    # ラベルの分布を確認
    unique_labels, counts = np.unique(y, return_counts=True)
    print("\nデータセット内のラベル分布:")
    for label, count in zip(unique_labels, counts):
        print(f"  {label}: {count}人")
    
    # ラベルを数値に変換
    label_mapping = {'ASD': 0, 'TD': 1}
    y_numeric = np.array([label_mapping[label] for label in y])
    
    # RandomForestの最適化パラメータ（balanced_optimization_results.csvから）
    best_params = {
        'n_estimators': 320,
        'max_depth': 3,
        'min_samples_split': 11,
        'min_samples_leaf': 10,
        'max_features': 'sqrt',
        'bootstrap': False,
        'random_state': 42
    }
    
    print(f"\nRandomForestパラメータ: {best_params}")
    
    # 特徴量名を取得（load_gaze_featuresと同じ方法）
    feature_columns = [
        'face_ratio', 'down_ratio', 'nogaze_ratio',
        'avg_face_duration_ratio',
        'std_face_duration_ratio', 'max_face_duration_ratio', 'min_face_duration_ratio',
        'median_face_duration_ratio',
        'avg_down_duration_ratio',
        'std_down_duration_ratio', 'max_down_duration_ratio', 'min_down_duration_ratio',
        'median_down_duration_ratio',
        'avg_nogaze_duration_ratio',
        'std_nogaze_duration_ratio', 'max_nogaze_duration_ratio', 'min_nogaze_duration_ratio',
        'median_nogaze_duration_ratio',
        'face_frequency_per_minute', 'down_frequency_per_minute', 'nogaze_frequency_per_minute',
        'speaking_frames_ratio', 'speaking_face_ratio', 'speaking_down_ratio', 'speaking_nogaze_ratio',
        'speaking_avg_face_duration_ratio',
        'speaking_std_face_duration_ratio', 'speaking_max_face_duration_ratio', 
        'speaking_min_face_duration_ratio', 'speaking_median_face_duration_ratio',
        'speaking_avg_down_duration_ratio',
        'speaking_std_down_duration_ratio', 'speaking_max_down_duration_ratio',
        'speaking_min_down_duration_ratio', 'speaking_median_down_duration_ratio',
        'speaking_avg_nogaze_duration_ratio',
        'speaking_std_nogaze_duration_ratio', 'speaking_max_nogaze_duration_ratio',
        'speaking_min_nogaze_duration_ratio', 'speaking_median_nogaze_duration_ratio',
        'listening_frames_ratio', 'listening_face_ratio', 'listening_down_ratio', 'listening_nogaze_ratio',
        'listening_avg_face_duration_ratio',
        'listening_std_face_duration_ratio', 'listening_max_face_duration_ratio', 
        'listening_min_face_duration_ratio', 'listening_median_face_duration_ratio',
        'listening_avg_down_duration_ratio',
        'listening_std_down_duration_ratio', 'listening_max_down_duration_ratio',
        'listening_min_down_duration_ratio', 'listening_median_down_duration_ratio',
        'listening_avg_nogaze_duration_ratio',
        'listening_std_nogaze_duration_ratio', 'listening_max_nogaze_duration_ratio',
        'listening_min_nogaze_duration_ratio', 'listening_median_nogaze_duration_ratio',
        'examiner_pause_frames_ratio', 'examiner_pause_face_ratio', 'examiner_pause_down_ratio', 'examiner_pause_nogaze_ratio',
        'examiner_pause_avg_face_duration_ratio',
        'examiner_pause_std_face_duration_ratio', 'examiner_pause_max_face_duration_ratio', 
        'examiner_pause_min_face_duration_ratio', 'examiner_pause_median_face_duration_ratio',
        'examiner_pause_avg_down_duration_ratio',
        'examiner_pause_std_down_duration_ratio', 'examiner_pause_max_down_duration_ratio',
        'examiner_pause_min_down_duration_ratio', 'examiner_pause_median_down_duration_ratio',
        'examiner_pause_avg_nogaze_duration_ratio',
        'examiner_pause_std_nogaze_duration_ratio', 'examiner_pause_max_nogaze_duration_ratio',
        'examiner_pause_min_nogaze_duration_ratio', 'examiner_pause_median_nogaze_duration_ratio',
        'face_ratio_speaking_period', 'face_ratio_listening_period', 'face_ratio_examiner_pause_period',
        'face_ratio_delta_speaking_to_listening',
        'latency_speaking_to_listening_mean', 'latency_speaking_to_listening_std', 'latency_speaking_to_listening_min', 'latency_speaking_to_listening_max',
        'latency_listening_to_examiner_pause_mean', 'latency_listening_to_examiner_pause_std', 'latency_listening_to_examiner_pause_min', 'latency_listening_to_examiner_pause_max',
        'transition_face_to_nogaze_frequency', 'transition_nogaze_to_face_frequency', 'transition_face_to_down_frequency',
        'transition_down_to_face_frequency', 'transition_down_to_nogaze_frequency', 'transition_nogaze_to_down_frequency'
    ]
    
    # catch22特徴量を動的に追加
    feature_dir = 'gaze_target_features'
    csv_files = glob.glob(os.path.join(feature_dir, 'gaze-feature-*.csv'))
    if csv_files:
        try:
            with open(csv_files[0], 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                first_row = next(reader)
                catch22_columns = [col for col in first_row.keys() if col.startswith('catch22_')]
                feature_columns.extend(catch22_columns)
        except Exception as e:
            print(f"警告: catch22特徴量の列名取得に失敗しました: {e}")
    
    feature_names = feature_columns[:X.shape[1]]  # 実際の特徴量数に合わせる
    
    # 全データでモデルを訓練（SHAP分析用）
    print("\n全データでRandomForestモデルを訓練中...")
    model = RandomForestClassifier(**best_params)
    model.fit(X, y_numeric)
    print("モデルの訓練が完了しました")
    
    # LOOCVでテストデータを収集（SHAP分析用）
    print("\n" + "=" * 80)
    print("LOOCVでテストデータを収集中...")
    print("=" * 80)
    
    kf = KFold(n_splits=len(X), shuffle=True, random_state=42)
    all_X_test = []
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_test = X[test_idx]
        all_X_test.append(X_test)
        if (fold + 1) % 10 == 0 or fold == 0:
            print(f"  Fold {fold + 1}/{len(X)} 処理完了")
    
    # すべてのテストデータを結合
    combined_X_test = np.vstack(all_X_test)
    print(f"\n結合後のテストデータ形状: {combined_X_test.shape}")
    
    # SHAP分析を実行
    print("\n" + "=" * 80)
    print("SHAP分析を実行中...")
    print("=" * 80)
    
    output_dir = 'balanced_optimization_results'
    os.makedirs(output_dir, exist_ok=True)
    
    importance_df = perform_shap_analysis(
        model, 
        X,  # 訓練データとして全データを使用
        combined_X_test,  # テストデータとしてLOOCVの全テストデータを使用
        feature_names, 
        'random_forest_loocv', 
        output_dir
    )
    
    if importance_df is not None:
        print("\n" + "=" * 80)
        print("SHAP分析が完了しました！")
        print("=" * 80)
        print(f"結果は {output_dir}/shap_analysis_random_forest_loocv/ フォルダに保存されました")
        print(f"  - shap_summary_plot.png")
        print(f"  - shap_feature_importance.png")
        print(f"  - shap_contribution_direction.png")
        print(f"  - shap_feature_importance.csv")
    else:
        print("\nエラー: SHAP分析の実行に失敗しました")


def main():
    """
    メイン処理
    """
    try:
        run_shap_loocv_random_forest()
    except Exception as e:
        print(f"エラーが発生しました: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

