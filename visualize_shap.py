#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SHAP値可視化スクリプト
保存済みSHAP値CSVから読み込んで可視化を実行
"""

import numpy as np
import pandas as pd
import os
import sys
import json
"""sqlite3 の実装差異によるシンボル未解決を回避するフォールバック"""
try:
    import sqlite3  # noqa: F401
except Exception:
    import pysqlite3 as sqlite3  # type: ignore
    sys.modules['sqlite3'] = sqlite3

# 可視化モジュールのインポート
from visualization import perform_shap_analysis_with_loocv


def load_integrated_features():
    """
    integrated_features.csvを読み込み、特徴量とラベルを準備
    """
    csv_file = 'dataset/integrated_features.csv'
    
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"エラー: {csv_file} が見つかりません")
    
    print(f"{csv_file} を読み込み中...")
    df = pd.read_csv(csv_file)
    
    print(f"読み込まれた行数: {len(df)}")
    print(f"読み込まれた列数: {len(df.columns)}")
    
    # labelカラムの存在確認
    if 'label' not in df.columns:
        raise ValueError("エラー: 'label'カラムが見つかりません")
    
    # 除外する列（ID、ファイル名、ラベル、非数値列など）
    exclude_columns = [
        'id', 'filename', 'file_name', 'label',
        'face_sequences', 'down_sequences', 'nogaze_sequences'
    ]
    
    # 実際に存在する除外列を取得
    actual_exclude = [col for col in exclude_columns if col in df.columns]
    
    # 特徴量列を取得（除外列以外で、数値型の列のみ）
    feature_columns = []
    for col in df.columns:
        if col not in actual_exclude:
            # 数値型の列のみを特徴量として使用
            if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                feature_columns.append(col)
            else:
                print(f"警告: {col} は数値型ではないため除外します")
    
    print(f"特徴量列数: {len(feature_columns)}")
    print(f"除外された列: {actual_exclude}")
    
    # ラベルを取得
    labels = df['label'].values
    
    # 特徴量を取得
    X = df[feature_columns].values
    
    # NaNやInfをチェック
    if np.isnan(X).any() or np.isinf(X).any():
        print("警告: NaN または Inf が検出されました。0で置換します。")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    return X, labels, feature_columns


def load_hyperparameters():
    """
    CSVファイルからハイパーパラメータを読み込む（可視化用、実際には使用しない）
    
    Returns:
    --------
    dict: モデル名をキーとするパラメータ辞書
    """
    hyperparams_file = 'integrated_features_optimization_results/hyperparameters.csv'
    
    if not os.path.exists(hyperparams_file):
        raise FileNotFoundError(f"エラー: {hyperparams_file} が見つかりません。先にoptimize_hyperparameters.pyを実行してください。")
    
    print(f"{hyperparams_file} を読み込み中...")
    df = pd.read_csv(hyperparams_file)
    
    hyperparameters = {}
    for _, row in df.iterrows():
        model_name = row['model_name']
        params_json = row['best_params_json']
        # JSON文字列を辞書に変換
        params = json.loads(params_json)
        hyperparameters[model_name] = params
    
    return hyperparameters


def load_feature_names():
    """
    特徴量名リストを読み込む
    
    Returns:
    --------
    list: 特徴量名のリスト
    """
    feature_names_file = 'integrated_features_optimization_results/feature_names.txt'
    
    if not os.path.exists(feature_names_file):
        raise FileNotFoundError(f"エラー: {feature_names_file} が見つかりません。先にoptimize_hyperparameters.pyを実行してください。")
    
    print(f"{feature_names_file} を読み込み中...")
    feature_names = []
    with open(feature_names_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines:
            # 形式: "   1. feature_name" から特徴量名を抽出
            if '.' in line and not line.startswith('='):
                parts = line.strip().split('.', 1)
                if len(parts) == 2:
                    feature_name = parts[1].strip()
                    if feature_name:
                        feature_names.append(feature_name)
    
    print(f"読み込まれた特徴量数: {len(feature_names)}")
    return feature_names


def main():
    """
    メイン処理
    """
    print("SHAP値可視化を開始します...")
    
    try:
        # データを読み込み（特徴量値の可視化用）
        print("\n=== データ読み込み ===")
        X, y, feature_columns = load_integrated_features()
        
        # ラベルを数値に変換
        label_mapping = {'ASD': 1, 'TD': 0}
        y_numeric = np.array([label_mapping[label] for label in y])
        
        # 特徴量名を読み込み
        feature_names_from_file = load_feature_names()
        if feature_names_from_file != feature_columns:
            print("警告: 特徴量名が一致しません。ファイルから読み込んだ特徴量名を使用します。")
            feature_names = feature_names_from_file
        else:
            feature_names = feature_columns
        
        # ハイパーパラメータを読み込み（後方互換性のため、実際には使用しない）
        hyperparameters = load_hyperparameters()
        
        # SHAP値可視化を実行（LightGBMとRandomForestのみ）
        print("\n=== SHAP値可視化実行 ===")
        for model_key in ['lightgbm', 'random_forest']:
            if model_key in hyperparameters:
                print(f"\n{model_key}のSHAP値可視化を実行中...")
                # パラメータは使用しないが、後方互換性のため渡す
                perform_shap_analysis_with_loocv(
                    model_key,
                    hyperparameters[model_key],  # 使用しないが、関数のシグネチャのため必要
                    X,
                    y_numeric,
                    feature_names,
                    num_boost_round=None  # CSVから読み込むため不要
                )
        
        print(f"\nSHAP値可視化が完了しました!")
        print("結果は integrated_features_optimization_results/shap_analysis_*/ フォルダに保存されました")
        
    except Exception as e:
        print(f"エラーが発生しました: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

