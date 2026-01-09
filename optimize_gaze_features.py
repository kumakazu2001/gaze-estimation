#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gaze特徴量によるASD/TD分類の最適化スクリプト
共通モジュールを使用してOptuna最適化とSHAP分析を実行
"""

import numpy as np
import pandas as pd
import os
import sys
"""sqlite3 の実装差異によるシンボル未解決を回避するフォールバック"""
try:
    import sqlite3  # noqa: F401
except Exception:
    import pysqlite3 as sqlite3  # type: ignore
    sys.modules['sqlite3'] = sqlite3

from common_optimization import optimize_model_with_optuna, evaluate_model_loocv, evaluate_model_loocv_overfit
from common_shap import calculate_and_save_shap_values, generate_shap_plots
from common_utils import save_hyperparameters, save_feature_names, clean_data, save_loocv_evaluation_results


def load_gaze_features():
    """
    all_gaze_features_summary.csvを読み込み、特徴量とラベルを準備
    ラベルはASD=1/TD=0に統一（元データはASD=0/TD=1なので変換）
    
    Returns:
    --------
    X : array-like
        特徴量データ
    y : array-like
        ラベル（ASD=1, TD=0）
    feature_names : list
        特徴量名のリスト
    file_names : list
        ファイル名のリスト
    """
    csv_file = 'gaze_target_features/all_gaze_features_summary.csv'
    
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
        'file_name', 'filename', 'label',
        'framerate', 'video_duration_minutes',
        'face_count', 'down_count', 'nogaze_count',
        'face_sequences_count', 'down_sequences_count', 'nogaze_sequences_count',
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
    
    # ラベルを取得してASD=1/TD=0にマッピング
    labels_original = df['label'].values
    
    # ラベルマッピング: 元データを直接ASD=1/TD=0に変換
    label_mapping = {'ASD': 1, 'TD': 0}
    if labels_original.dtype == object or isinstance(labels_original[0], str):
        # 文字列の場合: 'ASD' → 1, 'TD' → 0
        labels_numeric = np.array([label_mapping[label] for label in labels_original])
    else:
        # 数値の場合: そのまま使用（既にASD=1/TD=0として扱う）
        labels_numeric = labels_original.astype(int)
    
    # 特徴量を取得
    X = df[feature_columns].values
    
    # データクリーンアップ
    X = clean_data(X)
    
    # ラベルの分布を確認
    unique_labels, counts = np.unique(labels_numeric, return_counts=True)
    print("\nデータセット内のラベル分布:")
    for label_val, count in zip(unique_labels, counts):
        label_name = 'ASD' if label_val == 1 else 'TD'
        print(f"{label_name}: {count}人")
    
    # ファイル名を取得
    if 'file_name' in df.columns:
        file_names = df['file_name'].values.tolist()
    elif 'filename' in df.columns:
        file_names = df['filename'].values.tolist()
    else:
        file_names = [f"sample_{i+1}" for i in range(len(df))]
    
    return X, labels_numeric, feature_columns, file_names


def optimize_models():
    """
    共通モジュールを使用して最適化とSHAP分析を実行
    """
    output_dir = 'gaze_optimization_results'
    os.makedirs(output_dir, exist_ok=True)
    
    # データ読み込み
    print("=" * 70)
    print("Gaze特徴量データを読み込み中...")
    print("=" * 70)
    X, y, feature_names, file_names = load_gaze_features()
    
    print(f"\n読み込まれたサンプル数: {len(X)}")
    print(f"特徴量数: {X.shape[1]}")
    
    # 最適化結果を保存
    results = {}
    
    # LightGBMの最適化
    result_lgb = optimize_model_with_optuna('lightgbm', X, y, n_trials=50)
    if result_lgb:
        results['lightgbm'] = result_lgb
    
    # RandomForestの最適化
    result_rf = optimize_model_with_optuna('random_forest', X, y, n_trials=50)
    if result_rf:
        results['random_forest'] = result_rf
    
    # 最良のモデルを選択
    if len(results) > 0:
        best_model_name = max(results.keys(), key=lambda k: results[k]['best_value'])
        print(f"\n===== 最良のモデル: {best_model_name} =====")
        best_values = results[best_model_name].get('best_values', [0.0, 0.0])
        print(f"H: {best_values[0]:.4f}, ASD再現率: {best_values[1]:.4f}")
    
    # feature_namesをresultsに追加
    results['feature_names'] = feature_names
    
    # パラメータを保存
    save_hyperparameters(results, output_dir)
    save_feature_names(feature_names, output_dir)
    
    # LOOCV評価を実行（最適化後の最終評価）
    print(f"\n=== LOOCV評価を実行中 ===")
    evaluation_results = {}
    for model_key in ['lightgbm', 'random_forest']:
        if model_key not in results:
            continue
        
        eval_result = evaluate_model_loocv(
            model_key,
            results[model_key]['best_params'],
            results[model_key]['threshold'],
            X,
            y,
            file_names
        )
        evaluation_results[model_key] = eval_result
        results[model_key]['loocv_evaluation'] = eval_result
    
    # LOOCV評価結果をテキストファイルに保存
    save_loocv_evaluation_results(evaluation_results, output_dir)
    
    # オーバーフィッティング版のLOOCV評価を実行
    print(f"\n=== オーバーフィッティング版LOOCV評価を実行中 ===")
    evaluation_results_overfit = {}
    for model_key in ['lightgbm', 'random_forest']:
        if model_key not in results:
            continue
        
        eval_result_overfit = evaluate_model_loocv_overfit(
            model_key,
            results[model_key]['best_params'],
            results[model_key]['threshold'],
            X,
            y,
            file_names
        )
        evaluation_results_overfit[model_key] = eval_result_overfit
        results[model_key]['loocv_evaluation_overfit'] = eval_result_overfit
    
    # オーバーフィッティング版のLOOCV評価結果をテキストファイルに保存
    for model_key in evaluation_results_overfit.keys():
        eval_result = evaluation_results_overfit[model_key]
        model_result_file = os.path.join(output_dir, f'{model_key}_loocv_evaluation_overfit.txt')
        with open(model_result_file, 'w', encoding='utf-8') as f:
            f.write(f"{model_key.upper()} - オーバーフィッティング版LOOCV評価結果\n")
            f.write("（注意: テストデータも含めて全データで学習したモデルを使用）\n")
            f.write("=" * 70 + "\n\n")
            
            # 精度
            f.write("精度指標:\n")
            f.write("-" * 30 + "\n")
            f.write(f"全体精度 (Accuracy): {eval_result['overall_accuracy']:.4f} ({eval_result['overall_accuracy']*100:.2f}%)\n")
            f.write(f"ASD正解率 (Sensitivity): {eval_result['asd_accuracy']:.4f} ({eval_result['asd_accuracy']*100:.2f}%)\n")
            f.write(f"TD正解率 (Specificity): {eval_result['td_accuracy']:.4f} ({eval_result['td_accuracy']*100:.2f}%)\n")
            f.write(f"バランス精度 (Balanced Accuracy): {eval_result['balanced_accuracy']:.4f} ({eval_result['balanced_accuracy']*100:.2f}%)\n")
            f.write(f"調和平均 (Harmonic Mean): {eval_result['harmonic_mean']:.4f} ({eval_result['harmonic_mean']*100:.2f}%)\n")
            f.write("\n")
            
            # F値
            f.write("F値:\n")
            f.write("-" * 30 + "\n")
            f.write(f"ASD F1スコア: {eval_result['asd_f1']:.4f} ({eval_result['asd_f1']*100:.2f}%)\n")
            f.write(f"ASD適合率 (Precision): {eval_result['asd_precision']:.4f} ({eval_result['asd_precision']*100:.2f}%)\n")
            f.write(f"ASD再現率 (Recall): {eval_result['asd_recall']:.4f} ({eval_result['asd_recall']*100:.2f}%)\n")
            f.write("\n")
            
            # 混同行列
            f.write("混同行列:\n")
            f.write("-" * 30 + "\n")
            cm = eval_result['confusion_matrix']
            if cm.size == 1:
                f.write("混同行列が1要素のみです（予測が全て同じクラス）\n")
            else:
                tn, fp, fn, tp = cm.ravel()
                f.write("              予測\n")
                f.write("         TD    ASD\n")
                f.write(f"実際 TD {tn:3d}   {fp:3d}\n")
                f.write(f"     ASD {fn:3d}   {tp:3d}\n")
                f.write("\n")
                f.write("混同行列の詳細:\n")
                f.write(f"真陽性 (TP - ASDをASDと予測): {tp}\n")
                f.write(f"偽陰性 (FN - ASDをTDと予測): {fn}\n")
                f.write(f"偽陽性 (FP - TDをASDと予測): {fp}\n")
                f.write(f"真陰性 (TN - TDをTDと予測): {tn}\n")
                f.write(f"\nASD実際数: {tp + fn}\n")
                f.write(f"TD実際数: {fp + tn}\n")
                f.write(f"ASD予測数: {tp + fp}\n")
                f.write(f"TD予測数: {fn + tn}\n")
            f.write("\n")
            
            # 誤分類ファイル
            f.write("誤分類ファイル一覧:\n")
            f.write("-" * 30 + "\n")
            if eval_result.get('misclassified'):
                f.write(f"誤分類数: {len(eval_result['misclassified'])}\n\n")
                f.write("ファイル名, 実際のラベル, 予測ラベル, 予測確率\n")
                for fname, t, p, prob in eval_result['misclassified']:
                    t_label = 'ASD' if t == 1 else 'TD'
                    p_label = 'ASD' if p == 1 else 'TD'
                    f.write(f"{fname}, {t_label}, {p_label}, {prob:.4f}\n")
            else:
                f.write("誤分類なし（完璧な分類）\n")
        
        print(f"{model_key}のオーバーフィッティング版LOOCV評価結果を保存しました: {model_result_file}")
    
    # SHAP分析を実行（LightGBMとRandomForestのみ）
    print(f"\n=== SHAP値計算と可視化を実行中 ===")
    for model_key in ['lightgbm', 'random_forest']:
        if model_key not in results:
            continue
        
        print(f"\n{model_key}のSHAP値を計算中...")
        try:
            shap_values_dir = calculate_and_save_shap_values(
                model_key,
                results[model_key]['best_params'],
                X,
                y,
                feature_names,
                output_dir,
                cv_folds=None  # 常にLOOCVを使用
            )
            
            if shap_values_dir:
                # SHAP可視化を実行
                generate_shap_plots(shap_values_dir, X, feature_names, model_key, output_dir)
        except Exception as e:
            print(f"{model_key}のSHAP分析でエラーが発生しました: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n結果は {output_dir} フォルダに保存されました")
    return results


def main():
    """
    メイン処理
    """
    print("Gaze特徴量によるASD/TD分類の最適化を開始します...")
    
    try:
        results = optimize_models()
        print(f"\n最適化完了!")
        
    except Exception as e:
        print(f"エラーが発生しました: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

