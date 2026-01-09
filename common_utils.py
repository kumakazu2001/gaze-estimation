#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共通ユーティリティモジュール
パラメータ保存などの共通処理
"""

import os
import json
import csv
import numpy as np
import pandas as pd


def save_hyperparameters(results, output_dir):
    """
    最適化されたパラメータをCSVファイルに保存
    
    Parameters:
    -----------
    results : dict
        最適化結果の辞書（各モデルの'best_params', 'threshold', 'best_value', 'best_values'を含む）
    output_dir : str
        出力ディレクトリ
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # ハイパーパラメータをCSVに保存
    hyperparams_file = os.path.join(output_dir, 'hyperparameters.csv')
    with open(hyperparams_file, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model_name', 'harmonic_mean', 'asd_recall', 'threshold', 'best_params_json'])
        
        for model_name, result in results.items():
            if model_name == 'feature_names':
                continue
            # パラメータをJSON文字列として保存
            params_json = json.dumps(result['best_params'], ensure_ascii=False)
            best_values = result.get('best_values', [0.0, 0.0])
            writer.writerow([
                model_name,
                best_values[0] if len(best_values) > 0 else 0.0,  # H
                best_values[1] if len(best_values) > 1 else 0.0,  # ASD再現率
                result.get('threshold', 0.5),
                params_json
            ])
    
    print(f"ハイパーパラメータを保存しました: {hyperparams_file}")


def save_feature_names(feature_names, output_dir):
    """
    特徴量名リストをテキストファイルに保存
    
    Parameters:
    -----------
    feature_names : list
        特徴量名のリスト
    output_dir : str
        出力ディレクトリ
    """
    os.makedirs(output_dir, exist_ok=True)
    
    feature_names_file = os.path.join(output_dir, 'feature_names.txt')
    with open(feature_names_file, 'w', encoding='utf-8') as f:
        f.write("使用された特徴量リスト\n")
        f.write("=" * 50 + "\n\n")
        for i, feat_name in enumerate(feature_names, 1):
            f.write(f"{i:4d}. {feat_name}\n")
    
    print(f"特徴量リストを保存しました: {feature_names_file}")


def clean_data(X):
    """
    データのNaNやInfをチェックして処理
    
    Parameters:
    -----------
    X : array-like
        特徴量データ
    
    Returns:
    --------
    array-like
        クリーンアップされたデータ
    """
    X_clean = np.asarray(X)
    
    if np.isnan(X_clean).any() or np.isinf(X_clean).any():
        print("警告: NaN または Inf が検出されました。0で置換します。")
        X_clean = np.nan_to_num(X_clean, nan=0.0, posinf=0.0, neginf=0.0)
    
    return X_clean


def save_loocv_evaluation_results(evaluation_results, output_dir, model_name=None):
    """
    LOOCV評価結果をテキストファイルに保存
    
    Parameters:
    -----------
    evaluation_results : dict
        評価結果の辞書（各モデルの評価結果を含む）
    output_dir : str
        出力ディレクトリ
    model_name : str or None
        特定のモデル名を指定した場合、そのモデルのみ保存。Noneの場合は全モデルを保存
    """
    os.makedirs(output_dir, exist_ok=True)
    
    models_to_save = [model_name] if model_name else evaluation_results.keys()
    
    for model_key in models_to_save:
        if model_key not in evaluation_results:
            continue
        
        eval_result = evaluation_results[model_key]
        
        # 個別のモデル結果ファイル
        model_result_file = os.path.join(output_dir, f'{model_key}_loocv_evaluation.txt')
        
        with open(model_result_file, 'w', encoding='utf-8') as f:
            f.write(f"{model_key.upper()} - LOOCV評価結果\n")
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
        
        print(f"{model_key}のLOOCV評価結果を保存しました: {model_result_file}")
    
    # 全モデルのサマリーファイル
    summary_file = os.path.join(output_dir, 'loocv_evaluation_summary.txt')
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("LOOCV評価結果サマリー\n")
        f.write("=" * 70 + "\n\n")
        
        for model_key in models_to_save:
            if model_key not in evaluation_results:
                continue
            
            eval_result = evaluation_results[model_key]
            f.write(f"[{model_key.upper()}]\n")
            f.write(f"全体精度: {eval_result['overall_accuracy']:.4f}\n")
            f.write(f"ASD F1スコア: {eval_result['asd_f1']:.4f}\n")
            f.write(f"調和平均: {eval_result['harmonic_mean']:.4f}\n")
            
            cm = eval_result['confusion_matrix']
            if cm.size == 1:
                f.write("混同行列: 1要素のみ\n")
            else:
                tn, fp, fn, tp = cm.ravel()
                f.write(f"混同行列: TP={tp}, FN={fn}, FP={fp}, TN={tn}\n")
            
            misclassified_count = len(eval_result.get('misclassified', []))
            f.write(f"誤分類数: {misclassified_count}\n")
            f.write("\n")
    
    print(f"LOOCV評価結果サマリーを保存しました: {summary_file}")

