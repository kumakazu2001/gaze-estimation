#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASD/TD分類スクリプト - バランス最適化版
ASD正解率と全体のバランスを両立させる最適化
"""

import numpy as np
import pandas as pd
import os
import glob
import re
import csv
import sys
"""sqlite3 の実装差異によるシンボル未解決を回避するフォールバック"""
try:
    import sqlite3  # noqa: F401
except Exception:
    import pysqlite3 as sqlite3  # type: ignore
    sys.modules['sqlite3'] = sqlite3
import optuna
from datetime import datetime
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
try:
    from imblearn.ensemble import RUSBoostClassifier
    _HAS_IMBLEARN = True
except Exception:
    _HAS_IMBLEARN = False

# 可視化モジュールのインポート
from visualization import run_shap_analysis_for_models



def extract_label_from_filename(filename):
    """
    ファイル名からASD/TDラベルを抽出
    実際の形式: gaze-feature-数字-数字-数字-数字-数字-数字-文字-数字-フレームレート
    後ろから5つ目の数字: 2=TD, 0=ASD
    """
    # 実際のファイル名形式に合わせたパターン
    pattern = r'gaze-feature-(\d+)-(\d+)-(\d+)-(\d+)-(\d+)-(\d+)-(\w+)-(\d+)-(\d+)\.csv'
    match = re.search(pattern, filename)
    
    if match:
        # 後ろから5つ目の数字（5番目の数字）を取得
        label_digit = int(match.group(5))  # 5番目の数字（後ろから5つ目）
        if label_digit == 2:
            return 'TD'
        elif label_digit == 0:
            return 'ASD'
        else:
            return None
    return None

def load_gaze_features():
    """
    gaze-featureファイルを読み込み、特徴量とラベルを準備
    """
    feature_dir = 'gaze_target_features'
    csv_files = glob.glob(os.path.join(feature_dir, 'gaze-feature-*.csv'))
    
    all_features = []
    labels = []
    file_names = []
    
    # 特徴量列名を定義（sequences_countは除外、新しい特徴量とcatch22を追加）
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
        # per-minute frequencies to keep
        'face_frequency_per_minute', 'down_frequency_per_minute', 'nogaze_frequency_per_minute',
        # speaking の特徴量（旧 turn=1）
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
        # listening の特徴量（旧 turn=2）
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
        # examiner_pause の特徴量（旧 turn=4、turn=3と統合）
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
        # 新しい特徴量
        'face_ratio_speaking_period', 'face_ratio_listening_period', 'face_ratio_examiner_pause_period',
        'face_ratio_delta_speaking_to_listening',
        'latency_speaking_to_listening_mean', 'latency_speaking_to_listening_std', 'latency_speaking_to_listening_min', 'latency_speaking_to_listening_max',
        'latency_listening_to_examiner_pause_mean', 'latency_listening_to_examiner_pause_std', 'latency_listening_to_examiner_pause_min', 'latency_listening_to_examiner_pause_max',
        # 状態間推移頻度特徴量
        'transition_face_to_nogaze_frequency', 'transition_nogaze_to_face_frequency', 'transition_face_to_down_frequency',
        'transition_down_to_face_frequency', 'transition_down_to_nogaze_frequency', 'transition_nogaze_to_down_frequency'
    ]
    
    # catch22特徴量を動的に追加
    # まず1つのファイルを読み込んでcatch22特徴量の列名を取得
    if csv_files:
        try:
            with open(csv_files[0], 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                first_row = next(reader)
                catch22_columns = [col for col in first_row.keys() if col.startswith('catch22_')]
                feature_columns.extend(catch22_columns)
        except Exception as e:
            print(f"警告: catch22特徴量の列名取得に失敗しました: {e}")
    
    for csv_file in csv_files:
        filename = os.path.basename(csv_file)
        label = extract_label_from_filename(filename)
        
        if label is None:
            print(f"警告: {filename} からラベルを抽出できませんでした")
            continue
            
        try:
            # CSVファイルを読み込み
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                row = next(reader)  # 最初の行のみ読み込み
            
            # 特徴量を抽出
            features = []
            for col in feature_columns:
                if col in row:
                    features.append(float(row[col]))
                else:
                    print(f"警告: {col} が見つかりません")
                    features.append(0.0)
            
            all_features.append(features)
            labels.append(label)
            file_names.append(filename)
                
        except Exception as e:
            print(f"エラー: {csv_file} の読み込み中にエラーが発生しました: {str(e)}")
            continue
    
    return np.array(all_features), np.array(labels), file_names

def calculate_balanced_metrics(y_true, y_pred):
    """
    バランスの取れた分類性能を計算
    """
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape[0] >= 2 and cm.shape[1] >= 2:
        # ASD (label=0) の正解率
        asd_correct = cm[0, 0]
        asd_total = cm[0, 0] + cm[0, 1]
        asd_accuracy = asd_correct / asd_total if asd_total > 0 else 0
        
        # TD (label=1) の正解率
        td_correct = cm[1, 1]
        td_total = cm[1, 0] + cm[1, 1]
        td_accuracy = td_correct / td_total if td_total > 0 else 0
        
        # 全体の精度
        overall_accuracy = accuracy_score(y_true, y_pred)
        
        # バランス精度（各クラスの正解率の平均）
        balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
        
        # F1スコア（ASDクラス）
        asd_f1 = f1_score(y_true, y_pred, pos_label=0)
        
        # 適合率と再現率（ASDクラス）
        asd_precision = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
        asd_recall = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        
        # バランススコア（ASD正解率とTD正解率の調和平均）
        if asd_accuracy > 0 and td_accuracy > 0:
            balance_score = 2 * (asd_accuracy * td_accuracy) / (asd_accuracy + td_accuracy)
        else:
            balance_score = 0
        
        return {
            'asd_accuracy': asd_accuracy,
            'td_accuracy': td_accuracy,
            'overall_accuracy': overall_accuracy,
            'balanced_accuracy': balanced_accuracy,
            'balance_score': balance_score,
            'asd_f1': asd_f1,
            'asd_precision': asd_precision,
            'asd_recall': asd_recall,
            'confusion_matrix': cm
        }
    else:
        return {
            'asd_accuracy': 0,
            'td_accuracy': 0,
            'overall_accuracy': 0,
            'balanced_accuracy': 0,
            'balance_score': 0,
            'asd_f1': 0,
            'asd_precision': 0,
            'asd_recall': 0,
            'confusion_matrix': cm
        }

def objective_logistic_regression_balanced(trial, X, y):
    """
    ロジスティック回帰のバランス最適化目標関数
    """
    # ハイパーパラメータの提案
    penalty = trial.suggest_categorical('penalty', ['l1', 'l2', 'elasticnet'])
    C = trial.suggest_float('C', 0.01, 100.0, log=True)
    solver = trial.suggest_categorical('solver', ['liblinear', 'saga', 'lbfgs', 'newton-cg'])
    max_iter = trial.suggest_int('max_iter', 100, 2000)
    
    # penaltyとsolverの組み合わせをチェック
    if penalty == 'l1' and solver not in ['liblinear', 'saga']:
        solver = 'liblinear'
    elif penalty == 'elasticnet' and solver != 'saga':
        solver = 'saga'
    elif penalty == 'l2' and solver == 'liblinear':
        solver = 'lbfgs'
    elif penalty == 'l1' and solver == 'lbfgs':
        solver = 'liblinear'  # lbfgsはl1をサポートしない
    elif penalty == 'l1' and solver == 'newton-cg':
        solver = 'liblinear'  # newton-cgはl1をサポートしない
    
    # パラメータ設定
    params = {
        'penalty': penalty,
        'C': C,
        'solver': solver,
        'max_iter': max_iter,
        'random_state': 42
    }
    
    if penalty == 'elasticnet':
        l1_ratio = trial.suggest_float('l1_ratio', 0.1, 0.9)
        params['l1_ratio'] = l1_ratio
    
    # クロスバリデーション
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    balance_scores = []
    
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # 特徴量の標準化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # モデルの訓練
        try:
            model = LogisticRegression(**params)
            model.fit(X_train_scaled, y_train)
            
            # 予測
            y_pred = model.predict(X_val_scaled)
            
            # バランススコアを計算
            metrics = calculate_balanced_metrics(y_val, y_pred)
            balance_scores.append(metrics['balance_score'])
            
        except Exception as e:
            # エラーの場合は0を返す
            balance_scores.append(0.0)
    
    return np.mean(balance_scores)

def objective_lightgbm_balanced(trial, X, y):
    """
    LightGBMのバランス最適化目標関数
    """
    # ハイパーパラメータの提案
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': trial.suggest_int('num_leaves', 7, 63),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 20),
        'lambda_l1': trial.suggest_float('lambda_l1', 0, 10),
        'lambda_l2': trial.suggest_float('lambda_l2', 0, 10),
        'verbose': -1,
        'random_state': 42
    }
    
    # クロスバリデーション
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    balance_scores = []
    
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # LightGBMデータセット
        train_data = lgb.Dataset(X_train, label=y_train)
        
        # モデルの訓練
        try:
            model = lgb.train(params, train_data, num_boost_round=100, 
                            callbacks=[lgb.log_evaluation(0)])
            
            # 予測
            y_pred_proba = model.predict(X_val)
            y_pred = (y_pred_proba > 0.5).astype(int)
            
            # バランススコアを計算
            metrics = calculate_balanced_metrics(y_val, y_pred)
            balance_scores.append(metrics['balance_score'])
            
        except Exception as e:
            # エラーの場合は0を返す
            balance_scores.append(0.0)
    
    return np.mean(balance_scores)

def objective_random_forest_balanced(trial, X, y):
    """
    ランダムフォレストのバランス最適化目標関数
    """
    # ハイパーパラメータの提案
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
        'random_state': 42
    }
    
    # クロスバリデーション
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    balance_scores = []
    
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # モデルの訓練
        try:
            model = RandomForestClassifier(**params)
            model.fit(X_train, y_train)
            
            # 予測
            y_pred = model.predict(X_val)
            
            # バランススコアを計算
            metrics = calculate_balanced_metrics(y_val, y_pred)
            balance_scores.append(metrics['balance_score'])
            
        except Exception as e:
            # エラーの場合は0を返す
            balance_scores.append(0.0)
    
    return np.mean(balance_scores)

def objective_rusboost_balanced(trial, X, y):
    """
    RUSBoost のバランス最適化目標関数（不均衡データ対応）
    imbalanced-learn が必要。未インストール時はスコア0で返す。
    """
    if not _HAS_IMBLEARN:
        return 0.0
    # ハイパーパラメータの提案
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 1.0, log=True),
        'algorithm': trial.suggest_categorical('algorithm', ['SAMME', 'SAMME.R'])
    }
    max_depth = trial.suggest_int('max_depth', 1, 6)
    base_estimator = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    
    # クロスバリデーション
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    balance_scores = []
    
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        try:
            # imblearn 0.13系では引数名は estimator
            model = RUSBoostClassifier(
                estimator=base_estimator,
                n_estimators=params['n_estimators'],
                learning_rate=params['learning_rate'],
                algorithm=params['algorithm'],
                random_state=42
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            metrics = calculate_balanced_metrics(y_val, y_pred)
            balance_scores.append(metrics['balance_score'])
        except Exception:
            balance_scores.append(0.0)
    return np.mean(balance_scores)

def optimize_balanced_models():
    """
    バランスの取れたモデル最適化
    """
    print("特徴量データを読み込み中...")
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
        print(f"{label}: {count}人")
    
    # ラベルを数値に変換
    label_mapping = {'ASD': 0, 'TD': 1}
    y_numeric = np.array([label_mapping[label] for label in y])
    
    # 最適化結果を保存
    results = {}
    
    # 1. ロジスティック回帰の最適化
    print("\n=== ロジスティック回帰のバランス最適化中 ===")
    study_lr = optuna.create_study(direction='maximize')
    study_lr.optimize(lambda trial: objective_logistic_regression_balanced(trial, X, y_numeric), n_trials=50)
    
    print(f"最良のバランススコア: {study_lr.best_value:.4f}")
    print(f"最良のパラメータ: {study_lr.best_params}")
    results['logistic_regression'] = {
        'best_value': study_lr.best_value,
        'best_params': study_lr.best_params,
        'study': study_lr
    }
    
    # 2. LightGBMの最適化
    print("\n=== LightGBMのバランス最適化中 ===")
    study_lgb = optuna.create_study(direction='maximize')
    study_lgb.optimize(lambda trial: objective_lightgbm_balanced(trial, X, y_numeric), n_trials=50)
    
    print(f"最良のバランススコア: {study_lgb.best_value:.4f}")
    print(f"最良のパラメータ: {study_lgb.best_params}")
    results['lightgbm'] = {
        'best_value': study_lgb.best_value,
        'best_params': study_lgb.best_params,
        'study': study_lgb
    }
    
    # 3. ランダムフォレストの最適化
    print("\n=== ランダムフォレストのバランス最適化中 ===")
    study_rf = optuna.create_study(direction='maximize')
    study_rf.optimize(lambda trial: objective_random_forest_balanced(trial, X, y_numeric), n_trials=50)
    
    print(f"最良のバランススコア: {study_rf.best_value:.4f}")
    print(f"最良のパラメータ: {study_rf.best_params}")
    results['random_forest'] = {
        'best_value': study_rf.best_value,
        'best_params': study_rf.best_params,
        'study': study_rf
    }
    
    # 4. RUSBoost の最適化（imblearn が利用可能な場合）
    if _HAS_IMBLEARN:
        print("\n=== RUSBoostのバランス最適化中（不均衡対応） ===")
        study_rus = optuna.create_study(direction='maximize')
        study_rus.optimize(lambda trial: objective_rusboost_balanced(trial, X, y_numeric), n_trials=50)
        
        print(f"最良のバランススコア: {study_rus.best_value:.4f}")
        print(f"最良のパラメータ: {study_rus.best_params}")
        results['rusboost'] = {
            'best_value': study_rus.best_value,
            'best_params': study_rus.best_params,
            'study': study_rus
        }
    else:
        print("\n注意: imbalanced-learn が見つからないため RUSBoost はスキップしました")
    
    # 最良のモデルを選択
    best_model_name = max(results.keys(), key=lambda k: results[k]['best_value'])
    best_model = results[best_model_name]
    
    print(f"\n=== 最良のモデル: {best_model_name} ===")
    print(f"バランススコア: {best_model['best_value']:.4f}")
    print(f"パラメータ: {best_model['best_params']}")
    
    # 各モデルで最終評価（LOOCV）。混同行列・誤分類一覧を収集
    per_model_final_metrics = {}
    for model_key in ['logistic_regression', 'lightgbm', 'random_forest', 'rusboost']:
        if model_key in results:
            per_model_final_metrics[model_key] = final_evaluation_balanced(
                model_key, results[model_key]['best_params'], X, y_numeric, file_names
            )
    
    # SHAP分析を別ファイルで実行
    print(f"\n=== SHAP分析を実行中 ===")
    try:
        run_shap_analysis_for_models(results, X, y_numeric)
    except Exception as e:
        print(f"SHAP分析でエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
    
    # 結果を保存
    save_balanced_results(results, unique_labels, counts, per_model_final_metrics, best_model_name)
    
    return results


def final_evaluation_balanced(model_name, best_params, X, y, file_names):
    """
    最良のモデルでバランス評価を実行
    """
    print(f"\n=== {model_name} の最終バランス評価 ===")
    
    # Leave-One-Out Cross Validation
    kf = KFold(n_splits=len(X), shuffle=True, random_state=42)
    all_predictions = []
    all_true_labels = []
    all_probabilities = []
    misclassified = []  # (filename, true_label, pred_label, prob)
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        if model_name == 'logistic_regression':
            # 特徴量の標準化
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # penaltyとsolverの組み合わせをチェック
            params = best_params.copy()
            if params['penalty'] == 'l1' and params['solver'] not in ['liblinear', 'saga']:
                params['solver'] = 'liblinear'
            elif params['penalty'] == 'elasticnet' and params['solver'] != 'saga':
                params['solver'] = 'saga'
            elif params['penalty'] == 'l2' and params['solver'] == 'liblinear':
                params['solver'] = 'lbfgs'
            
            # モデルの訓練
            model = LogisticRegression(**params)
            model.fit(X_train_scaled, y_train)
            
            # 予測
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            y_pred = (y_pred_proba > 0.5).astype(int)
            
        elif model_name == 'lightgbm':
            # LightGBMデータセット
            train_data = lgb.Dataset(X_train, label=y_train)
            
            # モデルの訓練
            model = lgb.train(best_params, train_data, num_boost_round=100, 
                            callbacks=[lgb.log_evaluation(0)])
            
            # 予測
            y_pred_proba = model.predict(X_test)
            y_pred = (y_pred_proba > 0.5).astype(int)
            
        elif model_name == 'random_forest':
            # モデルの訓練
            model = RandomForestClassifier(**best_params)
            model.fit(X_train, y_train)
            
            # 予測
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_pred_proba > 0.5).astype(int)
        elif model_name == 'rusboost':
            if not _HAS_IMBLEARN:
                continue
            # base estimator は最適化時の構成に合わせる
            params = best_params.copy()
            max_depth = params.pop('max_depth', 3)
            base_estimator = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
            model = RUSBoostClassifier(
                estimator=base_estimator,
                n_estimators=params.get('n_estimators', 100),
                learning_rate=params.get('learning_rate', 0.1),
                algorithm=params.get('algorithm', 'SAMME.R'),
                random_state=42
            )
            model.fit(X_train, y_train)
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                y_pred = (y_pred_proba > 0.5).astype(int)
            else:
                y_pred = model.predict(X_test)
                y_pred_proba = np.array([0.5] * len(y_pred))
        
        all_predictions.extend(y_pred)
        all_true_labels.extend(y_test)
        all_probabilities.extend(y_pred_proba)

        # 誤分類の記録（テストは1件想定）
        for idx_in_fold, true_label in zip(test_idx, y_test):
            pred_label = y_pred[0] if isinstance(y_pred, np.ndarray) else y_pred
            prob_val = y_pred_proba[0] if isinstance(y_pred_proba, np.ndarray) else y_pred_proba
            if int(pred_label) != int(true_label):
                misclassified.append((file_names[idx_in_fold], int(true_label), int(pred_label), float(prob_val)))
    
    # 最終評価
    metrics = calculate_balanced_metrics(all_true_labels, all_predictions)
    
    print(f"最終評価結果:")
    print(f"  ASD正解率: {metrics['asd_accuracy']:.4f}")
    print(f"  TD正解率: {metrics['td_accuracy']:.4f}")
    print(f"  全体精度: {metrics['overall_accuracy']:.4f}")
    print(f"  バランス精度: {metrics['balanced_accuracy']:.4f}")
    print(f"  バランススコア: {metrics['balance_score']:.4f}")
    print(f"  ASD F1スコア: {metrics['asd_f1']:.4f}")
    print(f"  ASD適合率: {metrics['asd_precision']:.4f}")
    print(f"  ASD再現率: {metrics['asd_recall']:.4f}")
    
    print(f"\n混同行列:")
    cm = metrics['confusion_matrix']
    print(f"        Predicted")
    print(f"        ASD  TD")
    print(f"True ASD {cm[0,0]:3d} {cm[0,1]:3d}")
    print(f"     TD {cm[1,0]:3d} {cm[1,1]:3d}")
    
    # 返却用に誤分類一覧も含める
    metrics_with_details = metrics.copy()
    metrics_with_details['misclassified'] = misclassified
    return metrics_with_details

def save_balanced_results(results, unique_labels, counts, per_model_final_metrics, best_model_name):
    """
    バランス最適化結果を保存
    """
    output_dir = 'balanced_optimization_results'
    os.makedirs(output_dir, exist_ok=True)
    
    # サマリーをテキストファイルに保存
    with open(os.path.join(output_dir, 'balanced_optimization_summary.txt'), 'w', encoding='utf-8') as f:
        f.write("バランス最適化結果 - ASD正解率と全体バランスの両立\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("データセット情報:\n")
        f.write("-" * 20 + "\n")
        for label, count in zip(unique_labels, counts):
            f.write(f"{label}: {count}人\n")
        f.write(f"総ファイル数: {len(unique_labels)}\n\n")
        
        f.write("最適化結果（バランススコア順）:\n")
        f.write("-" * 30 + "\n")
        for model_name, result in results.items():
            f.write(f"\n{model_name.upper()}:\n")
            f.write(f"  バランススコア: {result['best_value']:.4f}\n")
            f.write(f"  最良のパラメータ:\n")
            for param, value in result['best_params'].items():
                f.write(f"    {param}: {value}\n")

        # 各モデルの最終評価（混同行列・誤分類一覧）
        f.write("\n最終評価結果（各モデル・LOOCV）:\n")
        f.write("=" * 35 + "\n")
        for model_name in ['logistic_regression', 'lightgbm', 'random_forest', 'rusboost']:
            if model_name not in per_model_final_metrics:
                continue
            m = per_model_final_metrics[model_name]
            f.write(f"\n[{model_name.upper()}]\n")
            f.write(f"ASD正解率: {m['asd_accuracy']:.4f}\n")
            f.write(f"TD正解率: {m['td_accuracy']:.4f}\n")
            f.write(f"全体精度: {m['overall_accuracy']:.4f}\n")
            f.write(f"バランス精度: {m['balanced_accuracy']:.4f}\n")
            f.write(f"バランススコア: {m['balance_score']:.4f}\n")
            f.write(f"ASD F1スコア: {m['asd_f1']:.4f}\n")
            f.write(f"ASD適合率: {m['asd_precision']:.4f}\n")
            f.write(f"ASD再現率: {m['asd_recall']:.4f}\n")
            
            f.write("混同行列:\n")
            f.write("-" * 15 + "\n")
            cm = m['confusion_matrix']
            f.write("        Predicted\n")
            f.write("        ASD  TD\n")
            f.write(f"True ASD {cm[0,0]:3d} {cm[0,1]:3d}\n")
            f.write(f"     TD {cm[1,0]:3d} {cm[1,1]:3d}\n")

            # 誤分類一覧
            f.write("誤分類ファイル一覧 (filename, true, pred, prob):\n")
            if m.get('misclassified'):
                for fname, t, p, prob in m['misclassified']:
                    t_label = 'ASD' if t == 0 else 'TD'
                    p_label = 'ASD' if p == 0 else 'TD'
                    f.write(f"  {fname}, {t_label}, {p_label}, {prob:.4f}\n")
            else:
                f.write("  なし\n")
        
        f.write(f"\n最良モデル: {best_model_name}\n")
    
    # 結果をCSVに保存
    with open(os.path.join(output_dir, 'balanced_optimization_results.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model_name', 'balance_score', 'best_params'])
        
        for model_name, result in results.items():
            writer.writerow([
                model_name,
                result['best_value'],
                str(result['best_params'])
            ])
    
    print(f"\n結果は {output_dir} フォルダに保存されました")

def main():
    """
    メイン処理
    """
    print("バランス最適化によるASD/TD分類を開始します...")
    
    try:
        results = optimize_balanced_models()
        print(f"\nバランス最適化完了!")
        
    except Exception as e:
        print(f"エラーが発生しました: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
