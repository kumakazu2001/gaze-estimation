#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共通最適化モジュール
Optunaを使用した多目的最適化（調和平均とASD再現率）の共通実装
"""

import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import optuna


def calculate_harmonic_mean_and_recall(y_true, prob, tp, fp, tn, fn):
    """
    調和平均とASD再現率を計算（2目的最適化用）
    
    Parameters:
    -----------
    y_true : array-like
        真のラベル（ASD=1, TD=0）
    prob : array-like
        予測確率（ASD=1の確率）
    tp : int
        真陽性（ASDをASDと予測）
    fp : int
        偽陽性（TDをASDと予測）
    tn : int
        真陰性（TDをTDと予測）
    fn : int
        偽陰性（ASDをTDと予測）
    
    Returns:
    --------
    tuple of (float, float)
        (調和平均H, ASD再現率) の2つの目的値
    """
    # ASD再現率（感度）
    asd_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    # TD正解率（特異度）
    td_accuracy = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    # 調和平均
    H = 2 * asd_recall * td_accuracy / (asd_recall + td_accuracy) if (asd_recall + td_accuracy) > 0 else 0.0
    
    return (H, asd_recall)


def objective_lightgbm_multi_objective(trial, X, y):
    """
    LightGBMの多目的最適化目標関数（調和平均とASD再現率の2目的）
    
    Parameters:
    -----------
    trial : optuna.Trial
        Optunaのトライアルオブジェクト
    X : array-like
        特徴量データ
    y : array-like
        ラベル（ASD=1, TD=0）
    
    Returns:
    --------
    tuple of (float, float)
        (調和平均H, ASD再現率) の2つの目的値（最大化）
    """
    param = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": trial.suggest_categorical("boosting_type", ["gbdt", "dart"]),
        "learning_rate": trial.suggest_loguniform("learning_rate", 1e-3, 0.1),
        "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 10, 100),
        "lambda_l1": trial.suggest_uniform("lambda_l1", 0, 10),
        "lambda_l2": trial.suggest_uniform("lambda_l2", 0, 10),
        "feature_fraction": trial.suggest_uniform("feature_fraction", 0.6, 1.0),
        "bagging_fraction": trial.suggest_uniform("bagging_fraction", 0.6, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "verbosity": -1,
        "random_state": 42,
    }

    # しきい値は trial 固有値として 1 回だけサンプリング
    threshold = trial.suggest_uniform("threshold", 0.30, 0.70)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    H_list = []
    asd_rec_list = []

    for tr_idx, va_idx in kf.split(X, y):
        try:
            model = lgb.LGBMClassifier(**param)
            model.fit(X[tr_idx], y[tr_idx])
            prob = model.predict_proba(X[va_idx])[:, 1]
            pred = (prob >= threshold).astype(int)

            # 混同行列を計算
            cm = confusion_matrix(y[va_idx], pred)
            if cm.size == 1:
                if len(np.unique(pred)) == 1:
                    if pred[0] == 0:
                        tn = cm[0, 0]
                        fp = fn = tp = 0
                    else:
                        tp = cm[0, 0]
                        tn = fp = fn = 0
                else:
                    tn = fp = fn = tp = 0
            else:
                tn, fp, fn, tp = cm.ravel()
            
            # 2目的スコアを計算
            H, asd_rec = calculate_harmonic_mean_and_recall(y[va_idx], prob, tp, fp, tn, fn)
            H_list.append(H)
            asd_rec_list.append(asd_rec)
        except Exception:
            H_list.append(0.0)
            asd_rec_list.append(0.0)

    # 2つの目的値を返す（すべて最大化）
    return np.mean(H_list), np.mean(asd_rec_list)


def objective_random_forest_multi_objective(trial, X, y):
    """
    ランダムフォレストの多目的最適化目標関数（調和平均とASD再現率の2目的）
    
    Parameters:
    -----------
    trial : optuna.Trial
        Optunaのトライアルオブジェクト
    X : array-like
        特徴量データ
    y : array-like
        ラベル（ASD=1, TD=0）
    
    Returns:
    --------
    tuple of (float, float)
        (調和平均H, ASD再現率) の2つの目的値（最大化）
    """
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
        'random_state': 42
    }
    
    # しきい値
    threshold = trial.suggest_uniform("threshold", 0.30, 0.70)
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    H_list = []
    asd_rec_list = []
    
    for tr_idx, va_idx in kf.split(X, y):
        try:
            model = RandomForestClassifier(**params)
            model.fit(X[tr_idx], y[tr_idx])
            prob = model.predict_proba(X[va_idx])[:, 1]
            pred = (prob >= threshold).astype(int)
            
            # 混同行列を計算
            cm = confusion_matrix(y[va_idx], pred)
            if cm.size == 1:
                if len(np.unique(pred)) == 1:
                    if pred[0] == 0:
                        tn = cm[0, 0]
                        fp = fn = tp = 0
                    else:
                        tp = cm[0, 0]
                        tn = fp = fn = 0
                else:
                    tn = fp = fn = tp = 0
            else:
                tn, fp, fn, tp = cm.ravel()
            
            # 2目的スコアを計算
            H, asd_rec = calculate_harmonic_mean_and_recall(y[va_idx], prob, tp, fp, tn, fn)
            H_list.append(H)
            asd_rec_list.append(asd_rec)
        except Exception:
            H_list.append(0.0)
            asd_rec_list.append(0.0)
    
    # 2つの目的値を返す（すべて最大化）
    return np.mean(H_list), np.mean(asd_rec_list)


def select_best_from_pareto_front(study, model_name):
    """
    パレート前線から最適なトライアルを選択
    H（調和平均）を優先しつつ、ASD再現率も考慮する
    
    Parameters:
    -----------
    study : optuna.Study
        OptunaのStudyオブジェクト
    model_name : str
        モデル名（ログ出力用）
    
    Returns:
    --------
    optuna.Trial or None
        最適なトライアル、見つからない場合はNone
    """
    pareto_trials = study.best_trials
    
    if len(pareto_trials) == 0:
        return None
    
    # Hを優先しつつ、ASD再現率も考慮するスコアでソート
    # スコア = H * 0.7 + asd_recall * 0.3
    scored_trials = []
    for trial in pareto_trials:
        values = trial.values
        if len(values) >= 2:
            H, asd_rec = values[0], values[1]
            score = 0.7 * H + 0.3 * asd_rec
            scored_trials.append((score, trial))
    
    if len(scored_trials) == 0:
        return pareto_trials[0]
    
    # スコアが高い順にソート
    scored_trials.sort(key=lambda x: x[0], reverse=True)
    best_trial = scored_trials[0][1]
    
    return best_trial


def optimize_model_with_optuna(model_name, X, y, n_trials=50, timeout=None):
    """
    Optunaを使用してモデルを最適化（多目的最適化: NSGA-II）
    
    Parameters:
    -----------
    model_name : str
        モデル名（'lightgbm' または 'random_forest'）
    X : array-like
        特徴量データ
    y : array-like
        ラベル（ASD=1, TD=0）
    n_trials : int
        最適化トライアル数（デフォルト: 50）
    timeout : float or None
        タイムアウト時間（秒）、Noneの場合はタイムアウトなし
    
    Returns:
    --------
    dict
        最適化結果を含む辞書:
        - 'best_params': 最適なパラメータ（thresholdを含む）
        - 'threshold': 最適なしきい値
        - 'best_value': Hの値（主要指標）
        - 'best_values': (H, asd_recall) のタプル
    """
    print(f"\n===== {model_name.upper()} の多目的最適化中（NSGA-II） =====")
    
    # 目的関数を選択
    if model_name == 'lightgbm':
        objective_func = lambda trial: objective_lightgbm_multi_objective(trial, X, y)
    elif model_name == 'random_forest':
        objective_func = lambda trial: objective_random_forest_multi_objective(trial, X, y)
    else:
        raise ValueError(f"サポートされていないモデル名: {model_name}")
    
    # NSGA-IIサンプラーでStudyを作成（2目的）
    study = optuna.create_study(
        directions=["maximize", "maximize"],
        sampler=optuna.samplers.NSGAIISampler(seed=42)
    )
    
    # 最適化を実行
    if timeout is not None:
        study.optimize(objective_func, n_trials=n_trials, timeout=timeout)
    else:
        study.optimize(objective_func, n_trials=n_trials)
    
    # パレート前線から最適なトライアルを選択
    best_trial = select_best_from_pareto_front(study, model_name)
    
    if best_trial is None:
        print("警告: パレート前線が見つかりませんでした")
        return None
    
    # パラメータを取得
    best_params = best_trial.params.copy()
    opt_threshold = best_params.pop("threshold")
    values = best_trial.values
    
    print(f"最良のH: {values[0]:.4f}, ASD再現率: {values[1]:.4f}")
    print(f"最適しきい値: {opt_threshold:.3f}")
    
    return {
        'best_params': best_params,
        'threshold': opt_threshold,
        'best_value': values[0] if values else 0.0,  # Hを主要指標として保存
        'best_values': values  # (H, asd_recall)
    }


def evaluate_model_loocv(model_name, best_params, threshold, X, y, file_names=None):
    """
    最適化後のモデルをLOOCVで評価
    
    Parameters:
    -----------
    model_name : str
        モデル名（'lightgbm' または 'random_forest'）
    best_params : dict
        最適化されたパラメータ（thresholdは含まない）
    threshold : float
        最適化されたしきい値
    X : array-like
        特徴量データ
    y : array-like
        ラベル（ASD=1, TD=0）
    file_names : list or None
        ファイル名のリスト（誤分類記録用）。Noneの場合はインデックスを使用
    
    Returns:
    --------
    dict
        評価結果を含む辞書:
        - 'harmonic_mean': 調和平均
        - 'asd_recall': ASD再現率
        - 'asd_accuracy': ASD正解率
        - 'td_accuracy': TD正解率
        - 'overall_accuracy': 全体精度
        - 'balanced_accuracy': バランス精度
        - 'asd_f1': ASD F1スコア
        - 'asd_precision': ASD適合率
        - 'confusion_matrix': 混同行列
        - 'misclassified': 誤分類ファイル一覧（(filename, true_label, pred_label, prob)のリスト）
    """
    print(f"\n=== {model_name.upper()} のLOOCV評価 ===")
    
    # LOOCV
    kf = KFold(n_splits=len(X), shuffle=False)
    all_predictions = []
    all_true_labels = []
    all_probabilities = []
    misclassified = []  # (filename, true_label, pred_label, prob)
    
    # ファイル名がない場合はインデックスを使用
    if file_names is None:
        file_names = [f"sample_{i+1}" for i in range(len(X))]
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
        if (fold_idx + 1) % 10 == 0:
            print(f"  Fold {fold_idx + 1}/{len(X)} を処理中...")
        
        X_train_fold = X[train_idx]
        X_test_fold = X[test_idx]
        y_train_fold = y[train_idx]
        y_test_fold = y[test_idx]
        
        # モデルを学習
        if model_name == 'lightgbm':
            model_fold = lgb.LGBMClassifier(**best_params, objective="binary", metric="None", 
                                           random_state=42, verbosity=-1)
            model_fold.fit(X_train_fold, y_train_fold)
            prob = model_fold.predict_proba(X_test_fold)[:, 1]
        elif model_name == 'random_forest':
            model_fold = RandomForestClassifier(**best_params, random_state=42)
            model_fold.fit(X_train_fold, y_train_fold)
            prob = model_fold.predict_proba(X_test_fold)[:, 1]
        else:
            raise ValueError(f"サポートされていないモデル名: {model_name}")
        
        # しきい値を使用して予測
        pred = (prob >= threshold).astype(int)
        
        # 誤分類を記録
        for i, test_idx_val in enumerate(test_idx):
            true_label = int(y_test_fold[i])
            pred_label = int(pred[i]) if isinstance(pred, np.ndarray) else int(pred)
            prob_val = float(prob[i]) if isinstance(prob, np.ndarray) else float(prob)
            
            if pred_label != true_label:
                filename = file_names[test_idx_val] if test_idx_val < len(file_names) else f"sample_{test_idx_val+1}"
                misclassified.append((filename, true_label, pred_label, prob_val))
        
        all_predictions.extend(pred)
        all_true_labels.extend(y_test_fold)
        all_probabilities.extend(prob)
    
    # 混同行列を計算
    cm = confusion_matrix(all_true_labels, all_predictions)
    if cm.size == 1:
        if len(np.unique(all_predictions)) == 1:
            if all_predictions[0] == 0:
                tn = cm[0, 0]
                fp = fn = tp = 0
            else:
                tp = cm[0, 0]
                tn = fp = fn = 0
        else:
            tn = fp = fn = tp = 0
    else:
        tn, fp, fn, tp = cm.ravel()
    
    # 評価指標を計算
    asd_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    td_accuracy = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    harmonic_mean = 2 * asd_recall * td_accuracy / (asd_recall + td_accuracy) if (asd_recall + td_accuracy) > 0 else 0.0
    
    asd_accuracy = asd_recall  # ASD正解率 = ASD再現率
    overall_accuracy = accuracy_score(all_true_labels, all_predictions)
    balanced_accuracy = balanced_accuracy_score(all_true_labels, all_predictions)
    asd_f1 = f1_score(all_true_labels, all_predictions, pos_label=1, zero_division=0)
    asd_precision = precision_score(all_true_labels, all_predictions, pos_label=1, zero_division=0)
    
    print(f"LOOCV評価結果:")
    print(f"  調和平均: {harmonic_mean:.4f}")
    print(f"  ASD再現率: {asd_recall:.4f}")
    print(f"  ASD正解率: {asd_accuracy:.4f}")
    print(f"  TD正解率: {td_accuracy:.4f}")
    print(f"  全体精度: {overall_accuracy:.4f}")
    print(f"  バランス精度: {balanced_accuracy:.4f}")
    print(f"  ASD F1スコア: {asd_f1:.4f}")
    print(f"  ASD適合率: {asd_precision:.4f}")
    
    print(f"\n混同行列:")
    print(f"        Predicted")
    print(f"        TD  ASD")
    print(f"True TD {tn:3d} {fp:3d}")
    print(f"     ASD {fn:3d} {tp:3d}")
    
    return {
        'harmonic_mean': harmonic_mean,
        'asd_recall': asd_recall,
        'asd_accuracy': asd_accuracy,
        'td_accuracy': td_accuracy,
        'overall_accuracy': overall_accuracy,
        'balanced_accuracy': balanced_accuracy,
        'asd_f1': asd_f1,
        'asd_precision': asd_precision,
        'confusion_matrix': cm,
        'misclassified': misclassified,
        'all_predictions': all_predictions,
        'all_true_labels': all_true_labels,
        'all_probabilities': all_probabilities
    }


def evaluate_model_loocv_overfit(model_name, best_params, threshold, X, y, file_names=None):
    """
    オーバーフィッティング版: テストデータも含めて全データで学習したモデルをLOOCVで評価
    データリークがある状態での精度を確認するための評価
    
    Parameters:
    -----------
    model_name : str
        モデル名（'lightgbm' または 'random_forest'）
    best_params : dict
        最適化されたパラメータ（thresholdは含まない）
    threshold : float
        しきい値
    X : array-like
        特徴量データ
    y : array-like
        ラベル（ASD=1, TD=0）
    file_names : list or None
        ファイル名のリスト（誤分類記録用）。Noneの場合はインデックスを使用
    
    Returns:
    --------
    dict
        評価結果を含む辞書（evaluate_model_loocvと同じ形式）
    """
    print(f"\n=== {model_name.upper()} のオーバーフィッティング版LOOCV評価 ===")
    print("（注意: テストデータも含めて全データで学習したモデルを使用）")
    
    # LOOCV
    kf = KFold(n_splits=len(X), shuffle=False)
    all_predictions = []
    all_true_labels = []
    all_probabilities = []
    misclassified = []  # (filename, true_label, pred_label, prob)
    
    # ファイル名がない場合はインデックスを使用
    if file_names is None:
        file_names = [f"sample_{i+1}" for i in range(len(X))]
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
        if (fold_idx + 1) % 10 == 0:
            print(f"  Fold {fold_idx + 1}/{len(X)} を処理中...")
        
        X_test_fold = X[test_idx]
        y_test_fold = y[test_idx]
        
        # オーバーフィッティング: 全データ（train + test）でモデルを学習
        X_all_fold = X  # 全データを使用
        y_all_fold = y  # 全データを使用
        
        # モデルを学習
        if model_name == 'lightgbm':
            model_overfit = lgb.LGBMClassifier(**best_params, objective="binary", metric="None", 
                                               random_state=42, verbosity=-1)
            model_overfit.fit(X_all_fold, y_all_fold)
            prob = model_overfit.predict_proba(X_test_fold)[:, 1]
        elif model_name == 'random_forest':
            model_overfit = RandomForestClassifier(**best_params, random_state=42)
            model_overfit.fit(X_all_fold, y_all_fold)
            prob = model_overfit.predict_proba(X_test_fold)[:, 1]
        else:
            raise ValueError(f"サポートされていないモデル名: {model_name}")
        
        # しきい値を使用して予測
        pred = (prob >= threshold).astype(int)
        
        # 誤分類を記録
        for i, test_idx_val in enumerate(test_idx):
            true_label = int(y_test_fold[i])
            pred_label = int(pred[i]) if isinstance(pred, np.ndarray) else int(pred)
            prob_val = float(prob[i]) if isinstance(prob, np.ndarray) else float(prob)
            
            if pred_label != true_label:
                filename = file_names[test_idx_val] if test_idx_val < len(file_names) else f"sample_{test_idx_val+1}"
                misclassified.append((filename, true_label, pred_label, prob_val))
        
        all_predictions.extend(pred)
        all_true_labels.extend(y_test_fold)
        all_probabilities.extend(prob)
    
    # 混同行列を計算
    cm = confusion_matrix(all_true_labels, all_predictions)
    if cm.size == 1:
        if len(np.unique(all_predictions)) == 1:
            if all_predictions[0] == 0:
                tn = cm[0, 0]
                fp = fn = tp = 0
            else:
                tp = cm[0, 0]
                tn = fp = fn = 0
        else:
            tn = fp = fn = tp = 0
    else:
        tn, fp, fn, tp = cm.ravel()
    
    # 評価指標を計算
    asd_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    td_accuracy = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    harmonic_mean = 2 * asd_recall * td_accuracy / (asd_recall + td_accuracy) if (asd_recall + td_accuracy) > 0 else 0.0
    
    asd_accuracy = asd_recall  # ASD正解率 = ASD再現率
    overall_accuracy = accuracy_score(all_true_labels, all_predictions)
    balanced_accuracy = balanced_accuracy_score(all_true_labels, all_predictions)
    asd_f1 = f1_score(all_true_labels, all_predictions, pos_label=1, zero_division=0)
    asd_precision = precision_score(all_true_labels, all_predictions, pos_label=1, zero_division=0)
    
    print(f"オーバーフィッティング版LOOCV評価結果:")
    print(f"  調和平均: {harmonic_mean:.4f}")
    print(f"  ASD再現率: {asd_recall:.4f}")
    print(f"  ASD正解率: {asd_accuracy:.4f}")
    print(f"  TD正解率: {td_accuracy:.4f}")
    print(f"  全体精度: {overall_accuracy:.4f}")
    print(f"  バランス精度: {balanced_accuracy:.4f}")
    print(f"  ASD F1スコア: {asd_f1:.4f}")
    print(f"  ASD適合率: {asd_precision:.4f}")
    
    print(f"\n混同行列:")
    print(f"        Predicted")
    print(f"        TD  ASD")
    print(f"True TD {tn:3d} {fp:3d}")
    print(f"     ASD {fn:3d} {tp:3d}")
    
    return {
        'harmonic_mean': harmonic_mean,
        'asd_recall': asd_recall,
        'asd_accuracy': asd_accuracy,
        'td_accuracy': td_accuracy,
        'overall_accuracy': overall_accuracy,
        'balanced_accuracy': balanced_accuracy,
        'asd_f1': asd_f1,
        'asd_precision': asd_precision,
        'confusion_matrix': cm,
        'misclassified': misclassified,
        'all_predictions': all_predictions,
        'all_true_labels': all_true_labels,
        'all_probabilities': all_probabilities
    }

