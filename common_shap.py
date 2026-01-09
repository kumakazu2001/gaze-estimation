#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共通SHAP分析モジュール
SHAP値の計算と可視化の共通実装
"""

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb

try:
    import shap
    from evaluate_models_and_shap import _extract_shap_values
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False
    print("警告: SHAP関連モジュールが見つかりません。SHAP分析をスキップします。")

from feature_correlation_analysis import analyze_top_features_relationships


def calculate_and_save_shap_values(model_name, best_params, X, y, feature_names, output_dir, cv_folds=None):
    """
    SHAP値を計算してCSVファイルに保存
    
    Parameters:
    -----------
    model_name : str
        モデル名（'lightgbm' または 'random_forest'）
    best_params : dict
        最適化されたパラメータ（thresholdは含まない）
    X : array-like
        特徴量データ
    y : array-like
        ラベル（ASD=1, TD=0）
    feature_names : list
        特徴量名のリスト
    output_dir : str
        出力ディレクトリ
    cv_folds : int or None
        互換性のためのパラメータ（使用されません。常にLOOCVを使用）
    
    Returns:
    --------
    str
        SHAP値が保存されたディレクトリのパス
    """
    if not _HAS_SHAP:
        print("警告: SHAPが利用できないため、SHAP値計算をスキップします。")
        return None
    
    shap_dir = os.path.join(output_dir, f"shap_analysis_{model_name.lower()}")
    os.makedirs(shap_dir, exist_ok=True)
    shap_values_dir = os.path.join(shap_dir, "shap_values_loocv")
    os.makedirs(shap_values_dir, exist_ok=True)
    # オーバーフィッティング版（テストデータも含めて学習）のディレクトリ
    shap_values_overfit_dir = os.path.join(shap_dir, "shap_values_loocv_overfit")
    os.makedirs(shap_values_overfit_dir, exist_ok=True)
    
    print(f"\n=== {model_name.upper()} のSHAP値計算を開始 ===")
    
    # CVの設定: 常にLOOCVを使用
    kf = KFold(n_splits=len(X), shuffle=False)
    n_folds = len(X)
    
    shap_values_list = []
    shap_values_overfit_list = []
    
    # 各foldでSHAP値を計算
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
        if (fold_idx + 1) % 10 == 0:
            print(f"  Fold {fold_idx + 1}/{n_folds} を処理中...")
        
        X_train_fold = X[train_idx]
        X_test_fold = X[test_idx]
        y_train_fold = y[train_idx]
        
        # LOOCVの場合、test_idxは1要素
        if cv_folds is None:
            test_instance_idx = test_idx[0] if len(test_idx) > 0 else fold_idx
        else:
            test_instance_idx = test_idx.tolist()
        
        X_test_df = pd.DataFrame(X_test_fold, columns=feature_names)
        
        # 通常版のSHAP値計算
        shap_file_path = os.path.join(shap_values_dir, f"shap_values_fold_{fold_idx:04d}.csv")
        if os.path.exists(shap_file_path):
            # 既存のファイルを読み込む
            shap_df = pd.read_csv(shap_file_path)
            feature_cols = [col for col in shap_df.columns if col != 'instance_idx']
            shap_values_test = shap_df[feature_cols].values
            shap_values_list.append(shap_values_test)
        else:
            # モデルを学習（学習データのみ）
            if model_name == 'lightgbm':
                model_fold = lgb.LGBMClassifier(**best_params, objective="binary", metric="None", 
                                               random_state=42, verbosity=-1)
                model_fold.fit(X_train_fold, y_train_fold)
            elif model_name == 'random_forest':
                model_fold = RandomForestClassifier(**best_params, random_state=42)
                model_fold.fit(X_train_fold, y_train_fold)
            else:
                shap_values_list.append(np.zeros((1, len(feature_names))))
                continue
            
            # 背景データをサンプリング
            background_size = min(200, len(X_train_fold))
            if background_size < len(X_train_fold):
                np.random.seed(42)
                background_indices = np.random.choice(len(X_train_fold), size=background_size, replace=False)
                background_data = pd.DataFrame(X_train_fold[background_indices], columns=feature_names)
            else:
                background_data = pd.DataFrame(X_train_fold, columns=feature_names)
            
            # テストデータのSHAP値を計算
            shap_values_test = _extract_shap_values(model_fold, X_test_df, model_name, background_data)
            shap_values_test = np.asarray(shap_values_test)
            
            if len(shap_values_test.shape) == 1:
                shap_values_test = shap_values_test.reshape(1, -1)
            
            # SHAP値を保存
            shap_df_fold = pd.DataFrame(shap_values_test, columns=feature_names)
            shap_df_fold.insert(0, 'instance_idx', test_instance_idx)
            shap_df_fold.to_csv(shap_file_path, index=False)
            
            shap_values_list.append(shap_values_test)
        
        # オーバーフィッティング版: テストデータも含めて全データで学習
        shap_overfit_file_path = os.path.join(shap_values_overfit_dir, f"shap_values_fold_{fold_idx:04d}.csv")
        if os.path.exists(shap_overfit_file_path):
            # 既存のファイルを読み込む
            shap_overfit_df = pd.read_csv(shap_overfit_file_path)
            feature_cols = [col for col in shap_overfit_df.columns if col != 'instance_idx']
            shap_values_overfit_test = shap_overfit_df[feature_cols].values
            shap_values_overfit_list.append(shap_values_overfit_test)
        else:
            # 全データ（train + test）でモデルを学習
            X_all_fold = X  # 全データを使用
            y_all_fold = y  # 全データを使用
            
            if model_name == 'lightgbm':
                model_overfit = lgb.LGBMClassifier(**best_params, objective="binary", metric="None", 
                                                   random_state=42, verbosity=-1)
                model_overfit.fit(X_all_fold, y_all_fold)
            elif model_name == 'random_forest':
                model_overfit = RandomForestClassifier(**best_params, random_state=42)
                model_overfit.fit(X_all_fold, y_all_fold)
            else:
                shap_values_overfit_list.append(np.zeros((1, len(feature_names))))
                continue
            
            # 背景データをサンプリング（全データから）
            background_size = min(200, len(X_all_fold))
            if background_size < len(X_all_fold):
                np.random.seed(42)
                background_indices = np.random.choice(len(X_all_fold), size=background_size, replace=False)
                background_data_overfit = pd.DataFrame(X_all_fold[background_indices], columns=feature_names)
            else:
                background_data_overfit = pd.DataFrame(X_all_fold, columns=feature_names)
            
            # テストデータのSHAP値を計算（オーバーフィッティング版）
            shap_values_overfit_test = _extract_shap_values(model_overfit, X_test_df, model_name, background_data_overfit)
            shap_values_overfit_test = np.asarray(shap_values_overfit_test)
            
            if len(shap_values_overfit_test.shape) == 1:
                shap_values_overfit_test = shap_values_overfit_test.reshape(1, -1)
            
            # SHAP値を保存
            shap_overfit_df_fold = pd.DataFrame(shap_values_overfit_test, columns=feature_names)
            shap_overfit_df_fold.insert(0, 'instance_idx', test_instance_idx)
            shap_overfit_df_fold.to_csv(shap_overfit_file_path, index=False)
            
            shap_values_overfit_list.append(shap_values_overfit_test)
    
    print(f"LOOCV全foldの{model_name}のSHAP値計算が完了しました")
    print(f"LOOCV全foldの{model_name}のオーバーフィッティング版SHAP値計算が完了しました")
    
    # 全foldのSHAP値を結合
    if len(shap_values_list) > 0:
        all_shap_values = np.vstack(shap_values_list)
        
        # 全データで学習したモデルのSHAP値も計算
        print(f"\n全データで学習した{model_name}モデルのSHAP値を計算中...")
        if model_name == 'lightgbm':
            model_all = lgb.LGBMClassifier(**best_params, objective="binary", metric="None", 
                                          random_state=42, verbosity=-1)
            model_all.fit(X, y)
        elif model_name == 'random_forest':
            model_all = RandomForestClassifier(**best_params, random_state=42)
            model_all.fit(X, y)
        
        background_size = min(200, len(X))
        if background_size < len(X):
            np.random.seed(42)
            background_indices = np.random.choice(len(X), size=background_size, replace=False)
            background_data = pd.DataFrame(X[background_indices], columns=feature_names)
        else:
            background_data = pd.DataFrame(X, columns=feature_names)
        
        X_df = pd.DataFrame(X, columns=feature_names)
        shap_values_all = _extract_shap_values(model_all, X_df, model_name, background_data)
        shap_values_all = np.asarray(shap_values_all)
        
        if len(shap_values_all.shape) != 2:
            shap_values_all = shap_values_all.reshape(len(X), -1)
        
        shap_all_df = pd.DataFrame(shap_values_all, columns=feature_names)
        shap_all_df.insert(0, 'instance_idx', range(len(X)))
        shap_all_file_path = os.path.join(shap_values_dir, 'shap_values_full_data.csv')
        shap_all_df.to_csv(shap_all_file_path, index=False)
        print(f"全データのSHAP値を保存しました -> {shap_all_file_path}")
        
        # オーバーフィッティング版の全foldのSHAP値を結合
        if len(shap_values_overfit_list) > 0:
            all_shap_values_overfit = np.vstack(shap_values_overfit_list)
            shap_overfit_all_df = pd.DataFrame(all_shap_values_overfit, columns=feature_names)
            shap_overfit_all_df.insert(0, 'instance_idx', range(len(X)))
            shap_overfit_all_file_path = os.path.join(shap_values_overfit_dir, 'shap_values_full_data.csv')
            shap_overfit_all_df.to_csv(shap_overfit_all_file_path, index=False)
            print(f"オーバーフィッティング版の全データのSHAP値を保存しました -> {shap_overfit_all_file_path}")
    
    return shap_values_dir


def generate_shap_plots(shap_values_dir, X, feature_names, model_name, output_dir):
    """
    SHAP値からsummary_plotとfeature importance plotを生成
    
    Parameters:
    -----------
    shap_values_dir : str
        SHAP値CSVファイルが保存されているディレクトリ
    X : array-like
        特徴量データ（可視化用）
    feature_names : list
        特徴量名のリスト
    model_name : str
        モデル名
    output_dir : str
        出力ディレクトリ
    """
    if not _HAS_SHAP:
        print("警告: SHAPが利用できないため、SHAP可視化をスキップします。")
        return
    
    shap_dir = os.path.join(output_dir, f"shap_analysis_{model_name.lower()}")
    
    if not os.path.exists(shap_values_dir):
        print(f"警告: {model_name}のSHAP値ディレクトリが見つかりません")
        return
    
    print(f"\n=== {model_name.upper()} のSHAP可視化を実行中 ===")
    
    try:
        # 全foldのSHAP値を読み込む
        all_shap_values = []
        shap_files = sorted([f for f in os.listdir(shap_values_dir) if f.startswith('shap_values_fold_') and f.endswith('.csv')])
        
        for shap_file in shap_files:
            shap_file_path = os.path.join(shap_values_dir, shap_file)
            shap_df = pd.read_csv(shap_file_path)
            feature_cols = [col for col in shap_df.columns if col != 'instance_idx']
            all_shap_values.append(shap_df[feature_cols].values)
        
        if len(all_shap_values) == 0:
            print(f"警告: {model_name}のSHAP値が見つかりません")
            return
        
        all_shap_values = np.vstack(all_shap_values)
        
        # 特徴量重要度を計算
        feature_importance_abs = np.abs(all_shap_values).mean(0)
        feature_importance_mean = all_shap_values.mean(0)
        
        # 上位20特徴量を選択
        top_indices_20 = np.argsort(feature_importance_abs)[::-1][:20]
        top_features_20 = [feature_names[i] for i in top_indices_20]
        top_shap_values_20 = all_shap_values[:, top_indices_20]
        
        # Summary plot (上位20個)
        X_top_20 = pd.DataFrame(X[:, top_indices_20], columns=top_features_20)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(top_shap_values_20, X_top_20, show=False, max_display=20)
        plt.title(f'{model_name.upper()} - SHAP Summary Plot (Top 20)', fontsize=14)
        plt.tight_layout()
        summary_plot_path_20 = os.path.join(shap_dir, 'shap_summary_plot_top20_.png')
        plt.savefig(summary_plot_path_20, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"{model_name}のSHAP summary plot (上位20個)を保存しました -> {summary_plot_path_20}")
        
        # 上位7特徴量を選択
        top_indices_7 = np.argsort(feature_importance_abs)[::-1][:7]
        top_features_7 = [feature_names[i] for i in top_indices_7]
        top_shap_values_7 = all_shap_values[:, top_indices_7]
        
        # Summary plot (上位7個)
        X_top_7 = pd.DataFrame(X[:, top_indices_7], columns=top_features_7)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(top_shap_values_7, X_top_7, show=False, max_display=7)
        plt.title(f'{model_name.upper()} - SHAP Summary Plot (Top 7)', fontsize=14)
        plt.tight_layout()
        summary_plot_path_7 = os.path.join(shap_dir, 'shap_summary_plot_top7_.png')
        plt.savefig(summary_plot_path_7, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"{model_name}のSHAP summary plot (上位7個)を保存しました -> {summary_plot_path_7}")
        
        # 上位7特徴量間の関係を分析・可視化
        try:
            analyze_top_features_relationships(
                X, feature_names, top_indices_7, shap_dir, model_name, suffix=""
            )
        except Exception as e:
            print(f"上位7特徴量間の関係分析でエラーが発生しました: {e}")
            import traceback
            traceback.print_exc()
        
        # 後方互換性のため、元のファイル名でも保存（上位20個）
        summary_plot_path = os.path.join(shap_dir, 'shap_summary_plot_.png')
        import shutil
        shutil.copy(summary_plot_path_20, summary_plot_path)
        
        # Feature importance plot (上位20個を使用)
        importance_df = pd.DataFrame({
            'feature': [feature_names[i] for i in top_indices_20],
            'importance_abs': feature_importance_abs[top_indices_20],
            'importance_mean': feature_importance_mean[top_indices_20]
        }).sort_values('importance_abs', ascending=True)
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(importance_df)), importance_df['importance_abs'])
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel('Mean |SHAP value|')
        plt.title(f'{model_name.upper()} - SHAP Feature Importance')
        plt.tight_layout()
        importance_plot_path = os.path.join(shap_dir, 'shap_feature_importance_.png')
        plt.savefig(importance_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"{model_name}のSHAP feature importance plotを保存しました -> {importance_plot_path}")
        
        # CSVに保存
        importance_df.to_csv(os.path.join(shap_dir, 'shap_feature_importance_.csv'), index=False)
        print(f"{model_name}のSHAP feature importance CSVを保存しました")
        
        # オーバーフィッティング版のSHAP可視化
        print(f"\n=== {model_name.upper()} のオーバーフィッティング版SHAP可視化を実行中 ===")
        shap_values_overfit_dir = os.path.join(shap_dir, "shap_values_loocv_overfit")
        if os.path.exists(shap_values_overfit_dir):
            try:
                # 全foldのオーバーフィッティング版SHAP値を読み込む
                all_shap_values_overfit = []
                shap_overfit_files = sorted([f for f in os.listdir(shap_values_overfit_dir) 
                                            if f.startswith('shap_values_fold_') and f.endswith('.csv')])
                
                for shap_file in shap_overfit_files:
                    shap_file_path = os.path.join(shap_values_overfit_dir, shap_file)
                    shap_df = pd.read_csv(shap_file_path)
                    feature_cols = [col for col in shap_df.columns if col != 'instance_idx']
                    all_shap_values_overfit.append(shap_df[feature_cols].values)
                
                if len(all_shap_values_overfit) > 0:
                    all_shap_values_overfit = np.vstack(all_shap_values_overfit)
                    
                    # 特徴量重要度を計算
                    feature_importance_abs_overfit = np.abs(all_shap_values_overfit).mean(0)
                    feature_importance_mean_overfit = all_shap_values_overfit.mean(0)
                    
                    # 上位20特徴量を選択
                    top_indices_overfit_20 = np.argsort(feature_importance_abs_overfit)[::-1][:20]
                    top_features_overfit_20 = [feature_names[i] for i in top_indices_overfit_20]
                    top_shap_values_overfit_20 = all_shap_values_overfit[:, top_indices_overfit_20]
                    
                    # Summary plot (オーバーフィッティング版、上位20個)
                    X_top_overfit_20 = pd.DataFrame(X[:, top_indices_overfit_20], columns=top_features_overfit_20)
                    plt.figure(figsize=(10, 8))
                    shap.summary_plot(top_shap_values_overfit_20, X_top_overfit_20, show=False, max_display=20)
                    plt.title(f'{model_name.upper()} - SHAP Summary Plot (Overfit, Top 20)', fontsize=14)
                    plt.tight_layout()
                    summary_plot_overfit_path_20 = os.path.join(shap_dir, 'shap_summary_plot_overfit_top20_.png')
                    plt.savefig(summary_plot_overfit_path_20, dpi=300, bbox_inches='tight')
                    plt.close()
                    print(f"{model_name}のオーバーフィッティング版SHAP summary plot (上位20個)を保存しました -> {summary_plot_overfit_path_20}")
                    
                    # 上位7特徴量を選択
                    top_indices_overfit_7 = np.argsort(feature_importance_abs_overfit)[::-1][:7]
                    top_features_overfit_7 = [feature_names[i] for i in top_indices_overfit_7]
                    top_shap_values_overfit_7 = all_shap_values_overfit[:, top_indices_overfit_7]
                    
                    # Summary plot (オーバーフィッティング版、上位7個)
                    X_top_overfit_7 = pd.DataFrame(X[:, top_indices_overfit_7], columns=top_features_overfit_7)
                    plt.figure(figsize=(10, 8))
                    shap.summary_plot(top_shap_values_overfit_7, X_top_overfit_7, show=False, max_display=7)
                    plt.title(f'{model_name.upper()} - SHAP Summary Plot (Overfit, Top 7)', fontsize=14)
                    plt.tight_layout()
                    summary_plot_overfit_path_7 = os.path.join(shap_dir, 'shap_summary_plot_overfit_top7_.png')
                    plt.savefig(summary_plot_overfit_path_7, dpi=300, bbox_inches='tight')
                    plt.close()
                    print(f"{model_name}のオーバーフィッティング版SHAP summary plot (上位7個)を保存しました -> {summary_plot_overfit_path_7}")
                    
                    # 上位7特徴量間の関係を分析・可視化（オーバーフィッティング版）
                    try:
                        analyze_top_features_relationships(
                            X, feature_names, top_indices_overfit_7, shap_dir, model_name, suffix="overfit"
                        )
                    except Exception as e:
                        print(f"オーバーフィッティング版の上位7特徴量間の関係分析でエラーが発生しました: {e}")
                        import traceback
                        traceback.print_exc()
                    
                    # 後方互換性のため、元のファイル名でも保存（上位20個）
                    summary_plot_overfit_path = os.path.join(shap_dir, 'shap_summary_plot_overfit_.png')
                    import shutil
                    shutil.copy(summary_plot_overfit_path_20, summary_plot_overfit_path)
                    
                    # Feature importance plot (オーバーフィッティング版、上位20個を使用)
                    importance_overfit_df = pd.DataFrame({
                        'feature': [feature_names[i] for i in top_indices_overfit_20],
                        'importance_abs': feature_importance_abs_overfit[top_indices_overfit_20],
                        'importance_mean': feature_importance_mean_overfit[top_indices_overfit_20]
                    }).sort_values('importance_abs', ascending=True)
                    
                    plt.figure(figsize=(10, 8))
                    plt.barh(range(len(importance_overfit_df)), importance_overfit_df['importance_abs'])
                    plt.yticks(range(len(importance_overfit_df)), importance_overfit_df['feature'])
                    plt.xlabel('Mean |SHAP value|')
                    plt.title(f'{model_name.upper()} - SHAP Feature Importance (Overfit)')
                    plt.tight_layout()
                    importance_plot_overfit_path = os.path.join(shap_dir, 'shap_feature_importance_overfit_.png')
                    plt.savefig(importance_plot_overfit_path, dpi=300, bbox_inches='tight')
                    plt.close()
                    print(f"{model_name}のオーバーフィッティング版SHAP feature importance plotを保存しました -> {importance_plot_overfit_path}")
                    
                    # CSVに保存
                    importance_overfit_df.to_csv(os.path.join(shap_dir, 'shap_feature_importance_overfit_.csv'), index=False)
                    print(f"{model_name}のオーバーフィッティング版SHAP feature importance CSVを保存しました")
            except Exception as e:
                print(f"オーバーフィッティング版SHAP可視化でエラーが発生しました: {e}")
                import traceback
                traceback.print_exc()
        
    except Exception as e:
        print(f"SHAP可視化でエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()

