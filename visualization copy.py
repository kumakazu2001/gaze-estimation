#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可視化モジュール - SHAP分析と画像生成
"""

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from lightgbm import LGBMClassifier

try:
    import shap
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False


def _configure_japanese_font() -> None:
    """
    日本語が文字化けしないように Matplotlib のフォントを設定する。
    macOS/一般的な環境で利用可能なフォントを優先順に探索し、
    見つかったものを rcParams に反映する。ついでにマイナス記号も有効化。
    """
    candidate_fonts = [
        # macOS 系
        'Hiragino Sans', 'Hiragino Kaku Gothic ProN', 'AppleGothic',
        # Windows 系
        'Yu Gothic', 'Meiryo', 'MS Gothic',
        # OSS 系
        'Noto Sans CJK JP', 'Noto Sans JP', 'IPAexGothic', 'TakaoGothic'
    ]
    available = {f.name: f.fname for f in font_manager.fontManager.ttflist}
    for name in candidate_fonts:
        if name in available:
            plt.rcParams['font.family'] = name
            break
    # マイナス記号が四角になる問題の回避
    plt.rcParams['axes.unicode_minus'] = False


# モジュール import 時に一度だけ設定
_configure_japanese_font()


def _to_display_feature_names(original_feature_names):
    """
    表示名変換は行わず、そのまま返す（抽出済みの英語名を直接使用）。
    """
    return list(original_feature_names)

def _extract_shap_values(model, X_test_df, model_name, background_data):
    """
    SHAP値を抽出する共通関数（ASD=1クラスで統一）
    
    Returns:
    --------
    shap_values : ndarray
        SHAP値（ASD=1クラス向き）
    """
    if model_name == 'lightgbm':
        # 全てLGBMClassifierに統一されているため、model_output='probability'を使用
        explainer = shap.TreeExplainer(model, data=background_data, model_output='probability')
        shap_values = explainer.shap_values(X_test_df, check_additivity=False)
        print(f"LightGBM SHAP値の型: {type(shap_values)}")
        
        # 二値分類の場合、常にASD(=1)クラスのSHAP値を使用
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # クラス1（ASD）のSHAP値
            print("LightGBM: リスト形式からクラス1（ASD）を選択")
        else:
            # 単配列の場合、これは既にclass=1（ASD）のマージンなのでそのまま使用
            print("LightGBM: 単配列は既にASD（class=1）向き")
            
    elif model_name == 'random_forest':
        explainer = shap.TreeExplainer(model, data=background_data, model_output='probability')
        shap_values = explainer.shap_values(X_test_df, check_additivity=False)
        print(f"RandomForest SHAP値の型: {type(shap_values)}")
        
        # 二値分類の場合、常にASD(=1)クラスのSHAP値を使用
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # クラス1（ASD）のSHAP値
            print("RandomForest: リスト形式からクラス1（ASD）を選択")
        else:
            # 単配列の場合、これは既にclass=1（ASD）のマージンなのでそのまま使用
            print("RandomForest: 単配列は既にASD（class=1）向き")
    else:
        # その他のモデル用のExplainer（Treeベースのモデルの場合はTreeExplainerを使用）
        if hasattr(model, 'tree_') or hasattr(model, 'estimators_'):
            # Treeベースのモデルの場合
            explainer = shap.TreeExplainer(model, data=background_data, model_output='probability')
            shap_values = explainer.shap_values(X_test_df, check_additivity=False)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # クラス1（ASD）のSHAP値
        else:
            # その他のモデル用のExplainer
            explainer = shap.Explainer(model, background_data)
            shap_values = explainer(X_test_df)
            if hasattr(shap_values, 'values'):
                shap_values = shap_values.values
    
    return shap_values

def perform_shap_analysis(model, X_train, X_test, feature_names, model_name, output_dir, suffix=""):
    """
    SHAP分析を実行して特徴量の重要度を可視化
    
    Parameters:
    -----------
    suffix : str
        ファイル名に追加するサフィックス（パターン識別用）
    """
    if not _HAS_SHAP:
        print("SHAPが利用できないため、SHAP分析をスキップします。")
        return None
    
    try:
        print(f"\n{model_name}のSHAP分析を開始...")
        
        # SHAP Explainerを作成（モデルタイプに応じて、ASD=1クラスで統一）
        try:
            # X_trainとX_testをDataFrameに変換（色付けの一貫性確保）
            X_train_df = pd.DataFrame(X_train, columns=feature_names)
            X_test_df = pd.DataFrame(X_test, columns=feature_names)
            # 表示用の列名（番号でなく状態名）
            display_feature_names = _to_display_feature_names(feature_names)
            X_test_disp = X_test_df.copy()
            X_test_disp.columns = display_feature_names
            
            # 背景データをサンプリング（200サンプル、または全データが200未満なら全データ）
            background_size = min(200, len(X_train))
            if background_size < len(X_train):
                # 再現性のためランダムシードを固定
                np.random.seed(42)
                background_indices = np.random.choice(len(X_train), size=background_size, replace=False)
                background_data = X_train_df.iloc[background_indices]
            else:
                background_data = X_train_df
            
            shap_values = _extract_shap_values(model, X_test_df, model_name, background_data)
            
            print(f"最終的なSHAP値の形状: {shap_values.shape}")
            print(f"SHAP値の範囲: [{shap_values.min():.4f}, {shap_values.max():.4f}]")
            
        except Exception as e:
            print(f"SHAP Explainer作成でエラー: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        # 結果保存ディレクトリを作成
        shap_dir = os.path.join(output_dir, f"shap_analysis_{model_name.lower()}")
        os.makedirs(shap_dir, exist_ok=True)
        
        # ファイル名にサフィックスを追加
        file_suffix = f"_{suffix}" if suffix else ""
        
        # 1. 寄与の方向を表示するサマリープロット（メイン）
        try:
            plt.figure(figsize=(12, 10))
            shap.summary_plot(shap_values, X_test_disp, show=False, max_display=20)
            plt.title(f'{model_name} - SHAP Summary Plot{suffix}\n(positive→ASD, negative→TD)', fontsize=14)
            plt.xlabel('SHAP value (positive→ASD, negative→TD)', fontsize=12)
            plt.tight_layout()
            filename = f'shap_summary_plot{file_suffix}.png'
            plt.savefig(os.path.join(shap_dir, filename), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Created {model_name} SHAP summary plot: {os.path.join(shap_dir, filename)}")
        except Exception as e:
            print(f"{model_name}のサマリープロット作成でエラー: {e}")
            import traceback
            traceback.print_exc()
        
        # 2. 特徴量重要度のバープロット（絶対値）
        try:
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_test_disp, plot_type="bar", show=False)
            plt.title(f'{model_name} - SHAP Feature Importance (|SHAP|){suffix}', fontsize=14)
            plt.xlabel('mean |SHAP value|', fontsize=12)
            plt.tight_layout()
            filename = f'shap_feature_importance{file_suffix}.png'
            plt.savefig(os.path.join(shap_dir, filename), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Created {model_name} SHAP feature-importance bar plot")
        except Exception as e:
            print(f"{model_name}のバープロット作成でエラー: {e}")
            import traceback
            traceback.print_exc()
        
        # 3. 寄与の方向を色分けした散布図
        try:
            plt.figure(figsize=(14, 10))
            # 各特徴量の平均SHAP値と特徴量値を計算
            mean_shap = np.mean(shap_values, axis=0)
            mean_feature_values = np.mean(X_test_df, axis=0)
            
            # 正の寄与（ASD方向）と負の寄与（TD方向）を色分け
            colors = ['red' if x > 0 else 'blue' for x in mean_shap]
            
            plt.scatter(mean_feature_values, mean_shap, c=colors, alpha=0.7, s=100)
            
            # 特徴量名をプロット
            for i, feature in enumerate(display_feature_names):
                plt.annotate(feature, (mean_feature_values[i], mean_shap[i]), 
                           xytext=(5, 5), textcoords='offset points', fontsize=8)
            
            plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            plt.xlabel('feature mean value', fontsize=12)
            plt.ylabel('mean SHAP value', fontsize=12)
            plt.title(f'{model_name} - Contribution direction{suffix}\n(red:ASD, blue:TD)', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            filename = f'shap_contribution_direction{file_suffix}.png'
            plt.savefig(os.path.join(shap_dir, filename), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Created {model_name} contribution-direction scatter plot")
        except Exception as e:
            print(f"{model_name}の寄与方向散布図作成でエラー: {e}")
            import traceback
            traceback.print_exc()
        
        # 4. 特徴量重要度の数値データをCSVで保存（寄与の方向を含む）
        try:
            print(f"{model_name}のSHAP値の形状を確認中...")
            print(f"SHAP値の型: {type(shap_values)}")
            
            # SHAP値の形状を確認して適切に処理
            if hasattr(shap_values, 'values'):
                shap_array = shap_values.values
                print(f"SHAP値（values属性）の形状: {shap_array.shape}")
            else:
                shap_array = shap_values
                print(f"SHAP値の形状: {shap_array.shape}")
            
            # 2次元配列であることを確認
            if len(shap_array.shape) == 2:
                print(f"2次元配列として処理: {shap_array.shape}")
                # 絶対値の重要度
                feature_importance_abs = np.abs(shap_array).mean(0)
                # 平均SHAP値（寄与の方向）
                feature_importance_mean = shap_array.mean(0)
                # 標準偏差
                feature_importance_std = shap_array.std(0)
            else:
                print(f"1次元配列として処理: {shap_array.shape}")
                feature_importance_abs = np.abs(shap_array)
                feature_importance_mean = shap_array
                feature_importance_std = np.zeros_like(shap_array)
            
            print(f"特徴量数: {len(feature_names)}")
            print(f"重要度配列の長さ: {len(feature_importance_abs)}")
            
            # 寄与の方向を判定
            contribution_direction = ['ASD' if x > 0 else 'TD' for x in feature_importance_mean]
            
            # 特徴量名と重要度の長さを合わせる
            min_length = min(len(feature_names), len(feature_importance_abs))
            importance_df = pd.DataFrame({
                'feature': _to_display_feature_names(feature_names[:min_length]),
                'importance_abs': feature_importance_abs[:min_length],
                'importance_mean': feature_importance_mean[:min_length],
                'importance_std': feature_importance_std[:min_length],
                'contribution_direction': contribution_direction[:min_length]
            }).sort_values('importance_abs', ascending=False)
            
            csv_path = os.path.join(shap_dir, f'shap_feature_importance{file_suffix}.csv')
            importance_df.to_csv(csv_path, index=False)
            print(f"Saved feature-importance CSV for {model_name}: {csv_path}")
            
        except Exception as e:
            print(f"{model_name}の特徴量重要度計算でエラー: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        print(f"Saved SHAP analysis results to {shap_dir}")
        
        # 上位10の重要特徴量を表示（寄与の方向を含む）
        print(f"\n{model_name} - Top 10 important features (with direction){suffix}:")
        print("=" * 80)
        for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
            direction_symbol = "→ASD" if row['importance_mean'] > 0 else "→TD"
            print(f"{i:2d}. {row['feature']:<35} : {row['importance_abs']:.4f} ({direction_symbol})")
        
        print("\nDirection guide:")
        print("- Positive (→ASD): larger value pushes prediction toward ASD")
        print("- Negative (→TD): larger value pushes prediction toward TD")
        
        return importance_df
        
    except Exception as e:
        print(f"SHAP分析でエラーが発生しました: {e}")
        return None

def perform_shap_analysis_with_loocv(model_name, best_params, X, y_numeric, feature_names, num_boost_round=None):
    """
    LOOCVベースのSHAP分析を2パターンで実行（CSVから読み込んで可視化）
    
    パターン1: shap_summary_plot_loocv_all_folds
        - LOOCVの各foldで学習した33個のモデルで、それぞれのtestデータ（1インスタンス）のSHAP値を計算
        - 33個のtestデータのSHAP値を全部まとめて可視化
        - 各インスタンスごとのSHAP値のばらつきがわかる
    
    パターン2: shap_summary_plot_
        - 全33インスタンスで学習した1つのモデルで、全33インスタンスのSHAP値を計算
        - 学習データ・テストデータの区別なく、全データで学習したモデルのSHAP値
        - 全データで学習したモデルの特徴量の寄与度がわかる
    
    Parameters:
    -----------
    model_name : str
        モデル名
    best_params : dict
        最良のパラメータ（使用しないが、後方互換性のため残す）
    X : array-like
        特徴量データ（可視化用）
    y_numeric : array-like
        数値ラベルデータ（使用しないが、後方互換性のため残す）
    feature_names : list
        特徴量名のリスト
    num_boost_round : int, optional
        LightGBMのブーストラウンド数（使用しないが、後方互換性のため残す）
    """
    if not _HAS_SHAP:
        print("SHAPが利用できないため、SHAP分析をスキップします。")
        return
    
    output_dir = "integrated_features_optimization_results"
    shap_dir = os.path.join(output_dir, f"shap_analysis_{model_name.lower()}")
    shap_values_dir = os.path.join(shap_dir, "shap_values_loocv")
    
    if not os.path.exists(shap_values_dir):
        print(f"エラー: SHAP値のディレクトリが見つかりません: {shap_values_dir}")
        print("  先にSHAP値の計算を実行してください。")
        return
    
    display_feature_names = _to_display_feature_names(feature_names)
    
    # CSVからSHAP値を読み込む
    print(f"\n=== {model_name} のSHAP値可視化を開始（CSVから読み込み） ===")
    
    # ワイド形式のCSVから読み込む（最も効率的）
    shap_wide_file_path = os.path.join(shap_values_dir, 'shap_values_all_folds_wide.csv')
    if os.path.exists(shap_wide_file_path):
        print(f"  ワイド形式のSHAP値を読み込み中: {shap_wide_file_path}")
        shap_wide_df = pd.read_csv(shap_wide_file_path)
        instance_indices = shap_wide_df['instance_idx'].values
        feature_cols = [col for col in shap_wide_df.columns if col != 'instance_idx']
        all_shap_combined = shap_wide_df[feature_cols].values
        # 特徴量の順序を確認
        if list(feature_cols) != feature_names:
            print(f"  警告: 特徴量名の順序が異なります。順序を調整します。")
            all_shap_combined = shap_wide_df[feature_names].values
    else:
        # フォールバック: 各foldのファイルから読み込む
        print(f"  ワイド形式のCSVが見つかりません。各foldのファイルから読み込みます。")
        loo = KFold(n_splits=len(X), shuffle=False)
        all_shap_values = []
        instance_indices = []
        
        for fold_idx, (train_idx, test_idx) in enumerate(loo.split(X)):
            shap_file_path = os.path.join(shap_values_dir, f"shap_values_fold_{fold_idx:04d}.csv")
            if os.path.exists(shap_file_path):
                shap_df_fold = pd.read_csv(shap_file_path)
                feature_cols = [col for col in shap_df_fold.columns if col != 'instance_idx']
                shap_values_fold = shap_df_fold[feature_cols].values
                if list(feature_cols) != feature_names:
                    shap_values_fold = shap_df_fold[feature_names].values
                all_shap_values.append(shap_values_fold)
                instance_indices.append(test_idx[0])
        
        if len(all_shap_values) == 0:
            print("  エラー: SHAP値ファイルが見つかりませんでした。")
            return
        
        all_shap_combined = np.vstack(all_shap_values)
    
    # 対応する特徴量データを取得
    if len(instance_indices) == len(X):
        all_X_test_combined = X[instance_indices]
    else:
        all_X_test_combined = X
    
    # パターン1: LOOCVの各foldのtestデータのSHAP値を全部まとめたsummary plot
    # 各foldで学習した33個のモデルで、それぞれのtestデータ（1インスタンス）のSHAP値を計算し、全部まとめて可視化
    print(f"\n--- パターン1: LOOCV全foldのtestデータのSHAP値をまとめたsummary plot ---")
    print(f"  説明: 各foldで学習した33個のモデルで、それぞれのtestデータ（1インスタンス）のSHAP値を全部まとめて可視化")
    print(f"  出力ファイル: shap_summary_plot_loocv_all_folds.png")
    all_X_test_combined_df = pd.DataFrame(all_X_test_combined, columns=feature_names)
    all_X_test_combined_disp = all_X_test_combined_df.copy()
    all_X_test_combined_disp.columns = display_feature_names
    
    # パターン1のSHAP分析を実行（全foldのSHAP値をまとめて可視化）
    shap_dir = os.path.join(output_dir, f"shap_analysis_{model_name.lower()}")
    os.makedirs(shap_dir, exist_ok=True)
    
    try:
        # Summary plot（全foldのtestデータのSHAP値をまとめたもの）
        plt.figure(figsize=(12, 10))
        shap.summary_plot(all_shap_combined, all_X_test_combined_disp, show=False, max_display=20)
        plt.title(f'{model_name} - SHAP Summary Plot (LOOCV全foldのtestデータ)\n各foldで学習した33個のモデルで、それぞれのtestデータのSHAP値をまとめたもの\n(positive→ASD, negative→TD)', fontsize=12)
        plt.xlabel('SHAP value (positive→ASD, negative→TD)', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(shap_dir, 'shap_summary_plot_loocv_all_folds.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Created {model_name} SHAP summary plot (LOOCV全foldのtestデータ)")
        
        # Bar plot（全foldのtestデータのSHAP値をまとめたもの）
        plt.figure(figsize=(12, 8))
        shap.summary_plot(all_shap_combined, all_X_test_combined_disp, plot_type="bar", show=False)
        plt.title(f'{model_name} - SHAP Feature Importance (LOOCV全foldのtestデータ)', fontsize=14)
        plt.xlabel('mean |SHAP value|', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(shap_dir, 'shap_feature_importance_loocv_all_folds.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # CSV保存（全foldのtestデータのSHAP値をまとめたもの）
        feature_importance_abs = np.abs(all_shap_combined).mean(0)
        feature_importance_mean = all_shap_combined.mean(0)
        contribution_direction = ['ASD' if x > 0 else 'TD' for x in feature_importance_mean]
        importance_df = pd.DataFrame({
            'feature': display_feature_names,
            'importance_abs': feature_importance_abs,
            'importance_mean': feature_importance_mean,
            'contribution_direction': contribution_direction
        }).sort_values('importance_abs', ascending=False)
        importance_df.to_csv(os.path.join(shap_dir, 'shap_feature_importance_loocv_all_folds.csv'), index=False)
        print(f"Saved LOOCV全foldのtestデータのSHAP値のCSV")
        
    except Exception as e:
        print(f"LOOCV全foldのSHAP値のプロット作成でエラー: {e}")
        import traceback
        traceback.print_exc()
    
    # パターン2: 全データで学習したモデルのSHAP値（CSVから読み込み）
    # 全33インスタンスで学習した1つのモデルで、全33インスタンスのSHAP値を計算
    # 学習データ・テストデータの区別なく、全データで学習したモデルのSHAP値
    print(f"\n--- パターン2: 全データで学習したモデルのSHAP値（CSVから読み込み） ---")
    print(f"  説明: 全33インスタンスで学習した1つのモデルで、全33インスタンスのSHAP値を計算")
    print(f"  出力ファイル: shap_summary_plot_.png")
    shap_full_data_file_path = os.path.join(shap_values_dir, 'shap_values_full_data.csv')
    
    if os.path.exists(shap_full_data_file_path):
        print(f"  全データのSHAP値を読み込み中: {shap_full_data_file_path}")
        shap_full_df = pd.read_csv(shap_full_data_file_path)
        print(f"  SHAP値CSVの形状: {shap_full_df.shape}")
        print(f"  SHAP値CSVの列数: {len(shap_full_df.columns)}")
        print(f"  期待される特徴量数: {len(feature_names)}")
        
        feature_cols = [col for col in shap_full_df.columns if col != 'instance_idx']
        shap_values_full = shap_full_df[feature_cols].values
        if list(feature_cols) != feature_names:
            print(f"  警告: 特徴量名の順序が異なります。順序を調整します。")
            print(f"    CSVの特徴量数: {len(feature_cols)}")
            print(f"    期待される特徴量数: {len(feature_names)}")
            shap_values_full = shap_full_df[feature_names].values
        
        print(f"  SHAP値の形状: {shap_values_full.shape}")
        print(f"  SHAP値の統計: min={shap_values_full.min():.6f}, max={shap_values_full.max():.6f}, mean={shap_values_full.mean():.6f}")
        print(f"  非ゼロ値の数（全インスタンス合計）: {np.count_nonzero(shap_values_full)}")
        print(f"  ゼロ値の割合: {np.count_nonzero(shap_values_full == 0) / shap_values_full.size * 100:.2f}%")
        
        # 全データのSHAP値を使って可視化
        X_full_df = pd.DataFrame(X, columns=feature_names)
        print(f"  特徴量データの形状: {X_full_df.shape}")
        X_full_disp = X_full_df.copy()
        X_full_disp.columns = display_feature_names
        
        # SHAP値と特徴量データの形状が一致することを確認
        if shap_values_full.shape[0] != X_full_disp.shape[0]:
            print(f"  エラー: SHAP値のサンプル数({shap_values_full.shape[0]})と特徴量データのサンプル数({X_full_disp.shape[0]})が一致しません")
        if shap_values_full.shape[1] != X_full_disp.shape[1]:
            print(f"  エラー: SHAP値の特徴量数({shap_values_full.shape[1]})と特徴量データの特徴量数({X_full_disp.shape[1]})が一致しません")
        
        try:
            # Summary plot
            plt.figure(figsize=(12, 10))
            shap.summary_plot(shap_values_full, X_full_disp, show=False, max_display=20)
            plt.title(f'{model_name} - SHAP Summary Plot (全データ)\n全33インスタンスで学習した1つのモデルで、全33インスタンスのSHAP値を計算\n学習データ・テストデータの区別なく、全データで学習したモデルのSHAP値\n(positive→ASD, negative→TD)', fontsize=11)
            plt.xlabel('SHAP value (positive→ASD, negative→TD)', fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(shap_dir, 'shap_summary_plot_.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Created {model_name} SHAP summary plot (全データ)")
            
            # Bar plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values_full, X_full_disp, plot_type="bar", show=False)
            plt.title(f'{model_name} - SHAP Feature Importance (全データ)', fontsize=14)
            plt.xlabel('mean |SHAP value|', fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(shap_dir, 'shap_feature_importance_.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            # CSV保存
            feature_importance_abs = np.abs(shap_values_full).mean(0)
            feature_importance_mean = shap_values_full.mean(0)
            contribution_direction = ['ASD' if x > 0 else 'TD' for x in feature_importance_mean]
            importance_df = pd.DataFrame({
                'feature': display_feature_names,
                'importance_abs': feature_importance_abs,
                'importance_mean': feature_importance_mean,
                'contribution_direction': contribution_direction
            }).sort_values('importance_abs', ascending=False)
            importance_df.to_csv(os.path.join(shap_dir, 'shap_feature_importance_.csv'), index=False)
            print(f"Saved 全データのSHAP値のCSV")
            
        except Exception as e:
            print(f"全データのSHAP値のプロット作成でエラー: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"  警告: 全データのSHAP値ファイルが見つかりません: {shap_full_data_file_path}")
        print("  先にSHAP値の計算を実行してください。")
    
    print(f"\n{model_name}の3パターンのSHAP分析が完了しました")

def perform_shap_analysis_for_best_model(model_name, best_params, X, y, feature_names=None, model_object=None, num_boost_round=None):
    """
    最良のモデルでSHAP分析を実行（後方互換性のため残す）
    """
    if not _HAS_SHAP:
        print("SHAPが利用できないため、SHAP分析をスキップします。")
        return
    
    try:
        # データを分割
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        
        # Feature names aligned with extraction (English names)
        if feature_names is None:
            feature_names = [
            'face_ratio', 'down_ratio', 'nogaze_ratio',
            'avg_face_duration_ratio', 'std_face_duration_ratio', 'max_face_duration_ratio', 'min_face_duration_ratio', 'median_face_duration_ratio',
            'avg_down_duration_ratio', 'std_down_duration_ratio', 'max_down_duration_ratio', 'min_down_duration_ratio', 'median_down_duration_ratio',
            'avg_nogaze_duration_ratio', 'std_nogaze_duration_ratio', 'max_nogaze_duration_ratio', 'min_nogaze_duration_ratio', 'median_nogaze_duration_ratio',
            # speaking
            'speaking_frames_ratio', 'speaking_face_ratio', 'speaking_down_ratio', 'speaking_nogaze_ratio',
            'speaking_avg_face_duration_ratio', 'speaking_std_face_duration_ratio', 'speaking_max_face_duration_ratio', 'speaking_min_face_duration_ratio', 'speaking_median_face_duration_ratio',
            'speaking_avg_down_duration_ratio', 'speaking_std_down_duration_ratio', 'speaking_max_down_duration_ratio', 'speaking_min_down_duration_ratio', 'speaking_median_down_duration_ratio',
            'speaking_avg_nogaze_duration_ratio', 'speaking_std_nogaze_duration_ratio', 'speaking_max_nogaze_duration_ratio', 'speaking_min_nogaze_duration_ratio', 'speaking_median_nogaze_duration_ratio',
            # listening
            'listening_frames_ratio', 'listening_face_ratio', 'listening_down_ratio', 'listening_nogaze_ratio',
            'listening_avg_face_duration_ratio', 'listening_std_face_duration_ratio', 'listening_max_face_duration_ratio', 'listening_min_face_duration_ratio', 'listening_median_face_duration_ratio',
            'listening_avg_down_duration_ratio', 'listening_std_down_duration_ratio', 'listening_max_down_duration_ratio', 'listening_min_down_duration_ratio', 'listening_median_down_duration_ratio',
            'listening_avg_nogaze_duration_ratio', 'listening_std_nogaze_duration_ratio', 'listening_max_nogaze_duration_ratio', 'listening_min_nogaze_duration_ratio', 'listening_median_nogaze_duration_ratio',
            # examiner_pause
            'examiner_pause_frames_ratio', 'examiner_pause_face_ratio', 'examiner_pause_down_ratio', 'examiner_pause_nogaze_ratio',
            'examiner_pause_avg_face_duration_ratio', 'examiner_pause_std_face_duration_ratio', 'examiner_pause_max_face_duration_ratio', 'examiner_pause_min_face_duration_ratio', 'examiner_pause_median_face_duration_ratio',
            'examiner_pause_avg_down_duration_ratio', 'examiner_pause_std_down_duration_ratio', 'examiner_pause_max_down_duration_ratio', 'examiner_pause_min_down_duration_ratio', 'examiner_pause_median_down_duration_ratio',
            'examiner_pause_avg_nogaze_duration_ratio', 'examiner_pause_std_nogaze_duration_ratio', 'examiner_pause_max_nogaze_duration_ratio', 'examiner_pause_min_nogaze_duration_ratio', 'examiner_pause_median_nogaze_duration_ratio',
            # new features
            'face_ratio_speaking_period', 'face_ratio_listening_period', 'face_ratio_examiner_pause_period',
            'face_ratio_delta_speaking_to_listening',
            'latency_speaking_to_listening_mean', 'latency_speaking_to_listening_std', 'latency_speaking_to_listening_min', 'latency_speaking_to_listening_max',
            'latency_listening_to_examiner_pause_mean', 'latency_listening_to_examiner_pause_std', 'latency_listening_to_examiner_pause_min', 'latency_listening_to_examiner_pause_max',
            # transitions
            'transition_face_to_nogaze_frequency', 'transition_nogaze_to_face_frequency', 'transition_face_to_down_frequency',
            'transition_down_to_face_frequency', 'transition_down_to_nogaze_frequency', 'transition_nogaze_to_down_frequency',
            # optional per-minute frequencies
            'face_frequency_per_minute', 'down_frequency_per_minute', 'nogaze_frequency_per_minute'
            ]
            
            # catch22特徴量を動的に追加
            if len(feature_names) < X.shape[1]:
                catch22_count = X.shape[1] - len(feature_names)
                for i in range(catch22_count):
                    feature_names.append(f'catch22_feature_{i+1}')
        else:
            # feature_namesが渡された場合、長さを確認
            if len(feature_names) != X.shape[1]:
                print(f"警告: 特徴量名の数({len(feature_names)})と特徴量の数({X.shape[1]})が一致しません")
                # 不足分を補完
                if len(feature_names) < X.shape[1]:
                    for i in range(len(feature_names), X.shape[1]):
                        feature_names.append(f'feature_{i+1}')
                else:
                    feature_names = feature_names[:X.shape[1]]
        
        # モデルを作成・訓練（RandomForestとLightGBMのみ対応）
        if model_object is not None:
            # 学習済みモデルが渡された場合はそれを使用
            print(f"{model_name}: 渡された学習済みモデルを使用します")
            model = model_object
        else:
            # 学習済みモデルが渡されていない場合は、パラメータから学習
            print(f"{model_name}: パラメータからモデルを学習します")
            if model_name == 'lightgbm':
                # LGBMClassifierを使用（scikit-learnラッパー）
                params = best_params.copy()
                # num_boost_roundパラメータはn_estimatorsに変換
                if num_boost_round is not None:
                    params['n_estimators'] = num_boost_round
                elif 'n_estimators' not in params:
                    params['n_estimators'] = 100
                
                model = LGBMClassifier(**params, objective="binary", metric="None", random_state=42, verbosity=-1)
                model.fit(X_train, y_train)
            elif model_name == 'random_forest':
                model = RandomForestClassifier(**best_params, random_state=42)
                model.fit(X_train, y_train)
            else:
                print(f"SHAP分析対象外のモデル: {model_name}（RandomForestとLightGBMのみ対応）")
                return
        
        # SHAP分析を実行
        # 出力ディレクトリを設定（統合特徴量の場合は別ディレクトリに保存）
        output_dir = "integrated_features_optimization_results"
        os.makedirs(output_dir, exist_ok=True)
        
        importance_df = perform_shap_analysis(model, X_train, X_test, feature_names, model_name, output_dir)
        
        if importance_df is not None:
            print(f"\n{model_name}のSHAP分析が完了しました")
            print("結果は balanced_optimization_results/shap_analysis_* フォルダに保存されました")
        
    except Exception as e:
        print(f"SHAP分析でエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()

def run_shap_analysis_for_models(results, X, y_numeric, model_objects=None, num_boost_rounds=None):
    """
    複数のモデルでSHAP分析を実行（3パターンで出力）
    
    Parameters:
    -----------
    results : dict
        最適化結果の辞書（best_params等を含む）
    X : array-like
        特徴量データ
    y_numeric : array-like
        数値ラベルデータ
    model_objects : dict, optional
        学習済みモデルオブジェクトの辞書（キーはモデル名）
    num_boost_rounds : dict, optional
        LightGBMのブーストラウンド数の辞書（キーはモデル名）
    """
    # feature_namesをresultsから取得（存在する場合）
    feature_names = results.get('feature_names', None)
    
    # model_objectsがNoneの場合は空の辞書として扱う
    if model_objects is None:
        model_objects = {}
    
    # num_boost_roundsがNoneの場合は空の辞書として扱う
    if num_boost_rounds is None:
        num_boost_rounds = {}
    
    # RandomForestとLightGBMでSHAP分析を実行
    for model_key in ['random_forest', 'lightgbm']:
        if model_key in results:
            print(f"\n=== {model_key}でSHAP分析を実行中（3パターン） ===")
            try:
                # モデルオブジェクトとnum_boost_roundを取得
                model_obj = model_objects.get(model_key, None)
                num_boost = num_boost_rounds.get(model_key, None)
                
                # 3パターンのSHAP分析を実行
                perform_shap_analysis_with_loocv(
                    model_key, 
                    results[model_key]['best_params'], 
                    X, 
                    y_numeric,
                    feature_names=feature_names,
                    num_boost_round=num_boost
                )
            except Exception as e:
                print(f"{model_key}のSHAP分析でエラーが発生しました: {e}")
                import traceback
                traceback.print_exc()
