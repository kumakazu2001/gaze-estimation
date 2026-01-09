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
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import lightgbm as lgb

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

def perform_shap_analysis(model, X_train, X_test, feature_names, model_name, output_dir):
    """
    SHAP分析を実行して特徴量の重要度を可視化
    """
    if not _HAS_SHAP:
        print("SHAPが利用できないため、SHAP分析をスキップします。")
        return
    
    try:
        print(f"\n{model_name}のSHAP分析を開始...")
        
        # SHAP Explainerを作成（モデルタイプに応じて、ASD=0クラスで統一）
        try:
            # X_testをDataFrameに変換（色付けの一貫性確保）
            X_test_df = pd.DataFrame(X_test, columns=feature_names)
            # 表示用の列名（番号でなく状態名）
            display_feature_names = _to_display_feature_names(feature_names)
            X_test_disp = X_test_df.copy()
            X_test_disp.columns = display_feature_names
            
            if model_name == 'lightgbm':
                # LightGBM用のTreeExplainer（raw出力で統一）
                explainer = shap.TreeExplainer(model, model_output="raw")
                shap_values = explainer.shap_values(X_test_df)
                print(f"LightGBM SHAP値の型: {type(shap_values)}")
                
                # 二値分類の場合、常にASD(=0)クラスのSHAP値を使用
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]  # クラス0（ASD）のSHAP値
                    print("LightGBM: リスト形式からクラス0（ASD）を選択")
                else:
                    # 単配列の場合、これは通常class=1のマージンなので符号を反転
                    shap_values = -shap_values  # ASD向きに符号反転
                    print("LightGBM: 単配列を符号反転してASD向きに調整")
                    
            elif model_name == 'random_forest':
                # RandomForest用のTreeExplainer（確率SHAPに変更：安定・直感的）
                explainer = shap.TreeExplainer(model, model_output="probability")
                shap_values = explainer.shap_values(X_test_df)
                print(f"RandomForest SHAP値の型: {type(shap_values)}")
                if isinstance(shap_values, list):
                    print(f"RandomForest SHAP値のリスト長: {len(shap_values)}")
                    for i, sv in enumerate(shap_values):
                        print(f"  クラス{i}のSHAP値形状: {np.array(sv).shape if isinstance(sv, (list, np.ndarray)) else 'N/A'}")
                elif isinstance(shap_values, np.ndarray):
                    print(f"RandomForest SHAP値の形状: {shap_values.shape}")
                
                # 二値分類の場合、常にASD(=0)クラスのSHAP値を使用
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]  # クラス0（ASD）のSHAP値
                    print("RandomForest: リスト形式からクラス0（ASD）を選択")
                elif isinstance(shap_values, np.ndarray):
                    # 3次元配列の場合: (n_samples, n_features, n_classes)
                    if shap_values.ndim == 3:
                        shap_values = shap_values[:, :, 0]  # クラス0（ASD）を選択
                        print(f"RandomForest: 3次元配列からクラス0（ASD）を選択、形状: {shap_values.shape}")
                    elif shap_values.ndim == 2:
                        # 2次元配列の場合、そのまま使用（既にクラス0の値）
                        print(f"RandomForest: 2次元配列を使用、形状: {shap_values.shape}")
                    else:
                        print(f"RandomForest: 予期しない形状 {shap_values.shape}")
                
                # 最終的な形状を確認
                shap_values = np.array(shap_values)
                print(f"RandomForest 最終SHAP値形状: {shap_values.shape}")
                print(f"X_test_df形状: {X_test_df.shape}")
                print(f"特徴量数: {len(feature_names)}")
            elif model_name == 'logistic_regression':
                # Logistic Regression用のLinearExplainer（高速）
                # ただし、モデルが標準化されているため、X_trainも標準化されたバージョンを使用
                X_train_df = pd.DataFrame(X_train, columns=feature_names)
                explainer = shap.LinearExplainer(model, X_train_df)
                shap_values = explainer.shap_values(X_test_df)
                print(f"LogisticRegression SHAP値の型: {type(shap_values)}")
                
                # 二値分類の場合、ASD(=0)クラスのSHAP値を使用
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]  # クラス0（ASD）のSHAP値
                    print("LogisticRegression: リスト形式からクラス0（ASD）を選択")
                elif len(shap_values.shape) == 2 and shap_values.shape[1] == 2:
                    # 2列の配列の場合、最初の列（ASD）を使用
                    shap_values = shap_values[:, 0]
                    print("LogisticRegression: 2列配列からクラス0（ASD）を選択")
                else:
                    # 単一の配列の場合、そのまま使用（符号を調整する必要がある場合あり）
                    print("LogisticRegression: 単配列形式を使用")
            elif model_name == 'rusboost':
                # RUSBoostはTreeExplainerがネイティブ対応していないため、KernelExplainerに一本化
                # 背景（baseline）は少数サンプルに縮約（高速化）
                X_train_df = pd.DataFrame(X_train, columns=feature_names)
                
                # 背景はランダムサンプリング（再現性確保）
                bg_size = min(100, len(X_train_df))
                background = X_train_df.sample(bg_size, random_state=42)
                
                # 目的関数は「ASD=0 の確率のみ」を返すスカラー関数にする
                def f_asd_prob(X_):
                    # predict_proba が Nx2 を返す → [:, 0] で ASD=0 を抽出
                    return model.predict_proba(np.array(X_))[:, 0]
                
                explainer = shap.KernelExplainer(f_asd_prob, background)
                # nsamples を小さくして速度と精度のトレードオフ調整
                shap_values = explainer.shap_values(X_test_df, nsamples=100)
                
                # KernelExplainer は 2次元配列（N_samples, N_features）を返す
                # 念のため1次元に崩れた場合も考慮
                shap_values = np.array(shap_values)
                if shap_values.ndim == 1:
                    shap_values = shap_values.reshape(1, -1)
                
                print(f"RUSBoost SHAP値の型: {type(shap_values)}, 形状: {shap_values.shape}")
                print("RUSBoost: KernelExplainerでASD=0の確率に対するSHAP値を計算")
            else:
                # その他のモデル用のExplainer
                explainer = shap.Explainer(model, X_train)
                shap_values = explainer(X_test_df)
                if hasattr(shap_values, 'values'):
                    shap_values = shap_values.values
                    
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
        
        # SHAP値とX_test_dispの形状を確認・修正
        shap_values = np.array(shap_values)
        
        # 3次元配列の場合（n_samples, n_features, n_classes）を2次元に変換
        if shap_values.ndim == 3:
            print(f"3次元配列を検出: {shap_values.shape}")
            # クラス0（ASD）のSHAP値を使用
            shap_values = shap_values[:, :, 0]
            print(f"3次元配列からクラス0（ASD）を選択、形状: {shap_values.shape}")
        
        # 形状を確実に2次元配列（n_samples, n_features）にする
        if shap_values.ndim == 1:
            # 1次元配列の場合、2次元に変換
            if len(shap_values) == len(feature_names):
                # 1サンプル分のSHAP値の場合
                shap_values = shap_values.reshape(1, -1)
                print(f"1次元配列を2次元に変換: {shap_values.shape}")
            elif len(shap_values) == X_test_df.shape[0] * X_test_df.shape[1]:
                # フラット化された配列の場合
                shap_values = shap_values.reshape(X_test_df.shape[0], X_test_df.shape[1])
                print(f"フラット化された配列を2次元に変換: {shap_values.shape}")
            else:
                print(f"警告: SHAP値の形状が予期しない形式です: {shap_values.shape}")
        
        # 形状の整合性チェックと修正
        if shap_values.ndim == 2:
            n_samples, n_features = shap_values.shape
            print(f"SHAP値の形状: {shap_values.shape} (サンプル数: {n_samples}, 特徴量数: {n_features})")
            print(f"X_test_dfの形状: {X_test_df.shape} (サンプル数: {X_test_df.shape[0]}, 特徴量数: {X_test_df.shape[1]})")
            print(f"期待される特徴量数: {len(feature_names)}")
            
            # サンプル数の確認
            if n_samples != X_test_df.shape[0]:
                print(f"警告: SHAP値のサンプル数({n_samples})とX_test_dfのサンプル数({X_test_df.shape[0]})が一致しません")
                min_samples = min(n_samples, X_test_df.shape[0])
                shap_values = shap_values[:min_samples, :]
                X_test_df = X_test_df.iloc[:min_samples, :]
                X_test_disp = X_test_disp.iloc[:min_samples, :]
                print(f"サンプル数を{min_samples}に調整しました")
            
            # 特徴量数の確認と修正
            if n_features != X_test_df.shape[1]:
                print(f"警告: SHAP値の特徴量数({n_features})とX_test_dfの特徴量数({X_test_df.shape[1]})が一致しません")
                min_features = min(n_features, X_test_df.shape[1], len(feature_names))
                shap_values = shap_values[:, :min_features]
                X_test_df = X_test_df.iloc[:, :min_features]
                X_test_disp = X_test_disp.iloc[:, :min_features]
                feature_names = feature_names[:min_features]
                display_feature_names = display_feature_names[:min_features]
                print(f"特徴量数を{min_features}に調整しました")
            
            # 最終的な形状を確認
            print(f"最終的なSHAP値形状: {shap_values.shape}")
            print(f"最終的なX_test_disp形状: {X_test_disp.shape}")
            print(f"最終的な特徴量数: {len(feature_names)}")
        else:
            print(f"エラー: SHAP値が2次元配列ではありません: {shap_values.shape}")
            return None
        
        # X_test_dispの列名を確実に設定（形状調整後に再設定）
        X_test_disp.columns = display_feature_names[:X_test_disp.shape[1]]
        
        # 1. 寄与の方向を表示するサマリープロット（メイン）
        try:
            plt.figure(figsize=(12, 10))
            # summary_plotにはSHAP値と特徴量データ（DataFrame）を渡す
            # X_test_dispの列名が特徴量名として使用される
            shap.summary_plot(shap_values, X_test_disp, show=False, max_display=min(50, len(display_feature_names)))
            plt.title(f'{model_name} - SHAP Summary Plot\n(positive→ASD, negative→TD)', fontsize=14)
            plt.xlabel('SHAP value (positive→ASD, negative→TD)', fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(shap_dir, 'shap_summary_plot.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Created {model_name} SHAP summary plot with {X_test_disp.shape[1]} features")
        except Exception as e:
            print(f"{model_name}のサマリープロット作成でエラー: {e}")
            import traceback
            traceback.print_exc()
        
        # 2. 特徴量重要度のバープロット（絶対値）
        try:
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_test_disp, plot_type="bar", show=False, max_display=min(50, len(display_feature_names)))
            plt.title(f'{model_name} - SHAP Feature Importance (|SHAP|)', fontsize=14)
            plt.xlabel('mean |SHAP value|', fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(shap_dir, 'shap_feature_importance.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Created {model_name} SHAP feature-importance bar plot with {X_test_disp.shape[1]} features")
        except Exception as e:
            print(f"{model_name}のバープロット作成でエラー: {e}")
            import traceback
            traceback.print_exc()
        
        # 形状を再確認（後続処理用）
        print(f"後続処理用のSHAP値形状: {shap_values.shape}")
        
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
            plt.title(f'{model_name} - Contribution direction\n(red:ASD, blue:TD)', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(shap_dir, 'shap_contribution_direction.png'), dpi=300, bbox_inches='tight')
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
            
            csv_path = os.path.join(shap_dir, 'shap_feature_importance.csv')
            importance_df.to_csv(csv_path, index=False)
            print(f"Saved feature-importance CSV for {model_name}: {csv_path}")
            
            # 5. 個別サンプルのSHAP値を保存（上位10サンプル）
            if len(shap_array.shape) == 2 and shap_array.shape[0] >= 10:
                print(f"Saving per-sample SHAP values for {model_name}...")
                sample_shap_df = pd.DataFrame(
                    shap_array[:10], 
                    columns=_to_display_feature_names(feature_names[:shap_array.shape[1]]),
                    index=[f'Sample_{i+1}' for i in range(10)]
                )
                sample_csv_path = os.path.join(shap_dir, 'shap_sample_values.csv')
                sample_shap_df.to_csv(sample_csv_path)
                print(f"Saved per-sample SHAP values: {sample_csv_path}")
                
                # 各サンプルの寄与方向も保存
                sample_direction_df = pd.DataFrame(
                    [['ASD' if x > 0 else 'TD' for x in row] for row in shap_array[:10]],
                    columns=_to_display_feature_names(feature_names[:shap_array.shape[1]]),
                    index=[f'Sample_{i+1}' for i in range(10)]
                )
                direction_csv_path = os.path.join(shap_dir, 'shap_sample_directions.csv')
                sample_direction_df.to_csv(direction_csv_path)
                print(f"Saved per-sample contribution directions: {direction_csv_path}")
            else:
                print(f"{model_name}のサンプル数が不足しています: {shap_array.shape}")
        except Exception as e:
            print(f"{model_name}の特徴量重要度計算でエラー: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        print(f"Saved SHAP analysis results to {shap_dir}")
        
        # 上位10の重要特徴量を表示（寄与の方向を含む）
        print(f"\n{model_name} - Top 10 important features (with direction):")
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

def perform_shap_analysis_for_best_model(model_name, best_params, X, y):
    """
    最良のモデルでSHAP分析を実行
    """
    if not _HAS_SHAP:
        print("SHAPが利用できないため、SHAP分析をスキップします。")
        return
    
    try:
        # データを分割
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        
        # Feature names aligned with extraction (English names)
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
        
        # モデルを作成・訓練
        if model_name == 'lightgbm':
            model = lgb.LGBMClassifier(**best_params, random_state=42, verbose=-1)
        elif model_name == 'random_forest':
            model = RandomForestClassifier(**best_params, random_state=42)
        elif model_name == 'logistic_regression':
            # Logistic Regression用のパラメータ設定
            params = best_params.copy()
            # penaltyとsolverの組み合わせをチェック
            if params.get('penalty') == 'l1' and params.get('solver') not in ['liblinear', 'saga']:
                params['solver'] = 'liblinear'
            elif params.get('penalty') == 'elasticnet' and params.get('solver') != 'saga':
                params['solver'] = 'saga'
            elif params.get('penalty') == 'l2' and params.get('solver') == 'liblinear':
                params['solver'] = 'lbfgs'
            model = LogisticRegression(**params, random_state=42)
        elif model_name == 'rusboost':
            # RUSBoost用のモデル作成
            try:
                from imblearn.ensemble import RUSBoostClassifier
            except ImportError:
                print("imbalanced-learnがインストールされていません。RUSBoostのSHAP分析をスキップします。")
                return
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
        else:
            print(f"SHAP分析対象外のモデル: {model_name}")
            return
        
        # モデルを訓練
        if model_name == 'logistic_regression':
            # Logistic Regressionの場合は標準化が必要
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            model.fit(X_train_scaled, y_train)
            # SHAP分析用に標準化されたデータを使用
            X_train_for_shap = X_train_scaled
            X_test_for_shap = X_test_scaled
        else:
            model.fit(X_train, y_train)
            X_train_for_shap = X_train
            X_test_for_shap = X_test
        
        # SHAP分析を実行
        output_dir = "balanced_optimization_results"
        os.makedirs(output_dir, exist_ok=True)
        
        importance_df = perform_shap_analysis(model, X_train_for_shap, X_test_for_shap, feature_names, model_name, output_dir)
        
        if importance_df is not None:
            print(f"\n{model_name}のSHAP分析が完了しました")
            print("結果は balanced_optimization_results/shap_analysis_* フォルダに保存されました")
        
    except Exception as e:
        print(f"SHAP分析でエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()

def run_shap_analysis_for_models(results, X, y_numeric):
    """
    複数のモデルでSHAP分析を実行
    """
    # すべての利用可能なモデルでSHAP分析を実行
    for model_key in ['logistic_regression', 'lightgbm', 'random_forest', 'rusboost']:
        if model_key in results:
            print(f"\n=== {model_key}でSHAP分析を実行中 ===")
            try:
                perform_shap_analysis_for_best_model(
                    model_key, 
                    results[model_key]['best_params'], 
                    X, 
                    y_numeric
                )
            except Exception as e:
                print(f"{model_key}のSHAP分析でエラーが発生しました: {e}")
                import traceback
                traceback.print_exc()

