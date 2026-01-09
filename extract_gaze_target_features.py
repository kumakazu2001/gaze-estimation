#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gaze_targetの特徴量抽出スクリプト
anotated-csvフォルダ内のCSVファイルからgaze_targetの特徴量を抽出し、
各ファイルごとに結果を保存します。
"""

import pandas as pd
import numpy as np
import os
import glob
import re
from pathlib import Path
try:
    from catch22 import catch22_all
    _HAS_CATCH22 = True
except ImportError:
    _HAS_CATCH22 = False
    print("警告: catch22がインストールされていません。pip install catch22でインストールしてください。")

def extract_label_from_filename(filename):
    """
    ファイル名からASD/TDラベルを抽出
    ファイル名の形式: heatmap_analysis_person2_on_person1_28-26-0-5-2-0-e-5-30.csv
    または: merged_heatmap_analysis_283-35-1-12-0-4-a-5-60.csv
    後ろから5つ目の数字: 2=TD, 0=ASD
    """
    # ファイル名から拡張子を除去
    filename_without_ext = filename.replace('.csv', '')
    
    # ハイフンで分割
    parts = filename_without_ext.split('-')
    
    if len(parts) >= 5:
        # 後ろから5つ目の数字を取得
        label_digit = parts[-5]
        try:
            label_value = int(label_digit)
            if label_value == 2:
                return 'TD'
            elif label_value == 0:
                return 'ASD'
            else:
                return None
        except ValueError:
            return None
    
    return None

def extract_gaze_features(csv_file_path):
    """
    単一のCSVファイルからgaze_targetの特徴量を抽出
    
    Args:
        csv_file_path (str): CSVファイルのパス
        
    Returns:
        dict: 抽出された特徴量の辞書
    """
    try:
        # CSVファイルを読み込み
        df = pd.read_csv(csv_file_path)
        
        if 'gaze_target' not in df.columns:
            print(f"警告: {csv_file_path} にgaze_target列が見つかりません")
            return None
            
        # 基本統計
        total_frames = len(df)
        face_gaze_count = len(df[df['gaze_target'] == 1])  # 顔を見ている
        body_gaze_count = len(df[df['gaze_target'] == 2])  # 検査者の体を見ている
        down_gaze_count = len(df[df['gaze_target'] == 5])  # 下を見ている
        no_gaze_count = len(df[df['gaze_target'] == 6])    # どこも見ていない
        
        # 総顔を見ている割合（分母: 全フレーム数）
        face_gaze_ratio = face_gaze_count / total_frames if total_frames > 0 else 0
        
        # 各状態の継続時間の計算
        def calculate_sequences(gaze_target_value):
            sequences = []
            current_sequence_length = 0
            
            for gaze_target in df['gaze_target']:
                if gaze_target == gaze_target_value:
                    current_sequence_length += 1
                else:
                    if current_sequence_length > 0:
                        sequences.append(current_sequence_length)
                        current_sequence_length = 0
            
            # 最後のシーケンスが該当状態で終わっている場合
            if current_sequence_length > 0:
                sequences.append(current_sequence_length)
            
            return sequences
        
        # 顔を見ている継続時間の計算
        face_gaze_sequences = calculate_sequences(1)
        
        # 検査者の体を見ている継続時間の計算
        body_gaze_sequences = calculate_sequences(2)
        
        # 下を見ている継続時間の計算
        down_gaze_sequences = calculate_sequences(5)
        
        # どこも見ていない継続時間の計算
        no_gaze_sequences = calculate_sequences(6)
        
        # 継続時間の統計計算関数
        def calculate_sequence_stats(sequences):
            if sequences:
                return {
                    'avg': np.mean(sequences),
                    'std': np.std(sequences),
                    'max': np.max(sequences),
                    'min': np.min(sequences),
                    'median': np.median(sequences)
                }
            else:
                return {
                    'avg': 0,
                    'std': 0,
                    'max': 0,
                    'min': 0,
                    'median': 0
                }
        
        # 各状態の継続時間統計
        face_gaze_stats = calculate_sequence_stats(face_gaze_sequences)
        body_gaze_stats = calculate_sequence_stats(body_gaze_sequences)
        down_gaze_stats = calculate_sequence_stats(down_gaze_sequences)
        no_gaze_stats = calculate_sequence_stats(no_gaze_sequences)
        
        # 各状態の割合計算（分母: 全フレーム数）
        body_gaze_ratio = body_gaze_count / total_frames if total_frames > 0 else 0
        down_gaze_ratio = down_gaze_count / total_frames if total_frames > 0 else 0
        no_gaze_ratio = no_gaze_count / total_frames if total_frames > 0 else 0
        
        # turn=3をturn=4に置き換えてから処理（turn=3とturn=4を同一として扱う）
        df_processed = df.copy()
        if 'turn' in df_processed.columns:
            df_processed['turn'] = df_processed['turn'].replace(3, 4)  # turn=3をturn=4に置き換え
        
        # turn=2の時のgaze_target分布を分析（検査者が質問しているのを聞いている状態）
        turn_2_data = df_processed[df_processed['turn'] == 2] if 'turn' in df_processed.columns else pd.DataFrame()
        turn_2_total_frames = len(turn_2_data)
        
        # turn=1の時のgaze_target分布を分析
        turn_1_data = df_processed[df_processed['turn'] == 1] if 'turn' in df_processed.columns else pd.DataFrame()
        turn_1_total_frames = len(turn_1_data)
        
        # turn=4の時のgaze_target分布を分析（検査者が質問し終わって被験者が考えるまでの"間"）
        turn_4_data = df_processed[df_processed['turn'] == 4] if 'turn' in df_processed.columns else pd.DataFrame()
        turn_4_total_frames = len(turn_4_data)
        
        # turn=1の特徴量計算
        if turn_1_total_frames > 0:
            turn_1_face_gaze_count = len(turn_1_data[turn_1_data['gaze_target'] == 1])
            turn_1_body_gaze_count = len(turn_1_data[turn_1_data['gaze_target'] == 2])
            turn_1_down_gaze_count = len(turn_1_data[turn_1_data['gaze_target'] == 5])
            turn_1_no_gaze_count = len(turn_1_data[turn_1_data['gaze_target'] == 6])
            
            # turn=1の各状態の割合（分母: turn=1の総フレーム数）
            turn_1_face_gaze_ratio = turn_1_face_gaze_count / turn_1_total_frames
            turn_1_body_gaze_ratio = turn_1_body_gaze_count / turn_1_total_frames
            turn_1_down_gaze_ratio = turn_1_down_gaze_count / turn_1_total_frames
            turn_1_no_gaze_ratio = turn_1_no_gaze_count / turn_1_total_frames
        else:
            turn_1_face_gaze_ratio = 0
            turn_1_body_gaze_ratio = 0
            turn_1_down_gaze_ratio = 0
            turn_1_no_gaze_ratio = 0
        
        # turn=2の特徴量計算
        if turn_2_total_frames > 0:
            turn_2_face_gaze_count = len(turn_2_data[turn_2_data['gaze_target'] == 1])
            turn_2_body_gaze_count = len(turn_2_data[turn_2_data['gaze_target'] == 2])
            turn_2_down_gaze_count = len(turn_2_data[turn_2_data['gaze_target'] == 5])
            turn_2_no_gaze_count = len(turn_2_data[turn_2_data['gaze_target'] == 6])
            
            # turn=2の各状態の割合（分母: turn=2の総フレーム数）
            turn_2_face_gaze_ratio = turn_2_face_gaze_count / turn_2_total_frames
            turn_2_body_gaze_ratio = turn_2_body_gaze_count / turn_2_total_frames
            turn_2_down_gaze_ratio = turn_2_down_gaze_count / turn_2_total_frames
            turn_2_no_gaze_ratio = turn_2_no_gaze_count / turn_2_total_frames
        else:
            turn_2_face_gaze_ratio = 0
            turn_2_body_gaze_ratio = 0
            turn_2_down_gaze_ratio = 0
            turn_2_no_gaze_ratio = 0
        
        # turn=4の特徴量計算
        if turn_4_total_frames > 0:
            turn_4_face_gaze_count = len(turn_4_data[turn_4_data['gaze_target'] == 1])
            turn_4_body_gaze_count = len(turn_4_data[turn_4_data['gaze_target'] == 2])
            turn_4_down_gaze_count = len(turn_4_data[turn_4_data['gaze_target'] == 5])
            turn_4_no_gaze_count = len(turn_4_data[turn_4_data['gaze_target'] == 6])
            
            # turn=4の各状態の割合（分母: turn=4の総フレーム数）
            turn_4_face_gaze_ratio = turn_4_face_gaze_count / turn_4_total_frames
            turn_4_body_gaze_ratio = turn_4_body_gaze_count / turn_4_total_frames
            turn_4_down_gaze_ratio = turn_4_down_gaze_count / turn_4_total_frames
            turn_4_no_gaze_ratio = turn_4_no_gaze_count / turn_4_total_frames
        else:
            turn_4_face_gaze_ratio = 0
            turn_4_body_gaze_ratio = 0
            turn_4_down_gaze_ratio = 0
            turn_4_no_gaze_ratio = 0
        
        # turn=1の継続時間統計を計算
        if turn_1_total_frames > 0:
            def calculate_turn_1_sequences(gaze_target_value):
                sequences = []
                current_sequence_length = 0
                
                for _, row in turn_1_data.iterrows():
                    if row['gaze_target'] == gaze_target_value:
                        current_sequence_length += 1
                    else:
                        if current_sequence_length > 0:
                            sequences.append(current_sequence_length)
                            current_sequence_length = 0
                
                if current_sequence_length > 0:
                    sequences.append(current_sequence_length)
                
                return sequences
            
            turn_1_face_gaze_sequences = calculate_turn_1_sequences(1)
            turn_1_body_gaze_sequences = calculate_turn_1_sequences(2)
            turn_1_down_gaze_sequences = calculate_turn_1_sequences(5)
            turn_1_no_gaze_sequences = calculate_turn_1_sequences(6)
            
            turn_1_face_gaze_stats = calculate_sequence_stats(turn_1_face_gaze_sequences)
            turn_1_body_gaze_stats = calculate_sequence_stats(turn_1_body_gaze_sequences)
            turn_1_down_gaze_stats = calculate_sequence_stats(turn_1_down_gaze_sequences)
            turn_1_no_gaze_stats = calculate_sequence_stats(turn_1_no_gaze_sequences)
        else:
            turn_1_face_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
            turn_1_body_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
            turn_1_down_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
            turn_1_no_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
        
        # turn=2の継続時間統計を計算
        if turn_2_total_frames > 0:
            def calculate_turn_2_sequences(gaze_target_value):
                sequences = []
                current_sequence_length = 0
                
                for _, row in turn_2_data.iterrows():
                    if row['gaze_target'] == gaze_target_value:
                        current_sequence_length += 1
                    else:
                        if current_sequence_length > 0:
                            sequences.append(current_sequence_length)
                            current_sequence_length = 0
                
                if current_sequence_length > 0:
                    sequences.append(current_sequence_length)
                
                return sequences
            
            turn_2_face_gaze_sequences = calculate_turn_2_sequences(1)
            turn_2_body_gaze_sequences = calculate_turn_2_sequences(2)
            turn_2_down_gaze_sequences = calculate_turn_2_sequences(5)
            turn_2_no_gaze_sequences = calculate_turn_2_sequences(6)
            
            turn_2_face_gaze_stats = calculate_sequence_stats(turn_2_face_gaze_sequences)
            turn_2_body_gaze_stats = calculate_sequence_stats(turn_2_body_gaze_sequences)
            turn_2_down_gaze_stats = calculate_sequence_stats(turn_2_down_gaze_sequences)
            turn_2_no_gaze_stats = calculate_sequence_stats(turn_2_no_gaze_sequences)
        else:
            turn_2_face_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
            turn_2_body_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
            turn_2_down_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
            turn_2_no_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
        
        # turn=4の継続時間統計を計算
        if turn_4_total_frames > 0:
            def calculate_turn_4_sequences(gaze_target_value):
                sequences = []
                current_sequence_length = 0
                
                for _, row in turn_4_data.iterrows():
                    if row['gaze_target'] == gaze_target_value:
                        current_sequence_length += 1
                    else:
                        if current_sequence_length > 0:
                            sequences.append(current_sequence_length)
                            current_sequence_length = 0
                
                if current_sequence_length > 0:
                    sequences.append(current_sequence_length)
                
                return sequences
            
            turn_4_face_gaze_sequences = calculate_turn_4_sequences(1)
            turn_4_body_gaze_sequences = calculate_turn_4_sequences(2)
            turn_4_down_gaze_sequences = calculate_turn_4_sequences(5)
            turn_4_no_gaze_sequences = calculate_turn_4_sequences(6)
            
            turn_4_face_gaze_stats = calculate_sequence_stats(turn_4_face_gaze_sequences)
            turn_4_body_gaze_stats = calculate_sequence_stats(turn_4_body_gaze_sequences)
            turn_4_down_gaze_stats = calculate_sequence_stats(turn_4_down_gaze_sequences)
            turn_4_no_gaze_stats = calculate_sequence_stats(turn_4_no_gaze_sequences)
        else:
            turn_4_face_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
            turn_4_body_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
            turn_4_down_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
            turn_4_no_gaze_stats = {'avg': 0, 'std': 0, 'max': 0, 'min': 0, 'median': 0}
        
        # フレームレートをファイル名から抽出
        def extract_framerate_from_filename(filename):
            """ファイル名からフレームレートを抽出"""
            import re
            # パターン: 数字-数字-数字-数字-数字-数字-文字-数字-フレームレート
            pattern = r'(\d+-\d+-\d+-\d+-\d+-\d+-\w+-\d+)-(\d+)$'
            match = re.search(pattern, filename)
            if match:
                return int(match.group(2))
            return 30  # デフォルトは30fps
        
        framerate = extract_framerate_from_filename(os.path.basename(csv_file_path))
        
        # 動画の長さを推定（フレームレートを使用）
        video_duration_minutes = total_frames / (framerate * 60) if total_frames > 0 else 0
        
        # 各状態の発生頻度（1分当たり）
        face_gaze_frequency = len(face_gaze_sequences) / video_duration_minutes if video_duration_minutes > 0 else 0
        body_gaze_frequency = len(body_gaze_sequences) / video_duration_minutes if video_duration_minutes > 0 else 0
        down_gaze_frequency = len(down_gaze_sequences) / video_duration_minutes if video_duration_minutes > 0 else 0
        no_gaze_frequency = len(no_gaze_sequences) / video_duration_minutes if video_duration_minutes > 0 else 0
        
        # 状態間の遷移確率（条件付き確率）を計算
        def calculate_transition_count(from_state, to_state):
            """特定の遷移（A→B）の回数を計算"""
            transitions = 0
            for i in range(len(df['gaze_target']) - 1):
                if df['gaze_target'].iloc[i] == from_state and df['gaze_target'].iloc[i + 1] == to_state:
                    transitions += 1
            return transitions
        
        def calculate_total_transitions_from_state(from_state):
            """状態Aから始まる全遷移回数を計算（Aから他の状態への遷移の合計）"""
            total = 0
            for i in range(len(df['gaze_target']) - 1):
                if df['gaze_target'].iloc[i] == from_state:
                    # 次の状態が異なる場合のみ遷移としてカウント
                    if df['gaze_target'].iloc[i + 1] != from_state:
                        total += 1
            return total
        
        def calculate_transition_probability(from_state, to_state):
            """
            遷移確率（条件付き確率）を計算
            P(A → B) = (AからBへの遷移回数) / (Aから始まる全遷移の合計回数)
            """
            transition_count = calculate_transition_count(from_state, to_state)
            total_from_state = calculate_total_transitions_from_state(from_state)
            
            if total_from_state > 0:
                return transition_count / total_from_state
            else:
                return 0.0  # その状態から遷移がなかった場合は0を返す
        
        # catch22特徴量を計算（離散値でも使用可能な特徴量のみ）
        def calculate_catch22_features(gaze_series):
            """catch22特徴量を計算（離散値対応の特徴量のみ）"""
            if not _HAS_CATCH22 or len(gaze_series) < 22:
                return {}
            
            try:
                # gaze_targetを数値に変換（1=顔を見ている, 2=体を見ている, 5=下を見ている, 6=どこも見ていない）
                gaze_numeric = gaze_series.values.astype(float)
                
                # 離散値でも使用可能なcatch22特徴量のリスト（厳選）
                discrete_safe_features = [
                    # ヒストグラム関連（離散値に最適）
                    'DN_HistogramMode_5', 'DN_HistogramMode_10', 'DN_HistogramMode_20',
                    
                    # バイナリ統計（0/1の連続パターン分析）
                    'SB_BinaryStats_diff_longstretch0', 'SB_BinaryStats_mean_longstretch0',
                    
                    # モチーフ分析（パターン頻度）
                    'SB_MotifThree_quantile_hh', 'SB_MotifThree_quantile_hl', 
                    'SB_MotifThree_quantile_lh', 'SB_MotifThree_quantile_ll',
                    
                    # フラクタル分析（離散値でも適用可能）
                    'SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1', 'SC_FluctAnal_2_dfa_50_1_2_logi_prop_r2',
                    
                    # 自己相関（離散値でも意味を持つ）
                    'CO_Embed2_Dist_tau_d_expfit_meandiff', 'CO_Embed2_Dist_tau_d_expfit_stddiff',
                    
                    # 相互情報（離散値でも計算可能）
                    'IN_AutoMutualInfoStats_40_gaussian_fmmi', 'IN_AutoMutualInfoStats_40_gaussian_fmmi_std'
                ]
                
                # 全catch22特徴量を計算
                catch22_result = catch22_all(gaze_numeric)
                
                # 離散値対応の特徴量のみを抽出
                filtered_result = {}
                for feature_name in discrete_safe_features:
                    if feature_name in catch22_result:
                        try:
                            value = catch22_result[feature_name]
                            # NaNや無限大の値をチェック
                            if not (np.isnan(value) or np.isinf(value)):
                                filtered_result[feature_name] = value
                        except Exception as e:
                            print(f"警告: {feature_name}の値が無効です: {e}")
                            continue
                
                return filtered_result
            except Exception as e:
                print(f"catch22計算エラー: {e}")
                return {}
        
        # 新しい特徴量を計算
        def calculate_new_features(df, framerate):
            """新しい特徴量を計算"""
            features = {}
            
            # turn=1,2,4の開始・終了位置を特定（turn=3はturn=4に置き換え済み）
            turn_1_indices = df[df['turn'] == 1].index
            turn_2_indices = df[df['turn'] == 2].index
            turn_4_indices = df[df['turn'] == 4].index
            
            # Face比率の変化量 (ΔFace) - 各turn間の変化
            # turn=1からturn=2への変化
            if len(turn_1_indices) > 0 and len(turn_2_indices) > 0:
                turn_1_data_period = df.iloc[turn_1_indices[0]:turn_1_indices[-1]+1]
                # turn=1のFace比率（分母: turn=1のフレーム数）
                turn_1_face_ratio = len(turn_1_data_period[turn_1_data_period['gaze_target'] == 1]) / len(turn_1_data_period) if len(turn_1_data_period) > 0 else 0
                
                turn_2_data_period = df.iloc[turn_2_indices[0]:turn_2_indices[-1]+1]
                # turn=2のFace比率（分母: turn=2のフレーム数）
                turn_2_face_ratio = len(turn_2_data_period[turn_2_data_period['gaze_target'] == 1]) / len(turn_2_data_period) if len(turn_2_data_period) > 0 else 0
                
                features['face_ratio_delta_turn1_to_turn2'] = turn_2_face_ratio - turn_1_face_ratio
            else:
                features['face_ratio_delta_turn1_to_turn2'] = 0
            
            
            return features
        
        # 遷移確率（条件付き確率）の計算
        # P(A → B) = (AからBへの遷移回数) / (Aから始まる全遷移の合計回数)
        transition_1_to_2 = calculate_transition_probability(1, 2)  # 顔を見ている → 体を見ている
        transition_2_to_1 = calculate_transition_probability(2, 1)  # 体を見ている → 顔を見ている
        transition_1_to_6 = calculate_transition_probability(1, 6)  # 顔を見ている → どこも見ていない
        transition_6_to_1 = calculate_transition_probability(6, 1)  # どこも見ていない → 顔を見ている
        transition_1_to_5 = calculate_transition_probability(1, 5)  # 顔を見ている → 下を見ている
        transition_5_to_1 = calculate_transition_probability(5, 1)  # 下を見ている → 顔を見ている
        transition_2_to_5 = calculate_transition_probability(2, 5)  # 体を見ている → 下を見ている
        transition_5_to_2 = calculate_transition_probability(5, 2)  # 下を見ている → 体を見ている
        transition_2_to_6 = calculate_transition_probability(2, 6)  # 体を見ている → どこも見ていない
        transition_6_to_2 = calculate_transition_probability(6, 2)  # どこも見ていない → 体を見ている
        transition_5_to_6 = calculate_transition_probability(5, 6)  # 下を見ている → どこも見ていない
        transition_6_to_5 = calculate_transition_probability(6, 5)  # どこも見ていない → 下を見ている
        
        # 新しい特徴量を計算（turn=3をturn=4に置き換えたデータを使用）
        new_features = calculate_new_features(df_processed, framerate)
        
        # catch22特徴量を計算
        catch22_features = calculate_catch22_features(df['gaze_target'])
        
        # ファイル名からラベルを抽出
        filename = os.path.basename(csv_file_path)
        label = extract_label_from_filename(filename)
        
        # 特徴量を辞書にまとめる
        features = {
            'file_name': filename,
            'label': label,  # ASD/TDラベルを追加
            'framerate': framerate,
            'video_duration_minutes': video_duration_minutes,
            # gaze_target (1:face, 2:body, 5:down, 6:nogaze)
            'face_count': face_gaze_count,
            'body_count': body_gaze_count,
            'down_count': down_gaze_count,
            'nogaze_count': no_gaze_count,
            'face_ratio': face_gaze_ratio,
            'body_ratio': body_gaze_ratio,
            'down_ratio': down_gaze_ratio,
            'nogaze_ratio': no_gaze_ratio,
            
            # 顔を見ている継続時間特徴量（生のフレーム数）
            'face_sequences_count': len(face_gaze_sequences),
            'avg_face_duration': face_gaze_stats['avg'],
            'std_face_duration': face_gaze_stats['std'],
            'max_face_duration': face_gaze_stats['max'],
            'min_face_duration': face_gaze_stats['min'],
            'median_face_duration': face_gaze_stats['median'],
            'face_frequency_per_minute': face_gaze_frequency,
            
            # 検査者の体を見ている継続時間特徴量（生のフレーム数）
            'body_sequences_count': len(body_gaze_sequences),
            'avg_body_duration': body_gaze_stats['avg'],
            'std_body_duration': body_gaze_stats['std'],
            'max_body_duration': body_gaze_stats['max'],
            'min_body_duration': body_gaze_stats['min'],
            'median_body_duration': body_gaze_stats['median'],
            'body_frequency_per_minute': body_gaze_frequency,
            
            # 下を見ている継続時間特徴量（生のフレーム数）
            'down_sequences_count': len(down_gaze_sequences),
            'avg_down_duration': down_gaze_stats['avg'],
            'std_down_duration': down_gaze_stats['std'],
            'max_down_duration': down_gaze_stats['max'],
            'min_down_duration': down_gaze_stats['min'],
            'median_down_duration': down_gaze_stats['median'],
            'down_frequency_per_minute': down_gaze_frequency,
            
            # どこも見ていない継続時間特徴量（生のフレーム数）
            'nogaze_sequences_count': len(no_gaze_sequences),
            'avg_nogaze_duration': no_gaze_stats['avg'],
            'std_nogaze_duration': no_gaze_stats['std'],
            'max_nogaze_duration': no_gaze_stats['max'],
            'min_nogaze_duration': no_gaze_stats['min'],
            'median_nogaze_duration': no_gaze_stats['median'],
            'nogaze_frequency_per_minute': no_gaze_frequency,
            
            # 状態間遷移確率特徴量（条件付き確率）
            # P(A → B) = (AからBへの遷移回数) / (Aから始まる全遷移の合計回数)
            'transition_face_to_body_probability': transition_1_to_2,  # 1(face) → 2(body)
            'transition_body_to_face_probability': transition_2_to_1,  # 2(body) → 1(face)
            'transition_face_to_nogaze_probability': transition_1_to_6,  # 1(face) → 6(nogaze)
            'transition_nogaze_to_face_probability': transition_6_to_1,  # 6(nogaze) → 1(face)
            'transition_face_to_down_probability': transition_1_to_5,  # 1(face) → 5(down)
            'transition_down_to_face_probability': transition_5_to_1,  # 5(down) → 1(face)
            'transition_body_to_down_probability': transition_2_to_5,  # 2(body) → 5(down)
            'transition_down_to_body_probability': transition_5_to_2,  # 5(down) → 2(body)
            'transition_body_to_nogaze_probability': transition_2_to_6,  # 2(body) → 6(nogaze)
            'transition_nogaze_to_body_probability': transition_6_to_2,  # 6(nogaze) → 2(body)
            'transition_down_to_nogaze_probability': transition_5_to_6,  # 5(down) → 6(nogaze)
            'transition_nogaze_to_down_probability': transition_6_to_5,  # 6(nogaze) → 5(down)
            
        # turn=1の特徴量
        'speaking_frames_ratio': turn_1_total_frames / total_frames if total_frames > 0 else 0,  # 分母: 全フレーム数
        'speaking_face_ratio': turn_1_face_gaze_ratio,  # 分母: turn=1の総フレーム数
        'speaking_body_ratio': turn_1_body_gaze_ratio,  # 分母: turn=1の総フレーム数
        'speaking_down_ratio': turn_1_down_gaze_ratio,  # 分母: turn=1の総フレーム数
        'speaking_nogaze_ratio': turn_1_no_gaze_ratio,  # 分母: turn=1の総フレーム数
        
        # turn=2の特徴量
        'listening_frames_ratio': turn_2_total_frames / total_frames if total_frames > 0 else 0,  # 分母: 全フレーム数
        'listening_face_ratio': turn_2_face_gaze_ratio,  # 分母: turn=2の総フレーム数
        'listening_body_ratio': turn_2_body_gaze_ratio,  # 分母: turn=2の総フレーム数
        'listening_down_ratio': turn_2_down_gaze_ratio,  # 分母: turn=2の総フレーム数
        'listening_nogaze_ratio': turn_2_no_gaze_ratio,  # 分母: turn=2の総フレーム数
        
        # turn=1の継続時間特徴量（生のフレーム数）
        'speaking_avg_face_duration': turn_1_face_gaze_stats['avg'],
        'speaking_std_face_duration': turn_1_face_gaze_stats['std'],
        'speaking_max_face_duration': turn_1_face_gaze_stats['max'],
        'speaking_min_face_duration': turn_1_face_gaze_stats['min'],
        'speaking_median_face_duration': turn_1_face_gaze_stats['median'],
        
        'speaking_avg_body_duration': turn_1_body_gaze_stats['avg'],
        'speaking_std_body_duration': turn_1_body_gaze_stats['std'],
        'speaking_max_body_duration': turn_1_body_gaze_stats['max'],
        'speaking_min_body_duration': turn_1_body_gaze_stats['min'],
        'speaking_median_body_duration': turn_1_body_gaze_stats['median'],
        
        'speaking_avg_down_duration': turn_1_down_gaze_stats['avg'],
        'speaking_std_down_duration': turn_1_down_gaze_stats['std'],
        'speaking_max_down_duration': turn_1_down_gaze_stats['max'],
        'speaking_min_down_duration': turn_1_down_gaze_stats['min'],
        'speaking_median_down_duration': turn_1_down_gaze_stats['median'],
        
        'speaking_avg_nogaze_duration': turn_1_no_gaze_stats['avg'],
        'speaking_std_nogaze_duration': turn_1_no_gaze_stats['std'],
        'speaking_max_nogaze_duration': turn_1_no_gaze_stats['max'],
        'speaking_min_nogaze_duration': turn_1_no_gaze_stats['min'],
        'speaking_median_nogaze_duration': turn_1_no_gaze_stats['median'],
            
            # turn=2の継続時間特徴量（生のフレーム数）
        'listening_avg_face_duration': turn_2_face_gaze_stats['avg'],
        'listening_std_face_duration': turn_2_face_gaze_stats['std'],
        'listening_max_face_duration': turn_2_face_gaze_stats['max'],
        'listening_min_face_duration': turn_2_face_gaze_stats['min'],
        'listening_median_face_duration': turn_2_face_gaze_stats['median'],
            
        'listening_avg_body_duration': turn_2_body_gaze_stats['avg'],
        'listening_std_body_duration': turn_2_body_gaze_stats['std'],
        'listening_max_body_duration': turn_2_body_gaze_stats['max'],
        'listening_min_body_duration': turn_2_body_gaze_stats['min'],
        'listening_median_body_duration': turn_2_body_gaze_stats['median'],
            
        'listening_avg_down_duration': turn_2_down_gaze_stats['avg'],
        'listening_std_down_duration': turn_2_down_gaze_stats['std'],
        'listening_max_down_duration': turn_2_down_gaze_stats['max'],
        'listening_min_down_duration': turn_2_down_gaze_stats['min'],
        'listening_median_down_duration': turn_2_down_gaze_stats['median'],
            
        'listening_avg_nogaze_duration': turn_2_no_gaze_stats['avg'],
        'listening_std_nogaze_duration': turn_2_no_gaze_stats['std'],
        'listening_max_nogaze_duration': turn_2_no_gaze_stats['max'],
        'listening_min_nogaze_duration': turn_2_no_gaze_stats['min'],
        'listening_median_nogaze_duration': turn_2_no_gaze_stats['median'],
            
            # turn=4の特徴量（turn=3はturn=4に置き換え済み）
        'examiner_pause_frames_ratio': turn_4_total_frames / total_frames if total_frames > 0 else 0,  # 分母: 全フレーム数
        'examiner_pause_face_ratio': turn_4_face_gaze_ratio,  # 分母: turn=4の総フレーム数
        'examiner_pause_body_ratio': turn_4_body_gaze_ratio,  # 分母: turn=4の総フレーム数
        'examiner_pause_down_ratio': turn_4_down_gaze_ratio,  # 分母: turn=4の総フレーム数
        'examiner_pause_nogaze_ratio': turn_4_no_gaze_ratio,  # 分母: turn=4の総フレーム数
            
            # turn=4の継続時間特徴量（生のフレーム数、turn=3はturn=4に置き換え済み）
        'examiner_pause_avg_face_duration': turn_4_face_gaze_stats['avg'],
        'examiner_pause_std_face_duration': turn_4_face_gaze_stats['std'],
        'examiner_pause_max_face_duration': turn_4_face_gaze_stats['max'],
        'examiner_pause_min_face_duration': turn_4_face_gaze_stats['min'],
        'examiner_pause_median_face_duration': turn_4_face_gaze_stats['median'],
            
        'examiner_pause_avg_body_duration': turn_4_body_gaze_stats['avg'],
        'examiner_pause_std_body_duration': turn_4_body_gaze_stats['std'],
        'examiner_pause_max_body_duration': turn_4_body_gaze_stats['max'],
        'examiner_pause_min_body_duration': turn_4_body_gaze_stats['min'],
        'examiner_pause_median_body_duration': turn_4_body_gaze_stats['median'],
            
        'examiner_pause_avg_down_duration': turn_4_down_gaze_stats['avg'],
        'examiner_pause_std_down_duration': turn_4_down_gaze_stats['std'],
        'examiner_pause_max_down_duration': turn_4_down_gaze_stats['max'],
        'examiner_pause_min_down_duration': turn_4_down_gaze_stats['min'],
        'examiner_pause_median_down_duration': turn_4_down_gaze_stats['median'],
            
        'examiner_pause_avg_nogaze_duration': turn_4_no_gaze_stats['avg'],
        'examiner_pause_std_nogaze_duration': turn_4_no_gaze_stats['std'],
        'examiner_pause_max_nogaze_duration': turn_4_no_gaze_stats['max'],
        'examiner_pause_min_nogaze_duration': turn_4_no_gaze_stats['min'],
        'examiner_pause_median_nogaze_duration': turn_4_no_gaze_stats['median'],
            
        # 新しい特徴量
        'face_ratio_delta_speaking_to_listening': new_features['face_ratio_delta_turn1_to_turn2'],  # turn=2のFace比率 - turn=1のFace比率
            
            # 詳細データ（可視化用）
            'face_sequences': face_gaze_sequences,
            'body_sequences': body_gaze_sequences,
            'down_sequences': down_gaze_sequences,
            'nogaze_sequences': no_gaze_sequences
        }
        
        # catch22特徴量を追加
        if catch22_features:
            for key, value in catch22_features.items():
                features[f'catch22_{key}'] = value
        
        return features
        
    except Exception as e:
        print(f"エラー: {csv_file_path} の処理中にエラーが発生しました: {str(e)}")
        return None


def main():
    """
    メイン処理
    """
    # 入力・出力ディレクトリの設定
    input_dir = 'anotated-csv'
    output_dir = 'gaze_target_features'
    
    # 出力ディレクトリの作成
    os.makedirs(output_dir, exist_ok=True)
    
    # CSVファイルの検索
    csv_files = glob.glob(os.path.join(input_dir, '*.csv'))
    
    if not csv_files:
        print(f"エラー: {input_dir} フォルダにCSVファイルが見つかりません")
        return
    
    print(f"{len(csv_files)} 個のCSVファイルが見つかりました")
    
    # 全ファイルの特徴量を格納するリスト
    all_features = []
    
    # 各CSVファイルを処理
    for csv_file in csv_files:
        print(f"処理中: {os.path.basename(csv_file)}")
        
        # 特徴量を抽出
        features = extract_gaze_features(csv_file)
        
        if features:
            all_features.append(features)
            
            # 個別ファイルの結果をCSVに保存
            original_file_name = features['file_name'].replace('.csv', '')
            # ファイル名の後半部分を抽出（新しいパターン: 数字-数字-数字-数字-数字-数字-文字-数字-フレームレート）
            import re
            # 新しいパターン: 数字-数字-数字-数字-数字-数字-文字-数字-フレームレート
            pattern = r'(\d+-\d+-\d+-\d+-\d+-\d+-\w+-\d+-\d+)$'
            match = re.search(pattern, original_file_name)
            if match:
                file_suffix = match.group(1)
            else:
                # パターンにマッチしない場合は最後のハイフン以降を使用
                if '-' in original_file_name:
                    file_suffix = original_file_name.split('-')[-1]
                else:
                    file_suffix = original_file_name
            new_file_name = f'gaze-feature-{file_suffix}'
            individual_df = pd.DataFrame([features])
            individual_df.to_csv(os.path.join(output_dir, f'{new_file_name}.csv'), 
                               index=False, encoding='utf-8-sig')
    
    if not all_features:
        print("エラー: 有効な特徴量が抽出できませんでした")
        return
    
    # 全ファイルの結果をまとめて保存
    summary_df = pd.DataFrame(all_features)
    summary_df.to_csv(os.path.join(output_dir, 'all_gaze_features_summary.csv'), 
                     index=False, encoding='utf-8-sig')
    
    # ラベル分布の計算
    labels = [f['label'] for f in all_features if f['label'] is not None]
    label_counts = {}
    for label in labels:
        label_counts[label] = label_counts.get(label, 0) + 1
    
    # 統計サマリーの作成
    summary_stats = {
        'total_files_processed': len(all_features),
        'label_distribution': label_counts,
        'avg_face_ratio': np.mean([f['face_ratio'] for f in all_features]),
        'avg_face_duration': np.mean([f['avg_face_duration'] for f in all_features]),
        'avg_face_duration_std': np.mean([f['std_face_duration'] for f in all_features]),
        'avg_face_frequency_per_minute': np.mean([f['face_frequency_per_minute'] for f in all_features]),
        'avg_transition_face_to_nogaze': np.mean([f['transition_face_to_nogaze_probability'] for f in all_features]),
        'avg_transition_nogaze_to_face': np.mean([f['transition_nogaze_to_face_probability'] for f in all_features]),
        'total_face_sequences': sum([f['face_sequences_count'] for f in all_features])
    }
    
    # 統計サマリーをテキストファイルに保存
    with open(os.path.join(output_dir, 'gaze_features_summary.txt'), 'w', encoding='utf-8') as f:
        f.write("Gaze Target 特徴量抽出結果サマリー\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"処理されたファイル数: {summary_stats['total_files_processed']}\n")
        
        # ラベル分布の表示
        f.write(f"\nラベル分布:\n")
        for label, count in summary_stats['label_distribution'].items():
            f.write(f"  {label}: {count}ファイル\n")
        
        f.write(f"\n平均顔を見ている割合: {summary_stats['avg_face_ratio']:.3f}\n")
        f.write(f"平均継続時間(フレーム): {summary_stats['avg_face_duration']:.2f}\n")
        f.write(f"平均継続時間標準偏差(フレーム): {summary_stats['avg_face_duration_std']:.2f}\n")
        f.write(f"平均発生頻度: {summary_stats['avg_face_frequency_per_minute']:.2f} 回/分\n")
        f.write(f"平均遷移確率(face→nogaze): {summary_stats['avg_transition_face_to_nogaze']:.4f}\n")
        f.write(f"平均遷移確率(nogaze→face): {summary_stats['avg_transition_nogaze_to_face']:.4f}\n")
        f.write(f"総シーケンス数: {summary_stats['total_face_sequences']}\n\n")
        
        f.write("各ファイルの詳細:\n")
        f.write("-" * 30 + "\n")
        for features in all_features:
            f.write(f"ファイル: {features['file_name']}\n")
            f.write(f"  ラベル: {features['label']}\n")
            f.write(f"  動画時間: {features['video_duration_minutes']:.1f}分\n")
            f.write(f"  顔を見ている割合: {features['face_ratio']:.3f}\n")
            f.write(f"  継続時間の平均(フレーム): {features['avg_face_duration']:.2f}\n")
            f.write(f"  継続時間の標準偏差(フレーム): {features['std_face_duration']:.2f}\n")
            f.write(f"  発生頻度: {features['face_frequency_per_minute']:.2f}回/分\n")
            f.write(f"  遷移確率(face→nogaze): {features['transition_face_to_nogaze_probability']:.4f}\n")
            f.write(f"  遷移確率(nogaze→face): {features['transition_nogaze_to_face_probability']:.4f}\n")
            f.write(f"  シーケンス数: {features['face_sequences_count']}\n")
            f.write(f"  speakingの割合: {features['speaking_frames_ratio']:.3f}\n")
            f.write(f"  speakingのface割合: {features['speaking_face_ratio']:.3f}\n")
            f.write(f"  listeningの割合: {features['listening_frames_ratio']:.3f}\n")
            f.write(f"  listeningのface割合: {features['listening_face_ratio']:.3f}\n")
            f.write(f"  examiner_pauseの割合: {features['examiner_pause_frames_ratio']:.3f}\n")
            f.write(f"  examiner_pauseのface割合: {features['examiner_pause_face_ratio']:.3f}\n")
            f.write(f"  Face比率変化量(speaking→listening): {features['face_ratio_delta_speaking_to_listening']:.3f}\n\n")
    
    print(f"\n処理完了!")
    print(f"結果は {output_dir} フォルダに保存されました")
    print(f"- 個別ファイルの特徴量: {len(all_features)} ファイル")
    print(f"- 全体サマリー: all_gaze_features_summary.csv")
    print(f"- 統計レポート: gaze_features_summary.txt")

if __name__ == "__main__":
    main()
