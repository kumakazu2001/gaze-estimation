#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CSVファイルにfram列を追加してanotated-csvフォルダに保存するスクリプト

使用方法:
    python add_frame_column.py <入力ファイルパス> <frame数>
    
例:
    python add_frame_column.py fps_overlay_20-29-1-2-2-0-e-5_fps30.0 1000
"""

import pandas as pd
import os
import sys
import re
from pathlib import Path


def create_output_filename(input_filename):
    """
    出力ファイル名を生成
    
    例: fps_overlay_20-29-1-2-2-0-e-5_fps30.0
    -> heatmap_analysis_person2_on_person1_20-29-1-2-2-0-e-5-30
    """
    base_name = os.path.basename(input_filename)
    # 拡張子を除去
    base_name = os.path.splitext(base_name)[0]
    
    # fps_overlay_ を除去
    if base_name.startswith('fps_overlay_'):
        base_name = base_name.replace('fps_overlay_', '')
    
    # _fps30.0 のようなパターンから数字を抽出して30に変換
    # 例: 20-29-1-2-2-0-e-5_fps30.0 -> 20-29-1-2-2-0-e-5 と 30
    fps_match = re.search(r'_fps(\d+(?:\.\d+)?)', base_name)
    fps_value = 30  # デフォルト値
    if fps_match:
        fps_value = int(float(fps_match.group(1)))
        # _fps30.0 の部分を除去
        base_name = base_name.replace(f"_fps{fps_match.group(1)}", '')
    
    # 出力ファイル名を生成
    output_filename = f"heatmap_analysis_person2_on_person1_{base_name}-{fps_value}"
    
    return output_filename


def add_frame_column(input_file_path, frame_count, output_dir='anotated-csv'):
    """
    CSVファイルにfram列を追加して保存
    
    Args:
        input_file_path (str): 入力CSVファイルのパス
        frame_count (int): fram列に追加するframe数の最大値（0からframe_countまで）
        output_dir (str): 出力ディレクトリ
    """
    try:
        # 入力ファイルの存在確認
        if not os.path.exists(input_file_path):
            print(f"エラー: 入力ファイルが見つかりません: {input_file_path}")
            return False
        
        # CSVファイルを読み込み
        print(f"ファイルを読み込んでいます: {input_file_path}")
        df = pd.read_csv(input_file_path)
        
        # 現在の行数を確認
        current_rows = len(df)
        
        # fram列を追加（0からframe_countまで）
        # frame_countが現在の行数より大きい場合、不足分の行を追加
        if frame_count + 1 > current_rows:
            # 不足している行を追加（最後の行の値をコピー）
            missing_rows = (frame_count + 1) - current_rows
            print(f"行数を{frame_count + 1}に拡張しています（現在: {current_rows}行）")
            last_row = df.iloc[-1:].copy()
            new_rows = []
            for i in range(missing_rows):
                new_row = last_row.copy()
                new_row['fram'] = current_rows + i
                new_rows.append(new_row)
            df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        
        # fram列を追加（0からframe_countまで、ただし現在の行数まで）
        actual_frame_count = min(frame_count, len(df) - 1)
        df['fram'] = range(min(frame_count + 1, len(df)))
        
        # 出力ディレクトリの作成
        os.makedirs(output_dir, exist_ok=True)
        
        # 出力ファイル名を生成
        input_filename = os.path.basename(input_file_path)
        output_filename = create_output_filename(input_filename, frame_count)
        output_file_path = os.path.join(output_dir, f"{output_filename}.csv")
        
        # ファイルを保存
        df.to_csv(output_file_path, index=False)
        print(f"ファイルを保存しました: {output_file_path}")
        print(f"  行数: {len(df)}")
        print(f"  fram列の範囲: 0 ～ {df['fram'].max()}")
        
        return True
        
    except Exception as e:
        print(f"エラーが発生しました: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """
    メイン処理
    """
    if len(sys.argv) < 3:
        print("使用方法:")
        print("  python add_frame_column.py <入力ファイルパス> <frame数>")
        print("")
        print("例:")
        print("  python add_frame_column.py fps_overlay_20-29-1-2-2-0-e-5_fps30.0 1000")
        sys.exit(1)
    
    input_file_path = sys.argv[1]
    
    try:
        frame_count = int(sys.argv[2])
        if frame_count < 0:
            print("エラー: frame数は0以上である必要があります")
            sys.exit(1)
    except ValueError:
        print("エラー: frame数は整数である必要があります")
        sys.exit(1)
    
    # 処理を実行
    success = add_frame_column(input_file_path, frame_count)
    
    if success:
        print("\n処理が完了しました。")
    else:
        print("\n処理中にエラーが発生しました。")
        sys.exit(1)


if __name__ == "__main__":
    main()
