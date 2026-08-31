# File: DA2/src/data_processing.py
import pandas as pd
import numpy as np

def process_modern_features(df):
    """Tiền xử lý tọa độ và gán cờ (Flags) cho Event Data"""
    # Bóc tách tọa độ an toàn
    df['start_x'] = df['location'].apply(lambda x: x[0] if isinstance(x, list) else np.nan)
    df['start_y'] = df['location'].apply(lambda x: x[1] if isinstance(x, list) and len(x)>1 else np.nan)
    
    df['end_x'] = np.nan
    df['end_y'] = np.nan
    
    for col, action in [('pass_end_location', 'Pass'), ('carry_end_location', 'Carry')]:
        if col in df.columns:
            is_action = df['type'] == action
            df.loc[is_action, 'end_x'] = df.loc[is_action, col].apply(lambda x: x[0] if isinstance(x, list) else np.nan)
            df.loc[is_action, 'end_y'] = df.loc[is_action, col].apply(lambda x: x[1] if isinstance(x, list) and len(x)>1 else np.nan)

    # Tính khoảng cách tịnh tiến
    goal_x, goal_y = 120.0, 40.0
    df['dist_to_goal_start'] = np.sqrt((goal_x - df['start_x'])**2 + (goal_y - df['start_y'])**2)
    df['dist_to_goal_end'] = np.sqrt((goal_x - df['end_x'])**2 + (goal_y - df['end_y'])**2)
    
    is_successful_pass = (df['type'] == 'Pass') & (df['pass_outcome'].isna())
    is_carry = df['type'] == 'Carry'
    df['is_progressive'] = np.where((is_successful_pass | is_carry) & (df['dist_to_goal_end'] <= 0.75 * df['dist_to_goal_start']), True, False)

    # Gán cờ Features
    df['is_switch'] = (df['pass_switch'] == True) if 'pass_switch' in df.columns else False
    df['is_defensive_action'] = df['type'].isin(['Interception', 'Ball Recovery', 'Duel', 'Block', 'Clearance'])
    df['is_prog_carry'] = (df['type'] == 'Carry') & (df['is_progressive'] == True)
    df['is_prog_pass'] = (df['type'] == 'Pass') & (df['is_progressive'] == True)
    
    in_box_x = df['end_x'] >= 102.0
    in_box_y = (df['end_y'] >= 18.0) & (df['end_y'] <= 62.0)
    df['is_touch_in_box'] = df['type'].isin(['Pass', 'Carry', 'Shot', 'Miscontrol', 'Ball Recovery']) & in_box_x & in_box_y
    
    df['is_key_pass'] = (df['pass_shot_assist'] == True) if 'pass_shot_assist' in df.columns else False
    df['is_under_pressure'] = (df['under_pressure'] == True) if 'under_pressure' in df.columns else False

    return df

def calculate_360_pressure(df_events, df_360_frames):
    """Tính khoảng cách đến đối phương gần nhất từ 360 Data"""
    df_opp = df_360_frames[df_360_frames['teammate'] == False].copy()
    df_opp['opp_x'] = df_opp['location'].apply(lambda x: x[0] if isinstance(x, list) else np.nan)
    df_opp['opp_y'] = df_opp['location'].apply(lambda x: x[1] if isinstance(x, list) and len(x)>1 else np.nan)
    
    # Inner join để lấy tọa độ bóng và đối phương cùng lúc
    df_spatial = pd.merge(
        df_events[['id', 'player', 'type', 'start_x', 'start_y']], 
        df_opp[['id', 'opp_x', 'opp_y']], 
        on='id', how='inner'
    )
    
    df_spatial['dist_to_opp'] = np.sqrt((df_spatial['start_x'] - df_spatial['opp_x'])**2 + (df_spatial['start_y'] - df_spatial['opp_y'])**2)
    
    # Lấy khoảng cách min (đối phương gần nhất)
    closest_def = df_spatial.groupby('id')['dist_to_opp'].min().reset_index()
    closest_def.rename(columns={'dist_to_opp': 'closest_defender_dist'}, inplace=True)
    
    # Gộp ngược lại vào bảng event gốc
    df_final = pd.merge(df_events, closest_def, on='id', how='left')
    return df_final