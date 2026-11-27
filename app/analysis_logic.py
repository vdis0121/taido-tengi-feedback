import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import cv2
import mediapipe as mp
from dtw import dtw

try:
    import japanize_matplotlib
except ImportError:
    os.system('pip install japanize_matplotlib')
    import japanize_matplotlib

# MediaPipeの描画ユーティリティをインポート
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(p1, p2, p3):
    """3点の座標から、点p2を頂点とする角度を計算する"""
    p1, p2, p3 = np.array(p1), np.array(p2), np.array(p3)
    rad = np.arctan2(p3[1] - p2[1], p3[0] - p2[0]) - np.arctan2(p1[1] - p2[1], p1[0] - p2[0])
    angle = np.abs(rad * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

# ▼▼▼ session_id を含む4つの引数を受け取るように修正 ▼▼▼
def analyze_and_save_all_csv(video_path: str, raw_csv_path: str, aligned_csv_path: str, session_id: str) -> str:
    """
    動画を解析してCSVを生成し、骨格を描画した動画を保存してファイル名を返す。
    """
    mp_pose = mp.solutions.pose
    pose_data_list_raw = []
    pose_data_list_aligned = []
    reference_torso_size = None
    initial_hip_position = None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"エラー: 動画ファイル {video_path} が開けませんでした。")

    # 骨格描画ビデオの保存設定
    annotated_video_filename = f"{session_id}_annotated.mp4"
    annotated_video_path = os.path.join("results", annotated_video_filename)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(annotated_video_path, fourcc, fps, (width, height))

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        frame_idx = 0
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark

                # CSVデータ生成
                hip_x = (landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x + landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x) / 2
                hip_y = (landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y + landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y) / 2
                shoulder_x = (landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x + landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x) / 2
                shoulder_y = (landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y + landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y) / 2
                knee_x = (landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x + landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x) / 2
                knee_y = (landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y + landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y) / 2
                hand_x = (landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].x + landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].x) / 2
                hand_y = (landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].y + landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].y) / 2
                foot_x = (landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].x + landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].x) / 2
                foot_y = (landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].y + landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].y) / 2

                pose_data_list_raw.append({'frame': frame_idx, 'hip_x': hip_x, 'hip_y': hip_y, 'shoulder_x': shoulder_x, 'shoulder_y': shoulder_y, 'knee_x': knee_x, 'knee_y': knee_y, 'hand_x': hand_x, 'hand_y': hand_y, 'foot_x': foot_x, 'foot_y': foot_y})
                if reference_torso_size is None: reference_torso_size = np.sqrt((shoulder_x - hip_x)**2 + (shoulder_y - hip_y)**2)
                if initial_hip_position is None: initial_hip_position = np.array([hip_x, hip_y])
                pose_data_list_aligned.append({'frame': frame_idx, 'hip_x': (hip_x - initial_hip_position[0]) / reference_torso_size, 'hip_y': (hip_y - initial_hip_position[1]) / reference_torso_size, 'hand_x': (hand_x - initial_hip_position[0]) / reference_torso_size, 'hand_y': (hand_y - initial_hip_position[1]) / reference_torso_size, 'foot_x': (foot_x - initial_hip_position[0]) / reference_torso_size, 'foot_y': (foot_y - initial_hip_position[1]) / reference_torso_size})

            # 骨格を描画してフレームを書き込む
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
            )
            video_writer.write(image)
            frame_idx += 1

    cap.release()
    video_writer.release()

    pd.DataFrame(pose_data_list_raw).to_csv(raw_csv_path, index=False)
    pd.DataFrame(pose_data_list_aligned).to_csv(aligned_csv_path, index=False)

    return annotated_video_filename

# run_full_analysis 関数は変更なしでOK
def run_full_analysis(expert_csv_path: str, practitioner_raw_path: str, practitioner_aligned_path: str, start_frame: int, handstand_frame: int, end_frame: int, session_id: str) -> tuple[dict, dict, dict]:
    scores = {}
    graphs = {}
    comments = {}

    # a. 軌道比較 (DTW)
    df_expert = pd.read_csv(expert_csv_path)
    df_aligned = pd.read_csv(practitioner_aligned_path)
    expert_traj = df_expert[['hip_x', 'hip_y']].values
    practitioner_traj = df_aligned[['hip_x', 'hip_y']].values
    alignment = dtw(expert_traj, practitioner_traj, keep_internals=True)
    dtw_distance = alignment.normalizedDistance
    scores['trajectory_score'] = 100 / (1 + (4.0 * dtw_distance) ** 2)
    graph_path_a = f"results/{session_id}_a_trajectory.png"
    plt.figure(figsize=(8, 8)); plt.plot(expert_traj[:, 0], expert_traj[:, 1], 'o-', label='お手本'); plt.plot(practitioner_traj[:, 0], practitioner_traj[:, 1], 'o-', alpha=0.7, label='練習者'); plt.title(f'a. 腰の軌道比較 (スコア: {scores["trajectory_score"]:.1f}点)'); plt.legend(); plt.grid(True); plt.gca().invert_yaxis(); plt.axis('equal'); plt.savefig(graph_path_a); plt.close()
    graphs['trajectory_graph_url'] = f"/{graph_path_a}"

    # b. 倒立時の姿勢分析
    df_raw = pd.read_csv(practitioner_raw_path)
    frame_data = df_raw[df_raw['frame'] == handstand_frame]
    if not frame_data.empty:
        hip = frame_data[['hip_x', 'hip_y']].iloc[0]
        hand = frame_data[['hand_x', 'hand_y']].iloc[0]
        foot = frame_data[['foot_x', 'foot_y']].iloc[0]
        angle = calculate_angle(foot, hip, hand)
        scores['handstand_score'] = max(0, angle*(100/180)) # 角度が0に近いほど高得点
        comments['handstand_comment'] = f"倒立時の手-腰-足の角度は{angle:.1f}度です。180度に近いほどまっすぐな倒立です。"
        graph_path_b = f"results/{session_id}_b_handstand.png"
        plt.figure(figsize=(8, 8)); plt.plot([foot[0], hip[0], hand[0]], [foot[1], hip[1], hand[1]], 'o-', color='red'); plt.plot([hand[0]], [hand[1]], 'o', markersize=10, label='手(支点)'); plt.title(f'b. 倒立時の姿勢 (フレーム: {handstand_frame}, スコア: {scores["handstand_score"]:.1f}点)'); plt.legend(); plt.grid(True); plt.gca().invert_yaxis(); plt.axis('equal'); plt.savefig(graph_path_b); plt.close()
        graphs['handstand_graph_url'] = f"/{graph_path_b}"
    else:
        scores['handstand_score'] = 0
        comments['handstand_comment'] = f"倒立時のフレーム({handstand_frame}F)でポーズを検出できませんでした。別のフレームを試してください。"
        print(f"❌ [フレームb] 倒立フレーム({handstand_frame}F)でポーズを検出できませんでした。")


    # df_raw = pd.read_csv(practitioner_raw_path)
    # frame_data = df_raw[df_raw['frame'] == handstand_frame]
    # if not frame_data.empty:
    #     hip = frame_data[['hip_x', 'hip_y']].iloc[0]
    #     hand = frame_data[['hand_x', 'hand_y']].iloc[0]
    #     foot = frame_data[['foot_x', 'foot_y']].iloc[0]
    #     angle = calculate_angle(foot, hand, hip)
    #     scores['handstand_score'] = max(0, 100 - angle * 5) # 角度が0に近いほど高得点
    #     comments['handstand_comment'] = f"倒立時の手-腰-足の角度は{angle:.1f}度です。0度に近いほどまっすぐな倒立です。"
    #     graph_path_b = f"results/{session_id}_b_handstand.png"
    #     plt.figure(figsize=(8, 8)); plt.plot([foot[0], hand[0], hip[0]], [foot[1], hand[1], hip[1]], 'o-', color='red'); plt.plot([hand[0]], [hand[1]], 'o', markersize=10, label='手(支点)'); plt.title(f'b. 倒立時の姿勢 (フレーム: {handstand_frame}, スコア: {scores["handstand_score"]:.1f}点)'); plt.legend(); plt.grid(True); plt.gca().invert_yaxis(); plt.axis('equal'); plt.savefig(graph_path_b); plt.close()
    #     graphs['handstand_graph_url'] = f"/{graph_path_b}"
    # else:
    #     scores['handstand_score'] = 0
    #     comments['handstand_comment'] = f"倒立時のフレーム({handstand_frame}F)でポーズを検出できませんでした。別のフレームを試してください。"
    #     print(f"❌ [フレームb] 倒立フレーム({handstand_frame}F)でポーズを検出できませんでした。")

    # c. 股関節の角度分析
    start_data = df_raw[df_raw['frame'] == start_frame]; end_data = df_raw[df_raw['frame'] == end_frame]
    if not start_data.empty and not end_data.empty:
        angle_s = calculate_angle(start_data[['shoulder_x', 'shoulder_y']].iloc[0], start_data[['hip_x', 'hip_y']].iloc[0], start_data[['knee_x', 'knee_y']].iloc[0])
        angle_e = calculate_angle(end_data[['shoulder_x', 'shoulder_y']].iloc[0], end_data[['hip_x', 'hip_y']].iloc[0], end_data[['knee_x', 'knee_y']].iloc[0])
        angle_diff = abs(angle_s - angle_e)
        scores['hip_angle_score'] = max(0, 100 - angle_diff*1/2) # 角度差が小さいほど高得点
        comments['hip_angle_comment'] = f"ジャンプ時と着地時の股関節の角度の差は{angle_diff:.1f}度でした。差が小さいほど安定しています。"
        graph_path_c = f"results/{session_id}_c_hip_angle.png"
        plt.figure(figsize=(8, 8)); plt.plot([start_data['shoulder_x'].iloc[0], start_data['hip_x'].iloc[0], start_data['knee_x'].iloc[0]], [start_data['shoulder_y'].iloc[0], start_data['hip_y'].iloc[0], start_data['knee_y'].iloc[0]], 'o-', color='blue', label=f'開始時 ({angle_s:.1f}°)')
        plt.plot([end_data['shoulder_x'].iloc[0], end_data['hip_x'].iloc[0], end_data['knee_x'].iloc[0]], [end_data['shoulder_y'].iloc[0], end_data['hip_y'].iloc[0], end_data['knee_y'].iloc[0]], 'o-', color='orange', label=f'終了時 ({angle_e:.1f}°)')
        plt.title(f'c. 股関節の角度比較 (スコア: {scores["hip_angle_score"]:.1f}点)'); plt.legend(); plt.grid(True); plt.gca().invert_yaxis(); plt.axis('equal'); plt.savefig(graph_path_c); plt.close()
        graphs['hip_angle_graph_url'] = f"/{graph_path_c}"
    else:
        scores['hip_angle_score'] = 0; error_message = "股関節の角度を計算できませんでした。"
        if start_data.empty: error_message += f"\n開始フレーム({start_frame}F)でポーズが検出できません。"; print(f"❌ [フレームc] 開始フレーム({start_frame}F)でポーズを検出できませんでした。")
        if end_data.empty: error_message += f"\n終了フレーム({end_frame}F)でポーズが検出できません。"; print(f"❌ [フレームc] 終了フレーム({end_frame}F)でポーズを検出できませんでした。")
        comments['hip_angle_comment'] = error_message

    return scores, graphs, comments
