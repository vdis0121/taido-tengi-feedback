from fastapi import FastAPI, File, UploadFile, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import shutil
import os
import uuid
import cv2
from contextlib import asynccontextmanager

from analysis_logic import analyze_and_save_all_csv, run_full_analysis

# --- パスの設定 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

EXPERT_VIDEO_PATH = os.path.join(BASE_DIR, "movie", "tehon.mov")
EXPERT_RAW_CSV_PATH = os.path.join(RESULTS_DIR, "expert_pose_raw.csv")
EXPERT_ALIGNED_CSV_PATH = os.path.join(RESULTS_DIR, "expert_pose_aligned.csv")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # アプリケーション起動時の処理
    print("--- アプリケーション起動処理を開始 ---")
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not os.path.exists(EXPERT_ALIGNED_CSV_PATH):
        print("💡 お手本動画の解析を開始します...")
        try:
            analyze_and_save_all_csv(EXPERT_VIDEO_PATH, EXPERT_RAW_CSV_PATH, EXPERT_ALIGNED_CSV_PATH, "expert")
            print("✅ お手本動画の解析が完了しました。")
        except Exception as e:
            print(f"❌ お手本動画の解析中にエラーが発生しました: {e}")
    else:
        print("✅ お手本動画の解析データは既に存在します。")

    yield
    print("--- アプリケーションを終了します ---")

app = FastAPI(lifespan=lifespan)

# 静的ファイルの公開前にフォルダが必要
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

@app.get("/", response_class=HTMLResponse)
async def upload_form(request: Request):
    return templates.TemplateResponse("upload_form.html", {"request": request, "message": None})

@app.post("/upload/")
async def handle_upload(request: Request, video_file: UploadFile = File(...)):
    session_id = str(uuid.uuid4())
    file_extension = os.path.splitext(video_file.filename)[1].lower()
    upload_path = os.path.join(UPLOADS_DIR, f"{session_id}{file_extension}")

    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(video_file.file, buffer)

    return RedirectResponse(url=f"/preview/{session_id}", status_code=303)

@app.get("/preview/{session_id}", response_class=HTMLResponse)
async def preview_page(request: Request, session_id: str):
    video_file = next((f for f in os.listdir(UPLOADS_DIR) if f.startswith(session_id)), None)
    if not video_file:
        return HTMLResponse("動画が見つかりません。", status_code=404)

    video_url = f"/uploads/{video_file}"
    video_path_full = os.path.join(UPLOADS_DIR, video_file)

    fps = 30
    try:
        cap = cv2.VideoCapture(video_path_full)
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
    except Exception as e:
        print(f"警告: 動画のFPS取得に失敗しました。デフォルト値を使用します。エラー: {e}")

    return templates.TemplateResponse("preview.html", {"request": request, "session_id": session_id, "video_url": video_url, "fps": fps})

@app.post("/analyze/{session_id}", response_class=HTMLResponse)
async def analyze_video(request: Request, session_id: str, start_frame: int = Form(...), handstand_frame: int = Form(...), end_frame: int = Form(...)):
    video_file = next((f for f in os.listdir(UPLOADS_DIR) if f.startswith(session_id)), None)
    if not video_file:
        return HTMLResponse("動画が見つかりません。", status_code=404)

    upload_path = os.path.join(UPLOADS_DIR, video_file)
    practitioner_raw_path = os.path.join(RESULTS_DIR, f"{session_id}_practitioner_raw.csv")
    practitioner_aligned_path = os.path.join(RESULTS_DIR, f"{session_id}_practitioner_aligned.csv")

    try:
        annotated_video_file = analyze_and_save_all_csv(upload_path, practitioner_raw_path, practitioner_aligned_path, session_id)

        scores, graphs, comments = run_full_analysis(EXPERT_ALIGNED_CSV_PATH, practitioner_raw_path, practitioner_aligned_path, start_frame, handstand_frame, end_frame, session_id)

        valid_scores = [s for s in scores.values() if s is not None]
        total_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0

        if total_score >= 90: rank, rank_comment = "S", "素晴らしい！"
        elif total_score >= 80: rank, rank_comment = "A", "とても上手です！"
        else: rank, rank_comment = "B", "良い動きです！"

        return templates.TemplateResponse("results.html", {
            "request": request,
            "total_score": f"{total_score:.1f}",
            "rank": rank,
            "rank_comment": rank_comment,
            "scores": scores,
            "graphs": graphs,
            "comments": comments,
            "annotated_video_url": f"/results/{annotated_video_file}"
        })
    except Exception as e:
        print(f"❌ 解析中にエラーが発生しました: {e}")
        return templates.TemplateResponse("upload_form.html", {"request": request, "message": f"解析中にエラーが発生しました: {e}"})
    finally:
        # 一時ファイル（アップロード動画、中間CSV）を削除
        if os.path.exists(upload_path): os.remove(upload_path)
        if os.path.exists(practitioner_raw_path): os.remove(practitioner_raw_path)
        if os.path.exists(practitioner_aligned_path): os.remove(practitioner_aligned_path)
