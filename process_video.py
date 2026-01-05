"""
影片音訊處理流程
自動從影片提取音訊、進行加噪降噪處理、再將新音訊寫回影片

使用方式：
1. 將影片放入 video_input/ 資料夾
2. 修改下方設定區塊
3. 執行 python process_video.py
"""

import os
import torch
import torchaudio
import subprocess
import shutil
import numpy as np
import scipy.io.wavfile as wavfile
from pathlib import Path
from add_noise import add_noise_to_audio
from denoise import denoise_audio

# ============================================================
# 設定區塊
# ============================================================
VIDEO_INPUT_DIR = "video_input"           # 影片輸入資料夾
VIDEO_OUTPUT_DIR = "output/video"         # 影片輸出資料夾
TEMP_AUDIO_DIR = "output/temp_audio"      # 暫存音訊資料夾
LATENT_DIR = "output/noisy_latents"       # Latent 暫存資料夾
DENOISED_DIR = "output/denoised_parts"    # 降噪後分段音訊

NOISE_LEVEL = 0.3                         # 噪音等級
STEPS = 200                               # 擴散步數
PROMPT = "High quality music"             # 文字提示
NEGATIVE_PROMPT = "noise, low quality"    # 負面提示
GUIDANCE_SCALE = 1.5                      # 引導強度
MODEL_ID = "ucsd-reach/musicldm"          # 模型 ID
SEED = 42                                 # 隨機種子 (固定種子以確保風格一致)
# ============================================================


def check_ffmpeg():
    """檢查 FFmpeg 是否已安裝"""
    if shutil.which("ffmpeg") is None:
        print("錯誤: 未偵測到 FFmpeg。")
        print("請安裝 FFmpeg 並確保它在系統 PATH 中。")
        print("下載位址: https://ffmpeg.org/download.html")
        return False
    return True


def extract_audio(video_path: str, audio_path: str):
    """從影片提取音訊"""
    print(f"正在從影片提取音訊: {video_path}")
    command = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",                    # 不處理視訊
        "-acodec", "pcm_s16le",   # 轉為 WAV
        "-ar", "16000",           # 取樣率 16kHz
        "-ac", "1",               # 單聲道
        audio_path
    ]
    subprocess.run(command, check=True)
    print(f"音訊已提取至: {audio_path}")


def merge_audio_video(video_path: str, audio_path: str, output_path: str):
    """將新音訊合併到影片"""
    print(f"正在合併音訊與影片...")
    # 取得影片長度
    duration_cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", video_path]
    video_duration = float(subprocess.check_output(duration_cmd).strip())
    
    # 取得音訊長度
    duration_cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", audio_path]
    audio_duration = float(subprocess.check_output(duration_cmd).strip())
    
    print(f"影片長度: {video_duration}s, 音訊長度: {audio_duration}s")
    
    # 如果音訊比影片短，就循環音訊；如果長，就截斷
    # 這裡簡單處理：直接合併，FFmpeg 會自動處理長度不一致（通常是截斷或靜音）
    # 為了保險，我們強制輸出長度等於影片長度
    
    command = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", audio_path,
        "-map", "0:v",            # 使用第一個輸入的視訊軌
        "-map", "1:a",            # 使用第二個輸入的音訊軌
        "-c:v", "copy",           # 視訊不重新編碼
        "-c:a", "aac",            # 音訊轉為 AAC
        "-shortest",              # 以最短的流為準（通常是影片）
        output_path
    ]
    subprocess.run(command, check=True)
    print(f"影片已建立: {output_path}")


def process_video(video_path: str):
    """處理單一影片的完整流程（支援任意長度音訊）"""
    video_name = Path(video_path).stem
    
    # 建立目錄
    os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)
    os.makedirs(LATENT_DIR, exist_ok=True)
    os.makedirs(DENOISED_DIR, exist_ok=True)
    os.makedirs(VIDEO_OUTPUT_DIR, exist_ok=True)
    
    # 1. 提取全長音訊
    full_audio_path = os.path.join(TEMP_AUDIO_DIR, f"{video_name}_full.wav")
    extract_audio(video_path, full_audio_path)
    
    # 2. 載入音訊並切分
    waveform, sr = torchaudio.load(full_audio_path)
    # 轉單聲道
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    total_samples = waveform.shape[1]
    chunk_samples = int(10.24 * sr) # MusicLDM 限制 10.24s (163840 samples at 16kHz)
    
    chunks = []
    # 切分音訊
    for i in range(0, total_samples, chunk_samples):
        chunk = waveform[:, i:i + chunk_samples]
        # 如果最後一段太短，補零 (這是選擇性，MusicLDM 其實接受短的，但為了對齊方便我們補齊或保留)
        # 這裡我們保留原狀，讓 MusicLDM 處理，但為了拼接方便，我們確保除了最後一段外都是滿的
        chunks.append(chunk)
    
    print(f"音訊已切分為 {len(chunks)} 段")
    
    processed_audio_parts = []
    
    # 3. 逐段處理
    for idx, chunk in enumerate(chunks):
        print(f"\n=== 正在處理第 {idx+1}/{len(chunks)} 段 ===")
        
        # 儲存暫存 chunk
        chunk_path = os.path.join(TEMP_AUDIO_DIR, f"{video_name}_part_{idx}.wav")
        torchaudio.save(chunk_path, chunk, sr)
        
        # 加噪 (使用固定 Seed)
        print(f"執行加噪 (Seed: {SEED})...")
        latent_path = add_noise_to_audio(
            audio_path=chunk_path,
            output_dir=LATENT_DIR,
            noise_level=NOISE_LEVEL,
            model_id=MODEL_ID,
            seed=SEED # 關鍵：使用固定種子
        )
        
        # 降噪 (使用固定 Seed)
        print(f"執行降噪 (Seed: {SEED})...")
        denoised_path = denoise_audio(
            input_path=latent_path,
            output_dir=DENOISED_DIR,
            init_noise_level=NOISE_LEVEL,
            steps=STEPS,
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            guidance_scale=GUIDANCE_SCALE,
            model_id=MODEL_ID,
            seed=SEED # 關鍵：使用固定種子
        )
        
        # 讀取處理後的音訊
        processed_sr, processed_wav = wavfile.read(denoised_path)
        processed_audio_parts.append(processed_wav)
    
    # 4. 合併音訊
    print("\n正在合併所有音訊段落...")
    final_audio = np.concatenate(processed_audio_parts)
    final_audio_path = os.path.join(TEMP_AUDIO_DIR, f"{video_name}_final.wav")
    wavfile.write(final_audio_path, 16000, final_audio)
    
    # 5. 合併回影片
    output_video_path = os.path.join(VIDEO_OUTPUT_DIR, f"{video_name}_processed.mp4")
    merge_audio_video(video_path, final_audio_path, output_video_path)
    
    # 清理暫存 (選擇性)
    # shutil.rmtree(TEMP_AUDIO_DIR)
    # shutil.rmtree(LATENT_DIR)
    # shutil.rmtree(DENOISED_DIR)
    
    print(f"\n影片處理完成！輸出檔案: {output_video_path}")


def main():
    if not check_ffmpeg():
        return

    # 檢查輸入目錄
    input_dir = Path(VIDEO_INPUT_DIR)
    if not input_dir.exists():
        os.makedirs(VIDEO_INPUT_DIR)
        print(f"已建立目錄 '{VIDEO_INPUT_DIR}'，請將影片放入此資料夾後再執行。")
        return

    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    video_files = []
    for ext in video_extensions:
        video_files.extend(input_dir.glob(f'*{ext}'))
    
    if not video_files:
        print(f"在 '{VIDEO_INPUT_DIR}' 中找不到影片檔案。")
        return
    
    print(f"找到 {len(video_files)} 個影片檔案")
    
    for video_file in video_files:
        print(f"\n>>> 開始處理影片: {video_file} <<<")
        process_video(str(video_file))


if __name__ == "__main__":
    main()
