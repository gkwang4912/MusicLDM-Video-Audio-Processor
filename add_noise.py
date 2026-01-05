"""
MusicLDM 音訊加噪腳本
在 latent 空間對音訊進行加噪處理

使用方式：
1. 將音訊檔案放入 input/ 資料夾
2. 修改下方設定區塊
3. 執行 python add_noise.py
"""

import os
import torch
import torchaudio
from pathlib import Path
from diffusers import MusicLDMPipeline
import numpy as np
import scipy.io.wavfile as wavfile

# ============================================================
# 設定區塊 - 可直接修改這些參數
# ============================================================
INPUT_DIR = "input"              # 輸入資料夾
OUTPUT_DIR = "output/noisy"      # 輸出資料夾
NOISE_LEVEL = 0.3                # 噪音等級 (0.0~1.0)，越大噪音越多
MODEL_ID = "ucsd-reach/musicldm" # 模型 ID
SEED = 42                        # 隨機種子
# ============================================================


def load_audio(audio_path: str, target_sr: int = 16000, max_duration: float = 10.24):
    """載入並預處理音訊"""
    waveform, sample_rate = torchaudio.load(audio_path)
    
    # 轉換為單聲道
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    # 重新取樣
    if sample_rate != target_sr:
        resampler = torchaudio.transforms.Resample(sample_rate, target_sr)
        waveform = resampler(waveform)
    
    # 限制長度（MusicLDM 最大支援 ~10.24 秒）
    max_samples = int(max_duration * target_sr)
    if waveform.shape[1] > max_samples:
        waveform = waveform[:, :max_samples]
    
    return waveform, target_sr


def add_noise_to_audio(
    audio_path: str,
    output_dir: str,
    noise_level: float = 0.3,
    model_id: str = "ucsd-reach/musicldm",
    seed: int = 42
):
    """
    對音訊進行加噪
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    print(f"使用裝置: {device}")
    print(f"載入模型: {model_id}")
    
    # 載入完整 pipeline
    pipe = MusicLDMPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe = pipe.to(device)
    
    # 設定生成器
    generator = torch.Generator(device=device).manual_seed(seed)
    
    # 載入音訊
    print(f"載入音訊: {audio_path}")
    waveform, sr = load_audio(audio_path)
    audio_length_in_s = waveform.shape[1] / sr
    print(f"音訊長度: {audio_length_in_s:.2f} 秒")
    
    # 使用 pipeline 生成一個基準 latent 來取得正確的維度
    # 這樣可以確保 latent 維度與 pipeline 期待的一致
    print("生成基準 latent...")
    with torch.no_grad():
        # 用很少的步數生成一個 latent 只是為了取得正確的維度
        result = pipe(
            prompt="music",
            num_inference_steps=1,
            audio_length_in_s=audio_length_in_s,
            generator=generator,
            output_type="latent"
        )
        latent_shape = result.audios.shape
        print(f"Latent 形狀: {latent_shape}")
    
    # 重新設定生成器
    generator = torch.Generator(device=device).manual_seed(seed)
    
    # 生成初始乾淨 latent
    clean_latent = torch.randn(latent_shape, generator=generator, device=device, dtype=dtype)
    
    # 設定 scheduler
    scheduler = pipe.scheduler
    num_train_timesteps = scheduler.config.num_train_timesteps
    scheduler.set_timesteps(num_train_timesteps)
    
    # 計算對應的 timestep
    timestep = int(noise_level * num_train_timesteps)
    timestep = min(timestep, num_train_timesteps - 1)
    t = torch.tensor([timestep], device=device)
    
    print(f"加噪等級: {noise_level} (timestep: {timestep}/{num_train_timesteps})")
    
    # 生成噪音
    noise = torch.randn_like(clean_latent)
    
    # 使用 scheduler 的加噪方法
    noisy_latent = scheduler.add_noise(clean_latent, noise, t)
    
    # 儲存結果
    os.makedirs(output_dir, exist_ok=True)
    audio_name = Path(audio_path).stem
    
    # 儲存加噪後的 latent 和相關資訊
    latent_path = os.path.join(output_dir, f"{audio_name}_noisy.pt")
    save_data = {
        'noisy_latent': noisy_latent.cpu(),
        'clean_latent': clean_latent.cpu(),
        'noise': noise.cpu(),
        'noise_level': noise_level,
        'timestep': timestep,
        'num_train_timesteps': num_train_timesteps,
        'audio_length_in_s': audio_length_in_s,
        'original_audio_path': audio_path,
        'seed': seed,
        'latent_shape': list(latent_shape)
    }
    torch.save(save_data, latent_path)
    print(f"已儲存 latent: {latent_path}")
    
    # 複製原始音訊作為參考
    ref_path = os.path.join(output_dir, f"{audio_name}_original.wav")
    waveform_np = waveform.squeeze().numpy()
    wavfile.write(ref_path, sr, waveform_np)
    print(f"已儲存原始音訊參考: {ref_path}")
    
    print("加噪完成!")
    print(f"\n提示: 請執行 denoise.py 來降噪生成音訊")
    return latent_path


def main():
    """主程式"""
    input_dir = Path(INPUT_DIR)
    
    if not input_dir.exists():
        print(f"錯誤: 輸入目錄 '{INPUT_DIR}' 不存在")
        print("請建立 input/ 資料夾並放入音訊檔案")
        return
    
    # 尋找音訊檔案
    audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(input_dir.glob(f'*{ext}'))
    
    if not audio_files:
        print(f"錯誤: 在 '{INPUT_DIR}' 中找不到音訊檔案")
        print(f"支援的格式: {', '.join(audio_extensions)}")
        return
    
    print(f"找到 {len(audio_files)} 個音訊檔案")
    
    for audio_file in audio_files:
        print(f"\n處理: {audio_file}")
        add_noise_to_audio(
            audio_path=str(audio_file),
            output_dir=OUTPUT_DIR,
            noise_level=NOISE_LEVEL,
            model_id=MODEL_ID,
            seed=SEED
        )


if __name__ == "__main__":
    main()
