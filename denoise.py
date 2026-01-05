"""
MusicLDM 音訊降噪腳本
使用擴散模型從加噪的 latent 進行去噪生成

使用方式：
1. 先執行 add_noise.py 產生加噪 latent
2. 修改下方設定區塊
3. 執行 python denoise.py
"""

import os
import torch
from pathlib import Path
from diffusers import MusicLDMPipeline
import numpy as np
import scipy.io.wavfile as wavfile

# ============================================================
# 設定區塊 - 可直接修改這些參數
# ============================================================
INPUT_PATH = "output/noisy"               # 輸入資料夾（包含 .pt 檔案）
OUTPUT_DIR = "output/denoised"            # 輸出資料夾
INIT_NOISE_LEVEL = 0.3                    # 初始噪音等級（需與加噪時相同）
STEPS = 200                               # 擴散步數，越多品質越好
PROMPT = "Hiphop beat"             # 文字提示
NEGATIVE_PROMPT = "noise"    # 負面提示
GUIDANCE_SCALE = 2.0                      # 引導強度
MODEL_ID = "ucsd-reach/musicldm"          # 模型 ID
# ============================================================


def denoise_audio(
    input_path: str,
    output_dir: str,
    init_noise_level: float = 0.3,
    steps: int = 200,
    prompt: str = "High quality music",
    negative_prompt: str = "low quality, noise",
    guidance_scale: float = 2.0,
    model_id: str = "ucsd-reach/musicldm",
    seed: int = 42
):
    """
    從加噪的 latent 進行去噪生成
    使用 MusicLDM pipeline 的 latents 參數實現 SDEdit
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    print(f"使用裝置: {device}")
    print(f"載入模型: {model_id}")
    
    # 載入 pipeline
    pipe = MusicLDMPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe = pipe.to(device)
    
    # 設定生成器
    generator = torch.Generator(device=device).manual_seed(seed)
    
    # 載入加噪的 latent 資料
    print(f"載入 latent 資料: {input_path}")
    data = torch.load(input_path, map_location=device, weights_only=False)
    
    noisy_latent = data['noisy_latent'].to(device).to(dtype)
    noise_level = data['noise_level']
    audio_length_in_s = data.get('audio_length_in_s', 10.24)
    original_path = data.get('original_audio_path', 'unknown')
    latent_shape = data.get('latent_shape', list(noisy_latent.shape))
    
    print(f"原始音訊: {original_path}")
    print(f"噪音等級: {noise_level}")
    print(f"音訊長度: {audio_length_in_s:.2f} 秒")
    print(f"Latent 形狀: {latent_shape}")
    
    # 計算實際要執行的步數
    # SDEdit: 從 noise_level * steps 開始，到 0 結束
    actual_steps = int(steps * (1 - init_noise_level))
    actual_steps = max(actual_steps, 10)  # 至少 10 步
    
    print(f"降噪參數:")
    print(f"  - 總推論步數: {actual_steps}")
    print(f"  - 提示: {prompt}")
    print(f"  - 負面提示: {negative_prompt}")
    print(f"  - 引導強度: {guidance_scale}")
    print(f"  - Seed: {seed}")
    
    print("開始降噪...")
    
    # 使用 pipeline 進行降噪
    # 傳入 latents 參數，pipeline 會從這個 latent 開始去噪
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        audio_length_in_s=audio_length_in_s,
        num_inference_steps=actual_steps,
        guidance_scale=guidance_scale,
        latents=noisy_latent,
        output_type="np",
        generator=generator
    )
    
    audio_output = result.audios[0]
    print(f"輸出音訊形狀: {audio_output.shape}")
    
    # 儲存結果
    os.makedirs(output_dir, exist_ok=True)
    input_name = Path(input_path).stem.replace('_noisy', '')
    output_path = os.path.join(output_dir, f"{input_name}_denoised.wav")
    
    # 正規化並儲存（16-bit PCM）
    audio_output = audio_output / (np.abs(audio_output).max() + 1e-8)
    audio_output = (audio_output * 32767).astype(np.int16)
    
    wavfile.write(output_path, 16000, audio_output)
    print(f"已儲存降噪音訊: {output_path}")
    print("降噪完成!")
    return output_path


def main():
    """主程式"""
    input_dir = Path(INPUT_PATH)
    
    if not input_dir.exists():
        print(f"錯誤: 輸入目錄 '{INPUT_PATH}' 不存在")
        print("請先執行 add_noise.py 產生加噪 latent")
        return
    
    pt_files = list(input_dir.glob('*_noisy.pt'))
    
    if not pt_files:
        print(f"錯誤: 在 '{INPUT_PATH}' 中找不到 .pt 檔案")
        print("請先執行 add_noise.py 產生加噪 latent")
        return
    
    print(f"找到 {len(pt_files)} 個 latent 檔案")
    
    for pt_file in pt_files:
        print(f"\n處理: {pt_file}")
        denoise_audio(
            input_path=str(pt_file),
            output_dir=OUTPUT_DIR,
            init_noise_level=INIT_NOISE_LEVEL,
            steps=STEPS,
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            guidance_scale=GUIDANCE_SCALE,
            model_id=MODEL_ID
        )


if __name__ == "__main__":
    main()
