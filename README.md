# MusicLDM 影片音訊風格轉換系統

## 專案總覽 (Project Overview)
本專案是一個自動化的影片音訊處理系統，利用 **MusicLDM** (基於 Latent Diffusion Models 的音樂生成模型) 技術，將影片中的原始音訊進行風格轉換或重製。

- **專案用途**：自動提取影片音訊，透過加噪與降噪 (SDEdit) 方法，根據文字提示 (Prompt) 重新生成高品質的背景音樂或音效，並合併回影片中。
- **解決的問題**：解決傳統音訊編輯需手動調整的繁瑣，透過 AI 生成與現有音訊結構相似但風格不同的新音訊。
- **使用對象**：影像創作者、AI 音訊研究人員、需要快速替換影片配樂的使用者。
- **專案性質**：多媒體處理工具 (Python Script / Pipeline)。

## 系統架構說明 (Architecture Overview)
本系統主要由三個核心 Python 腳本組成，透過 `process_video.py` 作為總控制器 (Orchestrator)，協調 FFmpeg 進行媒體處理，並調用 `add_noise.py` 與 `denoise.py` 進行 AI 推論。

- **Frontend / Entry**：`process_video.py` 負責處理檔案 I/O、切割音訊、合併結果。
- **AI Core**：依賴 `diffusers` 庫載入 `ucsd-reach/musicldm` 模型。
- **External Tool**：使用系統安裝的 `FFmpeg` 進行格式轉換與影音合併。

```mermaid
graph TD
    User([使用者]) -->|放入影片| InputFolder[video_input/]
    User -->|執行指令| Orchestrator[process_video.py]
    
    subgraph "核心處理模組 (Core Modules)"
        Orchestrator -->|1. 提取音訊| FFmpeg{FFmpeg 工具}
        Orchestrator -->|2. 切割音訊| AudioSlicer[Torchaudio 切割]
        Orchestrator -->|3. 調用加噪| AddNoise[add_noise.py]
        Orchestrator -->|4. 調用降噪| Denoise[denoise.py]
        Orchestrator -->|5. 合併影音| FFmpeg
    end

    subgraph "AI Inference (Diffusers)"
        AddNoise -->|Load| Model[MusicLDM Pipeline]
        Denoise -->|Load| Model
    end

    subgraph "資料流 (Data Flow)"
        InputFolder --> Orchestrator
        Orchestrator -->|Temp WAV| OutputTemp[output/temp_audio/]
        AddNoise -->|Noisy Latents| OutputLatent[output/noisy_latents/]
        OutputLatent --> Denoise
        Denoise -->|Denoised WAV| OutputDenoised[output/denoised_parts/]
        OutputDenoised --> Orchestrator
        Orchestrator -->|Final MP4| OutputVideo[output/video/]
    end
```

## 系統流程說明 (System Flow)
主要執行流程由 `process_video.py` 控制，採用「提取 -> 切分 -> 逐段轉換 -> 合併」的策略，以突破 MusicLDM 模型單次生成長度 (約 10.24 秒) 的限制。

```mermaid
flowchart TD
    Start([啟動 process_video.py]) --> CheckEnv{檢查環境}
    CheckEnv -->|無 FFmpeg| ErrorEnv([報錯提示安裝 FFmpeg])
    CheckEnv -->|Pass| ScanDir[掃描 video_input/ 資料夾]
    
    ScanDir -->|無影片| End([結束])
    ScanDir -->|發現影片| LoopVideo[遍歷每個影片]
    
    LoopVideo --> Step1[提取全影片音訊 (ffmpeg)]
    Step1 --> Step2[讀取並切分音訊 (每段 10.24s)]
    
    Step2 --> LoopChunk[逐段處理迴圈]
    
    subgraph "AI 處理迴圈"
        LoopChunk --> SaveChunk[儲存暫存音訊段]
        SaveChunk --> CallAddNoise[呼叫 add_noise_to_audio]
        CallAddNoise --> LatentGen[生成 Noisy Latent (.pt)]
        LatentGen --> CallDenoise[呼叫 denoise_audio]
        CallDenoise --> GenAudio[生成重製音訊 .wav]
    end
    
    GenAudio -->|下一段| LoopChunk
    LoopChunk -->|所有段落完成| MergeAudio[合併所有新音訊段 (numpy contract)]
    
    MergeAudio --> MergeVideo[合併新音訊與原視訊 (ffmpeg)]
    MergeVideo --> OutputSave[輸出至 output/video/]
    OutputSave -->|下一個影片| LoopVideo
    
    LoopVideo -->|全部完成| Finish([任務完成])
```

## 資料夾結構說明 (Folder Structure)
本專案採用輸入/輸出分離的結構，中間產物與最終結果皆位於 `output/` 下。

```
/ (Project Root)
├── MusicLDM/               # MusicLDM 原始碼或相關子模組 (參照 git submodule)
├── interface/              # (可能包含網頁或圖形介面相關程式碼，未直接參與主流程)
├── video_input/            # [輸入] 使用者需將待處理影片放入此處
├── output/                 # [輸出] 所有生成的檔案存放處
│   ├── temp_audio/         # [暫存] 原始提取的音訊與切分片段
│   ├── noisy_latents/      # [暫存] 經過 add_noise 轉換後的 Latent 檔案 (.pt)
│   ├── denoised_parts/     # [暫存] 經過 MusicLDM 重製後的音訊片段
│   └── video/              # [最終結果] 合成好的 MP4 影片
├── process_video.py        # [主程式] 整合完整流程的入口腳本
├── add_noise.py            # [模組] 負責將音訊轉為 Latent 並加噪
├── denoise.py              # [模組] 負責將 Noisy Latent 還原為音訊
├── musicldm_environment.yml # Conda 環境設定檔
└── README.md               # 本說明文件
```

## 核心模組與重要檔案 (Key Modules & Files)

### 1. `process_video.py` (Controller)
- **職責**：自動化批次處理腳本。負責檔案管理、呼叫 FFmpeg、切割長音訊以適配模型限制，並串接加噪與降噪函式。
- **關鍵函式**：
  - `extract_audio()`: 從影片剝離音訊。
  - `process_video()`: 核心邏輯，包含切割與迴圈。
  - `merge_audio_video()`: 將生成音訊封裝回影片。

### 2. `add_noise.py` (Encoder & Noise Injector)
- **職責**：將時域音訊 (WAV) 轉換為 Latent Representation，並根據設定的 `NOISE_LEVEL` 加入高斯雜訊。這是 SDEdit (Stochastic Differential Editing) 的第一步。
- **關鍵產出**：`.pt` 檔案，包含 `noisy_latent`, `clean_latent`, `noise_level` 等資訊。

### 3. `denoise.py` (Decoder & Generator)
- **職責**：讀取加噪後的 Latent，使用 MusicLDM 模型根據 Prompt (如 "High quality music") 進行去噪生成。
- **關鍵參數**：`PROMPT` (文字提示), `STEPS` (推論步數), `GUIDANCE_SCALE` (CFG Scale)。

模組依賴關係如下：

```mermaid
classDiagram
    class ProcessVideo {
        +VIDEO_INPUT_DIR
        +VIDEO_OUTPUT_DIR
        +process_video()
        +extract_audio()
        +merge_audio_video()
    }

    class AddNoiseModule {
        +add_noise_to_audio(audio_path, noise_level, seed)
        +load_audio()
    }

    class DenoiseModule {
        +denoise_audio(input_path, prompt, steps, seed)
    }

    class ExternalLib {
        +Diffusers.MusicLDMPipeline
        +FFmpeg
        +Torchaudio
    }

    ProcessVideo --> AddNoiseModule : Import & Call
    ProcessVideo --> DenoiseModule : Import & Call
    ProcessVideo ..> ExternalLib : System Call (FFmpeg)
    AddNoiseModule ..> ExternalLib : Uses Pipeline
    DenoiseModule ..> ExternalLib : Uses Pipeline
```

## 安裝與環境需求 (Installation & Requirements)

### 系統需求
- **OS**: Windows / Linux / macOS
- **GPU**: 強烈建議使用 NVIDIA GPU (CUDA 支援)，因為 Diffusion Model 推論極為耗時。
- **FFmpeg**: 必須安裝並加入系統環境變數 (PATH)。

### 語言與套件
- **Python**: 建議 3.8+
- **核心套件**:
  - `torch`, `torchaudio`
  - `diffusers` (Hugging Face)
  - `numpy`, `scipy`
  - `transformers`

### 安裝步驟
1. 建立環境 (參考 `musicldm_environment.yml`):
   ```bash
   conda env create -f musicldm_environment.yml
   conda activate musicldm
   ```
2. 確保 FFmpeg 可用:
   ```bash
   ffmpeg -version
   ```

## 使用方式 (How to Use)

### 1. 準備影片
將您想要處理的影片檔案 (支援 `.mp4`, `.avi`, `.mov`, `.mkv`) 放入 `video_input/` 資料夾中。若資料夾不存在，請手動建立。

### 2. 調整參數 (Optional)
開啟 `process_video.py`，編輯上方的設定區塊：
```python
NOISE_LEVEL = 0.3             # 0.0~1.0，越高品質破壞越多，重生成分越高
PROMPT = "High quality music" # 想要生成的音樂風格描述
STEPS = 200                   # 生成步數，越高細節通常越好但越慢
MODEL_ID = "ucsd-reach/musicldm"
```

### 3. 執行處理
在終端機執行：
```bash
python process_video.py
```
程式會自動掃描 `video_input` 中的所有影片，依序進行處理。

### 4. 取得結果
處理完成後，請至 `output/video/` 資料夾查看檔名後綴為 `_processed.mp4` 的影片。

## 設定說明 (Configuration)
主要設定參數位於各 Python 腳本的頂部全域變數區：

| 參數 | 所在檔案 | 預設值 | 說明 |
|------|----------|--------|------|
| `NOISE_LEVEL` | `process_video.py` / `add_noise.py` | 0.3 | 決定保留多少原音訊特徵。數值小則接近原音；數值大則接近純生成。 |
| `PROMPT` | `process_video.py` / `denoise.py` | "High quality music" | 指導生成的文字提示。 |
| `NEGATIVE_PROMPT` | `process_video.py` | "noise, low quality" | 負面提示，告訴模型不想要什麼。 |
| `STEPS` | `process_video.py` | 200 | 擴散模型的去噪步數。 |
| `SEED` | `process_video.py` | 42 | 固定隨機種子，確保結果可重現。 |

## 開發者指南 (Developer Guide)
- **程式碼修改路徑**：
  - 若要改變音訊預處理邏輯 (如 Sample Rate)，請修改 `add_noise.py` 中的 `load_audio`。
  - 若要更換模型 (如使用 AudioLDM)，請修改 `MODEL_ID` 並確保 `diffusers` Pipeline 相容。
  - 若要調整影片合併參數 (如 bitrate)，請修改 `process_video.py` 中的 `merge_audio_video` 函式。

## 已知限制與待辦事項 (Limitations & TODO)

### 已知限制 (Limitations)
- **長度限制**：MusicLDM 模型原生限制約 10.24 秒。本系統透過切分 (Chunking) 解決，但段落間可能會有極微小的接縫或風格不連貫。
- **處理速度**：Diffusion Model 推論單段需時較長，處理長影片會非常耗時。
- **FFmpeg 依賴**：必須依賴外部 FFmpeg 執行檔，無法純 Python 執行。

### 待辦事項 (TODO)
- [ ] 實作 Overlap-add 機制以消除段落間的接縫爆音。
- [ ] 支援批次處理多個 Prompt (針對影片不同段落)。
- [ ] 加入進度條顯示 (目前僅 print 文字進度)。

## 補充說明 (Notes)
- 首次執行時，`diffusers` 會自動下載 `ucsd-reach/musicldm` 模型權重 (約數 GB)，請確保網路連線暢通。
- 暫存檔案 (`output/temp_audio` 等) 預設不會自動刪除，以便除錯。若硬碟空間不足請手動清理。
