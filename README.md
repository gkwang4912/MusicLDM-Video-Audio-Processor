# MusicLDM Video Audio Processor

## 專案總覽 (Project Overview)
本專案為一個基於 MusicLDM 擴散模型的影片音訊風格轉換處理工具。
其主要目的是自動從輸入影片中提取音訊，透過 Latent Diffusion Model (LDM) 進行加噪 (Add Noise) 與降噪 (Denoise) 重建，最後將處理後的音訊合併回影片中。
此工具適用於需要對影片配樂進行風格化處理或音訊重生成的開發者與研究人員。
本專案性質為：Tool / Script。

## 系統架構說明 (Architecture Overview)
本系統主要由三個 Python 腳本協同運作：`process_video.py` 作為核心控制器，負責檔案管理與流程調度；`add_noise.py` 負責將原始音訊轉換為 Noisy Latent；`denoise.py` 負責從 Noisy Latent 生成新的目標音訊。
系統依賴 FFmpeg 進行多媒體格式轉換與合併，並使用 `diffusers` 套件載入 `ucsd-reach/musicldm` 模型進行推理。

資料流向為：影片檔 -> 原始 WAV -> 切分片段 -> 加噪 (Latent) -> 降噪 (WAV) -> 合併 WAV -> 輸出影片。

```mermaid
graph TD
    User[User] -->|Input Video| InputDir[video_input/]
    User -->|Execute| ProcessVideo[process_video.py]
    
    ProcessVideo -->|Extract Audio| FFmpeg1[FFmpeg System]
    FFmpeg1 -->|Raw WAV| TempAudio[output/temp_audio/]
    
    ProcessVideo -->|Call| AddNoise[add_noise.py]
    TempAudio -->|Read WAV| AddNoise
    AddNoise -->|Load| Model[MusicLDM Pipeline]
    AddNoise -->|Save Latent| NoisyLatents[output/noisy_latents/]
    
    ProcessVideo -->|Call| Denoise[denoise.py]
    NoisyLatents -->|Read Latent| Denoise
    Denoise -->|Inference| Model
    Denoise -->|Save Processed WAV| DenoisedParts[output/denoised_parts/]
    
    ProcessVideo -->|Concat Audio| FinalAudio[Final Merged WAV]
    ProcessVideo -->|Merge Audio/Video| FFmpeg2[FFmpeg System]
    InputDir -->|Original Video Stream| FFmpeg2
    FinalAudio --> FFmpeg2
    FFmpeg2 -->|Result| OutputDir[output/video/]
```

## 系統流程說明 (System Flow)
主要執行流程由 `process_video.py` 控制，針對每個輸入影片執行完整的 ETL (Extract, Transform, Load) 流程。
關鍵步驟包含音訊長度切分 (Chunking)，以符合 MusicLDM 對輸入長度的限制 (約 10.24 秒)。

```mermaid
flowchart TD
    Start([Start]) --> CheckEnv{Check FFmpeg}
    CheckEnv -- No --> Error[Print Error & Exit]
    CheckEnv -- Yes --> ScanDir[Scan video_input/]
    
    ScanDir --> HasFiles{Files Found?}
    HasFiles -- No --> End([End])
    HasFiles -- Yes --> LoopVideo[For Each Video]
    
    LoopVideo --> Extract[Extract Audio via FFmpeg]
    Extract --> LoadSplit[Load & Split into 10.24s Chunks]
    
    LoadSplit --> LoopChunk[For Each Chunk]
    LoopChunk --> SaveTemp[Save Temp WAV]
    SaveTemp --> CallAddNoise[Call add_noise.py]
    CallAddNoise --> GenLatent[Generate Noisy Latent .pt]
    GenLatent --> CallDenoise[Call denoise.py]
    CallDenoise --> GenAudio[Generate Denoised WAV]
    GenAudio --> StorePart[Store in List]
    
    StorePart --> LoopChunk
    LoopChunk -- All Chunks Done --> MergeParts[Concatenate Audio Parts]
    MergeParts --> MuxAV[Merge Video & New Audio via FFmpeg]
    MuxAV --> LoopVideo
    
    LoopVideo -- All Videos Done --> Finish([Finish])
```

## 資料夾結構說明 (Folder Structure)

*   `./` (專案根目錄)
    *   `process_video.py`: 主程式入口，負責批次處理影片與流程控制。
    *   `add_noise.py`: 功能模組，負責將音訊轉換為 Latent 並添加噪音。
    *   `denoise.py`: 功能模組，負責從 Latent 執行擴散降噪生成音訊。
    *   `MusicLDM/`: 包含專案相關庫或原始碼的目錄。
    *   `musicldm_environment.yml`: Conda 環境設定檔。
    *   `video_input/`: **[輸入]** 使用者需將待處理的影片檔案 (.mp4, .avi 等) 放入此處。
    *   `output/`: **[輸出]** 系統執行產生的所有輸出檔案。
        *   `video/`: 最終合成的結果影片。
        *   `temp_audio/`: 提取出的原始音訊與暫存片段。
        *   `noisy_latents/`: 中間產物，加噪後的 Latent tensor (.pt)。
        *   `denoised_parts/`: 中間產物，分段處理後的音訊 (.wav)。

## 核心模組與重要檔案 (Key Modules & Files)

| 檔案名稱 | 類型 | 功能職責 | 關鍵依賴 |
| :--- | :--- | :--- | :--- |
| `process_video.py` | Controller | 檢查環境、掃描檔案、調用 ffmpeg、切分音訊、整合子模組。 | `subprocess`, `torchaudio`, `numpy` |
| `add_noise.py` | Processor | 載入音訊、重取樣、執行 SDEdit 的加噪步驟 (Forward Process)。 | `diffusers.MusicLDMPipeline`, `torch` |
| `denoise.py` | Processor | 載入 Noisy Latent、執行 SDEdit 的降噪步驟 (Reverse Process)。 | `diffusers.MusicLDMPipeline`, `torch` |

模組關係圖：

```mermaid
classDiagram
    class ProcessVideo {
        +VIDEO_INPUT_DIR : str
        +process_video(video_path)
        +extract_audio()
        +merge_audio_video()
    }
    class AddNoise {
        +add_noise_to_audio()
        +load_audio()
        +steps : int
    }
    class Denoise {
        +denoise_audio()
        +prompt : str
        +guidance_scale : float
    }
    
    ProcessVideo ..> AddNoise : Imports & Calls
    ProcessVideo ..> Denoise : Imports & Calls
    AddNoise ..> HuggingFace : Uses MusicLDMPipeline
    Denoise ..> HuggingFace : Uses MusicLDMPipeline
    
    class HuggingFace {
        diffusers
        ucsd-reach/musicldm
    }
```

## 安裝與環境需求 (Installation & Requirements)

### 系統需求
*   OS: Windows / Linux / macOS
*   Python: 3.8+ (建議)
*   CUDA 支援 (建議用於加速 PyTorch 與 MusicLDM 推理)

### 外部工具
*   **FFmpeg**: 必須安裝並設定於系統 PATH 環境變數中。用於音訊提取與影片合成。

### Python 套件
主要依賴 (參考 `musicldm_environment.yml`):
*   `torch`, `torchaudio`
*   `diffusers`
*   `transformers` (diffusers 依賴)
*   `scipy`, `numpy`

### 安裝步驟 (範例)
```bash
# 若使用 Conda
conda env create -f musicldm_environment.yml
conda activate musicldm

# 或手動安裝 pip 套件
pip install torch torchaudio diffusers transformers scipy numpy
```

## 使用方式 (How to Use)

1.  **準備影片**: 將您的影片檔案 (.mp4, .avi, .mov, .mkv) 放入 `video_input/` 資料夾中。若資料夾不存在請自行建立。
2.  **調整設定 (可選)**: 開啟 `process_video.py` 修改開頭的設定區塊 (如 `PROMPT`, `NOISE_LEVEL`)。
3.  **執行程式**:
    ```bash
    python process_video.py
    ```
4.  **查看結果**: 處理完成後，前往 `output/video/` 查看生成的 `_processed.mp4` 影片。

## 設定說明 (Configuration)

所有可調整參數皆位於 Python 腳本開頭的「設定區塊」全域變數中。

**`process_video.py` 主要設定:**
*   `NOISE_LEVEL` (float): 預設 `0.3`。決定保留多少原始音訊特徵。值越高變化越大。
*   `STEPS` (int): 預設 `200`。擴散模型的採樣步數。
*   `PROMPT` (str): 預設 `"High quality music"`。引導生成風格的文字提示。
*   `NEGATIVE_PROMPT` (str): 預設 `"noise, low quality"`。
*   `GUIDANCE_SCALE` (float): 預設 `1.5`。Classifier-Free Guidance 強度。
*   `MODEL_ID` (str): 預設 `"ucsd-reach/musicldm"`。
*   `SEED` (int): 預設 `42`。固定種子以確保結果可重現。

**注意**: `add_noise.py` 與 `denoise.py` 內亦有相同參數設定，若單獨執行這兩個腳本時需注意參數同步。但在透過 `process_video.py` 執行時，其參數主要由 `process_video.py` 定義與控制 (雖然代碼中目前是各個檔案獨立定義變數，修改時建議三者同步確認)。

## 開發者指南 (Developer Guide)

### 建議閱讀順序
1.  `process_video.py`: 理解整體 ETL 流程與 FFmpeg 指令操作。
2.  `add_noise.py`: 理解如何使用 `MusicLDMPipeline` 取得 VAE Latent 並手動加噪。
3.  `denoise.py`: 理解如何將 Latent 傳回 Pipeline 並使用 `latents` 參數進行 SDEdit。

### 修改注意事項
*   **音訊長度**: MusicLDM 模型通常針對 10.24 秒 (16k 取樣率) 進行訓練。`process_video.py` 中的 `chunk_samples` 設定與此相關，修改時需謹慎。
*   **記憶體使用**: 載入 Diffusion Model 需要較大 VRAM。若遇 OOM (Out of Memory)，可嘗試降低 `chunk_samples` 或使用 CPU (但速度會極慢)。
*   **同步性**: 目前 `add_noise.py` 和 `denoise.py` 的參數是寫死在各自檔案開頭的，`process_video.py` 雖然有定義常數但實際呼叫時並未完全覆蓋所有子模組的預設值 (除了透過函式參數傳遞的部分)。建議在 `process_video.py` 統一管理並傳遞所有參數。

## 已知限制與待辦事項 (Limitations & TODO)

### 限制
*   **音訊接縫**: 由於採用切塊分別處理 (Chunking)，合併後的音訊在切分點可能會有不連續或爆音 (Clipping) 的聽感。
*   **執行速度**: 依賴 GPU 運算，處理長影片會非常耗時。
*   **參數同步**: 部分參數分散在三個檔案中，維護上較為不便。

### TODO
*   [ ] 實作 Overlap-Add 機制以消除音訊切分處的接縫。
*   [ ] 將所有參數提取至獨立的 `config.yaml` 或 `config.py` 統一管理。
*   [ ] 增加批次處理時的進度條顯示 (tqdm)。
*   [ ] 支援更多音訊格式輸入。

## 補充說明 (Notes)
*   本專案生成的 `output/` 資料夾可能會佔用大量磁碟空間 (尤其是 Latent 檔案)，建議定期清理。
*   若遇到 FFmpeg 錯誤，請優先檢查 FFmpeg 版本與系統環境變數設定。
