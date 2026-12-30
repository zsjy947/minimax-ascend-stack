# ComfyUI 工作流操作说明（昇腾 910B2 单卡 NPU 全能版）

> 适用环境：官方 ComfyUI `0.49.0+`（端口 `8189`，单卡 910B2 64GB NPU 模式）+ `vllm-omni-h3`（端口 `8190`，4×910B2 视频后端）。
> 浏览器入口：`http://${HOST_IP}:8189`
> 模型目录：`${MODEL_ROOT}/ComfyUI/models/`（零软链，通过 `extra_model_paths.yaml` 自动挂载；新增权重后在网页按 `R` 刷新节点列表即可，无需重启）。

---

## 0. 画布基础与显存共享机制

- **自动显存调度**：单卡 64GB 910B2 运行原生生图、2K 超分、Foley、BGM、TTS 全部模型时，ComfyUI 会按节点执行顺序自动加载与卸载显存，**无需手动重启切换模型**。
- **内置官方模板**：点击左侧边栏 **Templates（模板库）** 可直接搜索加载：
  - `MiniMax-H3-Image: Text to Image` / `Image Edit`
  - `Qwen Image 2.1: Text to Image` / `Image Edit` / `Remove Background`
  - `vLLM-Omni MiniMax-H3 ...`（T2VA / I2VA / Ref2VA / Latent Mask Editing）
- **文件查看与下载**：生成成品位于容器内 `/workspace/ComfyUI/output/`（图片在子目录或根目录，视频在 `video/`，音频在 `audio/`），网页右侧队列历史可直接预览或右键保存。

---

## 1. 工作流一：原生文生图 & 多图编辑（单卡 NPU）

### 1.1 `MiniMax-H3-Image`（8MP 印刷级主力，6 步极速）

**适用场景**：高分辨率商业海报、4K/8MP 写实/创意主视觉、多图参考编辑（最多 16 张参考图 `<Picture 1..16>`）、以及为 H3 视频生成定妆参考图。

**节点连接**：
```text
UNETLoader (minimax_h3_image_pruned_int8_convrot.safetensors, weight_dtype=default) ──┐
CLIPLoader (qwen3vl_32b_minimax_h3_int8_convrot.safetensors, type=minimax) ───────────┤
VAELoader  (minimax_h3_image_vae_fp16.safetensors) ───────────────────────────────────┤
                                                                                      ▼
MiniMaxH3ImageConditioning (prompt, width=2304, height=3456; 编辑时连 vae 与 image_1..N)
   ├─ positive ──► KSampler (positive)
   ├─ positive ──► ConditioningZeroOut ──► KSampler (negative)
   └─ LATENT   ──► KSampler (latent_image)
                     │
                     ▼
KSampler (steps=6, cfg=1.0, sampler_name=euler, scheduler=simple, denoise=1.0)
   └─► VAEDecode ──► SaveImage
```

**关键参数与实测经验**：
- **固定参数**：CFG 蒸馏模型，**必须保持 `steps = 6`、`cfg = 1.0`、`euler` + `simple`**，无需写负面提示词。
- **推荐分辨率**（有效甜点 4MP–16MP，宽高均为 32 的倍数）：
  - 竖版 2:3 海报：`1664×2496`（4MP）或 **`2304×3456`（8MP，暖机仅 `16.5s`）**；
  - 1:1 方形：`2048×2048` / `3072×3072`；横版 16:9：`2560×1440` / `3840×2176`。
- **多图编辑**：在 `MiniMaxH3ImageConditioning` 连入 `vae` 与 `image_1..N`，提示词中用 `<Picture 1>`、`<Picture 2>` 指代每张参考图的角色与保留项。

---

### 1.2 `Qwen-Image-2.1`（全 BF16，光影氛围 / 复杂排版 / 原生 RGBA 透明层）

**适用场景**：电影感暗调光影、复杂中英文文字排版、原生透明底 PNG（扣图/图层元素）、需要挂 LoRA 或精调负面提示词/ControlNet 的精细化工作流。

**节点连接**：
```text
UNETLoader (qwen_image_2.1_bf16.safetensors)
   └─► [可选] LoraLoaderModelOnly (qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors, strength=1.0)
   └─► QwenImage21Cache (device=auto, dtype=default) ──► KSampler (model)

CLIPLoader (qwen3vl_8b_bf16.safetensors, type=qwen_image) ──► TextEncodeQwenImage21 (prompt, negative_prompt, resolution=1024)
   ├─ positive ──► KSampler (positive)
   └─ negative ──► KSampler (negative)

EmptyLatentImage (width=1024~1280, height=1536~1920, batch_size=1) ──► KSampler (latent_image)
   └─► VAEDecode (vae=qwen_image_2.1_vae_bf16.safetensors) ──► SaveImage
```

**关键参数与实测经验**：
- **标准精修模式**（不挂 Turbo LoRA）：`steps = 25 ~ 35`、`cfg = 1.0`（可微调至 `1.5`）、`euler` + `simple`；`1280×1920` 35 步暖机约 **`37.1s`**。
- **8 步极速模式**：串入 `LoraLoaderModelOnly` 加载 `qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors`，步数降为 `8`、`cfg = 1.0`。
- **透明底与多图编辑**：`TextEncodeQwenImage21` 支持最多 10 张参考图（`image_1..10`）并原生支持 RGBA 4 通道透明图层直出。

---

## 2. 工作流二：MiniMax-H3 视频生成（单段 5–15s & 25s 两段无缝拼接）

### 2.1 单段 5–15s（T2VA / FL2VA / Ref2VA）

1. `VLLMOmniMiniMaxH3Params`：`flow_shift = 12.0`，`audio_flow_shift = 3.0`。
2. `VLLMOmniDiffusionSampling`：`num_inference_steps = 20`（精修可 35–50），`guidance_scale = 1.0`，`true_cfg_scale = 1.0`，`vae_use_tiling = True`，`vae_use_slicing = False`，`n = 1`。
3. `VLLMOmniGenerateVideo`：
   - `url = http://127.0.0.1:8190/v1`；`model = /data1/models/MiniMax/MiniMax-H3`；
   - `width = 1344, height = 768`（横屏 16:9；竖屏用 `768×1344`），`fps = 24`，`duration = 5.0 ~ 15.0`。
   - **Ref2VA**：接 `VLLMOmniVideoReferences`（`image_1..9`、`video_1..3`、`audio_1..3`）；
   - **FL2VA**：不接 `references`，改接 `first_frame` / `last_frame`；
   - **T2VA**：均不接。

> **Ref2VA 两个硬约束**：
> 1. 传入 `audio_1` 时**必须同时传入至少 1 张 `image_1` 或 `video_1`**（纯音频参考会报 400）；
> 2. 参考音频时长必须严格落在 **`[2, 15]` 秒**，建议用 `TrimAudioDuration` 截为 `14.8s`（避免帧对齐进位成 `15.07s` 触发 400 校验失败）。

### 2.2 25s 两段无缝续写（中点硬切零漂移）

```text
Seg 1 (15.0s, 362 帧) ──► GetVideoComponents
   ├─ 前半主体：ImageFromBatch (batch_index=0, length=326) ─────────────────────────┐
   └─ 尾部 3s 锚点：ImageFromBatch (batch_index=290, length=72) ──► CreateVideo      │
        │                                                                           │
        ├─► VLLMOmniMiniMaxH3TemporalMask (source_fps=24, duration=13.0,            │
        │       mode="extension", preserve_fraction=0.22)                           │
        └─► VLLMOmniLatentMaskEditing (audio_mask=-1.0) ──► Seg 2 (13.0s)           │
              └─► GetVideoComponents ──► ImageFromBatch (batch_index=36, length=292)┤
                                                                                    ▼
                                                              ImageBatch (合并得 618 帧 = 25.75s)
```

- **中点硬切原理**：Seg 1 与 Seg 2 有 72 帧（3 秒）重叠区，在重叠正中点（第 326 帧 / Seg 2 第 36 帧）硬切拼接，彻底避开段尾退化与段首跳变，且时间轴与外部音频严格帧对齐。
- **建议检查点**：拼完 618 帧后先接一个 `CreateVideo` + `SaveVideo` 落盘 768P 版本，再往下游送 2K 超分与音效，避免下游报错重跑前段。

---

## 3. 工作流三：视频 2K 超分（双路线一键串接）

直接接在 `GetVideoComponents`（单段）或 `ImageBatch`（25s 拼接帧）之后：

### 3.1 写实 / 真人视频：`RelayVSR 2×`（推荐主力）
```text
UNETLoader (relayvsr_x2_lightx2v_int8_convrot.safetensors) ──┬──► RelayVSRConditioning (images)
                                                             │         ├─ conditioning ──► KSampler (pos & neg)
                                                             │         └─ latent       ──► KSampler (latent_image)
                                                             └──► KSampler (steps=1, cfg=1.0, euler, simple, denoise=1.0)
                                                                       ▼
VAELoader (relayvsr_flash_vae_x2_fp32.safetensors) ──────────────► VSRDecode (images=原768P帧, detail=1.0)
                                                                       ▼
                                                             CreateVideo (fps=24.0, audio=最终音轨) ──► SaveVideo
```
- 效果：`1344×768` → 真 2K **`2688×1536`**，1 步出片、色彩自然零色雾；25s（618 帧）耗时约 9 分钟。

### 3.2 二次元 / 动漫视频：`2x_APISR`（极速主力）
```text
UpscaleModelLoader (2x_APISR_RRDB_GAN_generator.pth) ──► ImageUpscaleWithModel (images) ──► CreateVideo ──► SaveVideo
```
- 效果：15s 真 2K 约 4.2 分钟，线条锐利、平涂色块稳定无扩散晃动。

---

## 4. 工作流四：48kHz 三轨专业音频与口型同步（路线 1 全链路）

> 目标：彻底替换 H3 噪点原声，实现 **清晰人声口型同步 + 画面对点环境拟音 + 48kHz 立体声 BGM** 单图直出。

### 4.1 TTS-First 口型驱动（`IndexTTS-2` + SRT 时间轴）
1. `IndexTTSEmotionOptionsNode`：按需调 8 维情绪（如日常自然 `Happy=0.25, Calm=0.55`）。
2. `IndexTTSEngineNode`（**单卡 NPU 必填配置**）：
   - `model_path = "local:IndexTTS-2"`
   - `device = "cuda"`（由 `launch_npu.py` 自动路由到 NPU）
   - `use_fp16 = True`、`use_cuda_kernel = "false"`、`use_deepspeed = False`、`use_torch_compile = False`、`language = "Chinese"`。
3. `UnifiedTTSSRTNode`：
   - 在 `srt_content` 每条字幕前用 **`[voice_09]`**（清亮年轻女声）或 **`[voice_11]`**（成熟女声）等角色标签指定 `${MODEL_ROOT}/ComfyUI/models/voices/` 下的干声音色；
   - `narrator_voice = "none"`，`timing_mode = "smart_natural"`。
4. **切分喂给 H3 Ref2VA**：
   - `TrimAudioDuration(start_index=0.0, duration=14.8)` → 接 Seg 1 `VLLMOmniVideoReferences.audio_1`；
   - `TrimAudioDuration(start_index=12.08, duration=12.8)` → 接 Seg 2 `VLLMOmniVideoReferences.audio_1`（与 Seg 1 第 290 帧 `290/24 = 12.083s` 精准对齐！）。

### 4.2 画面对点环境音效（`HunyuanVideo-Foley` 48kHz）
1. `HunyuanModelLoader`：`model_name = "hunyuanvideo_foley.pth"`，`precision = "bf16"`，`quantization = "none"`。
2. `HunyuanDependenciesLoader`：`vae_name = "vae_128d_48k.pth"`，`synchformer_name = "synchformer_state_dict.pth"`。
3. `HunyuanFoleySampler`：
   - `image` 接 **768P 拼接帧**（勿传 2K 帧，省显存且效果一致）；
   - `frame_rate = 24.0`，`duration = 25.8`，`cfg_scale = 4.5`，`steps = 50`，`sampler = "euler"`，**`force_offload = True`**；
   - `negative_prompt` 建议写 `"harsh static noise, distortion, buzzing, hiss, muffled, voice, speech, music"`。

### 4.3 纯音乐 BGM（`ACE-Step 1.5 Turbo` 48kHz）
1. `CheckpointLoaderSimple`：`ckpt_name = "ace_step_1.5_turbo_aio.safetensors"`。
2. `TextEncodeAceStepAudio1.5`：填写风格 `tags`、`lyrics = "[Instrumental]"`、`duration = 26.0`、`bpm`、`keyscale`、`generate_audio_codes = True`；配 `ConditioningZeroOut` 作负条件。
3. `EmptyAceStep1.5LatentAudio(seconds=26.0)` → `KSampler(steps=8, cfg=1.0, euler, simple)` → `VAEDecodeAudio`。

### 4.4 原生三轨混音与封装
```text
HunyuanVideo-Foley ──► AudioAdjustVolume (-7 dB)  ──┐
                                                    ├──► AudioMerge (add) ──┐
ACE-Step 1.5 BGM   ──► AudioAdjustVolume (-15 dB) ──┘                       ├──► AudioMerge (add) ──► CreateVideo ──► SaveVideo
                                                                            │
IndexTTS-2 原干声  ──► AudioAdjustVolume (+6 dB)  ──────────────────────────┘
```
- **为什么混入原干声**：H3 Ref2VA 负责让人物嘴型严格对准 `IndexTTS-2` 节奏，最终成片直接用零噪点的原始 `IndexTTS-2` 干声替换 H3 伴音，音质达到专业录音棚水准。

---

## 5. 常用 API 与排障速查

### 5.1 常用 HTTP 接口
```bash
# 查看队列状态（running / pending）
curl -s http://${HOST_IP}:8189/queue

# 中断当前任务
curl -s -X POST http://${HOST_IP}:8189/interrupt

# 上传图片或音频到 input/ 目录（供 LoadImage / LoadAudio 使用）
curl -s -F "image=@sample.jpg" -F "overwrite=true" http://${HOST_IP}:8189/upload/image

# 查看某次任务执行状态与输出文件名
curl -s http://${HOST_IP}:8189/history/<prompt_id>
```

### 5.2 常见问题速查

| 现象 | 原因与解决方法 |
|---|---|
| `references requires at least one image or video` | Ref2VA 传 `audio_1` 时未同时连 `image_1` 或 `video_1`，补一张人物参考图即可 |
| `reference audio 0 duration must be in [2, 15] seconds` | `TrimAudioDuration` 设为 `15.0` 时音频帧取整略超 15s，改为 `14.8` 即可 |
| 新下载的模型在节点下拉框看不到 | 在 ComfyUI 网页按 `R` 刷新节点定义，并确认文件放进了 `${MODEL_ROOT}/ComfyUI/models/` 对应子目录 |
| `QwenEmotion` 启动日志提示 CUDA fallback | 仅影响文本情绪分析节点；8 维情绪滑块（`IndexTTSEmotionOptionsNode`）与音色克隆全部原生走 NPU，可忽略 |
| 删掉 `${MODEL_ROOT}/ComfyUI/hf_cache/` 后 Foley 报错 | `HunyuanVideo-Foley` 离线依赖 `hf_cache/` 里的 `siglip2` 与 `larger_clap_general`，**禁止删除该目录** |
