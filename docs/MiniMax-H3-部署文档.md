# MiniMax-H3 ComfyUI 视频生成服务 · 从零部署与使用手册

> 自包含手册：从下载权重、克隆代码开始，到服务可用、能发生成请求。
> 服务地址：`http://${HOST_IP}:8189`　　整理日期：2026-11-13

---

## 0. 环境约定

| 项 | 值 |
|---|---|
| 教程来源 | **https://ai.atomgit.com/Ascend-SACT/MiniMax-H3-Comfy-NPU**（交付仓库：补丁、安装脚本、版本台账、打包 Turbo 节点、官方工作流、启停脚本） |
| 宿主机工作目录 | `${HOME}/minimax-ascend-stack`，挂载为容器内 `/workspace`（下文命令写容器内路径，括号标注宿主机对应路径） |
| 权重目录 | 宿主机 `/data1/models/MiniMax-H3`，容器内同路径可见 |
| 硬件 | Atlas 910B 8 卡，使用物理卡 4-7，容器内枚举为逻辑 0-3 |
| 容器镜像 | `quay.io/ascend/vllm-omni:v0.32.0`（CANN 9.1.0 + torch-npu 2.10.0.post4） |
| 官方验证环境 | CANN 9.0.1 + torch-npu post2 + 镜像 `v0.26.0-a3`；差异带来的强制修改见第 6 节 |
| 端口 | 8189（ComfyUI 无认证，仅限内网） |

**锁定版本**（禁止升级/切换）：

| 组件 | 仓库 | Commit |
|---|---|---|
| ComfyUI | `https://github.com/Comfy-Org/ComfyUI.git` | `bd34f338ac505ea79e43968753968a464060e609`（v0.32.0） |
| ComfyUI-MiniMax-H3-Turbo | `https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo.git` | `546b5028f4934f5129eb6c7142c2f3e461dfddbf`（v1.2.3；**不得 git clone 安装**，用交付包内带 NPU 修改的打包版） |

---

## 一、下载权重（宿主机）

```bash
# DiT / 文本编码器 / VAE（目录结构随仓库子路径生成）
hf download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors \
  diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_fp16.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir /data1/models/MiniMax-H3

# Turbo LoRA（8 步加速）
hf download larryvrh/MiniMax-H3-Turbo-Lora \
  minimax_h3_turbo_v4_step600_ema.safetensors \
  --local-dir /data1/models/MiniMax-H3/loras
```

下载完成后的目录结构（即后续 `extra_model_paths.yaml` 依赖的结构）：

```text
/data1/models/MiniMax-H3/
├── diffusion_models/  minimax_h3_fl2va_int8_convrot.safetensors
│                      minimax_h3_ref2va_pruned_int8_convrot.safetensors
├── text_encoders/     qwen3vl_32b_minimax_h3_int8_convrot.safetensors
├── vae/               minimax_h3_video_vae_fp16.safetensors
│                      minimax_h3_audio_vae_fp32.safetensors
└── loras/             minimax_h3_turbo_v4_step600_ema.safetensors
```

可选项：Open-H3-Regenerate 节点的权重（共约 20GB，国内网络先 `export HF_ENDPOINT=https://hf-mirror.com`；用不到该节点可不下载）：

```bash
# 仓库根目录下执行；MODEL_ROOT 取自 .env，未设用 /data1/models
MODEL_ROOT=/data1/models bash scripts/h3_regen_weights.sh
# → vae/fast_h3_vae_noncausal_24l.safetensors、loras/open_h3_regenerate_2k_lora.safetensors、loras/sharp_curve_branches.safetensors
```

可选项（质量对照用，暂未下载）：`minimax_h3_ref2va_bf16.safetensors`（约 66.3 GB）、`qwen3vl_32b_minimax_h3_bf16.safetensors`（约 51.5 GB）、`minimax_h3_turbo_v4_step600.safetensors`。VAE 也可走镜像源 https://ai.gitcode.com/hf_mirrors/Comfy-Org/MiniMax-H3 。

---

## 二、克隆代码

```bash
# 宿主机 ${HOME}/minimax-ascend-stack 下：交付包（补丁与脚本来源）
cd ${HOME}/minimax-ascend-stack
git clone https://atomgit.com/Ascend-SACT/MiniMax-H3-Comfy-NPU.git patch
# → 宿主机 ${HOME}/minimax-ascend-stack/patch = 容器内 /workspace/patch
```

---

## 三、创建容器（宿主机）

物理卡 4-7 挂入容器，容器内 CANN 枚举为逻辑 0/1/2/3，后续配置一律按 `NPU_DEVICES=0,1,2,3`：

```bash
docker run -itd -u root \
  --name comfyui-npu \
  --network host --ipc host \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /data1/models/MiniMax-H3:/data1/models/MiniMax-H3 \
  -v ${HOME}/minimax-ascend-stack:/workspace \
  quay.io/ascend/vllm-omni:v0.32.0 /bin/bash

docker exec -it comfyui-npu /bin/bash
npu-smi info    # 验证容器内可见 4 卡
```

（挂载清单取自交付包 README 示例；容器断网时在有网机器下载后拷入。）

---

## 四、容器内：安装 ComfyUI 并打补丁

```bash
export COMFY_HOME=/workspace/ComfyUI            # 宿主机 ${HOME}/minimax-ascend-stack/ComfyUI
export PATCH_SOURCE=/workspace/patch

# 1) ComfyUI 锁定 commit（禁止 pull / 切版本）
git clone https://github.com/Comfy-Org/ComfyUI.git "${COMFY_HOME}"
git -C "${COMFY_HOME}" checkout --detach bd34f338ac505ea79e43968753968a464060e609

# 2) Python 依赖（镜像内 python 路径以实际为准：ls /usr/local/ | grep python）
PYTHON_BIN=$(ls /usr/local/python3.12.13/bin/python3 2>/dev/null || which python3)
"${PYTHON_BIN}" -m pip install -r "${COMFY_HOME}/requirements.txt"

# 3) 安装 Turbo 打包节点 + 官方工作流 + extra_model_paths 模板 + runtime 启停脚本
COMFY_HOME="${COMFY_HOME}" bash "${PATCH_SOURCE}/install_deps_minimax_h3.sh"
```

> **v0.32.0 镜像注意**：脚本开头的版本断言要求 `torch-npu==2.10.0.post2`，本镜像是 post4（实测可用）。断言报错时跳过断言、手工执行复制部分：
> ```bash
> cp -a "${PATCH_SOURCE}/additional_files/custom_nodes/ComfyUI-MiniMax-H3-Turbo" "${COMFY_HOME}/custom_nodes/"
> mkdir -p "${COMFY_HOME}/user/default/workflows/minimax-h3"
> cp -a "${PATCH_SOURCE}/additional_files/workflows/minimax-h3/." "${COMFY_HOME}/user/default/workflows/minimax-h3/"
> cp -n "${PATCH_SOURCE}/additional_files/extra_model_paths.yaml" "${COMFY_HOME}/extra_model_paths.yaml"
> mkdir -p /workspace/runtime && cp -a "${PATCH_SOURCE}/additional_files/runtime/." /workspace/runtime/
> ```

```bash
# 4) 应用源码补丁（--check 必须通过；出现 .rej 不得强行跳过）
cd "${COMFY_HOME}"
git apply --check "${PATCH_SOURCE}/comfy-ui-changes.patch"
git apply "${PATCH_SOURCE}/comfy-ui-changes.patch"
```

补丁内容：新增 `comfy/multidevice.py`（序列/张量并行协调器）、`comfy/multinpu.py`（HCCL 封装）；改造 `comfy_extras/nodes_minimax_h3.py`（`MultiNPUParallelConfig`、多卡 VAE 解码）、`comfy/ldm/minimax/model.py`（DiT 序列并行）、`comfy/ops.py`（INT8 走 `npu_quant_matmul`）。

> 交付包另含 ComfyUI-LTXVideo、ComfyUI-KJNodes 打包目录，属 LTX 工作流用，本服务不依赖；共享目录里其它节点的依赖告警（skimage/xFormers）忽略，以 `MultiNPUParallelConfig` 与 MiniMax Turbo 导入成功为准。

---

## 五、权重挂接

直接覆盖写入（若文件已存在则先看一眼有没有其它命名块需保留）：

```bash
cat > /workspace/ComfyUI/extra_model_paths.yaml <<'EOF'
minimax_h3:
  base_path: /data1/models/MiniMax-H3
  diffusion_models: diffusion_models
  text_encoders: text_encoders
  vae: vae
  loras: loras
EOF
cat /workspace/ComfyUI/extra_model_paths.yaml   # 确认内容
```

重启后启动日志出现 `Adding extra search path` 即生效。

---

## 六、本环境强制修改（与官方验证环境的差异，缺一不可）

官方按 CANN 9.0.1 验证；本镜像 CANN 9.1.0 实测两个致命问题，必须用环境变量修正：

1. **禁用 CANN TBE 算子知识库**。现象：Ref2VA 多卡首步静默挂死，约 600s 后 follower 抛 `BrokenBarrierError`（`multidevice.py:76`）。根因（faulthandler 抓栈定位）：CANN 9.1.0 的 TBE 知识库（`tbe/common/repository_manager`）遇新算子 shape 懒初始化，fork `multiprocessing.Manager`，在持有多 NPU 上下文的进程内死锁；Ref2VA 的 adaln shape 触发。开关依据：CANN `interface.py::validate_cannkb_entry()` 读 `CANN_KNOWLEDGE_BANK_PROCESS_NUM`，设 `0` 即禁用。
2. **多卡通信固定 peer 后端**。现象：默认 `auto` 选 HCCL `allgatherv` 时首步挂死（复现 5 次）；`peer_copy_cat` 稳定。开关依据：`comfy/multidevice.py::SequenceParallelCoordinator` 读 `COMFYUI_MULTI_DEVICE_BACKEND`（`auto/hccl/peer`）。
3. **CANN 路径适配**：runtime 脚本默认 `ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.0.1`，本镜像目录名不同，先 `ls /usr/local/Ascend/` 确认再设。

**启动前必设的全部环境变量**：

```bash
export COMFY_HOME=/workspace/ComfyUI
export COMFYUI_RUNTIME_ROOT=/workspace/runtime
export PYTHON_BIN=<第四节确认的 python3 路径>
export NPU_DEVICES=0,1,2,3
export COMFYUI_PORT=8189
export ASCEND_HOME_PATH=<第 3 条查到的 CANN 目录>
export COMFYUI_MULTI_DEVICE_BACKEND=peer      # 必须
export CANN_KNOWLEDGE_BANK_PROCESS_NUM=0      # 必须
```

`start_comfyui-4npu.sh` 内 `COMFYUI_MULTI_DEVICE_BACKEND` 取 `${VAR:-auto}`，预先 export 即覆盖；`CANN_KNOWLEDGE_BANK_PROCESS_NUM` 直接透传。也可把后两行写进启动脚本 `source set_env.sh` 之后。**漏任何一个，多卡 Ref2VA 必挂死。**

---

## 七、Turbo 节点的视频参考修复（必须应用，整段直接执行）

交付包内 Turbo 节点已含 NPU 验证修改，但其 adaln e-grid 注入只兼容**图参考**；工作流一旦带 `ref_videos`，第一步采样即崩 `RuntimeError: size of tensor a (3) must match size of tensor b (2)`。根因：`wrap` 统计 `unique_t` 行数时未解包 `CONDConstant`、ref-kind 字符串写错（视频参考在 layout 中是合块 kind `"video_audio"`）、硬编码行数。以下脚本将 `_inject_adaln_egrid` 内的 `wrap` 替换为 v3 逻辑（所需 `_time_shift_sigma` 等函数打包版已自带），自带唯一性断言、备份与语法校验：

```bash
cd /workspace/ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Turbo
cp __init__.py __init__.py.bak

python3 - <<'PYEOF'
p = "__init__.py"
src = open(p, encoding="utf-8").read()

OLD = '''    def wrap(executor, *args, **kwargs):
        ts = args[1] if len(args) > 1 else kwargs.get("timestep")
        ctx = args[2] if len(args) > 2 else kwargs.get("context")
        payload = kwargs.get("minimax_payload") or {}
        has_vc = bool(payload.get("keyframes") or payload.get("refs"))
        us = _unique_t(ts, shift_v, shift_a, has_vc)
        shared["silu_temb"] = _interp_egrid(us, E, ctx.device, ctx.dtype)
        return executor(*args, **kwargs)'''

NEW = '''    def wrap(executor, *args, **kwargs):
        ts = args[1] if len(args) > 1 else kwargs.get("timestep")
        ctx = args[2] if len(args) > 2 else kwargs.get("context")
        payload = kwargs.get("minimax_payload")
        for _ in range(3):
            if payload is None or isinstance(payload, dict):
                break
            payload = getattr(payload, "value", None)
        if not isinstance(payload, dict):
            payload = {}
        layout = payload.get("layout")
        segs = getattr(layout, "segments", None) or []
        kinds = {k for _, _, k in segs}
        if not kinds:
            kinds = {b.get("kind") for b in (payload.get("refs") or []) if isinstance(b, dict)}
        print("[h3turbo-debug] payload keys=%s seg_kinds=%s" % (
            sorted(payload.keys()), sorted(str(k) for k in kinds)), flush=True)
        sv = float(min(max(float(ts.flatten()[0]) / 1000.0, 1e-6), 1.0))
        t_v = 1.0 - sv
        t_a = 1.0 - _time_shift_sigma(sv, shift_v, shift_a)
        rows = {t_v, t_a}
        try:
            from comfy.ldm.minimax.model import VISUAL_COND_TIMESTEP as _VA, AUDIO_COND_TIMESTEP as _AA
        except Exception:
            _VA, _AA = 0.999, 1.0
        vis_aug = float(payload.get("visual_cond_noise_aug", _VA))
        aud_aug = float(payload.get("audio_cond_noise_aug", _AA))
        has_vis = bool(payload.get("keyframes")) or any(k in ("cond", "ref_img") for k in kinds)
        has_aud = "ref_audio" in kinds
        if has_vis:
            rows.add(max(t_v, vis_aug))
        if has_aud:
            rows.add(max(t_a, aud_aug))
        us = sorted(rows)
        shared["silu_temb"] = _interp_egrid(us, E, ctx.device, ctx.dtype)
        return executor(*args, **kwargs)'''

n = src.count(OLD)
assert n == 1, "expected exactly 1 occurrence of original wrap, found %d" % n
open(p, "w", encoding="utf-8").write(src.replace(OLD, NEW))
print("patched OK")
PYEOF

python3 -c "import ast; ast.parse(open('__init__.py', encoding='utf-8').read()); print('syntax OK')"
grep -n "seg_kinds" __init__.py      # 应命中替换后的 wrap
```

打印 `patched OK` + `syntax OK` 即成功；重复执行会因断言失败安全退出（幂等保护）。之后重启服务生效。行首 `[h3turbo-debug]` print 为诊断残留，可删。

---

## 八、启动与验收

```bash
# 按第六节设好全部环境变量后：
bash /workspace/runtime/restart-v1.sh
# 自动停旧进程、等端口释放、setsid 拉起、90s 内探活
# 日志：/workspace/runtime/comfyui-4npu-8189.log ；PID：同目录 .pid
```

验收四步（全过才算部署成功）：

| 步骤 | 操作 | 预期 |
|---|---|---|
| ① 探活 | `curl http://127.0.0.1:8189/system_stats` | 返回 JSON |
| ② FL2VA 冒烟 | 提交 9.3 节 JSON 去掉参考图字段（或官方 `fl2va_8steps_lora.json`） | 5s/768P 约 2-4 分钟 `success` |
| ③ 图参考 Ref2VA | 9.3 节 JSON 原样（1 图，16:9，10s） | 约 13-20 分钟 `success`；日志无 BrokenBarrierError |
| ④ 视频参考 | 9.4 节 delta 加回（1 图 + 1 视频） | 第一步不报 `3 vs 2`，日志出现 `seg_kinds=['image', 'video_audio']` |

### 8.1 可选组件：Open-H3-Regenerate 节点（NPU 适配版，已随仓库 vendored）

`custom_nodes/ComfyUI-Open-H3-Regenerate` 已在仓库树内，无需单独安装；下载上述权重后重启 ComfyUI 即可使用。它是 NVIDIA Open-H3-Regenerate-2K 的 ComfyUI 节点（上游 Apache-2.0，本仓库版含昇腾适配，改动清单见该目录下 `NPU_PATCHES.md`）。

验收：

| 检查 | 操作 | 预期 |
|---|---|---|
| 导入 | `grep -i "Open-H3-Regenerate" /workspace/runtime/comfyui-4npu-8189.log` | 有 `Import times` 一行，无 `Import failed` |
| 节点 | `curl -s http://127.0.0.1:8189/object_info \| grep -o '"OpenH3Regen[A-Za-z]*"' \| sort -u` | 列出 `OpenH3RegenLora`、`OpenH3RegenSigmas` 等 |

说明：

- 节点的 LoRA 合并与采样（`OpenH3RegenLora`、`OpenH3RegenSigmas` 等）在 4 卡 NPU 上实测可用；其 fast VAE 解码节点（`OpenH3RegenFastVAEDecode`）可运行但比仓库自带的 4 卡并行解码更慢，不建议使用。
- Ref2VA 草稿接 Open-H3 重绘时，须用 `OpenH3RegenRefineLatent` 锁死音频流（`silence (reference)` + `noise_mask`）、为 FL2VA 重绘底座单独编码纯文本条件，且多卡 NPU 下建议将 `curve_name` 设为 `none`（`curve_strength=0`）以避免 15s 中段崩坏与跨卡共享状态竞态。
- 上游工作流依赖的 Sol-Attn 仅支持 CUDA，NPU 上不可用。
- 首次使用需读入约 20GB 权重，明显慢于后续。

性能基线（官方 4 卡 768P 实测）：FL2VA/Ref2VA Turbo 8 步 5s ≈ 212-265s；Ref2VA Turbo 8 步 15s pruned INT8 ≈ 455s；21 步 ≈ 945s；50 步 ≈ 2263s。首次运行需读约 66-118 GB 权重建 rank 热缓存，显著慢于后续。

---

## 九、发请求（HTTP API 全流程）

### 9.1 上传素材（图片、视频同一接口）

```bash
curl -s -F "image=@ref.jpg" -F "overwrite=true" -F "type=input" http://${HOST_IP}:8189/upload/image
# 参考视频：模型按 24fps 训练，先转帧率再上传
ffmpeg -i in.mp4 -r 24 -c:v libx264 -crf 18 -c:a aac ref_24fps.mp4
curl -s -F "image=@ref_24fps.mp4" -F "overwrite=true" -F "type=input" http://${HOST_IP}:8189/upload/image
```

### 9.2 请求基底 workflow（图参考 Ref2VA，Turbo 8 步，实测可用原样）

> 存为 `wf.json`，改节点 `138`（提示词）、`132`（秒数）、`115`（分辨率）、`129`（seed）、`92`（输出名）、`137`（参考图文件名）后提交。节点 `139` 为未引用的遗留节点，可整段删除。

```json
{
 "120": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
 "119": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
 "128": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax", "device": "default"}},
 "127": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
 "150": {"class_type": "MiniMaxH3TurboLoRA", "inputs": {"model": ["127", 0], "lora_name": "minimax_h3_turbo_v4_step600_ema.safetensors", "strength": 1.0, "low_vram": false}},
 "147": {"class_type": "MultiNPUParallelConfig", "inputs": {"model": ["150", 0], "clip": ["128", 0], "video_vae": ["119", 0], "audio_vae": ["120", 0], "npu_count": "4"}},
 "115": {"class_type": "ResolutionSelector", "inputs": {"aspect_ratio": "16:9 (Widescreen)", "megapixels": 1.0, "multiple": 32}},
 "132": {"class_type": "PrimitiveFloat", "inputs": {"value": 10}},
 "131": {"class_type": "ComfyMathExpression", "inputs": {"expression": "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17", "values.a": ["132", 0]}},
 "138": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "PROMPT HERE (English recommended: identity lock + actions + scene + Audio: ...)"}},
 "136": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {"clip": ["147", 1], "vae": ["147", 2], "audio_vae": ["147", 3], "prompt": ["138", 0], "width": ["115", 0], "height": ["115", 1], "length": ["131", 1], "ref_image_size": "match", "ref_images.ref_image_0": ["137", 0]}},
 "137": {"class_type": "LoadImage", "inputs": {"image": "ref.jpg"}},
 "126": {"class_type": "BasicGuider", "inputs": {"model": ["147", 0], "conditioning": ["136", 0]}},
 "123": {"class_type": "MiniMaxH3TurboSampler", "inputs": {}},
 "124": {"class_type": "BasicScheduler", "inputs": {"model": ["147", 0], "scheduler": "beta", "steps": 8, "denoise": 1.0}},
 "129": {"class_type": "RandomNoise", "inputs": {"noise_seed": 20260813}},
 "125": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["129", 0], "guider": ["126", 0], "sampler": ["123", 0], "sigmas": ["124", 0], "latent_image": ["136", 1]}},
 "121": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["125", 0], "vae": ["147", 3]}},
 "122": {"class_type": "MiniMaxH3VAEDecodeParallel", "inputs": {"samples": ["125", 0], "vae": ["147", 2], "model": ["147", 0]}},
 "130": {"class_type": "CreateVideo", "inputs": {"images": ["122", 0], "fps": 24.0, "audio": ["121", 0], "bit_depth": 8}},
 "92":  {"class_type": "SaveVideo", "inputs": {"video": ["130", 0], "filename_prefix": "video/out", "format": "auto", "codec": "auto"}},
 "139": {"class_type": "LoadImage", "inputs": {"image": "mecha_dragon_lightning.png"}}
}
```

### 9.3 场景改法（在 9.2 基底上）

| 场景 | 改动 |
|---|---|
| 纯文生视频 FL2VA | 用官方 `fl2va_8steps_lora.json` 或按 `GET /object_info` 换 `MiniMaxH3ImageToVideo` |
| 多张参考图（实测 5 图同框） | 追加 LoadImage，在 `136` 加 `"ref_images.ref_image_1": ["170", 0]`、`ref_image_2`…（槽位自动增长） |
| 视频参考（动作迁移） | 见 9.4 |
| 非 Turbo 高质量 | 删节点 `150`，`147.model` 直连 `["127",0]`；`123` 换 `{"class_type":"KSamplerSelect","inputs":{"sampler_name":"res_multistep"}}`；`124.steps`=21 |

**9.4 视频参考 delta**：基底加两个节点，并在 `136` 增加字段：

```json
 "160": {"class_type": "LoadVideo", "inputs": {"file": "ref_24fps.mp4"}},
 "161": {"class_type": "GetVideoComponents", "inputs": {"video": ["160", 0]}},
```
`136.inputs` 增加：`"ref_videos.ref_video_0": ["161", 0], "ref_video_audios.ref_video_audio_0": ["161", 1]`

### 9.5 参数速查

| 节点 | 参数 | 说明 |
|---|---|---|
| `147` | `npu_count` | **字符串** `"1"/"2"/"4"`，必须与实际可见卡数一致，否则校验直接失败 |
| `136` | `ref_image_size` | `"match"` 快；`"max"` 慢数倍，短边拉到 2048，参考图身份/画风保真显著更强。画风被参考视频带偏、写实人物必选 `"max"` |
| `132` | 秒数 | 有效 5~15s；帧数自动对齐（`%17==5`），训练区间 124-362 帧 |
| `124` | `steps` | Turbo 8；质量对照 21（res_multistep）/50（euler） |
| `92` | `filename_prefix` | `video/xxx` → 输出 `output/video/xxx_00001_.mp4` |

提示词经验：画风保真写排除句（"2D anime style only, ignore the appearance/style of the reference video"）；动作迁移逐段描述动作序列；音频写在句尾 `Audio: ...`；后半段漂移时换 seed 或把参考视频切半分两次生成。

### 9.6 提交 / 轮询 / 观看

```bash
PID=$(curl -s -X POST http://${HOST_IP}:8189/prompt \
      -H "Content-Type: application/json" \
      -d "{\"prompt\": $(cat wf.json), \"client_id\": \"manual-1\"}" | python3 -c "import sys,json;print(json.load(sys.stdin)['prompt_id'])")
echo $PID

# 轮询（success 时打印输出文件名）
while :; do
  curl -s http://${HOST_IP}:8189/history/$PID | python3 -c "
import sys,json
h=json.load(sys.stdin)
for pid,e in h.items():
    st=e.get('status',{})
    if st.get('status_str')=='success':
        print('SUCCESS', json.dumps(e['outputs'].get('92',{}).get('images',[]))); sys.exit()
    if st.get('status_str')=='error':
        print('ERROR', json.dumps(st)[:500]); sys.exit()
"
  [ $? -eq 0 ] && break; sleep 30
done

# 浏览器直接观看（约定：不下载到本地）
# http://${HOST_IP}:8189/view?filename=xxx_00001_.mp4&subfolder=video&type=output

# 队列
curl -s http://${HOST_IP}:8189/queue
curl -s -X POST http://${HOST_IP}:8189/queue -H "Content-Type: application/json" -d '{"delete":["<prompt_id>"]}'   # 仅能取消排队中
```

提交返回 400 时看 `node_errors`：多为 COMBO 值不合法（如 `npu_count` 传了数字），按提示改成列表内字符串。

---

## 十、故障速查

| 现象 | 原因 | 处理 |
|---|---|---|
| 多卡首步挂死 → `BrokenBarrierError` | 第六节两个环境变量缺失其一 | 补齐 export → `restart-v1.sh` |
| 视频参考请求 `tensor a (3) vs b (2)` | 第七节 v3 修复未应用 | 应用修复 → 重启 |
| 挂死后 `/queue` 的 `queue_running` 残留删不掉 | API 不清运行态 | 只能 `restart-v1.sh`（正常报错会自动清队，无需重启） |
| 400 `value_not_in_list` | COMBO 传了数字/非法值 | 按 `node_errors` 修正为字符串 |
| 启动即退：`set_env.sh is missing` | `ASCEND_HOME_PATH` 指错 | 按第六节重新指向镜像内实际 CANN 目录 |
| 首次任务极慢 | 从存储读 ~66-118 GB 权重建 rank 热缓存 | 属预期，第二次起正常 |
| OOM | 序列并行不分摊权重显存，每卡需完整模型地址空间 | 降分辨率/时长或用 INT8 权重；先清队再重启，勿原样重提 |
| 启动日志 skimage / xFormers 告警 | 无关节点缺可选依赖 | 忽略，以 MultiNPUParallelConfig、MiniMax Turbo 导入成功为准 |

---

## 附：交付包自带工作流

`additional_files/workflows/minimax-h3/` 六个官方基线：`fl2va_{50,21,8steps_lora}.json`、`ref2va_{50,21,8steps_lora}.json`（安装脚本放入 `${COMFY_HOME}/user/default/workflows/minimax-h3/`，页面 Workflows 菜单可见，也可页面直接拖 JSON）。9.2 节基底即由 `ref2va_8steps_lora` 转 API 格式实测而来；页面使用时首次运行需在 LoadImage 重新选素材。
