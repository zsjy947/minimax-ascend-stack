---
license: apache-2.0
library_name: diffusers
language:
  - en
  - zh
base_model:
  - hf_mirrors/Comfy-Org/MiniMax-H3
pipeline_tag: image-text-to-text
tags:
  - torch_npu
  - Comfy-UI
hardware: NPU
---

# MiniMax-H3 ComfyUI Ascend NPU 多卡适配

- 本次补丁用于适配MiniMax-H3在ComfyUI上支持Ascend多NPU推理
- 在原始基线（vllm-omni 8*NPU Ref2va 生成 768P 15秒视频 2400s）效果基本相同的基础上，资源消耗下降一半，性能提升至相同场景500秒左右
- 支持euler 50步、res_mutilstep 21步、Turbo Lora 4~8步降噪
- 支持comfyui int8、pruned格式权重推理

## 1. 说明

### 1.1 模型说明

- MiniMax-H3：支持 FL2VA、Ref2VA，原生视频与音频联合生成。

| 权重 | 任务 | 输入 |
|---|---|---|
| `FL2VA` | T2VA | 0 图，文本生成音视频 |
| `FL2VA` | FL2VA | 1 图首帧，或 2 图首帧+尾帧生成音视频 |
| `Ref2VA` | Ref2VA | 单图/多图、图片加音频、单视频/多视频参考生成 |

### 1.2 补丁说明

补丁覆盖：

- 增加通用 `MultiNPUParallelConfig`，统一管理 1/2/4 NPU 的 DiT、文本编码器、视频 VAE 和音频 VAE 调度
- 把公共通信抽到 `comfy/multidevice.py` 与 `comfy/multinpu.py`，支持 HCCL `AllGatherV`、peer-copy 、张量并行 reduce
- MiniMax-H3 DiT 使用 packed-token 序列并行，Qwen3-VL 文本编码器使用张量并行，视频 VAE 使用多设备时间分块解码
- INT8 Linear 在 Ascend 走 `npu_quant_matmul`，避免 `_int_mm` 回退 CPU
- safetensors 只读取一次形成只读 CPU 权重底座；多卡下各rank 独立持有 NPU 热缓存，offload/reload 不重新读取共享存储或反序列化权重


## 2. 环境依赖

### 2.1 环境依赖

| 组件 | 已验证版本 |
| --- | --- |
| 硬件 | Ascend A3，4*NPU (单卡 64 GB HBM) |
| Python | `3.12.13` |
| CANN | `9.0.1` |
| PyTorch | `2.10.0+cpu` |
| torch-npu | `2.10.0.post2` |
| comfy-kitchen | `0.2.30` |
| comfy-aimdo | `0.4.13` |
| ComfyUI frontend | `1.48.7` |
| GCC / CMake | `11.4.0` / `3.22.1` |
| 网络 | 需拉取github源码以及依赖wheel包 |


- 适配时使用的容器镜像为`quay.io/ascend/vllm-omni:v0.26.0-a3`。
- 镜像仅作为已验证基础环境，服务本身只运行 ComfyUI。PyTorch、torch-npu、CANN 和驱动必须版本匹配。
- 如容器内无法联网，需提前下载所需的源码/依赖包，参考结尾的 `离线包下载`x

### 2.2 代码依赖

| 用途 | 仓库 | Commit |
| --- | --- | --- |
| ComfyUI | `https://github.com/Comfy-Org/ComfyUI.git` | `bd34f338ac505ea79e43968753968a464060e609` |
| MiniMax Turbo | `https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo.git` | `546b5028f4934f5129eb6c7142c2f3e461dfddbf` |

机器可读来源记录见 `source_deps_info.json`。归档自定义节点包含已验证的本地 NPU兼容修改，不应由包管理器自动更新覆盖。

## 3. 环境准备

### 3.1 创建容器

以下示例把前 4 张卡、权重目录、工作目录和交付目录挂入容器。路径按实际环境修改：

```bash
docker run -itd -u root \
  --name comfyui-npu \
  --network host --ipc host \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci_manager --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v {宿主机规划路径}:/workspace \
  -v {宿主机规划权重路径}:/weight \
  quay.io/ascend/vllm-omni:v0.26.0-a3 /bin/bash
```

### 3.2 拉取依赖代码

- 进入容器（docker exec -it xxx /bin/bash）

```bash
export COMFY_HOME=/workspace/ComfyUI
export PATCH_SOURCE=/workspace/patch
export PATH=$PATH:/usr/local/python3.12.13/bin/
export PYTHON_BIN="/usr/local/python3.12.13/bin/python3"

git clone https://github.com/Comfy-Org/ComfyUI.git "${COMFY_HOME}"
git -C "${COMFY_HOME}" checkout --detach \
  bd34f338ac505ea79e43968753968a464060e609
```

- 当前ComfyUI还未发布正式版本，需拉取指定commit bd34f338ac505ea79e43968753968a464060e609 


### 3.3 依赖包安装

#### 3.3.1 ComfyUI 公共依赖

```bash
/usr/local/python3.12.13/bin/python3 -m pip install -r "${COMFY_HOME}/requirements.txt"
```

- 推荐镜像内，python3路径为/usr/local/python3.12.13/bin/，如使用其它镜像，需安装配套python版本

#### 3.3.2 MiniMax-H3 依赖与归档文件

```bash
COMFY_HOME="${COMFY_HOME}" bash "${PATCH_SOURCE}/install_deps_minimax_h3.sh"
```

该脚本复制 `ComfyUI-MiniMax-H3-Turbo` 和 MiniMax-H3 工作流至ComfyUI规定的路径下。


### 3.4 补丁应用

```bash
cd "${COMFY_HOME}"
git apply --check "${PATCH_SOURCE}/comfy-ui-changes.patch"
git apply "${PATCH_SOURCE}/comfy-ui-changes.patch"
```

`git apply --check` 必须通过。不要忽略 `.rej` 或强行跳过某个文件。


## 4. 权重准备

### 4.1 下载清单

MiniMax-H3 基础权重：

| 分类 | BF16 / 4 卡 | INT8 / 低卡 | 下载链接 |
| --- | --- | --- | --- |
| FL2VA DiT | `minimax_h3_fl2va_bf16.safetensors` | `minimax_h3_fl2va_int8_convrot.safetensors` | https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main |
| Ref2VA DiT | `minimax_h3_ref2va_bf16.safetensors` | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main |
| Text Encoder | `qwen3vl_32b_minimax_h3_bf16.safetensors` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main |
| Video VAE | `minimax_h3_video_vae_fp16.safetensors` | - | https://ai.gitcode.com/hf_mirrors/Comfy-Org/MiniMax-H3 |
| Audio VAE | `minimax_h3_audio_vae_fp32.safetensors` | - | https://ai.gitcode.com/hf_mirrors/Comfy-Org/MiniMax-H3 |
| Turbo LoRA | `minimax_h3_turbo_v4_step600_ema.safetensors` | - | https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora/tree/main |
| Turbo LoRA | `minimax_h3_turbo_v4_step600.safetensors` | - | https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora/tree/main |

### 4.2 放置目录

#### 4.2.1 放到 ComfyUI 默认路径

ComfyUI 默认从 `${COMFY_HOME}/models/` 下的模型分类目录扫描权重：

```text
${COMFY_HOME}/models/
├── diffusion_models/
├── text_encoders/
├── vae/
├── loras/
└── model_patches/
```

#### 4.2.2 添加额外扫描路径 YAML

权重也可以继续放在共享存储，在 `${COMFY_HOME}/extra_model_paths.yaml` 添加或合并：

```yaml
minimax_h3:
  base_path: /path/models
  diffusion_models: diffusion_models
  text_encoders: text_encoders
  vae: vae
  loras: lora
```

/path/models为容器内可访问的模型权重路径，同一个 YAML 可以继续添加任意其它命名块。修改后重启服务，再从启动日志确认 `Adding extra search path`。

## 5. 配置导入

### 5.1 导入用户工作流目录

归档工作流按模型分开放置在同一个 `workflows` 根目录下，不再额外套一层
`workflow` 打包目录：

```text
additional_files/workflows/
└── minimax-h3/
    ├── fl2va_50steps.json
    ├── fl2va_21steps.json
    ├── fl2va_8steps_lora.json
    ├── ref2va_50steps.json
    ├── ref2va_21steps.json
    └── ref2va_8steps_lora.json
```

安装脚本会分别导入到：

- `${COMFY_HOME}/user/default/workflows/minimax-h3/`

也可以在页面中直接拖入 JSON。工作流不打包输入图片，首次运行前要在 `LoadImage` 节点重新选择素材。

## 6. 服务启动

推荐配置 4 卡。示例使用物理 NPU `0,1,2,3` 和端口 `8189`：

```bash
export COMFY_HOME=/workspace/ComfyUI
export COMFYUI_RUNTIME_ROOT=/workspace/runtime
export PYTHON_BIN=/usr/local/python3.12.13/bin/python3.12
export NPU_DEVICES=0,1,2,3
export COMFYUI_PORT=8189

bash "${COMFYUI_RUNTIME_ROOT}/restart-v1.sh"
```

脚本会安全停止同一 PID 文件对应的旧服务，等待端口释放，并等待健康检查通过。访问地址为 `http://<服务器IP>:8189/`。

如果服务只暴露 1 或 2 张卡，必须在页面打开工作流后，把`Multi-NPU Parallel Config` 节点的 `npu_count` 改为相同数量；否则运行前校验或设备创建会失败。可用值仅为 `1`、`2`、`4`。

## 7. 操作说明

推荐工作流基线：

| 模型 | 场景 | 推荐工作流 | 权重 |
| --- | --- | --- | --- |
| MiniMax-H3 | FL2VA | `fl2va_8steps_lora` | BF16 FL2VA + BF16 TE + EMA LoRA |
| MiniMax-H3 | Ref2VA 4 卡 | `gq_ref2va_8step-lora` | BF16 Ref2VA + BF16 TE + EMA LoRA |
| MiniMax-H3 | Ref2VA，低显存 | `ref2va_8steps_lora` | pruned INT8 Ref2VA + INT8 TE + EMA LoRA |
| MiniMax-H3 | 质量对照 | `ref2va_21steps` | BF16 Ref2VA + BF16 TE |


页面操作顺序：

1. 从 Workflows 菜单打开对应 JSON。
2. 在模型加载节点确认下拉权重名称与第 4 章一致。
3. MiniMax-H3 设置 `Multi-NPU Parallel Config` 的卡数；4 卡服务保持默认 `4`。
4. 在 `LoadImage` 节点上传或选择图片，填写 prompt、时长和分辨率。
5. 点击 Queue。历史产物在 Queue/History 页面查看，重启后记录仍保留。

MiniMax-H3 FL2VA 的首帧和尾帧均可选；Ref2VA 支持多张 reference image 动态
输入。768P、15 秒属于高负载场景，首次运行包含权重读取和 rank 模型构建。

## 8. 性能表现

核心场景统一使用 4 NPU、`1344x768`（768P）、24 fps、固定 seed `20260813`，单次顺序运行且不开 profiler。端到端耗时包含模型阶段切换、conditioning、采样、VAE 解码和产物保存。

### 8.1 核心性能场景

| 场景 | 权重 | NPU | 输出 | 端到端 |
| --- | --- | ---: | --- | ---: |
| FL2VA Turbo 8 步 | BF16 | 4 | 768P / 5 秒 | `212.33s` |
| FL2VA Turbo 8 步 | INT8 | 4 | 768P / 5 秒 | `113.51s` |
| Ref2VA Turbo 8 步 | BF16 | 4 | 768P / 5 秒 | `213.70s` |
| Ref2VA Turbo 8 步 | BF16 | 4 | 768P / 15 秒 | `495.79s` |
| Ref2VA Turbo 8 步 | pruned INT8 | 4 | 768P / 5 秒 | `265.42s` |
| Ref2VA Turbo 8 步 | pruned INT8 | 4 | 768P / 15 秒 | `454.77s` |

### 8.2 扩展性能与成功性验证

| 场景 | 权重 | NPU | 输出 | 端到端 |
| --- | --- | ---: | --- | ---: |
| FL2VA Turbo 8 步 | BF16 | 4 | 768P / 15 秒 | `441.32s` |
| FL2VA Turbo 8 步 | INT8 | 4 | 768P / 15 秒 | `389.37s` |
| Ref2VA Euler 50 步 | BF16 | 4 | 768P / 15 秒 | `2263.03s` |
| Ref2VA res_multistep 21 步 | BF16 | 4 | 768P / 15 秒 | `944.96s` |
| Ref2VA Turbo 8 步，同权重对照 | BF16 | 4 | 768P / 15 秒 | `413.65s` |
| FL2VA Turbo 8 步成功性 | INT8 | 1 | 480P / 15 秒 | `370.99s` |
| Ref2VA Turbo 8 步成功性 | pruned INT8 | 1 | 480P / 15 秒 | `448.55s` |

单卡只作为低资源成功性方案，推荐使用 INT8 量化权重；Ref2VA 必须优先使用pruned INT8 DiT，并把分辨率降低到 480P。单卡 BF16、768P、15 秒不作为支持基线。


## 9. 常见问题&限制

### 权重加载为何慢

首次任务需从 NFS 读取约 66.3 GB BF16 DiT 和约 51.5 GB 文本编码器，并建立各 rank 模型拓扑、CPU 热缓存和 NPU residency。

### 四卡显存为何仍然高

当前 DiT 是序列并行，不是参数分片。每张卡需要完整模型的可换入权重地址空间，四卡加速 token/attention 计算，但不会把单卡权重显存除以四。

### Euler50 / res_multistep21 很慢

采样耗时近似随步数增长。8 步 Turbo 是推荐性能基线；21/50 步用于质量对照。相同 BF16、768P、15 秒输入下，50/21/8 步采样约为 `35.00`、`14.98`、`5.79` 分钟。

### 任务失败后的处理

先读取 `runtime/*.log` 中第一条异常。OOM 后不要直接重复提交同一任务；确认队列为空后使用 `restart-v1.sh` 清理进程级 allocator 状态。

### 启动警告

当前共享代码目录还包含与本交付无关的自定义节点。其依赖缺失警告不代表MiniMax-H3失败；以 `MultiNPUParallelConfig`、MiniMax Turbo是否成功导入为准。
`ModuleNotFoundError: No module named 'skimage'` 表示可选 `comfyui_controlnet_aux` 姿态处理节点缺少 `scikit-image`，当前MiniMax-H3 工作流不依赖该节点。
`xFormers not available` 表示 NVIDIA CUDA 专用的 xFormers 加速不可用，在 Ascend NPU 环境属于预期提示，推理使用PyTorch/torch-npu 路径。

### 安全

ComfyUI 默认无认证。`--listen 0.0.0.0` 仅用于可信内网；对外开放必须由网关提供认证、TLS 和访问控制。归档脚本不包含代理用户名或密码。

### 离线包下载

- 在可联网的环境提前下载

1. 拉取固定版本代码：

```bash
git clone https://github.com/Comfy-Org/ComfyUI.git
git -C ComfyUI checkout bd34f338ac505ea79e43968753968a464060e609
```

2. 下载 Python 安装包：
```bash
mkdir wheelhouse
python3 -m pip download -d wheelhouse -r ComfyUI/requirements.txt
```
须在相同的 aarch64 + Python 3.12 环境下载

3. 完整复制到容器的/workspace路径下：
ComfyUI/
patch/
wheelhouse/


4.进入容器执行：
```bash
export PIP_NO_INDEX=1
export PIP_FIND_LINKS=/workspace/wheelhouse
export COMFY_HOME=/workspace/ComfyUI

python3 -m pip install --no-index --find-links="$PIP_FIND_LINKS"  -r "$COMFY_HOME/requirements.txt"

bash /workspace/install_deps_minimax_h3.sh

git -C "$COMFY_HOME" apply --check /workspace/comfy-ui-changes.patch
git -C "$COMFY_HOME" apply /workspace/comfy-ui-changes.patch
```
torch、torch-npu 和 CANN 建议由已验证的基础容器提供，不要在离线安装时随意替换版本。