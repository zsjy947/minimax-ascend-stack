# MiniMax-H3-Image 910B 部署方案

> 目标：910B（Atlas 800I A2，64 GB HBM/卡）部署 MiniMax-H3-Image（文生图 t2i + 参考图编辑 edit）在线服务；单卡 davinci3，双卡扩展 davinci3+4。
> 镜像：`quay.io/ascend/vllm-omni:minimax-h3-image`（已内置 vLLM-Omni 0.33 组件，无需另装 vllm-omni / mindiesd）；端口 18089。
> 整理日期：2026-11-16（单卡已实测验收通过；双卡实测可执行）

---

## 1. 部署步骤

### 1.1 下载权重（宿主机，~126 GiB，含内置 text_encoder）

```bash
pip install -U modelscope   # 如未安装
export MODEL=/data1/models/MiniMax-H3-Image
modelscope download --model MiniMax/MiniMax-H3-Image \
  --local_dir "${MODEL}" --max-workers 8
```

下载完成后建议做分片完整性校验（脚本见第 3.4 节）。

### 1.2 创建容器（宿主机，非 privileged，单卡只挂 davinci3，双卡挂 davinc3\davinci4）

```bash
# 先在宿主机 npu-smi info 确认设备空闲
export IMAGE=quay.io/ascend/vllm-omni:minimax-h3-image
export CONTAINER_NAME=h3-image

docker run -itd -u root --name ${CONTAINER_NAME} \
  --shm-size=2000g \
  --net=host \
  --device /dev/davinci3 \
  --device /dev/davinci4 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /data1/models:/data1/models \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  ${IMAGE} /bin/bash

docker exec -it ${CONTAINER_NAME} /bin/bash
```

### 1.3 启动单卡服务（容器内，官方 1 卡 A2 参考配置）

```bash
export MODEL=/data1/models/MiniMax-H3-Image
export LOG=/tmp/h3-image/vllm-18089.log
export PID=/tmp/h3-image/vllm-18089.pid
mkdir -p /tmp/h3-image

export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

nohup vllm serve "${MODEL}" --omni \
  --host 0.0.0.0 --port 18089 \
  --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --enforce-eager --num-gpus 1 \
  --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}' \
  > "${LOG}" 2>&1 &
echo $! > "${PID}"

tail -f "${LOG}"    # 就绪标志：Application startup complete（首次启动需数分钟）；此后可 exit 退出容器，不影响服务
curl -s http://127.0.0.1:18089/v1/models | head -c 200   # 探活，返回 JSON 即就绪
```

运维命令：

```bash
# 宿主机看日志（无需进容器）
docker exec h3-image tail -f /tmp/h3-image/vllm-18089.log

# 容器内停止 / 重启（重启 = 重新执行 1.3 的 export + nohup 段）
kill $(cat ${PID}) 2>/dev/null; sleep 5
pkill -f "vllm serve.*MiniMax-H3-Image" 2>/dev/null   # 兜底清残留；宿主机 npu-smi info 确认无占用
```

### 1.4 双卡启动（davinci3 + davinci4，实测可执行；与单卡互斥，切换需重建容器）


容器内启动（与单卡的差异：锁卡 0,1 / TP2 / 只卸载 text_encoder）：

```bash
export MODEL=/data1/models/MiniMax-H3-Image
export LOG=/tmp/h3-image/vllm-18089.log
export PID=/tmp/h3-image/vllm-18089.pid
mkdir -p /tmp/h3-image

export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

nohup vllm serve "${MODEL}" --omni \
  --host 0.0.0.0 --port 18089 \
  --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --enforce-eager \
  --num-gpus 2 --tensor-parallel-size 2 --text-encoder-tp-size 2 \
  --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}' \
  > "${LOG}" 2>&1 &
echo $! > "${PID}"
tail -f "${LOG}"
```

双卡收益：DiT 常驻 TP2（每卡 ~31 GiB）、pinned 主机内存 ~124→~62 GiB；1024² 实测 t2i ~10.4s / edit ~13.5s（单卡 27.4/28.4s，约 2~2.6 倍提速）；运维与请求方式与单卡完全相同。
落卡确认：容器内 `npu-smi info` 只显示挂载的 davinci3/4，两卡各出现 ~31 GB 进程即正确。

### 1.5 验收（两步全过即部署成功）

```bash
# ① 文生图 t2i
curl -fsS http://127.0.0.1:18089/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"MiniMaxAI/MiniMax-H3-Image",
    "prompt":"Documentary photograph of a lighthouse keeper on a cliff at dawn, Kodak Portra 400",
    "size":"1024x1024",
    "seed":42,
    "response_format":"b64_json"
  }' | jq -er '.data[0].b64_json' | base64 -d > t2i-1024.png

# ② 参考图编辑 edit（带图即 edit）
curl -fsS http://127.0.0.1:18089/v1/images/edits \
  -F 'model=MiniMaxAI/MiniMax-H3-Image' \
  -F 'image=@t2i-1024.png;type=image/png' \
  -F 'prompt=Edit Picture 1: change the time of day to night, add a starry sky and a bright full moon over the sea, keep the lighthouse and cliff composition unchanged' \
  -F 'size=1024x1024' \
  -F 'seed=1234' -F 'generator_device=cpu' \
  -F 'response_format=b64_json' -F 'output_format=png' \
  | jq -er '.data[0].b64_json' | base64 -d > edit-1024.png
```

> 内网访问把 `127.0.0.1` 换成宿主机 IP（如 `http://${HOST_IP}:18089`）；首个请求偏慢属预期（权重分层预取 + 冷读）。
> 单卡实测（2026-11-16，davinci3）：t2i 27.4s / edit 28.4s（1024²，输出可复现），峰值 HBM ~8.6 GB。
> 双卡实测（2026-11-16，davinci3+4）：t2i ~10.4s / edit ~13.5s（1024²），较单卡约 2~2.6 倍提速；同 seed 输出与单卡略有差异（TP2 浮点归约顺序不同，属预期）。

---

## 2. 请求参数速查

| 参数 | 约束 |
|---|---|
| `prompt` | 整图英文详述，截断至 4096 token；edit 时用 `Picture 1`、`Picture 2`… 指代按上传顺序排列的参考图 |
| `size` | 必填 `WIDTHxHEIGHT`，两边须为 32 的倍数；返回图严格等于该尺寸 |
| `num_inference_steps` | **只能省略或传 6**（6 步蒸馏），其它值会被拒绝 |
| `guidance_scale` | **只能省略或传 1**（CFG 已蒸馏），其它值会被拒绝 |
| `negative_prompt` | **不支持**，传了会被拒绝 |
| `image` | 仅 edit：1–9 张，每张一个 `image` 表单字段，上传顺序即 Picture 1…9 |
| `seed` / `generator_device` | 建议固定 seed 且 `generator_device=cpu`，保证跨机可复现 |
| `extra_args.min_generation_area` | 可选，最小画布面积（32²–4096²），默认 4194304（2048×2048）；小尺寸请求按同比在更大画布生成后 LANCZOS 缩回，如 1024x1024 返回精确 1024×1024 |

官方 16 MP 推荐尺寸（t2i/edit 通用）：4096x4096（1:1）、4736x3552（4:3）、5024x3360（3:2）、5472x3072（16:9）、6272x2688（21:9）及各自竖版。有效工作区间约 4–20 MP，最佳 ~16 MP。edit 建议直接按画布尺寸请求（跳过回缩，与参考图对齐最好）。

---

## 3. 注意事项 / 故障速查

### 3.1 部署前检查

| 资源 | 需求 | 检查方式 |
|---|---|---|
| 磁盘 `/data1` | ≥ 130 GB 空闲 | `df -h /data1`（权重全量 ~126 GiB） |
| 主机内存 | ≥ 160 GB 空闲 | `free -h`（单卡 offload 需 ~124 GiB pinned；双卡降到 ~62 GiB） |
| NPU | 目标卡空闲 | **宿主机** `npu-smi info`（非特权容器内只能看到挂载的卡） |

### 3.2 关键机制（实测踩坑背景）

- **非 privileged + 锁卡变量是成套的**：非特权容器里未挂的卡没有设备节点（天然杜绝误绑别人的卡，但容器内 `npu-smi info` 也只显示挂载的卡）。`ASCEND_RT_VISIBLE_DEVICES` 必设且按**容器内枚举序**取值：只挂 davinci3 → `0`；挂 davinci3+4 → `0,1`；不设则 torch_npu 按宿主机物理序枚举、撞上不存在的 `/dev/davinci0`，启动报 `NotImplementedError (set_device)`；privileged 容器 8 节点全可见，逻辑 0 = davinci0，不锁卡会挤占他人任务。
- **单卡可行性靠分层卸载**：DiT 33.1B BF16（~61.7 GiB）+ Qwen3-VL 文本编码器（~62 GiB）装不进单卡 64 GB HBM，`["dit","text_encoder"]` 卸载到主机内存、每步逐层搬入；双卡则 DiT 常驻 TP2、只卸载 text_encoder。
- **权重无在线量化**：启动不带 `--quantization`，按仓库原样加载（DiT BF16 / 文本编码器 BF16 / VAE FP32 / PDD 蒸馏头 FP32）；FP8 是 GPU 侧可选开关，NPU 未启用；offload 与量化互斥（代码强制 BF16）。
- **text_encoder 仓库已内置**：无需单独下载或软链；本地缺失时才会按 `model_index.json` 指针联网拉取（`HF_HUB_OFFLINE=1` 下必须补全）。

### 3.3 故障速查

| 现象 | 原因 | 处理 |
|---|---|---|
| 启动即报找不到 text_encoder | `HF_HUB_OFFLINE=1` 且 `${MODEL}/text_encoder/` 未下载完整 | 回 1.1 补下（检查目录里 `config.json` + 分片 safetensors 齐全） |
| 加载 text_encoder 分片报 `SafetensorError: incomplete metadata, file not fully covered` | 某个 safetensors 分片下载不完整/截断（多线程下载中断、磁盘写满、续传拼接出错）。日志特征：`Multi-thread loading shards x/14` 中途抛错 | 用 3.4 节脚本逐片校验定位坏片 → 删坏片 → 重跑 modelscope download 只补缺（如 `--include "text_encoder/model-00011-of-00014.safetensors"`）；顺查 `df -h /data1` 与 `.incomplete` 残留。实测坏片：`text_encoder/model-00011-of-00014.safetensors`（标准大小应为 4875990584 字节） |
| Worker 启动即报 `NotImplementedError`（`set_device`），随后 Rank 0 scheduler dead | 非 privileged 容器没设 `ASCEND_RT_VISIBLE_DEVICES`，torch_npu 枚举撞上不存在的 `/dev/davinci0`，NPU 判定不可用、回退通用平台 | 设锁卡变量：单卡 `=0`，双卡 `=0,1`（容器内逻辑序，见 3.2） |
| 多卡启动预热报 HCCL `error code is 5 (not support feature)`（`hcclCommInitRootInfoConfig`），Orchestrator 初始化失败 | `HCCL_NPU_SOCKET_PORT_RANGE=auto` 触发（verl #5074 同款报错）；或两张卡不在同一 PCIe switch 对 | 多卡一律不设该变量；仍报则换同对卡组合（本机 bus-id 规律 01↔41、02↔42、C1↔81、C2↔82，即 (0,4)(1,5)(2,6)(3,7)），空闲时优先如 3+7 |
| 启动 OOM（主机内存） | 卸载需要 ~124 GiB pinned 内存 | 释放内存或换更大内存机器；或改双卡（1.4 节，pinned 降到 ~62 GiB） |
| 首个请求 10+ 分钟 | 权重分层预取 + 冷读 ~124 GiB | 属预期，后续请求显著变快（实测热请求 ~26-28s/1024²） |
| 请求 400 且提示 steps/guidance 非法 | 传了非 6 的步数或非 1 的 guidance、或带 negative_prompt | 按第 2 节约束删掉/改掉 |
| 容器内看不到想用的卡 | 非特权容器只暴露挂载的设备节点 | docker run 里加 `--device /dev/davinciN` 重建容器，并确认该卡空闲 |
| 拉镜像失败 | 网络 | 在有网机器 `docker pull` 后 `docker save/load` 拷入 |

### 3.4 权重分片完整性校验脚本

```bash
python3 - <<'PYEOF'
import os, glob
from safetensors import safe_open
d = "/data1/models/MiniMax-H3-Image"   # 校验 transformer/ 与 text_encoder/ 全部 safetensors
for p in sorted(glob.glob(os.path.join(d, "*", "*.safetensors")) + glob.glob(os.path.join(d, "*.safetensors"))):
    try:
        with safe_open(p, framework="pt", device="cpu") as f:
            _ = list(f.keys())
        print("OK  ", p)
    except Exception as e:
        print("BAD ", p, "->", str(e)[:100])
PYEOF
```
