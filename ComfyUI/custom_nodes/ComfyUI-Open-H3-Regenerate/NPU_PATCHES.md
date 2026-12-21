# NPU（昇腾 910B）适配说明

本目录是上游 [`rdh9616/ComfyUI-Open-H3-Regenerate`](https://github.com/rdh9616/ComfyUI-Open-H3-Regenerate)
固定提交 `46ff77854417ed6d6f99d10ee4430faa7e9e72bf` 的源码，加上本项目为昇腾 NPU 所做的修改。
上游许可证为 Apache-2.0（见 `LICENSE`、`NOTICE`，均原样保留）。

## 相对上游的改动

| 文件 | 改动 |
|---|---|
| `__init__.py` | 运行设备不再写死 `cuda`，改为 `comfy.model_management.get_torch_device().type` |
| `fast_vae_decoder.py` | `torch.autocast("cuda")` 改为跟随实际运行设备 |
| `fast_vae_lean.py` | 同上；另外窗口划分与拼回改为逐窗口 ≤6 维拷贝（见下） |

其余文件与上游一致。未收录上游 `docs/` 下的 3 张 PNG 示意图与 `.gitignore`。

## 为什么改 fast_vae_lean.py

aclnn 的拷贝算子要求张量不超过 8 维，否则报
`The self tensor cannot be larger than 8 dimensions`。上游在窗口划分（`_partition`）与拼回
（`_unpartition`）处会经 permute + reshape 产生 8 维以上的中间张量，在 NPU 上直接报错。修改后：

- 划分时先把注意力头折进通道轴，分完窗口再还原；
- 拼回时不再做高维重排，逐窗口写入结果缓冲区。

数学结果与上游等价，已在 4×910B 上实测跑通。

## 实测结论（4×910B，torch-npu 2.10.0，CANN 9.0.1）

- `OpenH3RegenLora` + `OpenH3RegenSigmas`（3 步 Euler，CFG 1）：可用。
- `OpenH3RegenFastVAEDecode`：可运行，但比项目已有的 4 卡并行解码器
  （`MiniMaxH3VAEDecodeParallel`）更慢，未采用。
- 上游依赖的 Sol-Attn 仅支持 CUDA，NPU 上不可用，走普通 attention。

## 许可

代码：Apache-2.0。权重不入本仓库，各自适用其原始许可证
（Open-H3-Regenerate-2K 的 LoRA 与 fast VAE 为 MiniMax H3 Community License，与 H3 底座相同）。
