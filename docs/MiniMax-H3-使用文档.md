# MiniMax-H3 视频生成 使用指南

> 面向本目录的 agent / 使用者：读完即可发请求。部署与环境问题见同目录《MiniMax-H3部署运行手册.md》，本文只讲"怎么用"。

## 0. 一句话总览

服务地址 `http://${HOST_IP}:8189`（4 NPU，Turbo 8 步）。流程：**上传素材 → POST /prompt 提交 workflow → 浏览器 /view 看片**。最快路径是用 Apifox 导入本目录 `MiniMax-H3_Apifox.postman_collection.json`（6 个请求，body 已排版好）。

## 1. 基本约定

- workflow 是节点图 JSON；提交必须包壳：`{"prompt": <workflow>, "client_id": "任意串"}`，直接把裸 json 发给 `/prompt` 会报错。
- **没有"上传 workflow 文件"的接口**。`/upload/image` 只收媒体文件（图片/视频通用）。workflow 只能：粘贴进 body 的 `prompt` 值，或用 §2 的一行命令读本地文件提交。
- 生成结果只落在服务器 `output/video/`，**一律通过浏览器 `/view` 观看，不下载到本地**。
- 时长 5–15 秒（节点 132 的 value）；帧数由 131 数学节点按 24fps 对齐 17 的倍数，不用动。
- `/prompt` 返回 `prompt_id`；若返回 `node_errors` 说明校验被拒（最常见：引用的图片还没上传，LoadImage 报 value not in list）。

## 2. 命令行（cmd / PowerShell 直接跑）

上传图片或视频（保留原文件名；视频先转 24fps：`ffmpeg -i in.mp4 -r 24 out_24fps.mp4`）：

```cmd
curl.exe -s -F "image=@<本地文件>" -F "overwrite=true" -F "type=input" http://${HOST_IP}:8189/upload/image
```

> PowerShell 里必须写 `curl.exe`（裸 `curl` 是别名会出错）；cmd 里 `curl` 即可。

提交本地 workflow 文件（PowerShell，换文件名即用）：

```powershell
$g = Get-Content -Raw "workflows\api_prompt_yoga_floor_15s.json" | ConvertFrom-Json; Invoke-RestMethod -Uri "http://${HOST_IP}:8189/prompt" -Method Post -ContentType "application/json" -Body (@{prompt=$g; client_id="manual"} | ConvertTo-Json -Depth 100 -Compress)
```

查询结果 / 播放（浏览器直接开）：

```
http://${HOST_IP}:8189/history/<prompt_id>        ← outputs.92.images 出现即完成
http://${HOST_IP}:8189/view?filename=<前缀>_00001.mp4&subfolder=video&type=output
```

## 3. workflows/ 现成模板（4 个）

| 文件 | 参考图（先上传同名文件） | 时长 | 输出前缀 |
|---|---|---|---|
| api_prompt_xingcheng_10s.json | xingchen.jpg + xingchen2.jpg | 10s | video/xingchen_10s |
| api_prompt_xingchen_2_10s.json | xingchen.jpg + xingchen2.jpg | 10s | video/xingchen_2_10s |
| api_prompt_yoga_floor_15s.json | yoga.jpg + yoga_2.jpg | 15s | video/yoga_floor_15s |
| api_prompt_yoga_standing_15s.json | yoga.jpg + yoga_2.jpg | 15s | video/yoga_standing_15s |

所有模板的可改项相同（节点 id 稳定）：

| 节点 | 字段 | 说明 |
|---|---|---|
| 138 | value | 提示词（长英文句，末尾 `Audio:` 段描述配乐） |
| 132 | value | 时长，5–15 |
| 129 | noise_seed | 种子 |
| 115 | aspect_ratio / megapixels | 9:16、1.0MP |
| 92 | filename_prefix | `video/xxx`，输出为 `xxx_00001.mp4` |
| 137 / 170 | image | ref_image_0 / ref_image_1 引用的文件名 |

## 4. 新场景改法（任选一个模板当基底）

- **换人设**：上传新图（图参考最多 2 张：`ref_images.ref_image_0` / `ref_image_1`），改 137/170。
- **写实人设强保真**（照片级真人、参考视频风格压过人设时）：136 的 `ref_image_size` 用 `"max"`（短边 2048，慢几倍）；平时 `"match"` 快。
- **视频参考生视频**：删掉 137/170 与 `ref_images.*`，加两个节点
  `"160": {"class_type": "LoadVideo", "inputs": {"video": "<上传的视频文件名>"}}`、
  `"161": {"class_type": "GetVideoComponents", "inputs": {"video": ["160", 0]}}`，
  136 inputs 加 `"ref_videos.ref_video_0": ["161", 0]`、`"ref_video_audios.ref_video_audio_0": ["161", 1]`。
  视频 24fps；提示词里用 `<Video 1>` 引用参考视频；约 13–20 分钟。
- **文生视频（FL2VA）**：136 换 `class_type: MiniMaxH3ImageToVideo`，inputs 只留 `clip/vae/prompt/width/height/length`（无 ref、无 audio_vae、无 ref_image_size）；127 换 `minimax_h3_fl2va_int8_convrot.safetensors`。可选首尾帧：加 LoadImage 节点后 136 里 `"first_frame": ["<id>", 0]`（尾帧 `last_frame`）。约 4–5 分钟。
- **非 Turbo 高步数**：123 换 `KSamplerSelect`（sampler_name=`res_multistep`）、124 steps 改 21/50、删 150 LoRA 节点；21 步 ≈ 945s、50 步 ≈ 2263s。仅 Barbell 系列 BF16 权重可跑（本机只下载了 INT8/Turbo，跑前确认 127 的文件存在）。

## 5. 队列 / 记录 / 磁盘

- 队列：`GET /queue`；`POST /queue` body `{"delete":["<pid>"]}` 只能取消**排队中**任务；跑挂的 `queue_running` 只能重启清（容器内 `bash /workspace/runtime/restart-v1.sh`，需人工 docker exec）。
- 资产面板显示的是**内存历史**（`/history`），不是磁盘列表；清空记录：

```cmd
curl -X POST http://${HOST_IP}:8189/history -H "Content-Type: application/json" -d "{\"delete\": [\"<prompt_id>\", ...]}"
```

  注意：这个版本 `{"delete": []}` 是空操作，必须带 id 列表；全清要么逐条列 id，要么重启服务。
- 磁盘清理（宿主机路径；容器内为 `/workspace/ComfyUI/...`）：

```cmd
rm -f ${HOME}/minimax-ascend-stack/ComfyUI/output/video/*.mp4
```

  删除文件无需重启、不影响队列；历史记录要另用上面的接口清。
- 前端"资产"列表是打开页面时的一次快照，删完文件刷新页面即可。

## 6. 性能基线（4 NPU，Turbo 8 步，9:16 1.0MP）

| 任务 | 耗时 |
|---|---|
| FL2VA / 图参考 5s | ≈ 210–265s |
| 图参考 10s | ≈ 13–20 分钟 |
| 视频参考 15s | ≈ 455s+ |
| 首次运行 | 明显更慢（读 66–118GB 权重建缓存） |

提交后 1 分钟内开始采样属正常（文本编码 + 权重加载），别急着判挂。

## 7. 内容红线（长期有效）

- 生成视频一律浏览器 `/view` 观看，不下载到本地。
- 外形可能未成年的人设角色：只允许标准运动姿态、固定全身机位、克制着装与运动化描述；禁止任何性化内容。
- 真实公众人物：仅限非欺骗性的致敬类内容；人物风格化内容保持得体、非露骨。

## 8. 故障排查

见《MiniMax-H3部署运行手册.md》§十故障速查（多卡挂死的两个环境变量、Turbo LoRA v3 wrap 修复、py-spy 不可用时的 wchan/faulthandler 替代手段等）。若服务未启动，按手册 §八 启动与验收。
