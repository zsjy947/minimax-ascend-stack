# MiniMax-H3-Image 使用文档

自托管 vLLM-Omni 生图服务（MiniMaxAI/MiniMax-H3-Image）的日常使用说明。
部署见《MiniMax-H3-Image-部署文档》，接口字段细节见《MiniMax-H3-Image-接口文档》。

## 基本信息

| 项 | 值 |
|---|---|
| 服务地址 | `http://${HOST_IP}:18089` |
| 模型名 | `MiniMaxAI/MiniMax-H3-Image` |
| 鉴权 | 无（内网服务） |
| 单张耗时 | 约 1~2 分钟，客户端超时建议 ≥600s |

## 文生图：`POST /v1/images/generations`

JSON 请求体：

```json
{
  "model": "MiniMaxAI/MiniMax-H3-Image",
  "prompt": "提示词正文",
  "size": "1152x1536",
  "seed": 42,
  "response_format": "b64_json",
  "output_format": "png",
  "generator_device": "cpu"
}
```

响应：`{"data": [{"b64_json": "..."}]}`，base64 解码后直接写 `.png`。

要点：

- `response_format` 用 `b64_json`；`output_format` 固定 `png`。
- `generator_device=cpu` 必须显式传，参与随机数轨道。
- **确定性**：`seed + prompt + size + generator_device` 四者完全一致时逐字节复现同一张图；任何一项变了都是全新噪声。
- **size 规则**：宽高都必须是 32 的倍数，否则报错。常用组合：
  | 比例 | 可用尺寸 |
  |---|---|
  | 3:4 | 864x1152、**1152x1536**（画册页推荐） |
  | 2:3 | **1024x1536** |
  | 9:16 | 576x1024、**864x1536**、1152x2048 |
- **seed 池**：固定用一组种子抽卡对比，如 `1, 7, 42, 78, 91, 520, 2002`。

## 图生图（参考图编辑）：`POST /v1/images/edits`

multipart/form-data 请求：

| 字段 | 说明 |
|---|---|
| `model` | 同上 |
| `prompt` | 编辑提示词（以 Picture 1 为基准…） |
| `image` | 参考图，**可重复多个 `image` 字段**传入多张参考图 |
| `size` | 输出尺寸，规则同上 |
| `seed` | 同上 |
| `response_format` | **只支持 `b64_json`**（传 `file` 会 400） |

## 提示词怎么写

完整方法论见 `image/input/H3生图提示词指南.md`。速记：

- 文字内容逐字指定（名字块、标语、图注全部写出确切字符串），结尾加
  "页面所有中英文文字必须拼写准确、笔画正确、清晰可读，除上述指定文字外不得出现其他文字或乱码"。
- 复杂字渲染不可靠（如「霁」「澹」实测必坏），取名避开生僻复杂字。
- 衰老类词（皱纹/法令纹/泪沟/细纹）只允许出现在否定语境（"无皱纹"）。
- 版式用比例带描述（上部约两成…中部约四成…）。
- 参考同一立绘的局部特写，写"从该立绘某位置原样截取的局部"比另起描述更一致。

## 批量脚本（scripts/）

| 脚本 | 用途 |
|---|---|
| `h3image_t2i_batch.py` | 读提示词 JSON（name+prompt）批量文生图，改文件头 `JSON_PATH/OUT_ROOT/SIZE/SEEDS` 后运行 |
| `h3image_edit_batch.py` | 读提示词 JSON（name+prompt+images）批量图生图 |
| `h3image_t2i_single.py` / `h3image_edit_single.py` | 单条生成，输出图 + 同名 json 参数存档（便于复现） |

输出目录约定：`<OUT_ROOT>/<NAME>/<NAME>_<seed>.png`。

## 提示词 JSON 约定

- 只含 `name` + `prompt`（edit 版多一个 `images` 数组）。
- **正式提示词文件不带版本后缀**（`uniform.json`、`stocking.json`、`innerwear.json`、
  `h3image_prompts_allure_t2i.json`、`h3image_prompts_allure_edit.json`）；历史版本不留在正式目录。
- 修改正式 JSON 用断言守卫脚本（旧串唯一命中才替换、写盘回读校验），脚本放 `temp/`。
