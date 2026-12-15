#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H3-Image edits 批量脚本：读取 prompts json（只含 name+prompt+images），逐条调 /v1/images/edits 存图。

输出：{OUT_ROOT}/{NAME}/{NAME}_{seed}.png，同名文件直接覆盖（微调 prompt 后重跑即覆盖旧图）。
其余全部参数（尺寸/种子/路径/返回格式/随机设备）经环境变量覆盖（默认值见配置区），JSON 不放参数。
edits 接口只支持 response_format=b64_json（传 file 会 400），此处固定 b64_json。

JSON 格式（路径由 H3IMAGE_PROMPTS_JSON 或 --json 指定）：
{
  "prompts": [
    {"name": "name_a", "prompt": "……",
     "images": ["refs/name_a_ref1.png"]},
    …
  ]
}
prompt 里用 "Picture 1" 指代参考图（多图按 images 顺序 Picture 1..9，1~9 张）。

用法：
  python scripts/h3image_edit_batch.py                # 全量：每人 × SEEDS
  python scripts/h3image_edit_batch.py 名字1,名字2   # 只跑指定名字
  python scripts/h3image_edit_batch.py --json <路径> --out <输出根> --seeds 7,42,2002 --size 1152x1536 名字1,名字2
  # --json/--out/--seeds/--size 覆盖配置区同名项；位置参数（名字过滤）不变
"""
import base64
import json
import os
import sys
import threading
import time

import requests

# ==================== 配置区：环境变量优先，未设置用默认值 ====================
import os

JSON_PATH = os.environ.get("H3IMAGE_PROMPTS_JSON", "")   # 提示词 JSON：{"prompts":[{"name","prompt","images"}...]}
OUT_ROOT = os.environ.get("H3IMAGE_OUT_ROOT", "output")  # 输出根目录 → <OUT_ROOT>/<NAME>/<NAME>_<seed>.png
SEEDS = [int(s) for s in os.environ.get("H3IMAGE_SEEDS", "1,7,42").replace(" ", "").split(",") if s]
SIZE = os.environ.get("H3IMAGE_SIZE", "1024x1536")       # 输出尺寸，宽高均为 32 的倍数
OUTPUT_FORMAT = os.environ.get("H3IMAGE_OUTPUT_FORMAT", "png")
GENERATOR_DEVICE = os.environ.get("H3IMAGE_GENERATOR_DEVICE", "cpu")
TIMEOUT = int(os.environ.get("H3IMAGE_TIMEOUT", "600"))

BASE = os.environ.get("H3IMAGE_BASE_URL", "http://127.0.0.1:18089")
MODEL = os.environ.get("H3IMAGE_MODEL", "MiniMaxAI/MiniMax-H3-Image")
# ========================================================

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def post(url, **kw):
    """在子线程发请求、主线程 0.2s 一轮 join 等待，保证 Ctrl+C 能及时打断。

    Windows 下主线程阻塞在 socket 里时，KeyboardInterrupt 要等该调用返回
    （最长 TIMEOUT 秒）才会被抛出，表现为连按 Ctrl+C 都没反应；把阻塞挪进
    子线程后，主线程每 0.2 秒回到解释器层一次，信号最迟 0.2 秒生效。
    """
    box = {}

    def worker():
        try:
            box["r"] = requests.post(url, **kw)
        except Exception as e:
            box["e"] = e

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    while t.is_alive():
        t.join(0.2)
    if "e" in box:
        raise box["e"]
    return box["r"]


def generate(only_names=None):
    if not JSON_PATH:
        sys.exit('提示词 JSON 未指定：设置 H3IMAGE_PROMPTS_JSON 或用 --json <路径>')
    with open(JSON_PATH, encoding="utf-8") as f:
        cfg = json.load(f)

    for item in cfg["prompts"]:
        name = item["name"]
        if only_names and name not in only_names:
            continue
        prompt = item["prompt"].strip()
        char_dir = os.path.join(OUT_ROOT, name)
        os.makedirs(char_dir, exist_ok=True)

        # 参考图（1~9 张，重复 image 字段 = Picture 1..9），每个 item 读一次，跨 seed 复用
        files = []
        for p in item["images"]:
            ext = os.path.splitext(p)[1].lower()
            mime = MIME.get(ext, "application/octet-stream")
            with open(p, "rb") as fimg:
                files.append(("image", (os.path.basename(p), fimg.read(), mime)))

        for seed in SEEDS:
            body = files + [
                ("model", (None, MODEL)),
                ("prompt", (None, prompt)),
                ("size", (None, SIZE)),
                ("seed", (None, str(seed))),
                ("response_format", (None, "b64_json")),
                ("output_format", (None, OUTPUT_FORMAT)),
                ("generator_device", (None, GENERATOR_DEVICE)),
            ]
            t0 = time.time()
            print(f"[{name}] images={len(files)} size={SIZE} seed={seed} ...", flush=True)
            try:
                r = post(f"{BASE}/v1/images/edits", files=body, timeout=TIMEOUT)
                r.raise_for_status()
                img = base64.b64decode(r.json()["data"][0]["b64_json"])
                out = os.path.join(char_dir, f"{name}_{seed}.{OUTPUT_FORMAT}")
                with open(out, "wb") as f:
                    f.write(img)
                print(f"[{name}] OK {out} ({len(img)} bytes, {time.time()-t0:.1f}s)", flush=True)
            except Exception as e:
                print(f"[{name}] FAIL seed={seed} ({time.time()-t0:.1f}s): {e}", flush=True)
                resp = getattr(e, "response", None)
                if resp is not None:
                    print(f"    body: {resp.text[:500]}", flush=True)


if __name__ == "__main__":
    # CLI 解析：--json/--out/--seeds 覆盖配置区；其余位置参数 = 名字过滤
    args = sys.argv[1:]
    overrides, only_names = {}, []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--json":
            overrides["json"] = args[i + 1]; i += 2
        elif a == "--out":
            overrides["out"] = args[i + 1]; i += 2
        elif a == "--seeds":
            overrides["seeds"] = [int(x) for x in args[i + 1].split(",") if x.strip()]; i += 2
        elif a == "--size":
            overrides["size"] = args[i + 1]; i += 2
        else:
            only_names.append(a); i += 1
    if "json" in overrides:
        JSON_PATH = overrides["json"]
    if "out" in overrides:
        OUT_ROOT = overrides["out"]
    if "seeds" in overrides:
        SEEDS = overrides["seeds"]
    if "size" in overrides:
        SIZE = overrides["size"]
    only = set(",".join(only_names).split(",")) if only_names else None
    try:
        generate(only)
    except KeyboardInterrupt:
        print("\n[中断] Ctrl+C 终止；已完成部分已保存", flush=True)
        sys.exit(130)
