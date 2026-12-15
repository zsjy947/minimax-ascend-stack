#!/usr/bin/env python3
"""H3-Image 文生图请求脚本（POST /v1/images/generations）。

用法：设置环境变量后裸跑（全部参数有默认值，键见配置区与仓库 .env.template）：
  H3IMAGE_PROMPT="提示词" H3IMAGE_OUT_DIR=output python scripts/h3image_t2i_single.py

输出：<OUT_DIR>/<PREFIX>_seed<SEED>.png + 同名 .json 参数存档（便于复现）。

注意：
  - num_inference_steps 只能是 6，guidance_scale 只能是 1（服务端硬限制）。
  - size 宽高都必须是 32 的倍数。
"""

# ==================== 配置区：环境变量优先，未设置用默认值 ====================
import os

# 提示词：H3IMAGE_PROMPT 优先，其次 H3IMAGE_PROMPT_FILE（UTF-8 文件），皆空则退出
PROMPT = os.environ.get("H3IMAGE_PROMPT", "")
PROMPT_FILE = os.environ.get("H3IMAGE_PROMPT_FILE", "")

SEEDS = [int(s) for s in os.environ.get("H3IMAGE_SEEDS", "1,7,42").replace(" ", "").split(",") if s]
SIZE = os.environ.get("H3IMAGE_SIZE", "1024x1536")            # 宽高均为 32 的倍数
STEPS = int(os.environ.get("H3IMAGE_STEPS", "6"))             # 服务端仅支持 6
GUIDANCE = float(os.environ.get("H3IMAGE_GUIDANCE", "1"))     # 服务端仅支持 1
RESPONSE_FORMAT = os.environ.get("H3IMAGE_RESPONSE_FORMAT", "file")   # file=直接存二进制；b64_json=解码 JSON（带 metrics）
OUTPUT_FORMAT = os.environ.get("H3IMAGE_OUTPUT_FORMAT", "png")        # png / jpeg / webp
GENERATOR_DEVICE = os.environ.get("H3IMAGE_GENERATOR_DEVICE", "cpu")  # 改它等于换一套噪声轨道
OUT_DIR = os.environ.get("H3IMAGE_OUT_DIR", "output")         # 保存目录（自动创建）
NAME = os.environ.get("H3IMAGE_NAME", "output")               # 文件名前缀
TIMEOUT = int(os.environ.get("H3IMAGE_TIMEOUT", "300"))       # 请求超时（秒）

BASE = os.environ.get("H3IMAGE_BASE_URL", "http://127.0.0.1:18089")
MODEL = os.environ.get("H3IMAGE_MODEL", "MiniMaxAI/MiniMax-H3-Image")
# ========================================================

import base64
import json
import os
import sys
import threading
import time

import requests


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


def save_image(content: bytes, seed: int) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{NAME}_{seed}.{OUTPUT_FORMAT}")
    with open(path, "wb") as f:
        f.write(content)
    return path


def save_meta(meta: dict, seed: int) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{NAME}_seed{seed}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return path


def resolve_prompt() -> str:
    if PROMPT.strip():
        return PROMPT.strip()
    if PROMPT_FILE:
        with open(PROMPT_FILE, encoding="utf-8") as f:
            p = f.read().strip()
        if p:
            return p
    sys.exit('提示词为空：设置 H3IMAGE_PROMPT 或 H3IMAGE_PROMPT_FILE')


def main():
    prompt = resolve_prompt()
    print(f"seeds={SEEDS} size={SIZE} out={OUT_DIR} name={NAME}")

    ok = fail = 0
    for seed in SEEDS:
        payload = {
            "model": MODEL,
            "prompt": prompt,
            "size": SIZE,
            "seed": seed,
            "num_inference_steps": STEPS,
            "guidance_scale": GUIDANCE,
            "response_format": RESPONSE_FORMAT,
            "output_format": OUTPUT_FORMAT,
            "generator_device": GENERATOR_DEVICE,
        }
        t0 = time.time()
        try:
            r = post(f"{BASE}/v1/images/generations", json=payload, timeout=TIMEOUT)
        except Exception as e:
            print(f"[err] seed={seed} 请求异常: {e}")
            fail += 1
            continue

        if r.status_code != 200:
            print(f"[err] seed={seed} HTTP {r.status_code}: {r.text[:300]}")
            fail += 1
            continue

        ct = r.headers.get("content-type", "")
        metrics = None
        if "image" in ct:
            img = r.content
        else:
            j = r.json()
            img = base64.b64decode(j["data"][0]["b64_json"])
            metrics = j.get("metrics")

        path = save_image(img, seed)
        # meta_path = save_meta(
        #     {
        #         "endpoint": "/v1/images/generations",
        #         "model": MODEL,
        #         "prompt": prompt,
        #         "size": SIZE,
        #         "seed": seed,
        #         "num_inference_steps": STEPS,
        #         "guidance_scale": GUIDANCE,
        #         "response_format": RESPONSE_FORMAT,
        #         "metrics": metrics,
        #         "elapsed_s": round(time.time() - t0, 1),
        #         "image_file": os.path.basename(path),
        #     },
        #     seed,
        # )
        print(f"[ok] seed={seed} -> {path} ({len(img)} bytes, {time.time() - t0:.1f}s)")
        ok += 1

    print(f"done: {ok} ok, {fail} failed")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[中断] Ctrl+C 终止；已完成部分已保存", flush=True)
        sys.exit(130)
