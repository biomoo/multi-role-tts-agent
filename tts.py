import os
import sys

# --offline 必须在 import qwen_tts 之前设置，否则 HuggingFace 会尝试联网
if "--offline" in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import re
import time
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel


def split_text(text: str, max_chars: int = 300) -> list[str]:
    """按句子边界切分长文本，避免断在句子中间。"""
    sentences = re.split(r"(?<=[。！？.!?；;，,：:\n])", text)
    chunks = []
    current = ""
    for s in sentences:
        if len(current) + len(s) <= max_chars:
            current += s
        else:
            if current:
                chunks.append(current.strip())
            current = s
    if current.strip():
        chunks.append(current.strip())
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS 语音克隆命令行工具")
    parser.add_argument("-v", "--voice", required=True, help="参考音频路径")
    parser.add_argument("-vt", "--voice-text", required=True, help="参考音频对应的文本")
    parser.add_argument("-t", "--text", help="要合成的文本（与 -i 二选一）")
    parser.add_argument("-i", "--input", help="要合成的文本文件路径（与 -t 二选一）")
    parser.add_argument("-o", "--output", default="./output", help="输出目录，默认 ./output")
    parser.add_argument("-l", "--language", default="Chinese", help="语言，默认 Chinese")
    parser.add_argument("-c", "--chunk-size", type=int, default=300, help="每段最大字符数，默认 300")
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base", help="模型名称或路径")
    parser.add_argument("--offline", action="store_true", help="仅使用本地缓存，不联网")
    args = parser.parse_args()

    if not args.text and not args.input:
        parser.error("必须指定 --text 或 --input")
    if args.text and args.input:
        parser.error("--text 和 --input 不能同时使用")

    # 读取文本（自动尝试 UTF-8，失败则回退 GBK）
    if args.input:
        with open(args.input, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("gbk")
    else:
        text = args.text

    # 切分长文本
    chunks = split_text(text, args.chunk_size)
    if len(chunks) == 1:
        print(f"文本长度 {len(text)} 字符，1 段生成", flush=True)
    else:
        print(f"文本长度 {len(text)} 字符，切分为 {len(chunks)} 段，每段 ≤{args.chunk_size} 字符", flush=True)

    # 加载模型
    print("Loading model...", flush=True)
    model_path = args.model
    if args.offline and not os.path.isdir(args.model):
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(args.model, local_files_only=True)
    model = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    print("Model loaded.\n", flush=True)

    # 提取声音特征（只做一次）
    print(f"Extracting voice from: {args.voice}", flush=True)
    prompt = model.create_voice_clone_prompt(
        ref_audio=args.voice,
        ref_text=args.voice_text,
    )

    # 逐段生成
    os.makedirs(args.output, exist_ok=True)
    total_time = 0

    for i, chunk in enumerate(chunks, 1):
        tag = f"[{i}/{len(chunks)}]"
        print(f"{tag} Generating ({len(chunk)} chars): {chunk[:40]}...", flush=True)
        start = time.time()

        wavs, sr = model.generate_voice_clone(
            text=chunk,
            language=args.language,
            voice_clone_prompt=prompt,
        )

        elapsed = time.time() - start
        total_time += elapsed

        filename = os.path.join(args.output, f"chapter_{i:04d}.wav")
        sf.write(filename, wavs[0], sr)
        print(f"{tag} Saved: {filename} ({elapsed:.1f}s)", flush=True)

    print(f"\nDone! {len(chunks)} files in '{args.output}', total time: {total_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
