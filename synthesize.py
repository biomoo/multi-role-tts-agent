"""从 .voice.pt 加载音色，合成语音。完全离线运行。"""
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import re
import time
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem


def split_text(text: str, max_chars: int = 300) -> list[str]:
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


def load_voice(path: str) -> list:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    items = []
    for d in payload["items"]:
        ref_code = d.get("ref_code", None)
        if ref_code is not None and not torch.is_tensor(ref_code):
            ref_code = torch.tensor(ref_code)
        ref_spk = d.get("ref_spk_embedding", None)
        if not torch.is_tensor(ref_spk):
            ref_spk = torch.tensor(ref_spk)
        items.append(VoiceClonePromptItem(
            ref_code=ref_code,
            ref_spk_embedding=ref_spk,
            x_vector_only_mode=bool(d.get("x_vector_only_mode", False)),
            icl_mode=bool(d.get("icl_mode", True)),
            ref_text=d.get("ref_text", None),
        ))
    return items


def main():
    parser = argparse.ArgumentParser(description="从音色文件合成语音（完全离线）")
    parser.add_argument("--voice", required=True, help=".voice.pt 音色文件路径")
    parser.add_argument("-t", "--text", help="要合成的文本（与 -i 二选一）")
    parser.add_argument("-i", "--input", help="要合成的文本文件路径（与 -t 二选一）")
    parser.add_argument("-o", "--output", default="./output", help="输出目录")
    parser.add_argument("-l", "--language", default="Chinese", help="语言")
    parser.add_argument("-c", "--chunk-size", type=int, default=300, help="每段最大字符数")
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base", help="模型名称或路径")
    args = parser.parse_args()

    if not args.text and not args.input:
        parser.error("必须指定 --text 或 --input")

    # 读取文本
    if args.input:
        with open(args.input, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("gbk")
    else:
        text = args.text

    # 切分
    chunks = split_text(text, args.chunk_size)
    if len(chunks) == 1:
        print(f"{len(text)} chars, 1 chunk", flush=True)
    else:
        print(f"{len(text)} chars, {len(chunks)} chunks (≤{args.chunk_size}/chunk)", flush=True)

    # 解析模型本地路径
    model_path = args.model
    if not os.path.isdir(args.model):
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(args.model, local_files_only=True)

    # 加载模型
    print("Loading model...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    print("Model loaded.\n", flush=True)

    # 加载音色
    prompt_items = load_voice(args.voice)

    # 合成
    os.makedirs(args.output, exist_ok=True)
    total_time = 0

    for i, chunk in enumerate(chunks, 1):
        tag = f"[{i}/{len(chunks)}]"
        print(f"{tag} Generating ({len(chunk)} chars): {chunk[:40]}...", flush=True)
        start = time.time()

        wavs, sr = model.generate_voice_clone(
            text=chunk,
            language=args.language,
            voice_clone_prompt=prompt_items,
        )

        elapsed = time.time() - start
        total_time += elapsed

        filename = os.path.join(args.output, f"chapter_{i:04d}.wav")
        sf.write(filename, wavs[0], sr)
        print(f"{tag} Saved: {filename} ({elapsed:.1f}s)", flush=True)

    print(f"\nDone! {len(chunks)} files in '{args.output}', total {total_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
