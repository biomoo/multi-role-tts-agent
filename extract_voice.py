"""提取音色特征，保存为 .voice.pt 文件。首次需要 VPN 下载模型。"""
import os
import sys

if "--offline" in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import torch
from qwen_tts import Qwen3TTSModel


def main():
    parser = argparse.ArgumentParser(description="从参考音频提取音色特征")
    parser.add_argument("-v", "--voice", required=True, help="参考音频路径")
    parser.add_argument("-vt", "--voice-text", required=True, help="参考音频对应的文本")
    parser.add_argument("-o", "--output", required=True, help="输出 .voice.pt 路径")
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base", help="模型")
    parser.add_argument("--offline", action="store_true", help="仅使用本地缓存")
    args = parser.parse_args()

    model_path = args.model
    if args.offline and not os.path.isdir(args.model):
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(args.model, local_files_only=True)

    print("Loading model...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    print("Model loaded.\n", flush=True)

    print(f"Extracting voice from: {args.voice}", flush=True)
    prompt_items = model.create_voice_clone_prompt(
        ref_audio=args.voice,
        ref_text=args.voice_text,
    )

    data = {
        "items": [
            {
                "ref_code": it.ref_code,
                "ref_spk_embedding": it.ref_spk_embedding,
                "x_vector_only_mode": it.x_vector_only_mode,
                "icl_mode": it.icl_mode,
                "ref_text": it.ref_text,
            }
            for it in prompt_items
        ]
    }

    torch.save(data, args.output)
    size_mb = os.path.getsize(args.output) / 1024 / 1024
    print(f"Saved: {args.output} ({size_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
