"""多角色配音内容生产 Agent —— 一条命令跑完整流水线。"""
import os
import sys
import time
import argparse
import yaml

os.environ["HF_HUB_OFFLINE"] = "1"

from tts_core import load_model, load_voice, split_text, generate_audio
from script_parser import Script, parse
from assembler import Assembler


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="多角色配音 Agent")
    parser.add_argument("script", help="脚本文件路径 (.txt)")
    parser.add_argument("-c", "--config", default="voice_config.yaml", help="音色配置文件")
    parser.add_argument("-o", "--output", default="./output", help="输出目录")
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base", help="模型")
    parser.add_argument("--tracks", action="store_true", help="导出分角色音轨")
    parser.add_argument("--no-merge", action="store_true", help="不合并，仅保留分轨")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # === Stage 1: 解析脚本 ===
    print(f"\n{'='*50}")
    print("Stage 1/4: Parsing script...")
    print(f"{'='*50}")
    script: Script = parse(args.script)
    print(f"  Lines: {len(script.lines)}")
    print(f"  Roles: {', '.join(sorted(script.roles))}")
    if script.scenes:
        print(f"  Scenes: {', '.join(script.scenes)}")

    # === Stage 2: 加载音色配置 ===
    print(f"\n{'='*50}")
    print("Stage 2/4: Loading voices...")
    print(f"{'='*50}")
    config = load_config(args.config) if os.path.exists(args.config) else {}
    role_voices: dict[str, str] = config.get("roles") or {}
    default_voice = config.get("default", "my_voice.voice.pt")
    settings = config.get("settings") or {}

    # 加载模型（一次）
    model = load_model(args.model)

    # 预加载所有需要的音色
    voice_cache: dict[str, list] = {}
    for role in script.roles:
        vpath = role_voices.get(role, default_voice)
        if vpath not in voice_cache:
            print(f"  Loading {role} → {vpath}", flush=True)
            voice_cache[vpath] = load_voice(vpath)
        else:
            print(f"  {role} → {vpath} (cached)")

    def get_voice(role: str):
        vpath = role_voices.get(role, default_voice)
        return voice_cache[vpath]

    # === Stage 3: 逐条合成 ===
    print(f"\n{'='*50}")
    print("Stage 3/4: Synthesizing...")
    print(f"{'='*50}")

    assembler = Assembler(
        sr=settings.get("output_sr", 24000),
        pause_within_role=settings.get("pause_within_role", 0.5),
        pause_role_switch=settings.get("pause_role_switch", 1.0),
        pause_scene=settings.get("pause_scene", 2.0),
        pause_paragraph=settings.get("pause_paragraph", 1.2),
    )

    dialogue_lines = [l for l in script.lines if l.text]
    prev_role = ""
    start_time = time.time()

    for i, line in enumerate(script.lines):
        if line.is_scene:
            print(f"\n  [Scene] {line.text}", flush=True)
            assembler.add_scene(line.text)
            prev_role = ""
            continue

        if line.is_pause:
            print(f"  [Pause {line.pause_sec}s]", flush=True)
            assembler.segments.append(
                __import__("numpy").zeros(int(line.pause_sec * settings.get("output_sr", 24000)))
            )
            continue

        if not line.text:
            continue

        tag = f"[{i+1}/{len(script.lines)}]"
        emotion_str = f"[{line.emotion}]" if line.emotion else ""
        print(f"\n  {tag} {line.role}{emotion_str}: {line.text[:50]}...", flush=True)

        voice = get_voice(line.role)
        wav, sr = generate_audio(model, voice, line.text, language="Chinese")
        assembler.add_line(wav, line.role, prev_role)
        prev_role = line.role

    elapsed = time.time() - start_time
    print(f"\n  Synthesis done in {elapsed:.1f}s", flush=True)

    # === Stage 4: 导出 ===
    print(f"\n{'='*50}")
    print("Stage 4/4: Exporting...")
    print(f"{'='*50}")

    if not args.no_merge:
        merged_path = os.path.join(args.output, "merged.wav")
        assembler.export_merged(merged_path)
        duration = len(assembler.build()) / settings.get("output_sr", 24000)
        print(f"  Merged: {merged_path} ({duration:.1f}s)")

    if args.tracks:
        tracks_dir = os.path.join(args.output, "tracks")
        assembler.export_tracks(tracks_dir)
        print(f"  Tracks: {tracks_dir}/")

    print(f"\nDone! Output in '{args.output}/'")


if __name__ == "__main__":
    main()
