"""公共函数：模型加载、音色加载、文本分句。"""
import os
import re
import torch
from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem


def load_model(model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base") -> Qwen3TTSModel:
    """加载模型（自动解析本地缓存路径，完全离线）。"""
    model_path = model_name
    if not os.path.isdir(model_name):
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(model_name, local_files_only=True)
    print("Loading model...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    print("Model loaded.", flush=True)
    return model


def load_voice(path: str) -> list:
    """加载 .voice.pt 文件，返回 VoiceClonePromptItem 列表。"""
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


def split_text(text: str, max_chars: int = 300) -> list[str]:
    """按中英文标点边界切分，不截断句子。"""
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


def generate_audio(model, voice_prompt: list, text: str, language: str = "Chinese"):
    """用指定音色合成一段文本，返回 (wav, sample_rate)。"""
    wavs, sr = model.generate_voice_clone(
        text=text,
        language=language,
        voice_clone_prompt=voice_prompt,
    )
    return wavs[0], sr
