import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

print("Loading model...")
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    device_map="cuda:0",
    dtype=torch.bfloat16,
)
print("Model loaded.")

# 使用官方示例音频测试语音克隆
ref_audio = "d:/111/TTS/弟弟，脸怎么这么红啊？是不是也很喜欢姐姐啊？.wav"
ref_text = "弟弟，脸怎么这么红啊？是不是也很喜欢姐姐啊？"

print("Generating...")
wavs, sr = model.generate_voice_clone(
    text="三界传言：天地有难时，可往幽冥渊投一枚沉水石，若他愿见你，渊水自开。",
    language="Chinese",
    ref_audio=ref_audio,
    ref_text=ref_text,
)
sf.write("output_test.wav", wavs[0], sr)
print("Done! Saved to output_test.wav")
