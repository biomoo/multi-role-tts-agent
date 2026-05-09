# Qwen3-TTS 语音克隆工具

分离式架构：**提取音色（一次性） → 合成语音（日常使用）**

## 快速开始

```bash
conda activate qwen3-tts

# 第一步：提取音色（仅一次，需要 VPN 下载模型）
python extract_voice.py -v "参考音频.wav" -vt "音频里说的话" -o my_voice.voice.pt

# 第二步：合成（之后完全离线，不限次数）
python synthesize.py --voice my_voice.voice.pt -t "要合成的文字"
python synthesize.py --voice my_voice.voice.pt -i 小说.txt -o ./output
```

## extract_voice.py — 提取音色

| 参数 | 说明 |
|---|---|
| `-v, --voice` | 参考音频路径（**必填**） |
| `-vt, --voice-text` | 参考音频对应的文本（**必填**） |
| `-o, --output` | 输出 .voice.pt 路径（**必填**） |
| `--model` | 模型，默认 `Qwen3-TTS-12Hz-0.6B-Base` |
| `--offline` | 仅使用本地缓存（模型已下载后可加） |

## synthesize.py — 合成语音

| 参数 | 说明 |
|---|---|
| `--voice` | .voice.pt 音色文件路径（**必填**） |
| `-t, --text` | 要合成的文本（与 `-i` 二选一） |
| `-i, --input` | 文本文件路径（与 `-t` 二选一） |
| `-o, --output` | 输出目录，默认 `./output` |
| `-l, --language` | 语言，默认 `Chinese` |
| `-c, --chunk-size` | 每段最大字符数，默认 `300` |
| `--model` | 模型，默认 `Qwen3-TTS-12Hz-0.6B-Base` |

## 使用示例

```bash
# 提取音色（首次，开 VPN）
python extract_voice.py -v "my_voice.wav" -vt "你好，这是我录制的参考音频。" -o my_voice.voice.pt

# 一句话合成
python synthesize.py --voice my_voice.voice.pt -t "今天天气真不错。"

# 有声书合成
python synthesize.py --voice my_voice.voice.pt -i novel.txt -o ./audiobook

# 长段落
python synthesize.py --voice my_voice.voice.pt -i novel.txt -c 500

# 英文合成
python synthesize.py --voice eng_voice.voice.pt -t "Hello world." -l English
```

## 参考音频要求

- 时长 3 秒以上（3~10 秒最佳）
- 单人说话，背景安静
- 音质清晰，无背景音乐
- 支持 wav / mp3 格式

## 分段规则

按中英文标点边界切分（`。！？.!?；;，,：:\n`），不会从句子中间截断。默认每段 ≤300 字符，用 `-c` 参数可调整。

## 输出

输出文件按 `chapter_0001.wav`, `chapter_0002.wav` ... 编号。

## 常见问题

- **提示网络错误**：需要 VPN 访问 HuggingFace，模型下载一次后永久缓存
- **终端中文乱码**：先执行 `chcp 65001` 切换到 UTF-8 编码
- **显存不足**：减小 `-c` 值降低单段推理长度
