# 多角色配音内容生产 Agent

基于 Qwen3-TTS 0.6B 的自动化多角色配音流水线。一条命令，脚本到音频。

## 快速开始

```bash
conda activate qwen3-tts

# 第一步：提取音色（每个角色只需一次）
python extract_voice.py -v "参考音频.wav" -vt "音频里说的话" -o my_voice.voice.pt

# 第二步：运行 Agent
python agent.py scripts/demo.txt -c voice_config.yaml -o ./output --tracks
```

## 流水线

```
输入脚本 → 解析角色/情绪/场景 → 加载音色 → 逐条合成 → 拼接导出
```

## 项目结构

| 文件 | 说明 |
|---|---|
| `agent.py` | 主流水线入口 |
| `script_parser.py` | 多角色脚本解析 |
| `tts_core.py` | 模型加载、音色加载、分句、合成 |
| `assembler.py` | 音频拼接、智能停顿、分轨导出 |
| `voice_config.yaml` | 角色→音色映射配置 |
| `extract_voice.py` | 从参考录音提取音色 |
| `scripts/demo.txt` | 多角色示例脚本 |

## 脚本格式

```
# 场景：深夜书房

小明(疲惫)：又加班到这个点了……
小红(温柔)：你也别太拼了，身体要紧。
小明(感激)：谢谢你。
旁白：窗外的夜沉如墨。
```

## 依赖

- qwen-tts
- torch >= 2.5
- soundfile
- pyyaml
