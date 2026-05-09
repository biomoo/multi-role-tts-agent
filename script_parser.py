"""解析多角色脚本。格式: 角色名(情绪)：台词 或 角色名：台词"""
import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Line:
    """一条台词。"""
    role: str           # 角色名
    text: str           # 台词内容
    emotion: str = ""   # 情绪标记
    is_scene: bool = False     # 是否为场景标记
    is_pause: bool = False     # 是否为停顿指令
    pause_sec: float = 0.0     # 额外停顿秒数
    raw: str = ""              # 原始行


@dataclass
class Script:
    """解析后的脚本。"""
    lines: list[Line] = field(default_factory=list)
    roles: set[str] = field(default_factory=set)
    scenes: list[str] = field(default_factory=list)


def parse(path: str) -> Script:
    """从文件解析多角色脚本。"""
    with open(path, "rb") as f:
        raw = f.read()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        content = raw.decode("gbk")

    script = Script()
    for line_str in content.splitlines():
        stripped = line_str.strip()
        if not stripped:
            continue

        # 场景标记: # 场景：xxx 或 # Scene: xxx
        if stripped.startswith("#"):
            name = stripped.lstrip("#").strip()
            line = Line(role="", text=name, is_scene=True, raw=stripped)
            script.lines.append(line)
            script.scenes.append(name)
            continue

        # 停顿指令: 支持 # 停顿：2s 或直接 <pause=2s>
        pause_match = re.match(r"^<pause=([\d.]+)s?>", stripped)
        if pause_match:
            sec = float(pause_match.group(1))
            line = Line(role="", text="", is_pause=True, pause_sec=sec, raw=stripped)
            script.lines.append(line)
            continue

        # 解析台词: 角色(情绪)：台词 或 角色：台词
        match = re.match(r"^([^(：:]+)(?:\(([^)]*)\))?[：:]\s*(.*)", stripped)
        if match:
            role = match.group(1).strip()
            emotion = (match.group(2) or "").strip()
            text = match.group(3).strip()
            if text:
                line = Line(role=role, text=text, emotion=emotion, raw=stripped)
                script.lines.append(line)
                script.roles.add(role)

    return script
