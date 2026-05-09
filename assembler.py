"""音频拼接：合成结果 + 停顿 + 合并导出。"""
import os
import numpy as np
import soundfile as sf


class Assembler:
    """按顺序拼接音频段，插入停顿和场景切换空白。"""

    def __init__(
        self,
        sr: int = 24000,
        pause_within_role: float = 0.5,
        pause_role_switch: float = 1.0,
        pause_scene: float = 2.0,
        pause_paragraph: float = 1.2,
    ):
        self.sr = sr
        self.pause_within_role = pause_within_role
        self.pause_role_switch = pause_role_switch
        self.pause_scene = pause_scene
        self.pause_paragraph = pause_paragraph
        self.segments: list[np.ndarray] = []
        self.tracks: dict[str, list[np.ndarray]] = {}  # 分角色音轨

    def add_scene(self, name: str):
        """添加场景标记停顿。"""
        self.segments.append(np.zeros(int(self.pause_scene * self.sr)))

    def add_paragraph_break(self):
        """添加段落停顿。"""
        if self.segments:
            self.segments.append(np.zeros(int(self.pause_paragraph * self.sr)))

    def add_line(self, wav: np.ndarray, role: str, prev_role: str = ""):
        """添加一段台词音频，自动插入角色间停顿。"""
        if role != prev_role and self.segments:
            # 角色切换停顿
            self.segments.append(np.zeros(int(self.pause_role_switch * self.sr)))
        elif role == prev_role and self.segments:
            # 同角色连续停顿
            self.segments.append(np.zeros(int(self.pause_within_role * self.sr)))
        self.segments.append(wav)

        # 分轨
        if role not in self.tracks:
            self.tracks[role] = []
        self.tracks[role].append(wav)

    def build(self) -> np.ndarray:
        """合并所有音频段。"""
        if not self.segments:
            return np.zeros(0)
        return np.concatenate(self.segments)

    def export_merged(self, path: str):
        """导出合并音频。"""
        wav = self.build()
        sf.write(path, wav, self.sr)

    def export_tracks(self, out_dir: str):
        """导出分角色音轨。"""
        os.makedirs(out_dir, exist_ok=True)
        for role, waves in self.tracks.items():
            track = np.concatenate(waves)
            sf.write(os.path.join(out_dir, f"{role}.wav"), track, self.sr)
