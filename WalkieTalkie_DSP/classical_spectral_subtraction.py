#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
经典低通滤波器降噪（对比用）
缺点：仅滤除高频，对带内噪声无效，且语音高频损失严重，声音发闷。
输入: my_speech.wav (任意采样率，自动转8kHz)
输出: lpf_filtered.wav, 对比图
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, resample, welch
import matplotlib.pyplot as plt
import os, sys, subprocess, time

# ==================== 配置 ====================
TARGET_FS = 8000
CUTOFF_FREQ = 1000          # 低通截止频率 (Hz)
FILTER_ORDER = 4            # 滤波器阶数
# =============================================

def play_audio(filepath):
    if sys.platform == 'win32':
        os.startfile(filepath)
    elif sys.platform == 'darwin':
        subprocess.Popen(['afplay', filepath])
    else:
        try:
            subprocess.Popen(['aplay', filepath])
        except:
            subprocess.Popen(['xdg-open', filepath])

def load_audio(filepath, target_fs):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"请将 {filepath} 放在当前目录！")
    fs, data = wavfile.read(filepath)
    if data.dtype == np.int16:
        sig = data / 32768.0
    else:
        sig = data.astype(np.float32)
    if sig.ndim > 1:
        sig = sig[:, 0]
    if fs != target_fs:
        print(f"  重采样: {fs}Hz -> {target_fs}Hz")
        num = int(len(sig) * target_fs / fs)
        sig = resample(sig, num)
        fs = target_fs
    sig = sig / (np.max(np.abs(sig)) + 1e-12) * 0.95
    return sig, fs

def lowpass_filter(signal, fs, cutoff, order=4):
    """巴特沃斯低通滤波器（零相位）"""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    filtered = filtfilt(b, a, signal)
    return filtered

def main():
    print("=" * 60)
    print("  经典低通滤波器 (截止频率 {} Hz)".format(CUTOFF_FREQ))
    print("  局限：对带内噪声无效，语音高频丢失，声音发闷。")
    print("=" * 60)

    try:
        noisy, fs = load_audio("my_speech.wav", TARGET_FS)
    except FileNotFoundError as e:
        print(e)
        return
    print(f"✅ 采样率: {fs} Hz, 时长: {len(noisy)/fs:.2f}秒")

    print("⏳ 应用低通滤波器...")
    filtered = lowpass_filter(noisy, fs, CUTOFF_FREQ, FILTER_ORDER)
    filtered = filtered / (np.max(np.abs(filtered)) + 1e-12) * 0.95

    out_file = "lpf_filtered.wav"
    wavfile.write(out_file, fs, np.int16(filtered * 32767))
    print(f"✅ 已保存: {out_file}")

    print("🎧 播放低通滤波结果（请与维纳滤波对比）...")
    play_audio(out_file)
    time.sleep(0.5)

    # 绘图对比
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.figure(figsize=(14, 8))
    samples = int(0.2 * fs)
    t = np.arange(samples) / fs

    plt.subplot(2, 2, 1)
    plt.plot(t, noisy[:samples], 'r', alpha=0.7)
    plt.title("原始带噪 (时域)")
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 2)
    plt.plot(t, filtered[:samples], 'b', alpha=0.7)
    plt.title("低通滤波后 (时域)")
    plt.grid(True, alpha=0.3)

    f, Pxx = welch(noisy, fs, nperseg=1024)
    plt.subplot(2, 2, 3)
    plt.semilogy(f, Pxx, 'r')
    plt.xlim(20, fs/2)
    plt.title("原始带噪 功率谱")
    plt.grid(True, alpha=0.3)

    f2, Pxx2 = welch(filtered, fs, nperseg=1024)
    plt.subplot(2, 2, 4)
    plt.semilogy(f2, Pxx2, 'b')
    plt.xlim(20, fs/2)
    plt.title("低通滤波后 功率谱")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("lpf_comparison.png", dpi=150)
    plt.show()
    print("✅ 对比图已保存: lpf_comparison.png")

    print("=" * 60)
    print("结论：低通滤波器仅去除高频噪声，带内噪声（如汽车轰鸣）依然存在，")
    print("      同时语音高频成分被严重削弱，听感发闷、清晰度下降。")
    print("      相比维纳滤波，该方法不适合处理与语音同频段的噪声。")
    print("=" * 60)

if __name__ == "__main__":
    main()