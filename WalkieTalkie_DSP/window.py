#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
窗函数法 FIR 带通滤波器降噪（对比用）
设计方法：汉明窗，阶数255，通带300-3400Hz
缺点：对带内噪声无效，语音高频稍有损失。
输入: my_speech.wav (任意采样率，自动转8kHz)
输出: fir_bandpass.wav, 对比图, 滤波器频率响应
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import firwin, filtfilt, resample, welch, freqz
import matplotlib.pyplot as plt
import os, sys, subprocess, time

# ==================== 配置 ====================
TARGET_FS = 8000
ORDER = 255                # 滤波器阶数
LOWCUT = 300               # 通带下限 (Hz)
HIGHCUT = 3400             # 通带上限 (Hz)
WINDOW = 'hamming'         # 窗函数类型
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

def design_fir_bandpass(fs, lowcut, highcut, order, window):
    """设计窗函数法FIR带通滤波器"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b = firwin(order + 1, [low, high], pass_zero=False, window=window)
    return b

def main():
    print("=" * 60)
    print("  窗函数法 FIR 带通滤波器")
    print(f"  阶数: {ORDER}, 通带: {LOWCUT}-{HIGHCUT} Hz, 窗: {WINDOW}")
    print("=" * 60)

    try:
        noisy, fs = load_audio("my_speech.wav", TARGET_FS)
    except FileNotFoundError as e:
        print(e)
        return
    print(f"✅ 采样率: {fs} Hz, 时长: {len(noisy)/fs:.2f}秒")

    print("⏳ 设计 FIR 滤波器...")
    b = design_fir_bandpass(fs, LOWCUT, HIGHCUT, ORDER, WINDOW)

    print("⏳ 应用滤波器 (零相位)...")
    filtered = filtfilt(b, 1, noisy)   # a=1 表示 FIR
    filtered = filtered / (np.max(np.abs(filtered)) + 1e-12) * 0.95

    out_file = "fir_bandpass.wav"
    wavfile.write(out_file, fs, np.int16(filtered * 32767))
    print(f"✅ 已保存: {out_file}")

    print("🎧 播放滤波结果（请与维纳滤波对比）...")
    play_audio(out_file)
    time.sleep(0.5)

    # 绘图：时域、频谱、滤波器响应
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.figure(figsize=(14, 10))

    # 时域对比
    samples = int(0.2 * fs)
    t = np.arange(samples) / fs
    plt.subplot(2, 2, 1)
    plt.plot(t, noisy[:samples], 'r', alpha=0.7)
    plt.title("原始带噪 (时域)")
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 2)
    plt.plot(t, filtered[:samples], 'b', alpha=0.7)
    plt.title("FIR带通滤波后 (时域)")
    plt.grid(True, alpha=0.3)

    # 频谱对比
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
    plt.title("FIR带通滤波后 功率谱")
    plt.grid(True, alpha=0.3)

    # 单独绘制滤波器频率响应
    plt.figure(figsize=(8, 4))
    w, h = freqz(b, 1, worN=1024, fs=fs)
    plt.plot(w, 20 * np.log10(abs(h)), 'g')
    plt.xlim(0, fs/2)
    plt.axvline(LOWCUT, color='k', linestyle='--', alpha=0.5)
    plt.axvline(HIGHCUT, color='k', linestyle='--', alpha=0.5)
    plt.title("FIR带通滤波器频率响应 (汉明窗)")
    plt.xlabel("频率 (Hz)")
    plt.ylabel("幅度 (dB)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fir_freq_response.png", dpi=150)
    plt.show()

    print("✅ 滤波器响应图已保存: fir_freq_response.png")
    print("=" * 60)
    print("结论：FIR带通滤波器仅能切除通带外的噪声，对于通带内的平稳噪声（如汽车底噪）")
    print("      几乎没有抑制作用。同时，滤波器过渡带会损失部分高频语音成分，导致")
    print("      声音略微发闷。相比维纳滤波，该方法无法适应带内噪声，降噪效果有限。")
    print("=" * 60)

if __name__ == "__main__":
    main()