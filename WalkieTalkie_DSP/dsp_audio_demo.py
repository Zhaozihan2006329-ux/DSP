#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全新滤波器方法：基于先验SNR估计的维纳滤波 (Decision-Directed)
与FIR和谱减法不同，采用递归信噪比估计，实现更平滑的降噪。
输入: my_speech.wav (任意采样率，自动转8kHz以匹配文档)
输出: wiener_filtered.wav, 对比图
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample, welch, get_window
import matplotlib.pyplot as plt
import os, sys, subprocess, time

# ==================== 配置参数 ====================
TARGET_FS = 8000  # 目标采样率 (与NOIZEUS一致)
FFT_SIZE = 256  # 帧长
OVERLAP = 0.5  # 帧重叠率 (帧移=128)
ALPHA = 0.98  # 先验SNR平滑因子 (0.9~0.99)
NOISE_FRAMES = 10  # 用于估计噪声的起始帧数
FLOOR_GAIN = 0.01  # 最小增益限制 (防止过度抑制)


# =================================================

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


def wiener_filter_decision_directed(noisy, fs, nfft, overlap, alpha, noise_frames, floor_gain):
    """
    基于先验SNR估计的维纳滤波 (Decision-Directed)
    """
    step = int(nfft * (1 - overlap))
    window = get_window('hamming', nfft)

    # 分帧
    if len(noisy) < nfft:
        noisy = np.pad(noisy, (0, nfft - len(noisy)))
    num_frames = (len(noisy) - nfft) // step + 1

    # STFT
    X = np.zeros((num_frames, nfft), dtype=np.complex128)
    for i in range(num_frames):
        start = i * step
        frame = noisy[start:start + nfft] * window
        X[i] = np.fft.fft(frame)

    mag = np.abs(X)
    phase = np.angle(X)
    power = mag ** 2

    # 估计噪声功率谱 (前 noise_frames 帧)
    noise_frames = min(noise_frames, num_frames)
    noise_power = np.mean(power[:noise_frames], axis=0)

    # 初始化先验SNR (使用第一帧)
    prior_snr = np.ones(nfft) * 0.1
    # 后验SNR
    gamma = power[0] / (noise_power + 1e-12)
    # 增益矩阵
    gain = np.zeros_like(power)

    # 处理每一帧
    for i in range(num_frames):
        # 当前帧功率谱
        cur_power = power[i]
        # 后验SNR
        gamma = cur_power / (noise_power + 1e-12)
        # 先验SNR的DD估计
        if i == 0:
            # 第一帧使用后验SNR简单估计
            prior_snr = np.maximum(gamma - 1, 0.1)
        else:
            # 使用上一帧的增强幅度谱
            prev_mag_enh = mag[i - 1] * np.sqrt(gain[i - 1])  # 上一帧增强后的幅度
            prev_power_enh = prev_mag_enh ** 2
            # DD公式
            prior_snr = alpha * (prev_power_enh / (noise_power + 1e-12)) + (1 - alpha) * np.maximum(gamma - 1, 0)
            prior_snr = np.maximum(prior_snr, 1e-6)

        # 计算维纳增益
        gain_cur = prior_snr / (1 + prior_snr)
        gain_cur = np.clip(gain_cur, floor_gain, 1.0)
        gain[i] = gain_cur

        # 应用增益
        mag[i] = mag[i] * gain_cur

    # 重建复频谱
    Y = mag * np.exp(1j * phase)

    # 重叠相加逆变换
    y_recon = np.zeros(len(noisy))
    window_sum = np.zeros(len(noisy))
    for i in range(num_frames):
        start = i * step
        frame_hat = np.real(np.fft.ifft(Y[i])) * window
        y_recon[start:start + nfft] += frame_hat
        window_sum[start:start + nfft] += window ** 2
    window_sum[window_sum < 1e-12] = 1.0
    y_recon = y_recon / window_sum
    y_recon = y_recon[:len(noisy)]
    return y_recon


def main():
    print("=" * 60)
    print("  维纳滤波 (Decision-Directed 先验SNR估计)")
    print(f"  平滑因子 α = {ALPHA}, 帧长 = {FFT_SIZE}")
    print("=" * 60)

    # 加载音频
    print("⏳ 加载音频: my_speech.wav")
    try:
        noisy, fs = load_audio("my_speech.wav", TARGET_FS)
    except FileNotFoundError as e:
        print(e)
        return
    print(f"✅ 采样率: {fs} Hz, 时长: {len(noisy) / fs:.2f}秒")

    # 维纳滤波
    print("⏳ 执行维纳滤波...")
    denoised = wiener_filter_decision_directed(noisy, fs, FFT_SIZE, OVERLAP,
                                               ALPHA, NOISE_FRAMES, FLOOR_GAIN)
    # 归一化
    denoised = denoised / (np.max(np.abs(denoised)) + 1e-12) * 0.95

    # 保存结果
    output_file = "wiener_filtered.wav"
    wavfile.write(output_file, fs, np.int16(denoised * 32767))
    print(f"✅ 已保存: {output_file}")

    # 播放
    print("🎧 播放降噪后音频...")
    play_audio(output_file)
    time.sleep(0.5)

    # 绘制对比图
    print("📊 生成对比图...")
    plt.figure(figsize=(14, 8))
    samples = int(0.2 * fs)
    t = np.arange(samples) / fs

    plt.subplot(2, 2, 1)
    plt.plot(t, noisy[:samples], 'r', alpha=0.7)
    plt.title("原始带噪 (时域)")
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 2)
    plt.plot(t, denoised[:samples], 'b', alpha=0.7)
    plt.title("维纳滤波后 (时域)")
    plt.grid(True, alpha=0.3)

    f, Pxx = welch(noisy, fs, nperseg=1024)
    plt.subplot(2, 2, 3)
    plt.semilogy(f, Pxx, 'r')
    plt.xlim(20, fs / 2)
    plt.title("原始带噪 功率谱")
    plt.grid(True, alpha=0.3)

    f2, Pxx2 = welch(denoised, fs, nperseg=1024)
    plt.subplot(2, 2, 4)
    plt.semilogy(f2, Pxx2, 'b')
    plt.xlim(20, fs / 2)
    plt.title("维纳滤波后 功率谱")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("wiener_comparison.png", dpi=150)
    plt.show()
    print("✅ 对比图已保存: wiener_comparison.png")

    print("=" * 60)
    print("处理完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()