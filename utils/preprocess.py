import librosa
import numpy as np
import os

# 全局配置
SAMPLING_RATE = 22050
DURATION = 3
N_MFCC = 40
SAMPLES = SAMPLING_RATE * DURATION
EMO_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful"
}

def load_audio(file_path):
    y, sr = librosa.load(file_path, sr=SAMPLING_RATE)
    # 统一长度
    if len(y) > SAMPLES:
        y = y[:SAMPLES]
    else:
        pad_width = SAMPLES - len(y)
        y = np.pad(y, pad_width=((0, pad_width)), mode='constant')
    # 提取梅尔频谱
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MFCC)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db

def get_label(filename):
    # RAVDESS文件名格式：03-01-06-01-02-01-01.wav
    emo_code = filename.split('-')[2]
    return EMO_MAP[emo_code]

def process_dataset(dataset_dir, save_feature_dir):
    os.makedirs(save_feature_dir, exist_ok=True)
    features = []
    labels = []
    for root, _, files in os.walk(dataset_dir):
        for f in files:
            if f.endswith(".wav"):
                fp = os.path.join(root, f)
                mel_data = load_audio(fp)
                label = get_label(f)
                features.append(mel_data)
                labels.append(label)
    np.save(os.path.join(save_feature_dir, "feats.npy"), np.array(features))
    np.save(os.path.join(save_feature_dir, "labels.npy"), np.array(labels))
    print(f"特征保存完成，总样本数：{len(features)}")

if __name__ == "__main__":
    process_dataset("./dataset", "./features")