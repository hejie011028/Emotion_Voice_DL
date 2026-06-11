import torch
import numpy as np
from utils.preprocess import load_audio
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def predict_wav(wav_path, model_path="./model/best_model.pth"):
    # 加载模型与标签编码器
    ckpt = torch.load(model_path, map_location=device)
    from train import CNNLSTM
    model = CNNLSTM().to(device)
    model.load_state_dict(ckpt["model_state"])
    le = ckpt["le"]
    model.eval()

    mel_feat = load_audio(wav_path)
    x = torch.FloatTensor(mel_feat).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = np.argmax(prob)
        pred_label = le.inverse_transform([pred_idx])[0]
    res_dict = dict(zip(le.classes_, prob.tolist()))
    return pred_label, res_dict

if __name__ == "__main__":
    test_file = "./dataset/test.wav"
    label, prob_map = predict_wav(test_file)
    print(f"识别情绪：{label}")
    print("各类别置信度：")
    for emo, p in prob_map.items():
        print(f"{emo}: {p:.3f}")