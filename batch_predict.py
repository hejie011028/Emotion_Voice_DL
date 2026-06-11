import os
import csv
from predict import predict_wav

def batch_recognize(folder_path, out_csv="batch_result.csv"):
    rows = [["音频文件名", "预测情绪"]]
    for f in os.listdir(folder_path):
        if f.endswith(".wav"):
            fp = os.path.join(folder_path, f)
            pred_emo, _ = predict_wav(fp)
            rows.append([f, pred_emo])
    with open(out_csv, "w", encoding="utf-8", newline="") as fw:
        writer = csv.writer(fw)
        writer.writerows(rows)
    print(f"批量识别完成，结果存入 {out_csv}")

if __name__ == "__main__":
    batch_recognize("./dataset")