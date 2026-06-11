import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from utils.preprocess import N_MFCC, SAMPLES
from utils.visualize import plot_loss_acc, plot_confusion_matrix
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 30
LR = 1e-4

# 数据集封装
class VoiceDataset(Dataset):
    def __init__(self, feats, labels):
        self.feats = feats
        self.labels = labels
    def __len__(self):
        return len(self.feats)
    def __getitem__(self, idx):
        x = torch.FloatTensor(self.feats[idx]).unsqueeze(0)
        y = torch.LongTensor([self.labels[idx]])
        return x, y.squeeze()

# CNN+LSTM混合模型
class CNNLSTM(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, (3,3), padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2,2)),
            nn.Conv2d(32,64,(3,3),padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2,2)),
            nn.Dropout(0.25)
        )
        # LSTM输入维度自适应
        self.lstm_in_dim = 64 * (N_MFCC//4)
        self.lstm = nn.LSTM(input_size=self.lstm_in_dim, hidden_size=128, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        b, c, h, w = x.shape
        cnn_out = self.cnn(x)
        # 变换维度适配LSTM
        cnn_out = cnn_out.permute(0,3,1,2)
        b2, t, c2, h2 = cnn_out.shape
        lstm_in = cnn_out.reshape(b2, t, -1)
        lstm_out, _ = self.lstm(lstm_in)
        last_out = lstm_out[:, -1, :]
        out = self.drop(last_out)
        logits = self.fc(out)
        return logits

def main():
    # 加载特征
    feats = np.load("./features/feats.npy")
    labels_raw = np.load("./features/labels.npy")
    # 标签编码
    le = LabelEncoder()
    labels = le.fit_transform(labels_raw)
    class_names = le.classes_
    # 划分训练验证集
    X_train, X_val, y_train, y_val = train_test_split(feats, labels, test_size=0.2, random_state=42)
    train_ds = VoiceDataset(X_train, y_train)
    val_ds = VoiceDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = CNNLSTM(num_classes=6).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=LR)

    train_loss_list, val_loss_list = [], []
    train_acc_list, val_acc_list = [], []
    best_acc = 0

    for epoch in range(EPOCHS):
        # 训练
        model.train()
        total_train_loss = 0
        correct_train = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_train_loss += loss.item()
            correct_train += (torch.argmax(pred, dim=1) == y).sum().item()
        avg_train_loss = total_train_loss / len(train_loader)
        train_acc = correct_train / len(train_ds)

        # 验证
        model.eval()
        total_val_loss = 0
        correct_val = 0
        all_preds, all_trues = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = loss_fn(pred, y)
                total_val_loss += loss.item()
                pred_cls = torch.argmax(pred, dim=1)
                correct_val += (pred_cls == y).sum().item()
                all_preds.extend(pred_cls.cpu().numpy())
                all_trues.extend(y.cpu().numpy())
        avg_val_loss = total_val_loss / len(val_loader)
        val_acc = correct_val / len(val_ds)

        train_loss_list.append(avg_train_loss)
        val_loss_list.append(avg_val_loss)
        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)

        print(f"Epoch {epoch+1:02d} | Train Loss:{avg_train_loss:.4f} Acc:{train_acc:.4f} | Val Loss:{avg_val_loss:.4f} Acc:{val_acc:.4f}")

        # 保存最优模型
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs("./model", exist_ok=True)
            torch.save({
                "model_state": model.state_dict(),
                "le": le,
                "best_acc": best_acc
            }, "./model/best_model.pth")

    # 绘制曲线与混淆矩阵
    plot_loss_acc(train_loss_list, val_loss_list, train_acc_list, val_acc_list)
    plot_confusion_matrix(all_trues, all_preds, class_names)
    print(f"训练结束，最优验证准确率：{best_acc:.4f}")

if __name__ == "__main__":
    main()