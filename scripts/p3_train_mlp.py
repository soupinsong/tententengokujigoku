
# Step 3: train the classifier on windows from p2.
#
# Usage:
#   python scripts/p3_train_mlp.py --tag default --model mlp --exp-id E0
# Normally called through scripts/run_experiments.py.

from pathlib import Path
import sys
import json
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C
from utils.pose_features import augment_window, flip_permutation

DATA_DIR = C.DATASET_DIR
MODEL_DIR = C.MODEL_DIR
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = C.BATCH_SIZE        # 16 (professor)
EPOCHS = C.EPOCHS                # 30 (professor)
LEARNING_RATE = C.LEARNING_RATE  # 0.001 (professor)


# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    # [MOD] input_size is now T * P * C (e.g. 30 * 25 * 3 = 2250 for the upper body)
    # and num_classes defaults to 4. Layers are unchanged. No softmax at the end:
    # nn.CrossEntropyLoss already applies log-softmax.
    def __init__(self, input_size=30 * 99, num_classes=4):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ActionLSTM(nn.Module):
    # [MOD] New: minimal LSTM for experiment E2 (MLP vs LSTM). Reads the window
    # frame by frame (B, T, F) and classifies from the last hidden state.
    def __init__(self, n_features=99, hidden_size=64, num_layers=1, num_classes=4):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])


class ActionCNN1D(nn.Module):
    # [MOD] New: small 1D CNN for experiment E8 (my exam answer was "1D CNN").
    # The convolution runs along the TIME axis of the window: (B, T, F) -> (B, F, T),
    # two Conv1d layers (kernel 3), global average pooling over time, linear head.
    def __init__(self, n_features=99, channels=64, num_classes=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.head = nn.Linear(channels, num_classes)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))        # (B, channels, T)
        return self.head(h.mean(dim=2))


def build_model(model_type, seq_length, n_features, num_classes=len(C.CLASSES)):
    if model_type == "mlp":
        return ActionMLP(input_size=seq_length * n_features, num_classes=num_classes)
    if model_type == "lstm":
        return ActionLSTM(n_features=n_features, num_classes=num_classes)
    if model_type == "cnn":
        return ActionCNN1D(n_features=n_features, num_classes=num_classes)
    raise ValueError(model_type)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def set_seed(seed):
    # [MOD] fix every random source (reproducible runs)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class AugmentedWindows(Dataset):
    # [MOD] New: on-the-fly augmentation for the train split only
    # (flip with left/right swap, jitter, rotation +-10 deg, scale 0.9-1.1).
    def __init__(self, X, y, info, seed, flip=True, crop=True):
        self.X, self.y = X, y
        self.P, self.Cc = info["n_points"], info["n_coords"]
        self.normalized = info["normalize"]
        self.perm = flip_permutation(info["point_ids"], C.LR_PAIRS)
        self.rng = np.random.default_rng(seed)
        self.flip = flip
        # [MOD] webcam-crop augmentation needs the reliability channel and both shoulders
        self.has_mask = bool(info.get("mask", False))
        ids = info["point_ids"]
        self.shoulders = (ids.index(11), ids.index(12)) if 11 in ids and 12 in ids else None
        self.crop_p = C.AUG_CROP_P if crop else 0.0

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        T = self.X.shape[1]
        w = self.X[i].reshape(T, self.P, self.Cc)
        w = augment_window(w, self.rng, self.perm, self.normalized,
                           flip_p=C.AUG_FLIP_P, jitter_std=C.AUG_JITTER_STD,
                           rot_deg=C.AUG_ROT_DEG, scale_range=C.AUG_SCALE, do_flip=self.flip,
                           has_mask=self.has_mask, shoulder_idx=self.shoulders, crop_p=self.crop_p,
                           crop_bottom=C.AUG_CROP_BOTTOM, crop_top=C.AUG_CROP_TOP,
                           crop_side=C.AUG_CROP_SIDE)
        return torch.from_numpy(w.reshape(T, -1)), torch.tensor(self.y[i], dtype=torch.long)


def load_split(data_dir, split):
    return np.load(data_dir / f"X_{split}.npy"), np.load(data_dir / f"y_{split}.npy")


def train(tag="default", model_type="mlp", exp_id="E0", augment=True, flip=True, crop=True,
          epochs=EPOCHS, lr=LEARNING_RATE, batch_size=BATCH_SIZE, seed=C.SEED,
          patience=C.EARLY_STOP_PATIENCE, verbose=True, idle_hands_hidden=False):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print("Device:", device)

    data_dir = DATA_DIR / tag
    with open(data_dir / "dataset_info.json", "r", encoding="utf-8") as f:
        info = json.load(f)

    # Load dataset
    X_train, y_train = load_split(data_dir, "train")
    if idle_hands_hidden and info.get("mask", False):
        # [MOD] E11: copies of the IDLE windows with the wrists and hand points (15-22) marked as
        # out of the frame, like hands resting on a DJ controller below the webcam view.
        pids = list(info["point_ids"])
        hide = [pids.index(i) for i in range(15, 23) if i in pids]
        Xi = X_train[y_train == C.IDLE_ID].reshape(-1, X_train.shape[1], len(pids), info["n_coords"]).copy()
        Xi[:, :, hide, :] = 0.0                      # coords 0 and reliability flag 0
        X_train = np.concatenate([X_train, Xi.reshape(len(Xi), X_train.shape[1], -1)])
        y_train = np.concatenate([y_train, np.full(len(Xi), C.IDLE_ID, y_train.dtype)])
        if verbose:
            print(f"Added {len(Xi)} IDLE windows with hidden hands")
    X_val, y_val = load_split(data_dir, "val")
    seq_length, n_features = X_train.shape[1], X_train.shape[2]

    # [MOD] class balance: print counts, use weighted CE if they differ a lot
    counts = np.bincount(y_train, minlength=len(C.CLASSES))
    print("Train windows per class:", dict(zip(C.CLASSES, counts.tolist())))
    present = counts[counts > 0]
    use_weight = bool(len(present) > 0 and present.max() / present.min() > C.CLASS_WEIGHT_RATIO)
    weight = None
    if use_weight:
        w = np.where(counts > 0, counts.sum() / (len(C.CLASSES) * np.maximum(counts, 1)), 0.0)
        weight = torch.tensor(w, dtype=torch.float32, device=device)
        print("Using class weights:", np.round(w, 3).tolist())

    if augment:
        train_dataset = AugmentedWindows(X_train, y_train, info, seed, flip=flip, crop=crop)
    else:
        train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                      torch.tensor(y_train, dtype=torch.long))
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Create model
    model = build_model(model_type, seq_length, n_features).to(device)   # [MOD] mlp | lstm, 4 classes
    n_params = count_params(model)
    print(f"Model: {model_type}  params={n_params}")

    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc, best_val_loss, best_epoch, wait = -1.0, float("inf"), 0, 0
    ckpt_path = MODEL_DIR / f"{exp_id}_{model_type}.pth"
    history = []

    for epoch in range(epochs):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= max(len(val_dataset), 1)
        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / max(len(val_dataset), 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})

        if verbose:
            print(
                f"Epoch {epoch + 1:02d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.3f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.3f}"
            )

        # [MOD] best = highest val acc (ties -> lower val loss); early stopping on val
        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc, best_val_loss, best_epoch, wait = val_acc, val_loss, epoch + 1, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch + 1} (best epoch {best_epoch})")
                break

    model_cfg = {"exp_id": exp_id, "model_type": model_type, "seq_length": seq_length,
                 "n_features": n_features, "dataset_tag": tag, "dataset_info": info,
                 "n_params": n_params, "best_epoch": best_epoch, "class_weight": use_weight,
                 "classes": C.CLASSES}
    with open(MODEL_DIR / f"{exp_id}_{model_type}.json", "w", encoding="utf-8") as f:
        json.dump(model_cfg, f, indent=2)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f} (epoch {best_epoch})")
    return {"ckpt": ckpt_path, "history": history, "n_params": n_params,
            "best_epoch": best_epoch, "epochs_run": len(history), "class_weight": use_weight}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="default")
    ap.add_argument("--model", default="mlp", choices=["mlp", "lstm"])
    ap.add_argument("--exp-id", default="E0")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    a = ap.parse_args()
    train(a.tag, a.model, a.exp_id, not a.no_augment, not a.no_flip, not a.no_crop,
          a.epochs, a.lr, a.batch)


if __name__ == "__main__":
    main()
