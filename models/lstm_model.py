"""
LSTM-based time-series model for NSE stock price prediction.
Architecture: Multi-layer LSTM → Attention → Fully-connected head
"""
import os
import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class AttentionLayer(nn.Module):
    """Scaled dot-product attention over LSTM output sequence."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        # lstm_out: (batch, seq_len, hidden)
        scores = self.attention(lstm_out)          # (batch, seq_len, 1)
        weights = torch.softmax(scores, dim=1)     # (batch, seq_len, 1)
        context = (weights * lstm_out).sum(dim=1)  # (batch, hidden)
        return context


class NSELSTMModel(nn.Module):
    """
    Multi-layer LSTM with attention for NSE stock prediction.
    Input features: OHLCV + technical indicators + sentiment score.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = AttentionLayer(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_size),
        )

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        lstm_out, _ = self.lstm(x, hidden)       # (batch, seq, hidden)
        context = self.attention(lstm_out)        # (batch, hidden)
        context = self.dropout(context)
        out = self.fc(context)                    # (batch, output_size)
        return out


class StockDataset(Dataset):
    """PyTorch Dataset for sliding-window sequences."""

    def __init__(self, features: np.ndarray, targets: np.ndarray, seq_len: int):
        self.X, self.y = self._make_sequences(features, targets, seq_len)

    @staticmethod
    def _make_sequences(
        features: np.ndarray, targets: np.ndarray, seq_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for i in range(len(features) - seq_len):
            xs.append(features[i : i + seq_len])
            ys.append(targets[i + seq_len])
        return torch.FloatTensor(np.array(xs)), torch.FloatTensor(np.array(ys))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class LSTMTrainer:
    """Handles training, validation, and persistence of NSELSTMModel."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        lr: float = 1e-3,
        device: Optional[str] = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = NSELSTMModel(input_size, hidden_size, num_layers, dropout).to(
            self.device
        )
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=5, factor=0.5
        )

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
    ) -> dict:
        history = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        best_state = None

        for epoch in range(1, epochs + 1):
            self.model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                self.optimizer.zero_grad()
                preds = self.model(X_batch).squeeze(-1)
                loss = self.criterion(preds, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                train_loss += loss.item()

            val_loss = self._evaluate(val_loader)
            train_loss /= len(train_loader)
            self.scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

        if best_state:
            self.model.load_state_dict(best_state)

        return history

    def _evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        total = 0.0
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                preds = self.model(X_batch).squeeze(-1)
                total += self.criterion(preds, y_batch).item()
        return total / len(loader)

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.model.eval()
        tensor = torch.FloatTensor(x).to(self.device)
        with torch.no_grad():
            out = self.model(tensor).squeeze(-1).cpu().numpy()
        return out

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "model_config": {
                    "input_size": self.model.lstm.input_size,
                    "hidden_size": self.model.hidden_size,
                    "num_layers": self.model.num_layers,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "LSTMTrainer":
        checkpoint = torch.load(path, map_location="cpu")
        cfg = checkpoint["model_config"]
        trainer = cls(
            input_size=cfg["input_size"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            device=device,
        )
        trainer.model.load_state_dict(checkpoint["model_state"])
        return trainer
