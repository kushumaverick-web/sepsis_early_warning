"""PyTorch LSTM and GRU sequence models with temporal attention for ICU vital-sign windows."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from config import DEFAULT_SEED, SEQ_LEN


class TemporalAttentionPool(nn.Module):
    """Learnable additive attention over the causal time-window hidden states."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h_seq: torch.Tensor) -> torch.Tensor:
        # h_seq: (B, T, H)
        weights = torch.softmax(self.proj(h_seq), dim=1)  # (B, T, 1)
        return torch.sum(weights * h_seq, dim=1)          # (B, H)


class SepsisSequenceNet(nn.Module):
    """Causal LSTM or GRU backbone with input LayerNorm + temporal attention head."""

    def __init__(
        self,
        input_dim: int,
        rnn_type: Literal["lstm", "gru"] = "lstm",
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        rnn_cls = nn.LSTM if self.rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = TemporalAttentionPool(hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h_in = self.input_proj(x)
        h_seq, _ = self.rnn(h_in)
        h_last = h_seq[:, -1, :]
        h_attn = self.attn(h_seq)
        combined = torch.cat([h_last, h_attn], dim=-1)
        return self.head(combined).squeeze(-1)


def _build_window_index_table(
    n_hours: int,
    slices: Sequence[Tuple[int, int]],
    seq_len: int,
) -> torch.Tensor:
    """Build `(n_hours, seq_len)` int32 indices into a zero-prepended `(n_hours + 1, F)` tensor."""
    k_offsets = np.arange(-(seq_len - 1), 1, dtype=np.int32)[None, :]
    chunks: List[np.ndarray] = []
    for s, e in slices:
        length = e - s
        t_vec = np.arange(length, dtype=np.int32)[:, None]
        local = t_vec + k_offsets
        idx = np.where(local >= 0, local + s + 1, 0).astype(np.int32)
        chunks.append(idx)
    return torch.from_numpy(np.vstack(chunks))


class RNNSepsisModel:
    """High-level wrapper for training, evaluating, saving, and loading LSTM or GRU models."""

    def __init__(
        self,
        rnn_type: Literal["lstm", "gru"] = "lstm",
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-3,
        batch_size: int = 256,
        max_epochs: int = 22,
        patience: int = 5,
        device: str = "auto",
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.rnn_type = rnn_type.lower()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed

        if device in ("cuda", "cpu"):
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_dim: Optional[int] = None
        self.net: Optional[SepsisSequenceNet] = None
        self.history: List[Dict[str, float]] = []

    def _set_seed(self) -> None:
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        np.random.seed(self.seed)

    def _init_net_and_optim(self, input_dim: int, y_train: np.ndarray) -> Tuple[nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau]:
        self.input_dim = input_dim
        self.net = SepsisSequenceNet(
            input_dim=self.input_dim,
            rnn_type=self.rnn_type,  # type: ignore[arg-type]
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        n_pos = max(1, int(np.sum(y_train == 1)))
        n_neg = max(1, int(np.sum(y_train == 0)))
        pos_weight = torch.tensor([float(np.sqrt(n_neg / n_pos))], dtype=torch.float32, device=self.device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
        return criterion, optimizer, scheduler

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "RNNSepsisModel":
        self._set_seed()
        criterion, optimizer, scheduler = self._init_net_and_optim(int(X_train.shape[-1]), y_train)
        assert self.net is not None

        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        train_ds = TensorDataset(
            torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32)),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=use_amp,
        )

        best_val_auprc = -1.0
        best_state = None
        epochs_no_improve = 0
        self.history = []

        for epoch in range(1, self.max_epochs + 1):
            self.net.train()
            running_loss = 0.0
            n_batches = 0
            for bx, by in train_loader:
                bx = bx.to(self.device, non_blocking=use_amp)
                by = by.to(self.device, non_blocking=use_amp)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = self.net(bx)
                    loss = criterion(logits, by)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.5)
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item())
                n_batches += 1

            val_probs = self.predict_proba(X_val)
            val_auprc = float(average_precision_score(y_val, val_probs)) if np.any(y_val == 1) else 0.0
            scheduler.step(val_auprc)

            self.history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": running_loss / max(1, n_batches),
                    "val_auprc": val_auprc,
                }
            )

            if val_auprc > best_val_auprc + 1e-4:
                best_val_auprc = val_auprc
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def fit_compact(
        self,
        X_hourly_train: np.ndarray,
        slices_train: Sequence[Tuple[int, int]],
        y_train: np.ndarray,
        X_hourly_val: np.ndarray,
        slices_val: Sequence[Tuple[int, int]],
        y_val: np.ndarray,
        seq_len: int = SEQ_LEN,
    ) -> "RNNSepsisModel":
        """Train directly from compact `(total_hours, F)` arrays using on-the-fly causal window indexing."""
        self._set_seed()
        n_train, input_dim = X_hourly_train.shape
        criterion, optimizer, scheduler = self._init_net_and_optim(int(input_dim), y_train)
        assert self.net is not None

        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        X_pad_tr = torch.zeros((n_train + 1, input_dim), dtype=torch.float32)
        X_pad_tr[1:] = torch.from_numpy(np.ascontiguousarray(X_hourly_train, dtype=np.float32))
        idx_tr = _build_window_index_table(n_train, slices_train, seq_len)
        y_tr_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32))

        # Keep compact tables directly on GPU if under 1.5 GB VRAM
        total_bytes = (X_pad_tr.numel() + y_tr_t.numel()) * 4 + idx_tr.numel() * 4
        on_gpu = use_amp and total_bytes < int(1.5 * 1024**3)
        if on_gpu:
            X_pad_tr = X_pad_tr.to(self.device)
            idx_tr = idx_tr.to(self.device, dtype=torch.long)
            y_tr_t = y_tr_t.to(self.device)

        best_val_auprc = -1.0
        best_state = None
        epochs_no_improve = 0
        self.history = []

        for epoch in range(1, self.max_epochs + 1):
            self.net.train()
            running_loss = 0.0
            n_batches = 0
            perm = torch.randperm(n_train, device=self.device if on_gpu else torch.device("cpu"))

            for start in range(0, n_train, self.batch_size):
                b_ids = perm[start : start + self.batch_size]
                if on_gpu:
                    bx = X_pad_tr[idx_tr[b_ids]]
                    by = y_tr_t[b_ids]
                else:
                    b_idx = idx_tr[b_ids].long()
                    bx = X_pad_tr[b_idx].to(self.device, non_blocking=use_amp)
                    by = y_tr_t[b_ids].to(self.device, non_blocking=use_amp)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = self.net(bx)
                    loss = criterion(logits, by)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.5)
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item())
                n_batches += 1

            val_probs = self.predict_proba_compact(X_hourly_val, slices_val, seq_len=seq_len)
            val_auprc = float(average_precision_score(y_val, val_probs)) if np.any(y_val == 1) else 0.0
            scheduler.step(val_auprc)

            self.history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": running_loss / max(1, n_batches),
                    "val_auprc": val_auprc,
                }
            )

            if val_auprc > best_val_auprc + 1e-4:
                best_val_auprc = val_auprc
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict_proba(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Predict hourly sepsis probabilities for `(N, seq_len, input_dim)` tensors."""
        assert self.net is not None, "RNNSepsisModel must be trained before inference."
        self.net.eval()
        use_amp = self.device.type == "cuda"
        probs_list: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(X[start : start + batch_size], dtype=np.float32)).to(self.device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = self.net(batch)
                probs = torch.sigmoid(logits).float().cpu().numpy()
                probs_list.append(probs)
        return np.concatenate(probs_list, axis=0).astype(np.float32)

    def predict_proba_compact(
        self,
        X_hourly: np.ndarray,
        slices: Sequence[Tuple[int, int]],
        seq_len: int = SEQ_LEN,
        batch_size: int = 2048,
    ) -> np.ndarray:
        """Predict hourly sepsis probabilities from compact `(total_hours, input_dim)` arrays."""
        assert self.net is not None, "RNNSepsisModel must be trained before inference."
        self.net.eval()
        n_hours, input_dim = X_hourly.shape
        use_amp = self.device.type == "cuda"

        X_pad = torch.zeros((n_hours + 1, input_dim), dtype=torch.float32)
        X_pad[1:] = torch.from_numpy(np.ascontiguousarray(X_hourly, dtype=np.float32))
        idx_table = _build_window_index_table(n_hours, slices, seq_len)

        probs_list: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, n_hours, batch_size):
                b_idx = idx_table[start : start + batch_size].long()
                bx = X_pad[b_idx].to(self.device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = self.net(bx)
                probs = torch.sigmoid(logits).float().cpu().numpy()
                probs_list.append(probs)
        return np.concatenate(probs_list, axis=0).astype(np.float32)

    def save(self, path: Path) -> None:
        assert self.net is not None and self.input_dim is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "rnn_type": self.rnn_type,
                "input_dim": self.input_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "state_dict": self.net.state_dict(),
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "RNNSepsisModel":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        inst = cls(
            rnn_type=ckpt["rnn_type"],
            hidden_dim=ckpt["hidden_dim"],
            num_layers=ckpt["num_layers"],
            dropout=ckpt["dropout"],
        )
        inst.input_dim = ckpt["input_dim"]
        inst.net = SepsisSequenceNet(
            input_dim=inst.input_dim,
            rnn_type=inst.rnn_type,  # type: ignore[arg-type]
            hidden_dim=inst.hidden_dim,
            num_layers=inst.num_layers,
            dropout=inst.dropout,
        ).to(inst.device)
        inst.net.load_state_dict(ckpt["state_dict"])
        inst.net.eval()
        inst.history = ckpt.get("history", [])
        return inst
