"""Small cross-feature neural ranker with a normalized-gain Poisson objective.

Uses cached features, not transformer fine-tuning. Run in .venv-semantic.
"""

import copy

import numpy as np
import torch
from torch import nn

from avito_rank import config as C
from avito_rank.models import pctr_prior


class CrossNetwork(nn.Module):
    def __init__(self, numeric_count, category_sizes, depth):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size, 8, padding_idx=0) for size in category_sizes]
        )
        dimension = numeric_count + 8 * len(category_sizes)
        self.cross = nn.ModuleList([nn.Linear(dimension, dimension) for _ in range(2)])
        layers = []
        width = dimension
        for output in [128, 64, 32][:depth]:
            layers += [nn.Linear(width, output), nn.ReLU(), nn.Dropout(0.1)]
            width = output
        self.deep = nn.Sequential(*layers)
        self.output = nn.Linear(dimension + width, 1)
        for layer in self.cross:
            nn.init.normal_(layer.weight, std=0.005)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, numeric, categorical):
        embedded = [
            embedding(categorical[:, i]) for i, embedding in enumerate(self.embeddings)
        ]
        initial = torch.cat([numeric, *embedded], dim=1)
        crossed = initial
        for layer in self.cross:
            crossed = initial * layer(crossed) + crossed
        return (
            self.output(torch.cat([crossed, self.deep(initial)], dim=1))
            .flatten()
            .float()
            .clamp(-8, 8)
        )


class FeatureRanker:
    def __init__(
        self,
        steps=500,
        depth=2,
        learning_rate=0.001,
        weight_decay=0.01,
        seed=42,
        gpu=True,
    ):
        if not 1 <= depth <= 3:
            raise ValueError("neural hidden depth must be 1-3")
        self.steps = steps
        self.depth = depth
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed
        self.gpu = gpu
        self.device = "cuda" if gpu and torch.cuda.is_available() else "cpu"
        self.checkpoints = {}

    def _encode(self, frame, fit=False):
        numeric = frame[self.numeric].to_numpy(dtype=np.float32, copy=True)
        numeric[~np.isfinite(numeric)] = np.nan
        if fit:
            valid = np.isfinite(numeric).any(axis=0)
            self.lower = np.zeros(numeric.shape[1], dtype=np.float32)
            self.upper = np.zeros(numeric.shape[1], dtype=np.float32)
            self.lower[valid], self.upper[valid] = np.nanquantile(
                numeric[:, valid], [0.005, 0.995], axis=0
            )
        np.clip(numeric, self.lower, self.upper, out=numeric)
        if fit:
            self.mean = np.zeros(numeric.shape[1], dtype=np.float32)
            self.std = np.ones(numeric.shape[1], dtype=np.float32)
            self.mean[valid] = np.nanmean(numeric[:, valid], axis=0)
            self.std[valid] = np.nanstd(numeric[:, valid], axis=0).clip(1e-6)
        numeric -= self.mean
        numeric /= self.std
        np.nan_to_num(numeric, copy=False, nan=0, posinf=6, neginf=-6)
        np.clip(numeric, -6, 6, out=numeric)
        codes = []
        for column in self.categorical:
            values = frame[column].astype(str)
            if fit:
                self.maps[column] = {
                    value: i + 1 for i, value in enumerate(values.unique())
                }
            codes.append(
                values.map(self.maps[column]).fillna(0).to_numpy(dtype=np.int64)
            )
        categorical = (
            np.column_stack(codes)
            if codes
            else np.empty((len(frame), 0), dtype=np.int64)
        )
        return numeric, categorical

    def fit(self, frame, target, categorical):
        torch.set_num_threads(C.THREADS)
        torch.manual_seed(self.seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self.categorical = list(categorical)
        self.numeric = [c for c in frame if c not in self.categorical]
        self.maps = {}
        numeric, codes = self._encode(frame, fit=True)
        self.network_config = (
            len(self.numeric),
            [len(self.maps[c]) + 1 for c in self.categorical],
            self.depth,
        )
        self.network = CrossNetwork(*self.network_config).to(self.device)
        x = torch.from_numpy(numeric).to(self.device)
        cat = torch.from_numpy(codes).to(self.device)
        y = torch.as_tensor(np.asarray(target, dtype=np.float32), device=self.device)
        offset = torch.as_tensor(np.log(pctr_prior(frame)), device=self.device)
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        limits = {min(self.steps, n) for n in [25, 50, 100, 250, 500, 800, self.steps]}
        # One update sees the entire permitted training fold. Bound activation memory.
        batch_size = 32768
        for step in range(1, self.steps + 1):
            self.network.train()
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for start in range(0, len(frame), batch_size):
                end = min(start + batch_size, len(frame))
                with torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=use_amp
                ):
                    margin = (
                        self.network(x[start:end], cat[start:end]) + offset[start:end]
                    )
                    loss = (margin.exp() - y[start:end] * margin).sum() / len(frame)
                scaler.scale(loss).backward()
                total += float(loss.detach())
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            if step in limits:
                self.checkpoints[step] = {
                    k: v.detach().cpu().clone()
                    for k, v in self.network.state_dict().items()
                }
            if step == 1 or step % 100 == 0:
                print(
                    f"Feature NN step {step}/{self.steps}, loss {total:.6f}", flush=True
                )
        self.network.eval()
        return self

    def predict(self, frame, limit=None):
        if limit is not None:
            self.network.load_state_dict(self.checkpoints[limit])
        self.network.eval()
        numeric, codes = self._encode(frame)
        offset = np.log(pctr_prior(frame))
        results = []
        with torch.inference_mode():
            for start in range(0, len(frame), 8192):
                x = torch.from_numpy(numeric[start : start + 8192]).to(self.device)
                cat = torch.from_numpy(codes[start : start + 8192]).to(self.device)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=self.device == "cuda",
                ):
                    score = self.network(x, cat)
                results.append(
                    score.float().cpu().numpy() + offset[start : start + 8192]
                )
        return np.concatenate(results)

    def __getstate__(self):
        state = copy.copy(self.__dict__)
        state["network_state"] = {
            k: v.detach().cpu() for k, v in self.network.state_dict().items()
        }
        del state["network"]
        return state

    def __setstate__(self, state):
        weights = state.pop("network_state")
        self.__dict__.update(state)
        self.device = "cuda" if self.gpu and torch.cuda.is_available() else "cpu"
        self.network = CrossNetwork(*self.network_config).to(self.device)
        self.network.load_state_dict(weights)
        self.network.eval()
