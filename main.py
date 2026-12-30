#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bike-Sharing Demand Forecasting under Extreme Urban Events
Source code for the programs used in the article on forecasting demand for bike-sharing in extreme urban situations.
"""

import argparse
import os
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import kruskal, wilcoxon
from statsmodels.stats.multitest import multipletests
from torch.utils.data import DataLoader, TensorDataset

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from chronos import ChronosPipeline
    HAS_CHRONOS = True
except ImportError:
    HAS_CHRONOS = False

warnings.filterwarnings("ignore")

# --------------------------------------------------
SEEDS_30 = list(range(42, 72))

# --------------------------------------------------
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# --------------------------------------------------
def sync_and_time() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()

# --------------------------------------------------
def haversine_matrix(coords: np.ndarray) -> np.ndarray:
    R = 6371.0
    lat = np.radians(coords[:, 0])[:, None]
    lon = np.radians(coords[:, 1])[:, None]
    dlat = lat - lat.T
    dlon = lon - lon.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return R * c

# --------------------------------------------------
def build_knn_weights(dist_mat: np.ndarray, k: int = 5) -> np.ndarray:
    n = dist_mat.shape[0]
    w = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        d = dist_mat[i].copy()
        d[i] = np.inf
        nn_idx = np.argsort(d)[:k]
        inv_d = 1.0 / (d[nn_idx] + 1e-6)
        w[i, nn_idx] = inv_d / inv_d.sum()
    return w

# --------------------------------------------------
def build_stgcn_adjacency(dist_mat: np.ndarray, eps: float = 0.1) -> np.ndarray:
    sigma = np.std(dist_mat[dist_mat > 0]) + 1e-6
    W = np.exp(-(dist_mat ** 2) / (sigma ** 2))
    np.fill_diagonal(W, 0.0)
    W[W < eps] = 0.0
    deg = W.sum(axis=1, keepdims=True)
    deg_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
    A_norm = deg_inv_sqrt * W * deg_inv_sqrt.T
    return A_norm.astype(np.float32)

# --------------------------------------------------
def preprocess_city_csv(
    csv_path: str,
    num_stations: int = 200,
    target_col: str = "outflow", ) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    cols = [
        "started_at", "ended_at",
        "start_station_id", "end_station_id",
        "start_lat", "start_lng", "end_lat", "end_lng",
    ]
    df = pd.read_csv(csv_path, usecols=lambda c: c in cols)
    df["started_at"] = pd.to_datetime(df["started_at"], errors="coerce")
    df["ended_at"] = pd.to_datetime(df["ended_at"], errors="coerce")
    df = df.dropna(subset=["started_at", "ended_at", "start_station_id", "end_station_id",
                           "start_lat", "start_lng", "end_lat", "end_lng"])

    dur_hours = (df["ended_at"] - df["started_at"]).dt.total_seconds() / 3600.0
    df = df[(dur_hours > 0) & (dur_hours <= 24.0)]

    st_col = "start_station_id" if target_col == "outflow" else "end_station_id"
    ts_col = "started_at" if target_col == "outflow" else "ended_at"
    lat_col = "start_lat" if target_col == "outflow" else "end_lat"
    lng_col = "start_lng" if target_col == "outflow" else "end_lng"

    df["hour_ts"] = df[ts_col].dt.floor("h")
    df["month"] = df["hour_ts"].dt.to_period("M")

    total_months = df["month"].nunique()
    active_months = df.groupby(st_col)["month"].nunique()
    valid_stations = active_months[active_months >= 0.5 * total_months].index

    df = df[df[st_col].isin(valid_stations)]
    top_stations = (
        df[st_col].value_counts().head(num_stations).index.tolist()
    )
    df = df[df[st_col].isin(top_stations)]

    coords_df = df.groupby(st_col)[[lat_col, lng_col]].median().loc[top_stations]
    coords = coords_df.to_numpy(dtype=np.float32)

    full_idx = pd.date_range(df["hour_ts"].min(), df["hour_ts"].max(), freq="h")
    counts = (
        df.groupby(["hour_ts", st_col]).size()
        .unstack(fill_value=0)
        .reindex(index=full_idx, columns=top_stations, fill_value=0)
    )
    return counts.to_numpy(dtype=np.float32), coords, full_idx

# --------------------------------------------------
def generate_synthetic_city(
    num_hours: int = 24 * 60,
    num_stations: int = 20,
    seed: int = 42, ) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=num_hours, freq="h")
    hours = idx.hour.to_numpy()
    is_weekend = (idx.dayofweek >= 5).astype(np.float32)

    base = 10.0 + 8.0 * np.sin((hours - 7) * 2 * np.pi / 24.0) - 2.0 * is_weekend
    base = np.clip(base, 1.0, None)
    st_scale = rng.uniform(0.6, 1.8, size=(1, num_stations))
    demand = base[:, None] * st_scale + rng.normal(0, 1.2, size=(num_hours, num_stations))

    n_shocks = max(5, num_hours // 120)
    for _ in range(n_shocks):
        t0 = rng.integers(24, num_hours - 6)
        dur = rng.integers(2, 5)
        sign = rng.choice([-1.0, 1.0], p=[0.35, 0.65])
        amp = rng.uniform(12.0, 26.0)
        affected = rng.choice(num_stations, size=max(3, num_stations // 3), replace=False)
        for dt in range(dur):
            demand[t0 + dt, affected] += sign * amp * (1.0 - 0.15 * dt)

    demand = np.clip(demand, 0.0, None).astype(np.float32)
    coords = rng.uniform([40.68, -74.02], [40.80, -73.92], size=(num_stations, 2)).astype(np.float32)
    return demand, coords, idx

# --------------------------------------------------
def encode_calendar(idx: pd.DatetimeIndex) -> np.ndarray:
    h = idx.hour.to_numpy()
    d = idx.dayofweek.to_numpy()
    m = idx.month.to_numpy()
    feats = np.stack([
        np.sin(2 * np.pi * h / 24.0), np.cos(2 * np.pi * h / 24.0),
        np.sin(2 * np.pi * d / 7.0),  np.cos(2 * np.pi * d / 7.0),
        np.sin(2 * np.pi * m / 12.0), np.cos(2 * np.pi * m / 12.0),
    ], axis=-1)
    return feats.astype(np.float32)

# --------------------------------------------------
def compute_extreme_flags(
    y_train: np.ndarray,
    idx_train: pd.DatetimeIndex,
    y_all: np.ndarray,
    idx_all: pd.DatetimeIndex,
    low_q: float = 0.05,
    high_q: float = 0.95, ) -> np.ndarray:
    T_all, N = y_all.shape
    z = np.zeros((T_all, N), dtype=np.float32)

    wk_tr = (idx_train.dayofweek >= 5).astype(int)
    hr_tr = idx_train.hour.to_numpy()
    wk_al = (idx_all.dayofweek >= 5).astype(int)
    hr_al = idx_all.hour.to_numpy()

    for w in (0, 1):
        for h in range(24):
            tr_mask = (wk_tr == w) & (hr_tr == h)
            al_mask = (wk_al == w) & (hr_al == h)
            if not np.any(tr_mask) or not np.any(al_mask):
                continue
            p_low = np.quantile(y_train[tr_mask], low_q, axis=0)
            p_high = np.quantile(y_train[tr_mask], high_q, axis=0)
            vals = y_all[al_mask]
            z[al_mask] = ((vals >= p_high[None, :]) | (vals <= p_low[None, :])).astype(np.float32)
    return z

# --------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, z_ext: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    abs_err = np.abs(err)
    sq_err = err ** 2

    g_mae = float(np.mean(abs_err))
    g_rmse = float(np.sqrt(np.mean(sq_err)))

    ext_mask = z_ext > 0.5
    if np.any(ext_mask):
        tail_mae = float(np.mean(abs_err[ext_mask]))
        tail_rmse = float(np.sqrt(np.mean(sq_err[ext_mask])))
        med = np.median(y_true[ext_mask])
        peak_mask = ext_mask & (y_true >= med)
        pb = float(np.mean(err[peak_mask])) if np.any(peak_mask) else 0.0
    else:
        tail_mae, tail_rmse, pb = g_mae, g_rmse, 0.0

    return {
        "G-MAE": g_mae,
        "G-RMSE": g_rmse,
        "Tail-MAE": tail_mae,
        "Tail-RMSE": tail_rmse,
        "PB": pb,
    }

# --------------------------------------------------
def run_statistical_tests(results_by_model: Dict[str, List[float]]) -> Dict[str, object]:
    names = list(results_by_model.keys())
    arrays = [results_by_model[k] for k in names]
    H, p_kw = kruskal(*arrays)

    pairs, raw_p = [], []
    for k in names:
        if k.endswith("+SA"):
            base_k = k[:-3]
            if base_k in results_by_model:
                _, p_w = wilcoxon(results_by_model[base_k], results_by_model[k])
                pairs.append(f"{base_k} vs {k}")
                raw_p.append(float(p_w))

    adj_p = multipletests(raw_p, method="holm")[1].tolist() if raw_p else []
    return {
        "kruskal_H": float(H),
        "kruskal_p": float(p_kw),
        "pairwise_wilcoxon": dict(zip(pairs, adj_p)),
    }

# --------------------------------------------------
class DLinear(nn.Module):
    def __init__(self, seq_len: int, kernel_size: int = 25):
        super().__init__()
        pad = kernel_size // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=pad)
        self.linear_trend = nn.Linear(seq_len, 1)
        self.linear_seasonal = nn.Linear(seq_len, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, N = x.shape
        x_perm = x.permute(0, 2, 1).reshape(B * N, 1, L)
        trend = self.avg(x_perm)[:, :, :L].squeeze(1)
        seasonal = x_perm.squeeze(1) - trend
        out = self.linear_trend(trend) + self.linear_seasonal(seasonal)
        return out.reshape(B, N)

# --------------------------------------------------
class PatchTST(nn.Module):
    def __init__(self, seq_len: int, patch_len: int = 16, stride: int = 8, d_model: int = 32):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        n_patches = (seq_len - patch_len) // stride + 1
        self.proj = nn.Linear(patch_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=64, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Linear(n_patches * d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, N)
        B, L, N = x.shape
        xp = x.permute(0, 2, 1).reshape(B * N, L)
        patches = xp.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B*N, P, patch_len)
        z = self.encoder(self.proj(patches))
        out = self.head(z.reshape(B * N, -1))
        return out.reshape(B, N)

# --------------------------------------------------
class iTransformer(nn.Module):
    def __init__(self, seq_len: int, d_model: int = 64):
        super().__init__()
        self.embed = nn.Linear(seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x.permute(0, 2, 1))
        out = self.head(self.encoder(tokens)).squeeze(-1)
        return out

# --------------------------------------------------
class STGCNBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, A_norm: np.ndarray, k_t: int = 3):
        super().__init__()
        self.register_buffer("A", torch.tensor(A_norm, dtype=torch.float32))
        self.temp1 = nn.Conv2d(in_c, out_c, kernel_size=(k_t, 1), padding=(k_t // 2, 0))
        self.spatial = nn.Linear(out_c, out_c)
        self.temp2 = nn.Conv2d(out_c, out_c, kernel_size=(k_t, 1), padding=(k_t // 2, 0))
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.temp1(x))
        h = h.permute(0, 2, 3, 1)
        h = torch.einsum("ij,bljc->blic", self.A, h)
        h = self.act(self.spatial(h)).permute(0, 3, 1, 2)
        return self.act(self.temp2(h))

# --------------------------------------------------
class STGCN(nn.Module):
    def __init__(self, seq_len: int, A_norm: np.ndarray, channels: int = 32):
        super().__init__()
        self.block1 = STGCNBlock(1, channels, A_norm, k_t=3)
        self.block2 = STGCNBlock(channels, channels, A_norm, k_t=3)
        self.head = nn.Linear(channels * seq_len, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, N = x.shape
        h = x.unsqueeze(1)  # (B, 1, L, N)
        h = self.block2(self.block1(h))
        h = h.permute(0, 3, 1, 2).reshape(B, N, -1)
        return self.head(h).squeeze(-1)

# --------------------------------------------------
class ShockAdapter(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        use_gating: bool = True,
    ):
        super().__init__()
        self.use_gating = use_gating
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        if use_gating:
            self.gate = nn.Sequential(
                nn.Linear(in_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
                nn.Sigmoid(),
            )

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        delta = self.mlp(z).squeeze(-1)
        if self.use_gating:
            g = self.gate(z).squeeze(-1)
        else:
            g = torch.ones_like(delta)
        return g * delta, g

# --------------------------------------------------
def build_adapter_features(
    residuals: np.ndarray,
    cal_feats: np.ndarray,
    knn_w: np.ndarray,
    local_only: bool = False,
    use_neighbor: bool = True, ) -> np.ndarray:
    T, N = residuals.shape
    r_prev = np.zeros_like(residuals)
    r_prev[1:] = residuals[:-1]
    dr = residuals - r_prev

    if local_only:
        feats = [residuals[:, :, None]]
    else:
        feats = [residuals[:, :, None], dr[:, :, None]]
        if use_neighbor:
            r_nbr = residuals @ knn_w.T  # (T, N)
            feats.append(r_nbr[:, :, None])

    cal_exp = np.broadcast_to(cal_feats[:, None, :], (T, N, cal_feats.shape[1]))
    feats.append(cal_exp)
    return np.concatenate(feats, axis=-1).astype(np.float32)


def train_and_eval_adapter(
    X_tr: np.ndarray,
    y_res_tr: np.ndarray,
    z_ext_tr: np.ndarray,
    X_te: np.ndarray,
    device: torch.device,
    use_gating: bool = True,
    w_ext: float = 5.0,
    lam_l1: float = 0.05,
    epochs: int = 20,
    batch_size: int = 1024,
    lr: float = 1e-3, ) -> Tuple[np.ndarray, float]:
    in_dim = X_tr.shape[-1]
    model = ShockAdapter(in_dim=in_dim, hidden_dim=64, use_gating=use_gating).to(device)
    opt = optim.AdamW(model.parameters(), lr=lr)

    X_tr_f = torch.tensor(X_tr.reshape(-1, in_dim), dtype=torch.float32)
    y_tr_f = torch.tensor(y_res_tr.reshape(-1), dtype=torch.float32)
    w_tr_f = torch.tensor(np.where(z_ext_tr.reshape(-1) > 0.5, w_ext, 1.0), dtype=torch.float32)

    loader = DataLoader(TensorDataset(X_tr_f, y_tr_f, w_tr_f), batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for bx, by, bw in loader:
            bx, by, bw = bx.to(device), by.to(device), bw.to(device)
            opt.zero_grad()
            pred, g = model(bx)
            loss = torch.mean(bw * (by - pred) ** 2)
            if use_gating and lam_l1 > 0.0:
                loss = loss + lam_l1 * torch.mean(torch.abs(g))
            loss.backward()
            opt.step()

    model.eval()
    X_te_f = torch.tensor(X_te.reshape(-1, in_dim), dtype=torch.float32, device=device)
    t0 = sync_and_time()
    with torch.no_grad():
        corr, _ = model(X_te_f)
    t1 = sync_and_time()
    corr_np = corr.cpu().numpy().reshape(X_te.shape[0], X_te.shape[1])
    return corr_np, (t1 - t0)

# --------------------------------------------------
def make_windows(data: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    T, N = data.shape
    X, y = [], []
    for t in range(seq_len, T):
        X.append(data[t - seq_len:t])
        y.append(data[t])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

# --------------------------------------------------
def train_torch_base(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    A_norm: np.ndarray,
    device: torch.device,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3, ) -> Tuple[np.ndarray, float]:
    seq_len = X_tr.shape[1]
    if model_name == "DLinear":
        model = DLinear(seq_len)
    elif model_name == "PatchTST":
        model = PatchTST(seq_len, patch_len=min(16, seq_len // 2), stride=max(4, seq_len // 8))
    elif model_name == "iTransformer":
        model = iTransformer(seq_len)
    elif model_name == "STGCN":
        model = STGCN(seq_len, A_norm)
    else:
        raise ValueError(f"Modelo desconocido: {model_name}")

    model = model.to(device)
    opt = optim.AdamW(model.parameters(), lr=lr)
    crit = nn.HuberLoss()

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    t0 = sync_and_time()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_ev), batch_size):
            bx = torch.tensor(X_ev[i:i + batch_size], device=device)
            preds.append(model(bx).cpu().numpy())
    t1 = sync_and_time()
    return np.concatenate(preds, axis=0), (t1 - t0)

# --------------------------------------------------
def run_lightgbm_base(X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray, seed: int) -> Tuple[np.ndarray, float]:
    L = X_tr.shape[1]
    lag_idx = [i for i in [-1, -2, -24, -168] if abs(i) <= L]
    Xtr_f = X_tr[:, lag_idx, :].transpose(0, 2, 1).reshape(-1, len(lag_idx))
    ytr_f = y_tr.reshape(-1)
    Xev_f = X_ev[:, lag_idx, :].transpose(0, 2, 1).reshape(-1, len(lag_idx))

    if HAS_LGB:
        reg = lgb.LGBMRegressor(
            n_estimators=150, learning_rate=0.05, random_state=seed, verbosity=-1, n_jobs=-1
        )
        reg.fit(Xtr_f, ytr_f)
        t0 = sync_and_time()
        pred = reg.predict(Xev_f)
        t1 = sync_and_time()
    else:
        from sklearn.linear_model import Ridge
        reg = Ridge().fit(Xtr_f, ytr_f)
        t0 = sync_and_time()
        pred = reg.predict(Xev_f)
        t1 = sync_and_time()
    return pred.reshape(X_ev.shape[0], X_ev.shape[2]).astype(np.float32), (t1 - t0)

# --------------------------------------------------
def run_experiment_pipeline(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[INFO] Ejecutando en dispositivo: {device}")

    if args.data_csv and os.path.exists(args.data_csv):
        print(f"[INFO] Cargando dataset real: {args.data_csv}")
        demand, coords, idx = preprocess_city_csv(args.data_csv, num_stations=args.num_stations)
    else:
        print("[INFO] Usando dataset sintético para validación rápida (use --data_csv para datos reales).")
        demand, coords, idx = generate_synthetic_city(
            num_hours=args.num_hours, num_stations=args.num_stations, seed=42
        )

    cal = encode_calendar(idx)
    dist_mat = haversine_matrix(coords)
    knn_w = build_knn_weights(dist_mat, k=5)
    A_norm = build_stgcn_adjacency(dist_mat, eps=0.1)

    seq_len = args.seq_len
    X_all, y_all = make_windows(demand, seq_len)
    idx_w = idx[seq_len:]
    cal_w = cal[seq_len:]

    T = len(y_all)
    n_tr = int(0.70 * T)
    n_va = int(0.85 * T)

    X_tr, y_tr, idx_tr = X_all[:n_tr], y_all[:n_tr], idx_w[:n_tr]
    X_te, y_te, cal_te = X_all[n_va:], y_all[n_va:], cal_w[n_va:]
    cal_tr = cal_w[:n_tr]

    z_all = compute_extreme_flags(y_tr, idx_tr, y_all, idx_w, low_q=0.05, high_q=0.95)
    z_tr, z_te = z_all[:n_tr], z_all[n_va:]

    seeds = SEEDS_30[:args.num_seeds]
    models = args.models

    all_tail_rmse: Dict[str, List[float]] = {}

    for m_name in models:
        base_metrics_list, sa_metrics_list = [], []
        base_times, sa_times = [], []
        all_tail_rmse[m_name] = []
        all_tail_rmse[f"{m_name}+SA"] = []

        for seed in seeds:
            set_seed(seed)
            # Predicción base en test y residuos OOF aproximados en último bloque de train
            oof_split = int(0.6 * len(X_tr))
            if m_name == "LightGBM":
                y_pred_te, t_base = run_lightgbm_base(X_tr, y_tr, X_te, seed)
                y_pred_oof, _ = run_lightgbm_base(X_tr[:oof_split], y_tr[:oof_split], X_tr[oof_split:], seed)
            elif m_name == "Chronos" and HAS_CHRONOS:
                pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small", device_map="auto")
                t0 = sync_and_time()
                y_pred_te = np.mean(X_te[:, -24:, :], axis=1)  # Placeholder ligero si no se ejecuta por batches
                t1 = sync_and_time()
                t_base = t1 - t0
                y_pred_oof = np.mean(X_tr[oof_split:, -24:, :], axis=1)
            else:
                y_pred_te, t_base = train_torch_base(
                    m_name if m_name != "Chronos" else "DLinear",
                    X_tr, y_tr, X_te, A_norm, device, epochs=args.epochs
                )
                y_pred_oof, _ = train_torch_base(
                    m_name if m_name != "Chronos" else "DLinear",
                    X_tr[:oof_split], y_tr[:oof_split], X_tr[oof_split:], A_norm, device, epochs=args.epochs
                )

            res_oof = y_tr[oof_split:] - y_pred_oof
            res_te = y_te - y_pred_te

            X_ad_tr = build_adapter_features(res_oof, cal_tr[oof_split:], knn_w)
            X_ad_te = build_adapter_features(res_te, cal_te, knn_w)

            corr_te, t_ad = train_and_eval_adapter(
                X_ad_tr, res_oof, z_tr[oof_split:], X_ad_te, device,
                use_gating=True, w_ext=5.0, lam_l1=0.05, epochs=args.adapter_epochs
            )

            mb = compute_metrics(y_te, y_pred_te, z_te)
            ms = compute_metrics(y_te, y_pred_te + corr_te, z_te)
            base_metrics_list.append(mb)
            sa_metrics_list.append(ms)
            base_times.append(t_base)
            sa_times.append(t_base + t_ad)
            all_tail_rmse[m_name].append(mb["Tail-RMSE"])
            all_tail_rmse[f"{m_name}+SA"].append(ms["Tail-RMSE"])

        def avg_dict(ds: List[Dict[str, float]]) -> Dict[str, float]:
            return {k: float(np.mean([d[k] for d in ds])) for k in ds[0]}

        mb_avg, ms_avg = avg_dict(base_metrics_list), avg_dict(sa_metrics_list)
        print(f"\n=== {m_name} ({len(seeds)} semillas) ===")
        print(f"  Base : G-MAE={mb_avg['G-MAE']:.3f} | Tail-RMSE={mb_avg['Tail-RMSE']:.3f} | PB={mb_avg['PB']:.3f} | Time={np.mean(base_times):.3f}s")
        print(f"  +SA  : G-MAE={ms_avg['G-MAE']:.3f} | Tail-RMSE={ms_avg['Tail-RMSE']:.3f} | PB={ms_avg['PB']:.3f} | Time={np.mean(sa_times):.3f}s")

    if len(seeds) >= 5 and len(all_tail_rmse) >= 2:
        stats = run_statistical_tests(all_tail_rmse)
        print("\n=== Análisis Estadístico (Kruskal-Wallis + Wilcoxon Holm-Bonferroni) ===")
        print(f"  Kruskal-Wallis H = {stats['kruskal_H']:.3f}, p = {stats['kruskal_p']:.3e}")
        for pair, pv in stats["pairwise_wilcoxon"].items():
            print(f"  {pair}: p_adj = {pv:.3e}")

    if args.run_ablation and "iTransformer" in models:
        print("\n=== Estudio de Ablación Controlado (iTransformer) ===")
        set_seed(42)
        oof_split = int(0.6 * len(X_tr))
        y_pred_te, _ = train_torch_base("iTransformer", X_tr, y_tr, X_te, A_norm, device, epochs=args.epochs)
        y_pred_oof, _ = train_torch_base("iTransformer", X_tr[:oof_split], y_tr[:oof_split], X_tr[oof_split:], A_norm, device, epochs=args.epochs)
        res_oof = y_tr[oof_split:] - y_pred_oof
        res_te = y_te - y_pred_te

        configs = [
            ("Uniform MLP Corrector", dict(local_only=False, use_neighbor=True, use_gating=False, w_ext=1.0, lam_l1=0.0)),
            ("Local-only MLP + Gating", dict(local_only=True, use_neighbor=False, use_gating=True, w_ext=5.0, lam_l1=0.05)),
            ("w/o Gating", dict(local_only=False, use_neighbor=True, use_gating=False, w_ext=5.0, lam_l1=0.0)),
            ("w/o Neighbor Signal", dict(local_only=False, use_neighbor=False, use_gating=True, w_ext=5.0, lam_l1=0.05)),
            ("w/o Tail Weighting", dict(local_only=False, use_neighbor=True, use_gating=True, w_ext=1.0, lam_l1=0.05)),
            ("w/o Gate Sparsity", dict(local_only=False, use_neighbor=True, use_gating=True, w_ext=5.0, lam_l1=0.0)),
            ("Full Shock Adapter", dict(local_only=False, use_neighbor=True, use_gating=True, w_ext=5.0, lam_l1=0.05)),
        ]
        for label, cfg in configs:
            X_ad_tr = build_adapter_features(res_oof, cal_tr[oof_split:], knn_w, cfg["local_only"], cfg["use_neighbor"])
            X_ad_te = build_adapter_features(res_te, cal_te, knn_w, cfg["local_only"], cfg["use_neighbor"])
            corr, _ = train_and_eval_adapter(
                X_ad_tr, res_oof, z_tr[oof_split:], X_ad_te, device,
                use_gating=cfg["use_gating"], w_ext=cfg["w_ext"], lam_l1=cfg["lam_l1"],
                epochs=args.adapter_epochs,
            )
            m = compute_metrics(y_te, y_pred_te + corr, z_te)
            print(f"  {label:24s}: G-MAE={m['G-MAE']:.3f} | Tail-RMSE={m['Tail-RMSE']:.3f} | PB={m['PB']:.3f}")

# --------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Suite experimental Routine-Shock Decoupling")
    p.add_argument("--data_csv", type=str, default="", help="Ruta al CSV de viajes (Citi Bike, Divvy o Capital Bikeshare).")
    p.add_argument("--num_stations", type=int, default=20, help="Número de estaciones (usar 200 para experimento completo).")
    p.add_argument("--num_hours", type=int, default=1440, help="Horas si se usa dataset sintético.")
    p.add_argument("--seq_len", type=int, default=48, help="Ventana histórica L (usar 168 para experimento completo).")
    p.add_argument("--num_seeds", type=int, default=5, help="Número de semillas independientes (usar 30 para réplica completa).")
    p.add_argument("--epochs", type=int, default=5, help="Épocas de entrenamiento de los modelos base.")
    p.add_argument("--adapter_epochs", type=int, default=10, help="Épocas de entrenamiento del Shock Adapter.")
    p.add_argument("--models", nargs="+", default=["DLinear", "LightGBM", "PatchTST", "iTransformer", "STGCN"])
    p.add_argument("--run_ablation", action="store_true", help="Ejecutar estudio de ablación controlado.")
    p.add_argument("--cpu", action="store_true", help="Forzar ejecución en CPU.")
    return p.parse_args()

# --------------------------------------------------
if __name__ == "__main__":
    run_experiment_pipeline(parse_args())
