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

# --------------------------------------------------

# --------------------------------------------------

# --------------------------------------------------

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

if __name__ == "__main__":
    run_experiment_pipeline(parse_args())

