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
