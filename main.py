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

# Semillas fijas según el protocolo experimental (30 ejecuciones independientes)
SEEDS_30 = list(range(42, 72))

