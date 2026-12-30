import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import data, metrics, models, text as textmod
from src.runlog import RunLog

ROOT = Path.cwd()
DERIVED = ROOT / "dataset" / "derived"
DERIVED.mkdir(parents=True, exist_ok=True)
SEED = 42
K = 10
CHUNK = 2000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device={DEVICE}  torch={torch.__version__}")
