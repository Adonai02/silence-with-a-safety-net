"""Project-wide paths, constants, seeds and palette."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_VTAC = RAW / "vtac"
RAW_CINC = RAW / "cinc2015"
PROC = DATA / "processed"
# ALARMTRIAGE_RESULTS redirects every output (e.g. results/variants/<name>) for side-by-side variants;
# the main pipeline never sets it.
RESULTS = Path(os.environ.get("ALARMTRIAGE_RESULTS", ROOT / "results")).resolve()
IS_VARIANT = RESULTS != (ROOT / "results").resolve()
METRICS = RESULTS / "metrics"
FIG_PDF = RESULTS / "figures" / "pdf"
FIG_PNG = RESULTS / "figures" / "png"
EXAMPLES = RESULTS / "examples"
MODELS = RESULTS / "models"
VISION = RESULTS / "vision_llm"

for _d in (RAW_VTAC, RAW_CINC, PROC, METRICS, FIG_PDF, FIG_PNG, EXAMPLES, MODELS, VISION):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- sources
VTAC_URL = "https://physionet.org/files/vtac/1.1/"
CINC_URL = "https://physionet.org/files/challenge-2015/1.0.0/training/"

# ---------------------------------------------------------------- signal constants
FS = 250                      # Hz, both datasets
ONSET = 75_000                # alarm onset sample (VTaC: 5 min pre-alarm; CinC 's' records end here)
WIN = 2_500                   # 10 s model input
WIN_AUG = 2_750               # 11 s, training random-crop source
STORY_PRE = 20 * FS           # story plot: -20 s ...
STORY_POST = 10 * FS          # ... +10 s
CHANNELS = ("ecg1", "ecg2", "abp", "ppg")
ECG_PREF = ("II", "I", "III", "V", "AVR", "AVL", "AVF", "MCL")
ABP_NAMES = ("ABP", "ART")
PPG_NAMES = ("PLETH", "PPG")

# ---------------------------------------------------------------- experiment constants
SEEDS = (0, 1, 2, 3, 4)
ALPHAS = (0.10, 0.05, 0.02, 0.01)
DELTA = 0.05
POS_WEIGHT = 3.54             # value fixed by plan/code/PLAN.md §6. NOTE: it is NOT the class ratio
                              # (#false/#true in train = 2,897/1,163 = 2.49); 3.54 ~= sqrt(2.5 x 5), between
                              # the class ratio and the Challenge Score's 5x cost of a missed VT. It shifts
                              # logits by log(3.54); train.fit_temperature fits a bias to undo that.

# ---------------------------------------------------------------- palette (plan/README.md §6.4)
COL_SOUND = "#C0392B"
COL_DEFER = "#F39C12"
COL_QUIET = "#2E86C1"
COL_TRUE = "#7B241C"
COL_FALSE = "#7F8C8D"
COL_PUBLISHED = "#BDC3C7"
COL_ECG = "black"
COL_ABP = "#8B0000"
COL_PPG = "#00695C"
COL_SALIENCY = "#FF8C00"
DECISION_COLORS = {"SOUND": COL_SOUND, "DEFER": COL_DEFER, "QUIET": COL_QUIET}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def device():
    import torch

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
