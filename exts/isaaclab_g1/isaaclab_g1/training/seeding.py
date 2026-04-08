from __future__ import annotations

import os
import random
from typing import Dict


def seed_everything(seed: int) -> Dict[str, int]:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
    return {"python": seed, "numpy": seed, "torch": seed, "physics": seed}
