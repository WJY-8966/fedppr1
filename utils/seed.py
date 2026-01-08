import numpy as np
import torch


# ------------------------------
# 0) seed
# ------------------------------
def seed_torch(seed=2020):
    import random, os

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False










