from pathlib import Path
import os

HF_HUB_CACHE = str(Path("./.hf_cache").resolve())
os.environ["HF_HUB_CACHE"] = HF_HUB_CACHE
os.environ["HF_DATASETS_CACHE"] = HF_HUB_CACHE
OPENBMB_DATASET = "openbmb/Ultra-FineWeb"
CONFIGS = Path("./configs").resolve()
EMBEDDINGS = Path("./embeddings").resolve()
PLOTS = Path("./plots").resolve()
CACHED_EMBEDDINGS = Path("./cached_embeddings").resolve()
PCA_PLOTS = Path("./pca_plots").resolve()