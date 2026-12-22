from pathlib import Path
import os

HF_HUB_CACHE = str(Path("./.hf_cache").resolve())
os.environ["HF_HUB_CACHE"] = HF_HUB_CACHE
os.environ["HF_DATASETS_CACHE"] = HF_HUB_CACHE
OPENBMB_DATASET = "openbmb/Ultra-FineWeb"
CONFIGS = Path("./configs").resolve()
EMBEDDINGS = Path("./embeddings").resolve()

PLOTS = Path("./plots").resolve()
PLOTS_OLD = Path("./plots_old")
CACHED_EMBEDDINGS = Path("./cached_embeddings").resolve()
CACHED_EMBEDDINGS_OLD = Path("./cached_embeddings_old").resolve()
PCA_PLOTS = Path("./pca_plots").resolve()
PCA_PLOTS_OLD = Path("./pca_plots_old").resolve()

WORD_SIM_PLOTS = Path("./word_sim_plots").resolve()
WORD_SIM_PLOTS_OLD = Path("./word_sim_plots_old").resolve()

DIGIT_DIGIT = WORD_SIM_PLOTS / "digit_digit"
DIGIT_LETTER = WORD_SIM_PLOTS / "digit_letter"
LETTER_DIGIT = WORD_SIM_PLOTS / "letter_digit"
LETTER_LETTER = WORD_SIM_PLOTS / "letter_letter"

DIGIT_DIGIT_OLD = WORD_SIM_PLOTS_OLD / "digit_digit"
DIGIT_LETTER_OLD = WORD_SIM_PLOTS_OLD / "digit_letter"
LETTER_DIGIT_OLD = WORD_SIM_PLOTS_OLD / "letter_digit"
LETTER_LETTER_OLD = WORD_SIM_PLOTS_OLD / "letter_letter"