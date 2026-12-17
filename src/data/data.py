import os
from pathlib import Path
from src.data.paths import HF_HUB_CACHE, OPENBMB_DATASET
os.environ["HF_HUB_CACHE"] = HF_HUB_CACHE
os.environ["HF_DATASETS_CACHE"] = HF_HUB_CACHE
from huggingface_hub import list_repo_files
from datasets import load_dataset


files = list_repo_files(
    OPENBMB_DATASET,
    repo_type="dataset"
)
selected_files = []
for file in files[0:21]:
    if "en" in file and file.endswith(".parquet"):
        selected_files.append(file)
        load_dataset(OPENBMB_DATASET, data_files=file)
        