
from src.data.paths import CONFIGS
from pathlib import Path
import yaml
import torch

class TrainConfig():
    def __init__(self, lr: int, batch_size: int, context_length: int, total_tokens: int, num_embeddings: int):
        self.lr = lr
        self.batch_size = batch_size
        self.context_length = context_length
        self.total_tokens = total_tokens
        self.num_embeddings = num_embeddings

    @staticmethod
    def from_yaml(filename: Path) -> TrainConfig:
        with open(CONFIGS / filename) as file:
            cfg_dict = yaml.safe_load(file)
            train_cfg: TrainConfig = TrainConfig(
                lr=cfg_dict["lr"],
                batch_size=cfg_dict["batch_size"],
                context_length = cfg_dict["context_length"],
                total_tokens = int(cfg_dict["total_tokens"]),
                num_embeddings = int(cfg_dict["num_embeddings"]),
            )
        return train_cfg


class DataStreamer(torch.utils.data.IterableDataset):
    def __init__(self, dataset, context_length, tokenizer, group_size=64):
        self.dataset = dataset
        self.context_length = context_length
        self.tokenizer = tokenizer
        self.group_size = group_size

    def __iter__(self):
        buffer: list[int] = []
        texts: list[str] = []
        for example in self.dataset:
            texts.append(example["content"])
            if len(texts) > self.group_size:
                ids = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
                buffer.extend(i for doc_ids in ids for i in doc_ids)
                texts = []
                while len(buffer) >= self.context_length:
                    yield torch.tensor(buffer[:self.context_length])
                    buffer = buffer[self.context_length:]
