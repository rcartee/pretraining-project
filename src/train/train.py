
from src.data.paths import CONFIGS, EMBEDDINGS
from src.model.transformer import Transformer, TransformerDescriptor
from src.data.stream_data import LOADED_DATASET
from src.train.train_cfg import TrainConfig, DataStreamer
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import torch.nn.functional as torch_func
import yaml
import torch
from pathlib import Path
import math
from tqdm import tqdm
import matplotlib.pyplot as plt
from transformers import get_cosine_schedule_with_warmup

import os
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

if torch.cuda.is_available():
    device = "cuda" 
else:
    raise RuntimeError("no cuda")

with open(CONFIGS / "model.yaml") as model_cfg_file:
    model_cfg = yaml.safe_load(model_cfg_file)
    tokenizer_name = model_cfg["tokenizer"]

train_cfg_file = Path(CONFIGS / "train.yaml")
train_cfg: TrainConfig = TrainConfig.from_yaml(train_cfg_file)

tok_per_step = train_cfg.batch_size * train_cfg.context_length
num_iter: int = (train_cfg.total_tokens//tok_per_step)

tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.model_max_length = math.inf
model_descriptor: TransformerDescriptor = TransformerDescriptor(
    depth = model_cfg["depth"],
    d_embed = model_cfg["d_embed"],
    d_hidden = model_cfg["d_hidden"],
    attn_heads = model_cfg["attn_heads"],
    vocab_size = tokenizer.vocab_size
)

model: Transformer = Transformer(model_descriptor, tokenizer.vocab_size, train_cfg.context_length).to(device)
print(f"num params: {model_descriptor.num_params()}")
print(f"compiling...")
compiled_model = torch.compile(model)
optimizer = torch.optim.AdamW(compiled_model.parameters(), lr=train_cfg.lr, weight_decay=0.01) # type: ignore
num_warmup = int(0.02 * num_iter)
scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=num_warmup,
    num_training_steps=num_iter,
)


def tokenize(example):
    return tokenizer(
        [ex["content"] for ex in example],  
        truncation=True, 
        max_length=train_cfg.context_length,
        padding="max_length", 
        return_tensors = "pt"
    )

streamer: DataStreamer = DataStreamer(LOADED_DATASET, train_cfg.context_length, tokenizer)

loader = DataLoader(
    streamer, 
    batch_size=train_cfg.batch_size,
    drop_last=True,
    pin_memory=True
)


speed = 0.0
loss_curve = []
steps = []
iter = 0
num_saved = 0
pbar = tqdm(total=train_cfg.total_tokens, unit_scale=True, unit="tokens")
for batch in loader: 
    if (iter / num_iter) >= (num_saved) / train_cfg.num_embeddings:
        torch.save(compiled_model.embedding.state_dict(), EMBEDDINGS / f"embedding-{num_saved}.pt") #type: ignore
        num_saved += 1
    iter += 1
    batch = batch.to(device, non_blocking=True)
    outputs = compiled_model(batch)
    answers = batch

    shifted_logits = outputs[:, :-1, :]
    shifted_answers = answers[:, 1:]
    loss = torch_func.cross_entropy(
        shifted_logits.reshape(-1, outputs.shape[-1]),
        shifted_answers.reshape(-1)
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(compiled_model.parameters(), 1.0) #type: ignore
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step()

    pbar.update(tok_per_step)
    pbar.set_postfix(loss=f"{loss.item():.2f}")
    if iter % 10 == 0:
        loss_curve.append(loss.item())
        steps.append(pbar.n)

    if pbar.n > pbar.total:
        break
pbar.close()

plt.plot(steps, loss_curve, linestyle='-')
plt.xlabel("Tokens Processed")
plt.ylabel("Loss")
plt.title("Training Progress")
plt.show()

