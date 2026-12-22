from src.data.paths import (
    CONFIGS, 
    EMBEDDINGS, 
    PLOTS, 
    CACHED_EMBEDDINGS, 
    CACHED_EMBEDDINGS_OLD,
    PCA_PLOTS, 
    DIGIT_DIGIT, 
    DIGIT_LETTER, 
    LETTER_DIGIT, 
    LETTER_LETTER,
    DIGIT_DIGIT_OLD,
    DIGIT_LETTER_OLD,
    LETTER_DIGIT_OLD,
    LETTER_LETTER_OLD,
    PLOTS,
    PLOTS_OLD,
    )
from src.visualizations.embed_tokens import (
    american, 
    british, 
    word_pairs, 
    number_matchings, 
    string_tokens, 
    numerical_tokens, 
    colors
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import torch
from typing import Optional
import numpy as np

def similarity(embedding: torch.Tensor, first: int, second: int) -> float:
    average_direction: torch.Tensor = embedding.mean(dim=0, keepdim=True)
    first_adjusted: torch.Tensor = embedding[first] - average_direction
    second_adjusted: torch.Tensor = embedding[second] - average_direction
    return torch.nn.functional.cosine_similarity(first_adjusted.T, second_adjusted.T, dim=0).item()

def similarity_over_time(
    pairs: list[tuple[str, str]], 
    first_items: dict[str, int], 
    second_items: dict[str, int], 
):
    num_files = sum(1 for _ in CACHED_EMBEDDINGS.glob("*.pt"))
    similarities: dict[tuple[str, str], list[float]] = {}
    x: list[float] = list(range(num_files))
    x = [i * 100/num_files for i in x]


    for tup in pairs:
        similarities[tup] = []

    for embed in sorted(CACHED_EMBEDDINGS.glob("*.pt"), key=lambda filename: int(filename.stem.split("-")[1])):
        embedding = torch.load(embed, map_location="cpu")["weight"]
        for first, second in pairs: 
            first_id: Optional[int] = first_items.get(first)
            second_id: Optional[int] = second_items.get(second)

            assert first_id is not None
            assert second_id is not None

            sim: float = similarity(embedding, first_id, second_id)
            similarities[(first, second)].append(sim)

    return x, similarities

def plot_similarity(
    pairs: list[tuple[str, str]],
    first_items: dict[str, int],
    second_items: dict[str, int],
    name: str,
    filename: str
):
    cmap = plt.colormaps["rainbow"]
    colors = cmap(np.linspace(0, 0.9, len(pairs)))
    x, similarities = similarity_over_time(pairs, first_items, second_items)

    fig, axes = plt.subplots(nrows=1, ncols=1)

    legend: list[str] = []
    for index, (tuple, series) in enumerate(similarities.items()):
        first = tuple[0]
        second = tuple[1]
        axes.plot(x, series, color=colors[index])
        legend.append((f"{first}-{second}"))

    axes.set_xlabel("Training Progress")
    axes.set_ylabel("Mean-Adjusted Similarity")
    axes.set_title(name)
    axes.legend(legend, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.savefig(
        Path(PLOTS / filename),
        dpi=300,
        bbox_inches="tight"
    )
    
def plot_sim_in_group(
    id: int,
    group: dict[str, int],
    name: str,
    filename: str,
    save_path: Path,
    minlim: float = -0.25,
    maxlim: float = 1.25,
):   
    for index, file in enumerate(CACHED_EMBEDDINGS_OLD.glob("*.pt")):

        fig, axes = plt.subplots(nrows=1, ncols=1)
        plot_vals: list[tuple[str, float]] = []
        embedding = torch.load(file, map_location="cpu")["weight"]

        for second_item, second_id in group.items():
            sim: float = similarity(embedding, id, second_id)
            plot_vals.append((second_item, sim))

        labels: list[str] = [i[0] for i in plot_vals]
        sims: list[float] = [i[1] for i in plot_vals]
        axes.plot(labels, sims)
        axes.set_ylabel("similarity")
        axes.set_title(name + f", Training Progress = {index}")
        axes.set_ylim(minlim, maxlim)
        fig.savefig(
            Path(save_path / (filename + f"-{index}")),
            dpi=300,
            bbox_inches="tight"
        )

def fit_pca(input: np.ndarray):
    mean = input.mean(axis=0)
    centered = input - mean
    _, S, Vt = np.linalg.svd(centered, full_matrices=False)
    return {
        "mean": mean,
        "components": Vt[:2],
    }

def transform_pca(input: np.ndarray, basis: dict) -> np.ndarray:
    return (input - basis["mean"]) @ basis["components"].T

def PCA_snapshot(
    items: dict[str, int],
    name: str,
    filename: str,
):
    cmap = plt.colormaps["rainbow"]
    colors = cmap(np.linspace(0, 0.9, len(items)))

    pca_out: Optional[dict] = None
    for file in CACHED_EMBEDDINGS_OLD.glob("*-100.pt"):
        embedding: torch.Tensor = torch.load(file, map_location="cpu")["weight"]
        pca_out = fit_pca(embedding.numpy())
    assert pca_out is not None
    

    for index, file in enumerate(CACHED_EMBEDDINGS_OLD.glob("*.pt")):
        embedding: torch.Tensor = torch.load(file, map_location="cpu")["weight"]

        fig, axes = plt.subplots(nrows=1, ncols=1)

        for item, id in items.items():
            embed: np.ndarray = embedding[id].numpy()
            pca_embed: np.ndarray = transform_pca(embed, pca_out)
            if item != "white":
                axes.scatter(pca_embed[0], pca_embed[1], color=item, s=80, label=item)
            else:
                axes.scatter(pca_embed[0], pca_embed[1], color=item, s=80, label=item, edgecolors="black")

        axes.legend(loc="upper right", bbox_to_anchor=(1.02, 1))
        axes.set_xlabel("Principal Component 1")
        axes.set_ylabel("Principal Component 2")
        axes.set_title(f"{name}, Training Progress = {index}")
        axes.set_xlim(-1.5, 0)
        axes.set_ylim(-0.25, 0.75)
        fig.savefig(
            Path(PCA_PLOTS / (filename + f"-{index}")),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

# plot_similarity(word_pairs, american, british, "American-British Word Pairs", "american-british")
# plot_similarity(number_matchings, numerical_tokens, string_tokens, "Number-Letter Word Pairs", "number-letter")

# number: str = "5"
# letter: str = "five"
# number_id: Optional[int] = numerical_tokens.get(number)
# letter_id: Optional[int] = string_tokens.get(letter)
# assert number_id is not None
# assert letter_id is not None

# plot_sim_in_group(number_id, numerical_tokens, "Similarity between \"5\" and Digit-Numbers, 7M Params", filename="7m-digit-digit", save_path=DIGIT_DIGIT_OLD)
# plot_sim_in_group(number_id, string_tokens, "Similarity between \"5\" and Letter-Numbers, 7M Params", filename="7m-digit-letter", save_path=DIGIT_LETTER_OLD)
# plot_sim_in_group(letter_id, numerical_tokens, "Similarity between \"five\" and Digit-Numbers, 7M Params", filename="7m-letter-digit", save_path=LETTER_DIGIT_OLD)
# plot_sim_in_group(letter_id, string_tokens, "Similarity between \"five\" and Letter-Numbers, 7M Params", filename="7m-letter-letter", save_path=LETTER_LETTER_OLD)
PCA_snapshot(colors, "2-D Color PCA, 7M Params", "colors-pca")