from src.data.paths import PCA_PLOTS, PLOTS

from PIL import Image
from pathlib import Path

files = sorted(PCA_PLOTS.glob("*.png"), key=lambda filename: int(filename.stem.split("-")[2]))
frames = [Image.open(file).convert("RGB") for file in files]

frames[0].save(
    PLOTS / "colors.gif",
    save_all=True,
    append_images=frames[1:],
    duration=200,
    loop=0
)