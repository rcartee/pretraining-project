from src.data.paths import (
    PCA_PLOTS, 
    PLOTS_OLD, 
    LETTER_LETTER, 
    LETTER_DIGIT, 
    DIGIT_DIGIT, 
    DIGIT_LETTER,
    LETTER_LETTER_OLD,
    LETTER_DIGIT_OLD,
    DIGIT_DIGIT_OLD,
    DIGIT_LETTER_OLD)

from PIL import Image
from pathlib import Path

def to_gif(original: Path, new: Path, name: str, is_color=False):
    index = 2 if is_color else 3
    files = sorted(original.glob("*.png"), key=lambda filename: int(filename.stem.split("-")[index]))
    frames = [Image.open(file).convert("RGB") for file in files]

    frames[0].save(
        new / (name + ".gif"),
        save_all=True,
        append_images=frames[1:],
        duration=200,
        loop=0
    )

for name, original in [
    ("letter-letter", LETTER_LETTER_OLD),
    ("letter-digit", LETTER_DIGIT_OLD),
    ("digit-letter", DIGIT_LETTER_OLD),
    ("digit-digit", DIGIT_DIGIT_OLD), 
    ("colors", PCA_PLOTS),
]:
    if name == "colors":
        to_gif(original, PLOTS_OLD, name, is_color=True)
    to_gif(original, PLOTS_OLD, name)