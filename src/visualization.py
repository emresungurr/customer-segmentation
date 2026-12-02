"""Save and display figures produced by the analysis pipeline."""

from pathlib import Path
import re
import matplotlib.pyplot as plt


def save_figures(output_dir="charts"):
    """Save all open Matplotlib figures and return their paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for index, number in enumerate(plt.get_fignums(), start=1):
        figure = plt.figure(number)
        title = next((ax.get_title() for ax in figure.axes if ax.get_title()), "figure")
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
        path = output_dir / f"{index:02d}_{slug}.png"
        figure.savefig(path, dpi=150, bbox_inches="tight")
        saved_paths.append(path)

    print(f"Saved {len(saved_paths)} figures to {output_dir}")
    return saved_paths
