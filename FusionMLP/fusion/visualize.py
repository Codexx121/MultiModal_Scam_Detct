"""
Visualization utilities for FusionMLP embeddings.

Generates PCA and t-SNE projections for text, audio, and fusion embeddings.
Saves plots to the outputs directory.
"""

import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from fusion.config import cfg

logger = logging.getLogger(__name__)


def plot_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: str,
    method: str = "pca",
    perplexity: float = 30.0,
    random_state: int = 42,
) -> None:
    """
    Reduce embeddings to 2D and plot with class coloring.

    Args:
        embeddings: Array of shape (N, D).
        labels: Array of shape (N,) — 0=LEGITIMATE, 1=SCAM.
        title: Plot title.
        save_path: Path to save the PNG.
        method: 'pca' or 'tsne'.
        perplexity: t-SNE perplexity (ignored for PCA).
        random_state: Random seed.
    """
    n_samples = embeddings.shape[0]

    # Adjust perplexity if needed (must be < n_samples)
    if method == "tsne" and perplexity >= n_samples:
        perplexity = max(5.0, n_samples / 3.0)
        logger.info(f"  Adjusted perplexity to {perplexity:.1f} (n_samples={n_samples})")

    # Reduce to 2D
    if method == "pca":
        reducer = PCA(n_components=2, random_state=random_state)
        reduced = reducer.fit_transform(embeddings)
    elif method == "tsne":
        reducer = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=random_state,
            max_iter=1000,
        )
        reduced = reducer.fit_transform(embeddings)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = ["#2ecc71", "#e74c3c"]  # green=legitimate, red=scam
    class_names = ["LEGITIMATE", "SCAM"]

    for class_idx in [0, 1]:
        mask = labels == class_idx
        if mask.sum() == 0:
            continue
        ax.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            c=colors[class_idx],
            label=class_names[class_idx],
            alpha=0.6,
            s=10,
            edgecolors="none",
        )

    ax.set_title(f"{title} ({method.upper()})", fontsize=14, fontweight="bold")
    ax.set_xlabel(f"{method.upper()} Component 1")
    ax.set_ylabel(f"{method.upper()} Component 2")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved {save_path}")


def generate_all_visualizations(
    text_embeddings: np.ndarray,
    audio_embeddings: np.ndarray,
    fusion_embeddings: np.ndarray,
    labels: np.ndarray,
    output_dir: str = None,
) -> None:
    """
    Generate all PCA and t-SNE plots for the three embedding types.

    Args:
        text_embeddings:   (N, 384)
        audio_embeddings:  (N, 128)
        fusion_embeddings: (N, 512)
        labels:            (N,)  — 0=LEGITIMATE, 1=SCAM
        output_dir:        Directory to save PNGs (default: cfg.OUTPUTS_DIR).
    """
    if output_dir is None:
        output_dir = str(cfg.OUTPUTS_DIR)

    logger.info("Generating embedding visualizations...")

    # PCA
    plot_embeddings(
        text_embeddings, labels,
        "Text Embeddings", f"{output_dir}/pca_text.png", method="pca",
    )
    plot_embeddings(
        audio_embeddings, labels,
        "Audio Embeddings", f"{output_dir}/pca_audio.png", method="pca",
    )
    plot_embeddings(
        fusion_embeddings, labels,
        "Fusion Embeddings", f"{output_dir}/pca_fusion.png", method="pca",
    )

    # t-SNE
    plot_embeddings(
        text_embeddings, labels,
        "Text Embeddings", f"{output_dir}/tsne_text.png", method="tsne",
    )
    plot_embeddings(
        audio_embeddings, labels,
        "Audio Embeddings", f"{output_dir}/tsne_audio.png", method="tsne",
    )
    plot_embeddings(
        fusion_embeddings, labels,
        "Fusion Embeddings", f"{output_dir}/tsne_fusion.png", method="tsne",
    )

    logger.info("All visualizations complete.")
