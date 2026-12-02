
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


def low_dimensional_representation(
    data_ori: np.ndarray,
    data_gen: np.ndarray,
    technique: str,
    random_state: int = 42
) -> tuple:
    """
    Transform original and generated time-series data into
    a two-dimensional representation using PCA or t-SNE.
    """

    data_ori = np.asarray(data_ori)
    data_gen = np.asarray(data_gen)

    if data_ori.ndim != 3 or data_gen.ndim != 3:
        raise ValueError(
            "Expected 3D arrays: (samples, sequence_length, features)."
        )

    if data_ori.shape[1:] != data_gen.shape[1:]:
        raise ValueError(
            "Original and generated data must have matching "
            "sequence length and feature dimensions."
        )

    sample_no = min(1000, len(data_ori), len(data_gen))

    if sample_no < 2:
        raise ValueError("At least two samples are required.")

    rng = np.random.default_rng(seed=random_state)
    idx = rng.permutation(len(data_ori))[:sample_no]

    # Use the same sample indices for original and generated data.
    data_ori = data_ori[idx]
    data_gen = data_gen[idx]

    # Preserve the original TimeGAN representation method.
    prep_data = np.mean(data_ori, axis=2)
    prep_data_hat = np.mean(data_gen, axis=2)

    if technique == "pca":

        pca = PCA(n_components=2, random_state=random_state)
        pca.fit(prep_data)

        return (
            pca.transform(prep_data),
            pca.transform(prep_data_hat)
        )

    elif technique == "tsne":

        prep_data_final = np.concatenate(
            (prep_data, prep_data_hat),
            axis=0
        )

        perplexity = min(40, len(prep_data_final) - 1)

        tsne = TSNE(
            n_components=2,
            verbose=1,
            perplexity=perplexity,
            max_iter=300,
            random_state=random_state,
            init="pca",
            learning_rate="auto"
        )

        tsne_result = tsne.fit_transform(prep_data_final)

        return (
            tsne_result[:sample_no],
            tsne_result[sample_no:]
        )

    else:
        raise ValueError(
            f"Unknown technique: {technique}. Use 'pca' or 'tsne'."
        )


def plot_distribution_estimate(
    lowdim_data_ori: np.ndarray,
    lowdim_data_gen: np.ndarray,
    technique: str,
    output_dir: str = "results"
) -> None:
    """
    Visualize and save the distribution estimate.
    Each experiment can use its own output directory.
    """

    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots()

    ax.add_line(
        mpl.lines.Line2D(
            lowdim_data_ori[:, 0],
            lowdim_data_ori[:, 1],
            ls="",
            marker="o",
            markersize=3,
            c="red",
            alpha=0.2,
            rasterized=True,
            label="Original"
        )
    )

    ax.add_line(
        mpl.lines.Line2D(
            lowdim_data_gen[:, 0],
            lowdim_data_gen[:, 1],
            ls="",
            marker="o",
            markersize=3,
            c="blue",
            alpha=0.2,
            rasterized=True,
            label="Generated"
        )
    )

    ax.autoscale_view()
    ax.set_xlabel(f"x-{technique}")
    ax.set_ylabel(f"y-{technique}")
    ax.legend()

    output_path = os.path.join(
        output_dir,
        f"{technique}.png"
    )

    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Saved {technique.upper()} plot to: {output_path}")

    plt.close(fig)
