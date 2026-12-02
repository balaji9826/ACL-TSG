
import argparse
import csv
import json
import os
import random
from datetime import datetime

import numpy as np
import torch

from data_loading import load_dataset
from timegan import TimeGAN

from metrics.discriminative_metrics import discriminative_score_metrics
from metrics.predictive_metrics import predictive_score_metrics

from metrics.visualization_metrics import (
    low_dimensional_representation,
    plot_distribution_estimate
)

from utils import chronological_preprocessing


# ============================================================
# 1. DEVICE SELECTION
# ============================================================

def get_device() -> str:
    """Select the best available PyTorch device."""

    if torch.cuda.is_available():
        return "cuda"

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return "mps"

    return "cpu"


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed: int) -> None:
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f"Random seed: {seed}")


# ============================================================
# 3. DIRECTORY AND FILE UTILITIES
# ============================================================

def create_experiment_directory(
    results_dir: str,
    experiment_name: str,
    seed: int
) -> str:
    """Create a unique directory for each experiment."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    folder_name = (
        f"{experiment_name}_seed{seed}_{timestamp}"
    )

    output_dir = os.path.join(results_dir, folder_name)

    os.makedirs(output_dir, exist_ok=False)

    print(f"\nExperiment directory: {output_dir}")

    return output_dir


def save_json(data, output_path: str) -> None:
    """Save information as formatted JSON."""

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)

    print(f"Saved: {output_path}")


def save_array(data: np.ndarray, output_path: str) -> None:
    """Save NumPy arrays."""

    np.save(output_path, data)

    print(f"Saved: {output_path}")


def save_training_history(model, output_path: str) -> None:
    """Save TimeGAN training history as CSV."""

    history = getattr(model, "history", {})
    losses = getattr(model, "losses", [])

    embedding = history.get("embedding", [])
    supervised = history.get("supervised", [])
    joint = history.get("joint", [])

    max_epochs = max(
        len(embedding),
        len(supervised),
        len(joint),
        len(losses)
    )

    columns = [
        "epoch",
        "embedding_loss",
        "supervised_loss",
        "generator_loss",
        "embedder_loss",
        "discriminator_loss"
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for index in range(max_epochs):

            row = {
                "epoch": index + 1,
                "embedding_loss": "",
                "supervised_loss": "",
                "generator_loss": "",
                "embedder_loss": "",
                "discriminator_loss": ""
            }

            if index < len(embedding):
                row["embedding_loss"] = float(embedding[index])

            if index < len(supervised):
                row["supervised_loss"] = float(supervised[index])

            if index < len(joint):
                joint_item = joint[index]

                if isinstance(joint_item, dict):
                    row["generator_loss"] = joint_item.get(
                        "generator", ""
                    )
                    row["embedder_loss"] = joint_item.get(
                        "embedder", ""
                    )
                    row["discriminator_loss"] = joint_item.get(
                        "discriminator", ""
                    )

                elif isinstance(joint_item, (list, tuple, np.ndarray)):
                    if len(joint_item) >= 3:
                        row["generator_loss"] = float(joint_item[0])
                        row["embedder_loss"] = float(joint_item[1])
                        row["discriminator_loss"] = float(joint_item[2])

            elif index < len(losses):
                loss_item = losses[index]

                if len(loss_item) >= 3:
                    row["generator_loss"] = float(loss_item[0])
                    row["embedder_loss"] = float(loss_item[1])
                    row["discriminator_loss"] = float(loss_item[2])

            writer.writerow(row)

    print(f"Saved training history: {output_path}")


# ============================================================
# 4. METRIC EVALUATION
# ============================================================

def evaluate_metrics(
    data_train: np.ndarray,
    data_gen: np.ndarray,
    device: str,
    metric_iteration: int
) -> dict:
    """
    Evaluate discriminative and predictive scores.

    These calls preserve the existing TimeGAN metric protocol.
    """

    if metric_iteration <= 0:
        print("\nMetric evaluation skipped.")

        return {}

    discriminative_scores = []
    predictive_scores = []

    print("\nStarting metric evaluation...")

    for iteration in range(metric_iteration):

        print(
            f"\nMetric iteration "
            f"{iteration + 1}/{metric_iteration}"
        )

        discriminative_score = discriminative_score_metrics(
            data_train,
            data_gen,
            device
        )

        predictive_score = predictive_score_metrics(
            data_train,
            data_gen,
            device
        )

        discriminative_scores.append(
            float(discriminative_score)
        )

        predictive_scores.append(
            float(predictive_score)
        )

    results = {
        "discriminative_scores": discriminative_scores,
        "predictive_scores": predictive_scores,
        "discriminative_mean": float(
            np.mean(discriminative_scores)
        ),
        "discriminative_std": float(
            np.std(discriminative_scores)
        ),
        "predictive_mean": float(
            np.mean(predictive_scores)
        ),
        "predictive_std": float(
            np.std(predictive_scores)
        ),
        "metric_iterations": metric_iteration
    }

    print("\nMetric results:")
    print(
        f"Discriminative score: "
        f"{results['discriminative_mean']:.6f} "
        f"+/- {results['discriminative_std']:.6f}"
    )
    print(
        f"Predictive score: "
        f"{results['predictive_mean']:.6f} "
        f"+/- {results['predictive_std']:.6f}"
    )

    return results


# ============================================================
# 5. MAIN EXPERIMENT
# ============================================================

def main(args: argparse.Namespace) -> None:

    # Set random seeds.
    set_seed(args.seed)

    # Select device.
    device = get_device()

    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"NumPy version: {np.__version__}")

    # Create experiment directory.
    output_dir = create_experiment_directory(
        args.results_dir,
        args.experiment_name,
        args.seed
    )

    # --------------------------------------------------------
    # STEP 1: LOAD DATASET
    # --------------------------------------------------------

    print("\nLoading dataset...")

    data = load_dataset(args.data)

    data = np.asarray(data, dtype=np.float64)

    print(f"Dataset shape: {data.shape}")

    if data.ndim != 2:
        raise ValueError(
            "Dataset must have shape (observations, features)."
        )

    if not np.isfinite(data).all():
        raise ValueError(
            "Dataset contains NaN or infinite values."
        )

    # --------------------------------------------------------
    # STEP 2: CHRONOLOGICAL PREPROCESSING
    # --------------------------------------------------------

    print("\nPreprocessing dataset...")

    data_train, data_val, data_test, scaler = (
        chronological_preprocessing(
            data,
            sequence_length=args.seq_len,
            train_ratio=0.70,
            val_ratio=0.15,
            random_state=args.seed
        )
    )

    print("\nFinal dataset dimensions:")
    print(f"Training:   {data_train.shape}")
    print(f"Validation: {data_val.shape}")
    print(f"Testing:    {data_test.shape}")

    # Save dataset partitions.
    save_array(
        data_train,
        os.path.join(output_dir, "train_data.npy")
    )

    save_array(
        data_val,
        os.path.join(output_dir, "validation_data.npy")
    )

    save_array(
        data_test,
        os.path.join(output_dir, "test_data.npy")
    )

    # Save scaler information.
    scaler_information = {
        "feature_minimum": scaler.data_min_.tolist(),
        "feature_maximum": scaler.data_max_.tolist(),
        "feature_range": list(scaler.feature_range),
        "scaler_fitted_on": "training observations only"
    }

    save_json(
        scaler_information,
        os.path.join(output_dir, "scaler_information.json")
    )

    # --------------------------------------------------------
    # STEP 3: INITIALIZE TIMEGAN
    # --------------------------------------------------------

    print("\nInitializing original TimeGAN baseline...")

    model = TimeGAN(
        input_features=data_train.shape[2],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        module_name=args.module,
        device=device
    ).to(device)

    # --------------------------------------------------------
    # STEP 4: TRAIN TIMEGAN
    # --------------------------------------------------------

    print("\nStarting TimeGAN training...")

    training_start = datetime.now()

    model.fit(data_train)

    training_end = datetime.now()

    training_duration = (
        training_end - training_start
    ).total_seconds()

    print(
        f"\nTraining completed in "
        f"{training_duration:.2f} seconds."
    )

    # Save training history.
    save_training_history(
        model,
        os.path.join(output_dir, "training_history.csv")
    )

    # --------------------------------------------------------
    # STEP 5: GENERATE SYNTHETIC DATA
    # --------------------------------------------------------

    print("\nGenerating synthetic time-series data...")

    data_gen = model.transform(data_train.shape)

    data_gen = np.asarray(data_gen)

    print(f"Generated data shape: {data_gen.shape}")

    if not np.isfinite(data_gen).all():
        raise ValueError(
            "Generated data contains NaN or infinite values."
        )

    save_array(
        data_gen,
        os.path.join(output_dir, "generated_data.npy")
    )

    # --------------------------------------------------------
    # STEP 6: EVALUATE METRICS
    # --------------------------------------------------------

    metric_results = evaluate_metrics(
        data_train,
        data_gen,
        device,
        args.metric_iteration
    )

    save_json(
        metric_results,
        os.path.join(output_dir, "metrics.json")
    )

    # --------------------------------------------------------
    # STEP 7: PCA VISUALIZATION
    # --------------------------------------------------------

    print("\nGenerating PCA visualization...")

    pca_real, pca_generated = low_dimensional_representation(
        data_train,
        data_gen,
        "pca",
        random_state=args.seed
    )

    plot_distribution_estimate(
        pca_real,
        pca_generated,
        "pca",
        output_dir=output_dir
    )

    # --------------------------------------------------------
    # STEP 8: t-SNE VISUALIZATION
    # --------------------------------------------------------

    print("\nGenerating t-SNE visualization...")

    tsne_real, tsne_generated = low_dimensional_representation(
        data_train,
        data_gen,
        "tsne",
        random_state=args.seed
    )

    plot_distribution_estimate(
        tsne_real,
        tsne_generated,
        "tsne",
        output_dir=output_dir
    )

    # --------------------------------------------------------
    # STEP 9: SAVE EXPERIMENT CONFIGURATION
    # --------------------------------------------------------

    experiment_config = {
        "experiment_name": args.experiment_name,
        "model": "Original TimeGAN baseline",
        "dataset": args.data,
        "sequence_length": args.seq_len,
        "module": args.module,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "metric_iterations": args.metric_iteration,
        "random_seed": args.seed,
        "device": device,
        "pytorch_version": torch.__version__,
        "numpy_version": np.__version__,
        "training_duration_seconds": training_duration,
        "original_dataset_shape": list(data.shape),
        "training_shape": list(data_train.shape),
        "validation_shape": list(data_val.shape),
        "test_shape": list(data_test.shape),
        "generated_shape": list(data_gen.shape),
        "scaler": "MinMaxScaler fitted on training observations only",
        "chronological_split": {
            "training": 0.70,
            "validation": 0.15,
            "testing": 0.15
        }
    }

    save_json(
        experiment_config,
        os.path.join(output_dir, "experiment_config.json")
    )

    # --------------------------------------------------------
    # STEP 10: EXPERIMENT COMPLETED
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("TIMEGAN BASELINE EXPERIMENT COMPLETED")
    print("=" * 60)

    print(f"Experiment folder: {output_dir}")
    print(f"Training duration: {training_duration:.2f} seconds")
    print(f"Generated samples: {len(data_gen)}")
    print(f"Device: {device}")

    print("\nSaved experiment files:")

    for filename in sorted(os.listdir(output_dir)):
        print(f"  - {filename}")

    print("\nExperiment completed successfully.")


# ============================================================
# 6. COMMAND-LINE ARGUMENTS
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Original TimeGAN baseline experiment"
    )

    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to the input CSV dataset."
    )

    parser.add_argument(
        "--seq_len",
        type=int,
        default=24
    )

    parser.add_argument(
        "--module",
        type=str,
        default="gru"
    )

    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=24
    )

    parser.add_argument(
        "--num_layers",
        type=int,
        default=3
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10000
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--metric_iteration",
        type=int,
        default=10
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--experiment_name",
        type=str,
        default="timegan_baseline"
    )

    parser.add_argument(
        "--results_dir",
        type=str,
        default="results"
    )

    args = parser.parse_args()

    # Validate arguments.
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")

    if args.batch_size < 1:
        parser.error("--batch_size must be at least 1.")

    if args.metric_iteration < 0:
        parser.error("--metric_iteration cannot be negative.")

    if args.seq_len < 1:
        parser.error("--seq_len must be at least 1.")

    if args.num_layers < 2:
        parser.error("--num_layers must be at least 2.")

    if args.hidden_dim < 1:
        parser.error("--hidden_dim must be positive.")

    if args.learning_rate <= 0:
        parser.error("--learning_rate must be positive.")

    main(args)
