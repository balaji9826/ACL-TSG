import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import shuffle

def preprocessing(data, sequence_length: int, use_scaling: bool = True, use_shuffling: bool = True, random_state: int = None) -> np.ndarray | tuple:
    """
    Conduct preprocessing: scale data, slice data into sequences and shuffle data stack
    
    Args:
        data: Raw input data
        sequence_length (int): Length of the sequences to be created
        use_scaling (bool): Default = True; Apply Min-Max scaling
        use_shuffling (bool): Default = True; Shuffle data stack
        random_state (int): Default = None; No random state
    Returns:
        np.ndarray | tuple: Preprocessed data stack or tuple of data stack, max values, and min values
    """
    # Minimum-Maximum scaling
    if use_scaling:
        scaler = MinMaxScaler().fit(data)
        data = scaler.transform(data)
        print('\nMaximum values:\n', scaler.data_max_, '\nMinimum values:\n', scaler.data_min_)

    # Create list of sequences defined by sequence_length and stack to a 3-dimensional array (batch, sequence_length, feature)
    data_stack = np.stack([data[i:i+sequence_length] for i in range(len(data) - sequence_length)])

    if use_shuffling:
        # In TimeGAN code the data set is mixed to make it similar to independent and identically distributed (iid)
        data_stack = shuffle(data_stack, random_state=random_state)

    return (data_stack, scaler.data_max_, scaler.data_min_) if use_scaling else data_stack


def chronological_preprocessing(
    data: np.ndarray,
    sequence_length: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_state: int = 42
):
    """
    Split raw time-series chronologically, fit the scaler on training
    data only, and create windows separately for each split.
    """

    from sklearn.preprocessing import MinMaxScaler
    from sklearn.utils import shuffle

    data = np.asarray(data, dtype=np.float64)

    if data.ndim != 2:
        raise ValueError("Expected a 2D array: (rows, features).")

    if not np.isfinite(data).all():
        raise ValueError("Dataset contains NaN or infinite values.")

    if sequence_length < 1:
        raise ValueError("sequence_length must be positive.")

    if not (0 < train_ratio < 1 and 0 < val_ratio < 1):
        raise ValueError("Split ratios must be between 0 and 1.")

    if train_ratio + val_ratio >= 1:
        raise ValueError("Training and validation ratios must sum to less than 1.")

    # 1. Split raw observations before scaling or windowing.
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_raw = data[:train_end]
    val_raw = data[train_end:val_end]
    test_raw = data[val_end:]

    # 2. Fit scaler ONLY on training observations.
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_raw)
    val_scaled = scaler.transform(val_raw)
    test_scaled = scaler.transform(test_raw)

    # 3. Build windows independently within each partition.
    def make_windows(values, name):
        if len(values) < sequence_length:
            raise ValueError(
                f"{name} has {len(values)} rows, but "
                f"sequence_length is {sequence_length}."
            )

        windows = np.stack([
            values[i:i + sequence_length]
            for i in range(len(values) - sequence_length + 1)
        ])

        return windows.astype(np.float32)

    train_windows = make_windows(train_scaled, "Training set")
    val_windows = make_windows(val_scaled, "Validation set")
    test_windows = make_windows(test_scaled, "Test set")

    # 4. Shuffle training windows only.
    train_windows = shuffle(
        train_windows,
        random_state=random_state
    )

    print("\nChronological data split:")
    print(f"Training rows:   {len(train_raw)}")
    print(f"Validation rows: {len(val_raw)}")
    print(f"Test rows:       {len(test_raw)}")

    print("\nGenerated windows:")
    print(f"Training:   {train_windows.shape}")
    print(f"Validation: {val_windows.shape}")
    print(f"Test:       {test_windows.shape}")

    print("\nScaler fitted on training data only.")
    print("Training maximum values:\n", scaler.data_max_)
    print("Training minimum values:\n", scaler.data_min_)

    return train_windows, val_windows, test_windows, scaler
