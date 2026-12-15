import numpy as np
import os
from pathlib import Path
from scipy import signal
from scipy.io import wavfile
import logging
from paths import CONFIG_PATH
import yaml
from tqdm import tqdm
import pandas as pd
import random
import re


logger: logging.Logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def wav2Spectrum(audio_file: os.PathLike):
    sample_rate, samples = wavfile.read(audio_file)

    if samples.ndim == 2:
        samples = samples.mean(axis=1)

    window_size = int(sample_rate * 0.020)
    hop_size = int(sample_rate * 0.010)

    frames = np.lib.stride_tricks.sliding_window_view(
        samples, window_size
    )[::hop_size]

    window = signal.windows.hamming(window_size, sym=True)
    frames = frames * window

    spectrum = np.abs(np.fft.rfft(frames, axis=1))

    freq = np.fft.rfftfreq(window_size, 1 / sample_rate)
    times = np.arange(len(frames)) * hop_size / sample_rate

    return freq, times, spectrum.T


def MSE(x: np.ndarray, y: np.ndarray) -> np.float64:
    assert x.shape == y.shape, f"Dimension mismatch in MSE calculation: x has dim {x.size}, y has dim {y.size}"
    return np.mean((x-y)**2)


def create_windows(spectrograms, labels, window_size=25, stride=10) -> tuple[np.ndarray, np.ndarray]:
    X, Y = [], []

    half = window_size // 2

    for spec, target in zip(spectrograms, labels):
        n_frames = min(spec.shape[1], target.shape[0])

        spec = spec[:, :n_frames]
        target = target[:n_frames]

        for t in range(half, n_frames - half, stride):

            X.append(spec[:, t-half:t+half+1])
            Y.append(target[t])

    return np.asarray(X), np.asarray(Y)




ID_PREFIX_PATTERN = re.compile(r"^([^_]+)_") # Makes it faster then creating a new regex each time
def match_file2id(filepath: str, participant_ids: set[str]) -> str | None:
    """
    Extracts the stem of the filepath i.e. the filename, looks at all character until the first '_' 
    and tries to match it to one of the given ids
    """
    stem = Path(filepath).stem
    match = ID_PREFIX_PATTERN.match(stem)
    if match is None:
        return None
    candidate_id = match.group(1)
    return candidate_id if candidate_id in participant_ids else None

def list_wavs(directory: str) -> list[str]:
    return sorted(
        str(Path(directory) / entry.name)
        for entry in os.scandir(directory)
        if entry.is_file() and entry.name.lower().endswith(".wav")
    )


def build_clean_to_noisy_map(clean_path: str, noisy_path: str) -> dict[str, str]:
    """
    Pair clean and noisy files 1 to 1 by sorted filename order
    This presumes that each file has a corresponding feature extracted csv file
    I check for the length of the directories to make sure there is the same number,
    but it would be very costly to make a regex check at each file
    """
    clean_files = list_wavs(clean_path)
    noisy_files = list_wavs(noisy_path)
    if len(clean_files) != len(noisy_files):
        raise ValueError(f"Clean/noisy mismatch: {len(clean_files)} clean vs {len(noisy_files)} noisy files.")
    return dict(zip(clean_files, noisy_files))
    
def split_audio_files(
    data_path: str,
    demographics: pd.DataFrame,
    mask: str,
    seed: int = 4, # Idk, just seemed like a nice number
) -> tuple[list[str], dict[str, list[str]]]:
    """
    Returns:
        train_val_files: files matching `mask` excluding all test files.
        test_pools: dict with 4 equally sized sub-pools (~20% of final train_val + test):
            - "healthy_male"
            - "healthy_female"
            - "path_male"
            - "path_female"
    """
    rng = random.Random(seed)

    valid_data_files = sorted(
        str(Path(data_path) / entry.name)
        for entry in os.scandir(data_path)
        if entry.is_file() and entry.name.lower().endswith(".wav")
    )

    demo = demographics.copy()
    demo["Participant ID "] = demo["Participant ID "].astype(str).str.strip()

    is_healthy = demo["Diagnosis "].isna() | (demo["Diagnosis "] == "N")
    sex = demo["Gender"].astype(str).str.strip().str.upper()
    
    # Create sets of the groups of interest when splitting the files
    healthy_male_ids = set(demo[is_healthy & (sex == "M")]["Participant ID "])
    healthy_female_ids = set(demo[is_healthy & (sex == "F")]["Participant ID "])
    path_male_ids = set(demo[~is_healthy & (sex == "M")]["Participant ID "])
    path_female_ids = set(demo[~is_healthy & (sex == "F")]["Participant ID "])

    all_ids = healthy_male_ids | healthy_female_ids | path_male_ids | path_female_ids

    strata_files: dict[str, list[str]] = {
        "healthy_male": [],
        "healthy_female": [],
        "path_male": [],
        "path_female": [],
    }
    file_to_group: dict[str, str] = {}

    for fpath in valid_data_files:
        pid = match_file2id(fpath, all_ids)
        if pid is None:
            continue
        if pid in healthy_male_ids:
            strata_files["healthy_male"].append(fpath)
            file_to_group[fpath] = "healthy"
        elif pid in healthy_female_ids:
            strata_files["healthy_female"].append(fpath)
            file_to_group[fpath] = "healthy"
        elif pid in path_male_ids:
            strata_files["path_male"].append(fpath)
            file_to_group[fpath] = "path"
        elif pid in path_female_ids:
            strata_files["path_female"].append(fpath)
            file_to_group[fpath] = "path"

    shuffled_strata: dict[str, list[str]] = {}
    for key, files in strata_files.items():
        copy_files = files.copy()
        rng.shuffle(copy_files)
        shuffled_strata[key] = copy_files

    max_per_subpool = min(len(files) for files in shuffled_strata.values())

    match mask:
        case "healthy":
            # Get only healthy speakers
            total_healthy = sum(1 for g in file_to_group.values() if g == "healthy")
            target_test_total = int(total_healthy * 0.20)
            subpool_size = min(target_test_total // 4, max_per_subpool)

            test_pools = {
                key: sorted(shuffled_strata[key][:subpool_size])
                for key in strata_files
            }
            used_in_test = {f for pool in test_pools.values() for f in pool}
            train_val_files = sorted(
                f for f in valid_data_files
                if f not in used_in_test and file_to_group.get(f) == "healthy"
            )

        case "path":
            # Get only pathological speakers
            total_path = sum(1 for g in file_to_group.values() if g == "path")
            target_test_total = int(total_path * 0.20)
            subpool_size = min(target_test_total // 4, max_per_subpool)

            test_pools = {
                key: sorted(shuffled_strata[key][:subpool_size])
                for key in strata_files
            }
            used_in_test = {f for pool in test_pools.values() for f in pool}
            train_val_files = sorted(
                f for f in valid_data_files
                if f not in used_in_test and file_to_group.get(f) == "path"
            )

        case "balanced" | "noise":
            # Splits 50/50 the number of healthy, and pathological speakers
            # When called with 'noise', the labels are the same but the input files are taken from the noisy directory
            total_healthy = sum(1 for g in file_to_group.values() if g == "healthy")
            total_path = sum(1 for g in file_to_group.values() if g == "path")
            max_group_total = min(total_healthy, total_path)

            subpool_size = min(max_per_subpool, max_group_total // 11)

            test_pools = {
                key: sorted(shuffled_strata[key][:subpool_size])
                for key in strata_files
            }
            used_in_test = {f for pool in test_pools.values() for f in pool}

            remaining_healthy = [
                f for f in valid_data_files
                if f not in used_in_test and file_to_group.get(f) == "healthy"
            ]
            remaining_path = [
                f for f in valid_data_files
                if f not in used_in_test and file_to_group.get(f) == "path"
            ]

            n_each = min(len(remaining_healthy), len(remaining_path))
            h_sample = remaining_healthy.copy()
            p_sample = remaining_path.copy()
            rng.shuffle(h_sample)
            rng.shuffle(p_sample)
            train_val_files = sorted(h_sample[:n_each] + p_sample[:n_each])

        case _:
            raise ValueError(f"Unsupported mask '{mask}'. Expected 'healthy', 'path', 'balanced', or 'noise'.")

    return train_val_files, test_pools

def label_path_for_audio(audio_file: str, labels_path: str) -> Path:
    """Resolve `<stem>_opensmile_extract.csv` for a given audio file."""
    stem = Path(audio_file).stem
    return Path(labels_path) / f"{stem}_opensmile_extract.csv"


def load_audio_and_labels(
    file_list: list[str],
    labels_path: str,
    audio_path: str,
    desc: str = "Loading audio & labels"
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Loads spectrograms and raw openSMILE measured features arrays for a the audio files in the list"""
    freqs, times, spectrograms, raw_labels = [], [], [], []

    for audio_file in tqdm(file_list, desc=desc):
        label_file = label_path_for_audio(audio_file, labels_path)
        assert label_file.is_file(), f"Missing label file for {audio_file}: expected {label_file}"

        input_file = audio_path[audio_file] if audio_path is not None else audio_file
        f, t, sg = wav2Spectrum(input_file)
        target = (
            pd.read_csv(label_file)
            .drop(columns=["file", "start", "end"])
            .to_numpy(dtype=np.float32)
        )

        freqs.append(f)
        times.append(t)
        spectrograms.append(sg)
        raw_labels.append(target)

    return freqs, times, spectrograms, raw_labels


def import_data_labels(
    mask: str,
    use_noisy: bool = False,
    val_ratio: float = 0.2,
    seed: int = 42
):
    with open(CONFIG_PATH) as config_path:
        config = yaml.safe_load(config_path)
        
    audio_path = None # this is only needed when using both the noisy and non-noisy files i.e. when mask == "noise"
    if mask == "noise":
        data_path = config["paths"]["resampled_audio"]
        audio_path = build_clean_to_noisy_map(
            clean_path=data_path,
            noisy_path=config["paths"]["noisy_audio"],
        )
    elif use_noisy:
        data_path = config["paths"]["noisy_audio"]
    else:
        data_path = config["paths"]["resampled_audio"]

    labels_path = config["paths"]["opensmile_feature_prediction_path"]
    demographics_path = config["paths"]["demographics_path"]

    demographics = pd.read_excel(demographics_path)
    
    train_val_files, test_pools = split_audio_files(
        data_path=data_path,
        demographics=demographics,
        mask=mask,
        seed=seed,
    )

    if len(train_val_files) < 2:
        raise ValueError(f"Not enough train/val files ({len(train_val_files)}) for mask='{mask}'.")

    # Split train_val_files into train and validation sets
    rng = random.Random(seed)
    tv_shuffled = train_val_files.copy()
    rng.shuffle(tv_shuffled)

    val_count = max(1, int(len(tv_shuffled) * val_ratio))
    if val_count >= len(tv_shuffled):
        val_count = len(tv_shuffled) - 1

    val_files = sorted(tv_shuffled[:val_count])
    train_files = sorted(tv_shuffled[val_count:])

    test_files = sorted(
        f for subpool in test_pools.values() for f in subpool
    )

    _, _, train_specs, train_raw_labels = load_audio_and_labels(
        train_files, labels_path, desc="Loading train data", audio_path =audio_path
    )
    _, _, val_specs, val_raw_labels = load_audio_and_labels(
        val_files, labels_path, desc="Loading val data", audio_path =audio_path
    )
    _, _, test_specs, test_raw_labels = load_audio_and_labels(
        test_files, labels_path, desc="Loading test data", audio_path =audio_path
    )

    # Normalize labels using training set statistics only
    label_totals = np.concatenate(train_raw_labels, axis=0)
    label_mean = np.mean(label_totals, axis=0)
    label_std = np.std(label_totals, axis=0)
    label_std[label_std < 1e-8] = 1.0

    train_labels = [(y - label_mean) / label_std for y in train_raw_labels]
    val_labels = [(y - label_mean) / label_std for y in val_raw_labels]
    test_labels = [(y - label_mean) / label_std for y in test_raw_labels]

    X_train, Y_train = create_windows(train_specs, train_labels)
    X_val, Y_val = create_windows(val_specs, val_labels)
    X_test, Y_test = create_windows(test_specs, test_labels)

    X_train = np.log1p(np.maximum(X_train, 0.0))
    X_val = np.log1p(np.maximum(X_val, 0.0))
    X_test = np.log1p(np.maximum(X_test, 0.0))

    spec_mean = X_train.mean()
    spec_std = X_train.std()
    if spec_std < 1e-8:
        spec_std = 1.0

    X_train = (X_train - spec_mean) / spec_std
    X_val = (X_val - spec_mean) / spec_std
    X_test = (X_test - spec_mean) / spec_std

    logger.info(f"Train files: {len(train_files)} | Val files: {len(val_files)}| Test files: {len(test_files)}")
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Validation samples: {len(X_val)}")
    logger.info(f"Test samples: {len(X_test)}")
    logger.info(f"Input dimensions: {X_train.shape}")
    logger.info(f"Target dimensions: {Y_train.shape}")

    return X_train, X_val, X_test, Y_train, Y_val, Y_test

