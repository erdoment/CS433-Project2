import random
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from torch.utils.data import Dataset

from paths import CONFIG_PATH
from utils import _label_path_for_audio, split_audio_files

HOP = 160
FRAME_RATE = 100
N_FEATURES = 25


class TargetNormalizer:
    #z-score
    def __init__(self, train_targets, feature_names):
        y = np.concatenate(train_targets).astype(np.float64)
        self.mean = y.mean(axis=0)
        self.std = np.maximum(y.std(axis=0), 1e-8)
        self.feature_names = feature_names

    def normalize(self, y):
        return ((y - self.mean) / self.std).astype(np.float32)

    def denormalize(self, y):
        return y * self.std + self.mean


def pvqd_health(demo):
    # same healthy/pathological rule as split_audio_files in utils.py
    # (ids upper-cased: some filenames are "Sj5007" while the sheet says "SJ5007")
    ids = demo["Participant ID "].astype(str).str.strip().str.upper()
    healthy = demo["Diagnosis "].isna() | (demo["Diagnosis "] == "N")
    return {pid: "healthy" if h else "pathological" for pid, h in zip(ids, healthy)}


def pvqd_record(wav_path, csv_dir, health):
    wav_path = Path(wav_path)
    return {
        "name": wav_path.stem,
        "health": health[wav_path.stem.split("_")[0].upper()],
        "wav": wav_path,
        "csv": _label_path_for_audio(str(wav_path), str(csv_dir)),
    }


def split_like_cnn(audio_dir, csv_dir, demo_path, mask, val_ratio=0.2, seed=42):
    # use exactly the CNN's files: Hugo's split_audio_files, then the same val split as import_data_labels
    # (split per file, not per speaker, so a test speaker can also appear in train/val)
    demo = pd.read_excel(demo_path)
    train_val_files, test_pools = split_audio_files(audio_dir, demo, mask, seed=seed)

    rng = random.Random(seed)
    shuffled = train_val_files.copy()
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_ratio))
    files = {
        "train": sorted(shuffled[n_val:]),
        "val": sorted(shuffled[:n_val]),
        "test": sorted(f for pool in test_pools.values() for f in pool),
    }

    health = pvqd_health(demo)
    return {name: [pvqd_record(f, csv_dir, health) for f in fs] for name, fs in files.items()}


class WaveformDataset(Dataset):
    def __init__(self, records, targets, crop_frames=None):
        self.records = records
        self.targets = targets
        self.crop_frames = crop_frames

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        audio, sr = sf.read(rec["wav"], dtype="float32")
        assert sr == 16000, f"expected 16 kHz, got {sr}"

        y = self.targets[idx]
        start = 0
        n_frames = len(y)
        if self.crop_frames is not None and n_frames > self.crop_frames:
            start = int(torch.randint(0, n_frames - self.crop_frames + 1, (1,)))
            n_frames = self.crop_frames

        audio_slice = audio[start * HOP : (start + n_frames) * HOP]
        target_slice = y[start : start + n_frames]
        return torch.from_numpy(audio_slice), torch.from_numpy(target_slice), rec["health"]


# pad shorter clips in a batch to the same length and track real frames with a mask
def pad_collate(batch):
    n_max = max(len(y) for _, y, _ in batch)
    batch_size = len(batch)

    audio = torch.zeros(batch_size, n_max * HOP)
    targets = torch.zeros(batch_size, n_max, N_FEATURES)
    mask = torch.zeros(batch_size, n_max, dtype=torch.bool)
    health = []

    for i, (a, y, h) in enumerate(batch):
        audio[i, : len(a)] = a
        targets[i, : len(y)] = y
        mask[i, : len(y)] = True
        health.append(h)

    return audio, targets, mask, health


def load_datasets(mask="balanced", crop_seconds=1.0, seed=42):
    with open(CONFIG_PATH) as f:
        paths = yaml.safe_load(f)["paths"]

    splits = split_like_cnn(
        paths["resampled_audio"],
        paths["opensmile_feature_prediction_path"],
        paths["demographics_path"],
        mask,
        seed=seed,
    )

    header = pd.read_csv(splits["train"][0]["csv"], nrows=0).columns
    feature_names = [c for c in header if c not in ("file", "start", "end")]

    raw_targets = {}
    for split_name, records in splits.items():
        raw_targets[split_name] = [
            pd.read_csv(r["csv"])[feature_names].to_numpy(np.float32)
            for r in records
        ]

    normalizer = TargetNormalizer(raw_targets["train"], feature_names)
    crop = round(crop_seconds * FRAME_RATE)

    train_y = [normalizer.normalize(y) for y in raw_targets["train"]]
    val_y = [normalizer.normalize(y) for y in raw_targets["val"]]
    test_y = [normalizer.normalize(y) for y in raw_targets["test"]]

    train_set = WaveformDataset(splits["train"], train_y, crop_frames=crop)
    val_set = WaveformDataset(splits["val"], val_y, crop_frames=None)
    test_set = WaveformDataset(splits["test"], test_y, crop_frames=None)

    return train_set, val_set, test_set, normalizer


def _scan_voicebank(audio_dir, lld_dir):
    records = []
    for wav_path in sorted(Path(audio_dir).glob("*.wav")):
        csv_path = _label_path_for_audio(str(wav_path), str(lld_dir))
        if csv_path.is_file():
            records.append({
                "name": wav_path.stem,
                "speaker": wav_path.stem.split("_")[0],
                "health": "healthy",
                "wav": wav_path,
                "csv": csv_path,
            })
    return records


def load_voicebank_datasets(crop_seconds=1.0, val_speakers=3, seed=42):
    with open(CONFIG_PATH) as f:
        paths = yaml.safe_load(f)["paths"]

    vb_all = _scan_voicebank(paths["voicebank_train_audio"], paths["voicebank_train_lld"])
    vb_test_recs = _scan_voicebank(paths["voicebank_test_audio"], paths["voicebank_test_lld"])

    # hold out a few VoiceBank speakers for validation
    speakers = sorted({r["speaker"] for r in vb_all})
    rng = random.Random(seed)
    rng.shuffle(speakers)
    val_spks = set(speakers[:val_speakers])

    vb_train_recs = [r for r in vb_all if r["speaker"] not in val_spks]
    vb_val_recs = [r for r in vb_all if r["speaker"] in val_spks]

    # load all PVQD files as an unseen cross-domain test set
    health = pvqd_health(pd.read_excel(paths["demographics_path"]))
    pvqd_recs = []
    for wav_path in sorted(Path(paths["resampled_audio"]).glob("*.wav")):
        rec_csv = _label_path_for_audio(str(wav_path), paths["opensmile_feature_prediction_path"])
        if wav_path.stem.split("_")[0].upper() in health and rec_csv.is_file():
            pvqd_recs.append(pvqd_record(wav_path, paths["opensmile_feature_prediction_path"], health))

    header = pd.read_csv(vb_train_recs[0]["csv"], nrows=0).columns
    feature_names = [c for c in header if c not in ("file", "start", "end")]

    def load_targets(records):
        return [pd.read_csv(r["csv"], usecols=feature_names)[feature_names].to_numpy(np.float32) for r in records]

    vb_train_raw = load_targets(vb_train_recs)
    vb_val_raw = load_targets(vb_val_recs)
    vb_test_raw = load_targets(vb_test_recs)
    pvqd_raw = load_targets(pvqd_recs)

    normalizer = TargetNormalizer(vb_train_raw, feature_names)
    crop = round(crop_seconds * FRAME_RATE)

    train_set = WaveformDataset(vb_train_recs, [normalizer.normalize(y) for y in vb_train_raw], crop_frames=crop)
    val_set = WaveformDataset(vb_val_recs, [normalizer.normalize(y) for y in vb_val_raw], crop_frames=None)
    vb_test_set = WaveformDataset(vb_test_recs, [normalizer.normalize(y) for y in vb_test_raw], crop_frames=None)
    pvqd_test_set = WaveformDataset(pvqd_recs, [normalizer.normalize(y) for y in pvqd_raw], crop_frames=None)

    return train_set, val_set, vb_test_set, pvqd_test_set, normalizer
