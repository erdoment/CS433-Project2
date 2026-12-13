import random
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from torch.utils.data import Dataset

from paths import CONFIG_PATH
from utils import _label_path_for_audio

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


def split_by_speaker(audio_dir, csv_dir, demo_path, val_ratio=0.1, test_ratio=0.1, seed=42):
    #split by speaker so we evaluate on unseen speakers (and not memorizing voices)
    demo = pd.read_excel(demo_path)
    demo.columns = demo.columns.str.strip()
    demo = demo.dropna(subset=["Participant ID"])

    diagnosis = demo["Diagnosis"].fillna("").astype(str).str.strip().str.upper()
    speaker_info = {}
    for pid, diag, gender in zip(demo["Participant ID"], diagnosis, demo["Gender"]):
        speaker_id = str(pid).strip().upper()
        if speaker_id not in speaker_info:
            health = "healthy" if diag in ("", "N") else "pathological"
            sex = str(gender).strip()[:1].upper()
            speaker_info[speaker_id] = (health, sex)

    files_by_speaker = {}
    for wav_path in sorted(Path(audio_dir).glob("*.wav")):
        speaker = wav_path.stem.split("_")[0].upper()
        csv_path = _label_path_for_audio(str(wav_path), str(csv_dir))
        if speaker in speaker_info and csv_path.is_file():
            entry = {
                "name": wav_path.stem,
                "health": speaker_info[speaker][0],
                "wav": wav_path,
                "csv": csv_path,
            }
            files_by_speaker.setdefault(speaker, []).append(entry)

    # group speakers by health and gender so splits stay balanced
    groups = {}
    for speaker in sorted(files_by_speaker):
        key = speaker_info[speaker]
        groups.setdefault(key, []).append(speaker)

    rng = random.Random(seed)
    split_speakers = {"train": [], "val": [], "test": []}
    for key in sorted(groups):
        spks = groups[key]
        rng.shuffle(spks)
        n_test = max(1, round(len(spks) * test_ratio))
        n_val = max(1, round(len(spks) * val_ratio))
        split_speakers["test"].extend(spks[:n_test])
        split_speakers["val"].extend(spks[n_test : n_test + n_val])
        split_speakers["train"].extend(spks[n_test + n_val :])

    splits = {}
    for split_name, spks in split_speakers.items():
        records = []
        for spk in sorted(spks):
            records.extend(files_by_speaker[spk])
        splits[split_name] = records

    return splits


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


def load_datasets(crop_seconds=1.0, seed=42):
    with open(CONFIG_PATH) as f:
        paths = yaml.safe_load(f)["paths"]

    splits = split_by_speaker(
        paths["resampled_audio"],
        paths["opensmile_feature_prediction_path"],
        paths["demographics_path"],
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
    pvqd_splits = split_by_speaker(
        paths["resampled_audio"],
        paths["opensmile_feature_prediction_path"],
        paths["demographics_path"],
        seed=seed,
    )
    pvqd_recs = pvqd_splits["train"] + pvqd_splits["val"] + pvqd_splits["test"]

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
