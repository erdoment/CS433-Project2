from pathlib import Path
import yaml

import numpy as np
import pandas as pd

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml" 

with open(CONFIG_PATH, encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)

IN_DIR   = Path(config["paths"]["opensmile_feature_prediction_path"])
OUT_FILE = Path(__file__).resolve().parents[1] / "pre_processing_results" / "egemaps_combined.xlsx"

FEATURES = [
    "Loudness", "alphaRatio", "hammarbergIndex", "slope0-500", "slope500-1500", "spectralFlux",
    "mfcc1", "mfcc2", "mfcc3", "mfcc4",
    "F0semitone", "jitterLocal", "shimmerLocaldB", "HNRdBACF", "logRelF0-H1-H2", "logRelF0-H1-A3",
    "F1frequency", "F1bandwidth", "F1amplitude",
    "F2frequency", "F2bandwidth", "F2amplitude",
    "F3frequency", "F3bandwidth", "F3amplitude",
]

VOICED_ONLY = ["F0semitone", "jitterLocal", "shimmerLocaldB", "HNRdBACF", "logRelF0-H1-H2", "logRelF0-H1-A3"]

rows = []
for path in sorted(IN_DIR.glob("*_ENSS_*.npy")):
    speaker, _, sentence = path.stem.split("_")
    speaker = speaker.upper()
    df = pd.DataFrame(np.load(path), columns=FEATURES)
    df[VOICED_ONLY] = df[VOICED_ONLY].replace(0, np.nan)
    rows.append(df.mean().rename((speaker, sentence)))  # mean over frames

per_sentence = pd.DataFrame(rows)

per_sentence.index = pd.MultiIndex.from_tuples(per_sentence.index, names=["speaker", "sentence"])

combined = per_sentence.groupby("speaker").mean().reset_index()  # mean over sentences

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
combined.to_excel(OUT_FILE, index=False)
print(f"{len(combined)} speakers, {len(rows)} files -> {OUT_FILE}")