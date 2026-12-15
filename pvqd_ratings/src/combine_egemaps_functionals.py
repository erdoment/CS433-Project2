from pathlib import Path
import yaml

import numpy as np
import pandas as pd

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml" 

with open(CONFIG_PATH, encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)

IN_DIR   = Path(config["paths"]["opensmile_feature_prediction_path_functionals"])
OUT_FILE = Path(__file__).resolve().parents[1] / "pre_processing_results" / "egemaps_combined_functionals.xlsx"

FEATURES = (IN_DIR / "feature_names.txt").read_text(encoding="utf-8").splitlines()

rows = {}
for path in sorted(IN_DIR.rglob("*_ENSS_*.npy")):
    speaker, _, sentence = path.stem.split("_")
    rows[(speaker.upper(), sentence)] = np.load(path)[0]

if not rows:
    raise SystemExit(f"No *_ENSS_*.npy files found in {IN_DIR}")

per_sentence = pd.DataFrame.from_dict(rows, orient="index", columns=FEATURES)
per_sentence.index = pd.MultiIndex.from_tuples(per_sentence.index, names=["speaker", "sentence"])

combined = per_sentence.groupby("speaker").mean().reset_index()  # mean over sentences

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
combined.to_excel(OUT_FILE, index=False)
print(f"{len(combined)} speakers, {len(rows)} files, {len(FEATURES)} features -> {OUT_FILE}")