import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from TCN.plots import plot_r_comparison, short_name

# run train_tcn.py for healthy, balanced, balanced --conv and voicebank first
RESULTS = Path(__file__).resolve().parent / "results"


def load(tag):
    return json.loads((RESULTS / f"{tag}_metrics.json").read_text())


runs = {
    "TCN healthy": "healthy",
    "TCN balanced": "balanced",
    "TCN balanced, Conv1d": "balanced_conv",
    "VoiceBank on healthy test": "voicebank_on_healthy",
    "VoiceBank on balanced test": "voicebank_on_balanced",
}
metrics = {label: load(tag) for label, tag in runs.items()}
names = metrics["TCN balanced"]["feature_names"]

# front end, same balanced split
plot_r_comparison(
    names,
    metrics["TCN balanced"]["pearson_r"],
    metrics["TCN balanced, Conv1d"]["pearson_r"],
    "STFT",
    "Conv1d",
    "STFT vs Conv1d front end (balanced split)",
    RESULTS / "stft_vs_conv.png",
)

# trained on healthy speech only: PVQD healthy split vs VoiceBank, same PVQD test set
plot_r_comparison(
    names,
    metrics["TCN healthy"]["pearson_r"],
    metrics["VoiceBank on healthy test"]["pearson_r"],
    "Trained on PVQD healthy",
    "Trained on VoiceBank",
    "Healthy-only training, PVQD healthy-split test set",
    RESULTS / "voicebank_vs_pvqd.png",
)

# L1 on z-scored targets at the CNN's test samples, same numbers as the CNN table
table = pd.DataFrame({label: m["l1"] for label, m in metrics.items()}, index=[short_name(n) for n in names])
table.loc["Baseline"] = [m["baseline_l1"] for m in metrics.values()]
table.loc["Mean L1"] = table.drop(index="Baseline").mean()
table.loc["Mean r"] = [sum(m["pearson_r"]) / len(m["pearson_r"]) for m in metrics.values()]
table.round(3).to_csv(RESULTS / "l1_comparison.csv")
print(table.round(3).to_string())
