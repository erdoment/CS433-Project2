---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# CAPE-V Ratings Calibration

```python
import pandas as pd
import yaml
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

project_root = os.path.abspath("..")
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from paths import CONFIG_PATH

with open(CONFIG_PATH, encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)

raw_feature_path = Path(config["paths"]["ratings"])
feature_path = (
    raw_feature_path
    if raw_feature_path.is_absolute()
    else Path(project_root) / raw_feature_path
)
os.makedirs(feature_path, exist_ok=True)
                    
FILES = {                                  
    "Loudness": "cape_v_loudness_only.xlsx",
    "Pitch":    "cape_v_pitch_only.xlsx",
    "Severity": "cape_v_severity_only.xlsx",
    "Breathiness": "cape_v_breathiness_only.xlsx",
    "Strain": "cape_v_strain_only.xlsx",
    "Roughness": "cape_v_roughness_only.xlsx",
}

RATERS = [1, 2, 3, 4]
FULL, PARTIAL = ["Rater 1", "Rater 2", "Rater 3"], "Rater 4"
```

## 1. Load the data

```python
def load_criterion(path, name):
    raw = pd.read_excel(path)
    raw.columns = raw.columns.str.strip()
    raw["File"] = raw["File"].astype(str).str.strip()

    #we compile all of our data into a single database
    parts = []
    for r in RATERS:
        for t in (1, 2):
            col = next(c for c in raw.columns if c.lower() == f"rater {r} time {t}")
            parts.append(
                pd.DataFrame({
                    "criterion": name,
                    "File": raw["File"],
                    "rater": f"Rater {r}",
                    "time": t,
                    "rating": pd.to_numeric(raw[col], errors="coerce"),
                })
            )
    return pd.concat(parts, ignore_index=True).dropna(subset=["rating"])


base_dir = Path(feature_path)
long = pd.concat([load_criterion(base_dir / f, n) for n, f in FILES.items()],ignore_index=True,)
long
```

```python
#we would like to have the list of recordings that have ratings from all 4 raters for later use
CRITERIA, RATER_ORDER = list(FILES), [f"Rater {r}" for r in RATERS]

n_r = long.groupby(["criterion", "File"])["rater"].nunique().rename("n").reset_index()
common = n_r[n_r["n"] == 4][["criterion", "File"]]
long_common = long.merge(common, on=["criterion", "File"])
long_common
```

```python
#merge both times together by taking the average and pivot
rater_file = (long.groupby(["criterion", "File", "rater"], as_index=False)["rating"].mean())
wide = rater_file.pivot_table(index=["criterion", "File"], columns="rater", values="rating")

#we would like to look at the bias some raters might have in order to correct it
rows = []
for (crit, f), r in wide.iterrows():
    for rater in RATER_ORDER:
        if pd.notna(r[rater]):
            others = r.drop(rater).dropna()
            if len(others):
                #add mean of other raters and difference between rater and others
                rows.append((crit, f, rater, r[rater], others.mean(), r[rater] - others.mean()))
bias = pd.DataFrame(rows, columns=["criterion", "File", "rater", "score", "others_mean", "diff"])
bias.head()
```

# 2. Visualize

```python
#we can now look at general features of rater per category
summary = (long.groupby(["criterion", "rater"])["rating"]
           .agg(n="size", mean="mean", median="median", sd="std", p90=lambda s: s.quantile(.9))
           .round(1))
summary
```

```python
#display differences between raters 
g = sns.displot(data=long_common, x="rating", hue="rater", hue_order=RATER_ORDER, col="criterion",
                col_order=CRITERIA, kind="ecdf", height=4, aspect=1.1)
g.set_axis_labels("rating (0-100)", "share of ratings at or below")
g.set_titles("{col_name}")
g.figure.suptitle("Raw ratings")
plt.show()
```

```python
#display bias using box plot
g = sns.catplot(data=bias, x="rater", y="diff", col="criterion", kind="box", order=RATER_ORDER, col_order=CRITERIA,
                showmeans=True, height=4, meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black"))
for ax in g.axes.flat: ax.axhline(0, color="red", ls="--", lw=1)
g.set_axis_labels("", "rater - mean of other raters")
g.set_titles("{col_name}")
g.figure.suptitle("Systematic offset per rater (0 = agrees with the others)", y=1.03)
plt.show()
```

# 3. Z-Shift

```python
#apply z - score on all raters
params = long.groupby(["criterion", "rater"])["rating"].agg(mu="mean", sd="std").reset_index()
zlong = long.merge(params, on=["criterion", "rater"])
zlong["z"] = (zlong["rating"] - zlong["mu"]) / zlong["sd"]

# look at full raters performance in the recordings Rater 4 rated
r4_files = long.loc[long["rater"] == PARTIAL, ["criterion", "File"]].drop_duplicates()
ref_z = (zlong[zlong["rater"].isin(FULL)].merge(r4_files, on=["criterion", "File"])
         .groupby(["criterion", "rater"])["z"].agg(["mean", "std"])
         .groupby("criterion").mean())                    

# use formula shift + scale*(rating - mu)/std on rater 4
is4 = zlong["rater"] == PARTIAL
zlong.loc[is4, "z"] = (zlong.loc[is4, "criterion"].map(ref_z["mean"])
                       + zlong.loc[is4, "criterion"].map(ref_z["std"]) * zlong.loc[is4, "z"])

# create reference to be used in exporting
ref = (params[params["rater"].isin(FULL)].groupby("criterion")[["mu", "sd"]].mean()
       .rename(columns={"mu": "ref_mu", "sd": "ref_sd"}))
params
```

```python
#we visualize the new data in the same way we did before to see if there are improvements
zc = zlong.merge(common, on=["criterion", "File"])
g = sns.displot(data=zc, x="z", hue="rater", hue_order=RATER_ORDER, col="criterion", col_order=CRITERIA,
                kind="ecdf", height=4, aspect=1.1)
g.set_axis_labels("z-score", "share of ratings at or below")
g.set_titles("{col_name}")
g.figure.suptitle("After z-shift")
plt.show()
```

# 4. Export

```python
z_rater = zlong.groupby(["criterion", "File", "rater"], as_index=False)["z"].mean()     #here we compute an average (might be changed later)

#we use the concencus of all raters to come to a conclusion
cons = (z_rater.groupby(["criterion", "File"])["z"]
        .agg(z_consensus="mean", z_sd_between_raters="std", n_raters="size").reset_index()
        .merge(ref, on="criterion"))

# go back from z values to ratings
cons["calibrated_0_100"] = (cons["z_consensus"] * cons["ref_sd"] + cons["ref_mu"]).clip(0, 100)
cons = cons.drop(columns=["ref_mu", "ref_sd"])

#final exporting details
final = cons.pivot(index="File", columns="criterion",
                   values=["calibrated_0_100", "z_consensus", "z_sd_between_raters"])
final.columns = [f"{crit}_{metric}" for metric, crit in final.columns]
final = final.reset_index()
final.to_excel("cape_v_consensus.xlsx", index=False)
final.head()
```
