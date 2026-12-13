import matplotlib.pyplot as plt
import numpy as np

from TCN.data import FRAME_RATE


def short_name(name):
    return name.replace("_sma3nz", "").replace("_sma3", "")


def plot_loss_curve(train_losses, val_losses, out_path):
    epochs = np.arange(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train_losses, label="Training loss")
    ax.plot(epochs, val_losses, label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("TCN training vs validation loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_feature_r(feature_names, rs, out_path):
    order = np.argsort(rs)
    labels = [short_name(feature_names[i]) for i in order]
    values = [rs[i] for i in order]
    mean_r = np.mean(rs)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(labels, values, color="steelblue")
    ax.axvline(mean_r, color="tab:red", ls="--", lw=1.2, label=f"Mean r = {mean_r:.3f}")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Test Pearson r")
    ax.set_title("TCN per-feature test correlation")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_trajectory(pred, target, feature_names, title, out_path):
    features = (
        "Loudness_sma3",
        "F0semitoneFrom27.5Hz_sma3nz",
        "mfcc1_sma3",
        "HNRdBACF_sma3nz",
    )
    t = np.arange(len(target)) / FRAME_RATE

    fig, axes = plt.subplots(len(features), 1, figsize=(10, 7), sharex=True)
    for ax, name in zip(axes, features):
        i = feature_names.index(name)
        r = np.corrcoef(pred[:, i], target[:, i])[0, 1]
        ax.plot(t, target[:, i], label="openSMILE", lw=1.4, color="black", alpha=0.8)
        ax.plot(t, pred[:, i], label="TCN", lw=1.3, color="tab:red", ls="--")
        ax.set_title(f"{short_name(name)} (r = {r:.3f})", fontsize=10, loc="left")
        ax.grid(alpha=0.25)

    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Test utterance: {title}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_frontend_comparison(feature_names, r_stft, r_conv, out_path):
    r_stft = np.asarray(r_stft)
    r_conv = np.asarray(r_conv)
    order = np.argsort(r_stft - r_conv)
    y = np.arange(len(order))
    labels = [short_name(feature_names[i]) for i in order]

    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.barh(y + 0.19, r_stft[order], height=0.38, color="steelblue", label=f"STFT (mean r = {r_stft.mean():.3f})")
    ax.barh(y - 0.19, r_conv[order], height=0.38, color="darkorange", label=f"Conv1d (mean r = {r_conv.mean():.3f})")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Test Pearson r")
    ax.set_title("STFT vs Conv1d front end", pad=28)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
