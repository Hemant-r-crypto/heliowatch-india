"""Visualization utilities for HelioWatch India."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from src.ingest.goes_live import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    detect_flare_peaks,
    load_config,
)

FLARE_LINES: list[tuple[str, float, str]] = [
    ("A", 1.0e-8, "#6c757d"),
    ("B", 1.0e-7, "#2a9d8f"),
    ("C", 1.0e-6, "#e9c46a"),
    ("M", 1.0e-5, "#f4a261"),
    ("X", 1.0e-4, "#e76f51"),
]


def plot_goes_7day(
    parquet_path: Path,
    output_path: Path,
    max_annotations: int = 10,
) -> Path:
    """Plot 7-day GOES XRS-A and XRS-B flux on a log scale with flare markers."""
    df = pd.read_parquet(parquet_path)
    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True)
    df = df.sort_values("time_tag").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(13, 6), dpi=150)

    ax.plot(
        df["time_tag"],
        df["xrsb"],
        color="#d62828",
        linewidth=1.1,
        label="GOES XRS-B (0.1–0.8 nm)",
        zorder=3,
    )
    ax.plot(
        df["time_tag"],
        df["xrsa"],
        color="#1d3557",
        linewidth=0.8,
        alpha=0.75,
        label="GOES XRS-A (0.05–0.4 nm)",
        zorder=2,
    )

    ax.set_yscale("log")
    ax.set_ylim(1.0e-9, 1.0e-3)

    # Horizontal flare class threshold lines and right-side labels
    x_max = df["time_tag"].max()
    for label, level, color in FLARE_LINES:
        ax.axhline(
            level,
            color=color,
            linestyle="--",
            linewidth=0.8,
            alpha=0.7,
            zorder=1,
        )
        ax.text(
            x_max,
            level * 1.12,
            f" {label}",
            color=color,
            fontsize=9,
            fontweight="bold",
            va="bottom",
            ha="left",
            clip_on=False,
        )

    # Detect >= C-class flares; fall back to >= M-class if many C-flares exist
    peaks = detect_flare_peaks(df, min_class="C")
    if len(peaks) > max_annotations:
        m_peaks = detect_flare_peaks(df, min_class="M")
        if len(m_peaks) > 0:
            peaks = m_peaks

    if not peaks.empty:
        top_peaks = (
            peaks.sort_values("peak_flux", ascending=False)
            .head(max_annotations)
            .sort_values("peak_time")
        )
        ax.scatter(
            top_peaks["peak_time"],
            top_peaks["peak_flux"],
            color="#9b2226",
            marker="v",
            s=36,
            zorder=4,
            label="Detected flare peaks",
        )
        for idx, row in enumerate(top_peaks.itertuples(index=False)):
            y_offset = 1.35 if idx % 2 == 0 else 1.85
            ax.annotate(
                row.flare_label,
                xy=(row.peak_time, row.peak_flux),
                xytext=(row.peak_time, min(row.peak_flux * y_offset, 7.5e-4)),
                fontsize=7.5,
                fontweight="bold",
                color="#333333",
                ha="center",
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6},
                zorder=5,
            )

    ax.set_title(
        "NOAA GOES Primary X-Ray Flux (7-Day UTC)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Time (UTC)", fontsize=10)
    ax.set_ylabel("X-Ray Flux (W/m²)", fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(True, which="major", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", frameon=True, fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    parquet_path = PROJECT_ROOT / cfg["paths"]["goes_live_parquet"]
    output_path = PROJECT_ROOT / cfg["paths"]["goes_7d_plot"]
    saved = plot_goes_7day(parquet_path=parquet_path, output_path=output_path)
    print(f"Saved 7-day GOES X-ray plot to: {saved}")


if __name__ == "__main__":
    main()
