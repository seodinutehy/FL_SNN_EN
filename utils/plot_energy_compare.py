import argparse
import csv
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_energy_csv(path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    rows: List[Dict[str, str]] = []
    with open(path, "r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            rows.append(row)
    return reader.fieldnames or [], rows


def to_float(value: str) -> float:
    if value is None:
        return 0.0
    value = str(value).strip()
    if value == "":
        return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def build_index(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    return {row.get("layer", ""): row for row in rows}


def plot_compare(ann_csv: str, snn_csv: str, out_path: str, title: str) -> None:
    _, ann_rows = load_energy_csv(ann_csv)
    _, snn_rows = load_energy_csv(snn_csv)

    ann_index = build_index(ann_rows)
    snn_index = build_index(snn_rows)

    layers = [row.get("layer", "") for row in ann_rows if row.get("layer", "") in snn_index]
    ann_energy = [to_float(ann_index[layer].get("energy_ann_pj")) for layer in layers]
    snn_energy = [to_float(snn_index[layer].get("energy_snn_pj")) for layer in layers]
    spike_rate = [to_float(snn_index[layer].get("spike_rate")) for layer in layers]

    x = list(range(len(layers)))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(12, 4))
    ax1.bar([i - width / 2 for i in x], ann_energy, width, label="ANN Energy (pJ)", color="#c62828")
    ax1.bar([i + width / 2 for i in x], snn_energy, width, label="SNN Energy (pJ)", color="#1565c0")
    ax1.set_ylabel("Estimated Energy (pJ)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(layers, rotation=45, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(x, spike_rate, color="#616161", label="Spike Activity")
    ax2.set_ylabel("Spike Activity")

    ax1.set_title(title)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann_csv", required=True, help="Path to ANN energy CSV")
    parser.add_argument("--snn_csv", required=True, help="Path to SNN energy CSV")
    parser.add_argument("--out", required=True, help="Output plot path (png)")
    parser.add_argument("--title", default="Layer-wise Estimated Energy and Spike Rate", help="Plot title")
    args = parser.parse_args()

    plot_compare(args.ann_csv, args.snn_csv, args.out, args.title)


if __name__ == "__main__":
    main()
