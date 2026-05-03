import csv
from typing import List, Dict, Any

import torch
import torch.nn as nn

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def collect_layer_ops(model: nn.Module, input_shape: tuple, device: torch.device) -> List[Dict[str, Any]]:
    model.eval()
    layer_ops: List[Dict[str, Any]] = []
    hooks = []
    seen = set()

    def register_hook(layer_name: str, layer: nn.Module) -> None:
        def hook(module: nn.Module, inputs, output) -> None:
            if layer_name in seen:
                return
            if isinstance(module, nn.Conv2d):
                in_shape = inputs[0].shape
                out_shape = output.shape
                k_h, k_w = module.kernel_size
                ops = int(out_shape[2] * out_shape[3] * in_shape[1] * out_shape[1] * k_h * k_w)
                layer_ops.append({
                    "name": layer_name,
                    "type": "Conv2d",
                    "ops": ops,
                })
                seen.add(layer_name)
            elif isinstance(module, nn.Linear):
                ops = int(module.in_features * module.out_features)
                layer_ops.append({
                    "name": layer_name,
                    "type": "Linear",
                    "ops": ops,
                })
                seen.add(layer_name)
        hooks.append(layer.register_forward_hook(hook))

    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            register_hook(name, layer)

    with torch.no_grad():
        dummy = torch.zeros((1,) + tuple(input_shape), device=device)
        model(dummy)

    for hook in hooks:
        hook.remove()

    return layer_ops


def compute_energy_ann(layer_ops: List[Dict[str, Any]], e_mac_pj: float) -> None:
    for item in layer_ops:
        item["energy_ann_pj"] = item["ops"] * e_mac_pj


def compute_energy_snn(layer_ops: List[Dict[str, Any]], spike_rates: List[float], timesteps: int, e_ac_pj: float) -> None:
    if len(spike_rates) != len(layer_ops):
        raise ValueError("Spike rate count does not match layer ops count")
    for item, spike_rate in zip(layer_ops, spike_rates):
        item["spike_rate"] = float(spike_rate)
        item["energy_snn_pj"] = item["ops"] * item["spike_rate"] * timesteps * e_ac_pj


def write_energy_csv(path: str, layer_ops: List[Dict[str, Any]]) -> None:
    fieldnames = ["layer", "type", "ops", "spike_rate", "energy_ann_pj", "energy_snn_pj"]
    with open(path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for item in layer_ops:
            writer.writerow({
                "layer": item.get("name", ""),
                "type": item.get("type", ""),
                "ops": item.get("ops", ""),
                "spike_rate": item.get("spike_rate", ""),
                "energy_ann_pj": item.get("energy_ann_pj", ""),
                "energy_snn_pj": item.get("energy_snn_pj", ""),
            })


def plot_energy_bar(path: str, layer_ops: List[Dict[str, Any]], title: str, energy_key: str) -> None:
    labels = [item.get("name", "") for item in layer_ops]
    values = [item.get(energy_key, 0.0) or 0.0 for item in layer_ops]

    plt.figure(figsize=(12, 4))
    plt.bar(range(len(values)), values)
    plt.xticks(range(len(values)), labels, rotation=45, ha="right")
    plt.ylabel("Energy (pJ)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
