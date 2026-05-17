"""
Robustness Study: how do GNN architectures degrade under graph perturbations?

Two perturbation regimes, applied at test time after training on the clean graph:

  1. Edge dropping  -- randomly remove a fraction p of edges.
     Tests reliance on neighbourhood density (community-level signal).

  2. Feature noise  -- add Gaussian noise N(0, sigma^2) to node features.
     Tests reliance on node attributes vs structural signal.

For each (model, dataset, perturbation, level), we average over multiple seeds
and report mean accuracy +/- std. Outputs a JSON dump and a markdown summary.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import dropout_edge

# Reuse models & helpers from the benchmark module.
import importlib.util, sys
spec = importlib.util.spec_from_file_location("bench", os.path.join(os.path.dirname(__file__), "12_sota_benchmark.py"))
bench = importlib.util.module_from_spec(spec)
sys.modules["bench"] = bench
spec.loader.exec_module(bench)

DEVICE = bench.DEVICE
EDGE_DROP_LEVELS = [0.0, 0.1, 0.25, 0.5, 0.75]
NOISE_LEVELS = [0.0, 0.1, 0.25, 0.5, 1.0]
SEEDS = [0, 1, 2, 3, 4]
DATASETS = ["Cora", "PubMed"]
MODEL_SUBSET = ["GCN", "GAT", "GraphSAGE", "GIN", "GraphTransformer"]


def train_clean(model_cls, data, num_classes, seed):
    bench.set_seed(seed)
    model = model_cls(data.num_node_features, num_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=bench.LR, weight_decay=bench.WEIGHT_DECAY)
    model.train()
    for _ in range(bench.EPOCHS):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def eval_with_perturb(model, data, edge_index_perturbed, x_perturbed):
    with torch.no_grad():
        pred = model(x_perturbed, edge_index_perturbed).argmax(dim=1)
    y_true = data.y[data.test_mask].cpu().numpy()
    y_pred = pred[data.test_mask].cpu().numpy()
    return accuracy_score(y_true, y_pred)


def run_for_dataset(dataset_name: str):
    print(f"\n=== Robustness on {dataset_name} ===")
    dataset = Planetoid(root="./data", name=dataset_name)
    data = dataset[0].to(DEVICE)
    num_classes = dataset.num_classes

    out: dict = {"edge_drop": {}, "feature_noise": {}}

    for model_name in MODEL_SUBSET:
        cls = bench.MODELS[model_name]
        edge_curve = {p: [] for p in EDGE_DROP_LEVELS}
        noise_curve = {s: [] for s in NOISE_LEVELS}

        for seed in SEEDS:
            model = train_clean(cls, data, num_classes, seed)

            # Edge dropping
            for p in EDGE_DROP_LEVELS:
                bench.set_seed(seed * 100 + int(p * 1000))
                if p == 0.0:
                    ei = data.edge_index
                else:
                    ei, _ = dropout_edge(data.edge_index, p=p, force_undirected=True)
                acc = eval_with_perturb(model, data, ei, data.x)
                edge_curve[p].append(acc)

            # Feature noise
            for sigma in NOISE_LEVELS:
                bench.set_seed(seed * 100 + int(sigma * 1000))
                if sigma == 0.0:
                    x = data.x
                else:
                    x = data.x + torch.randn_like(data.x) * sigma
                acc = eval_with_perturb(model, data, data.edge_index, x)
                noise_curve[sigma].append(acc)

        out["edge_drop"][model_name] = {
            str(p): {"mean": float(np.mean(v)), "std": float(np.std(v)), "values": v}
            for p, v in edge_curve.items()
        }
        out["feature_noise"][model_name] = {
            str(s): {"mean": float(np.mean(v)), "std": float(np.std(v)), "values": v}
            for s, v in noise_curve.items()
        }

        print(f"  {model_name:20s} edge_drop[0.5]={np.mean(edge_curve[0.5]):.4f}  "
              f"noise[0.5]={np.mean(noise_curve[0.5]):.4f}")

    return out


def main():
    os.makedirs("processed", exist_ok=True)
    all_results = {ds: run_for_dataset(ds) for ds in DATASETS}

    with open("processed/robustness_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Markdown summary
    lines = ["# Robustness Study", ""]
    for ds, res in all_results.items():
        lines.append(f"## {ds}")
        lines.append("")
        lines.append("### Edge dropping (test-time)")
        levels = EDGE_DROP_LEVELS
        header = "| Model | " + " | ".join(f"p={p}" for p in levels) + " |"
        sep = "|" + "---|" * (len(levels) + 1)
        lines.append(header)
        lines.append(sep)
        for m in MODEL_SUBSET:
            row = f"| {m} | " + " | ".join(
                f"{res['edge_drop'][m][str(p)]['mean']:.3f}" for p in levels
            ) + " |"
            lines.append(row)
        lines.append("")
        lines.append("### Feature noise (Gaussian sigma)")
        levels = NOISE_LEVELS
        header = "| Model | " + " | ".join(f"s={s}" for s in levels) + " |"
        sep = "|" + "---|" * (len(levels) + 1)
        lines.append(header)
        lines.append(sep)
        for m in MODEL_SUBSET:
            row = f"| {m} | " + " | ".join(
                f"{res['feature_noise'][m][str(s)]['mean']:.3f}" for s in levels
            ) + " |"
            lines.append(row)
        lines.append("")

    with open("processed/robustness_table.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nSaved: processed/robustness_results.json")
    print("Saved: processed/robustness_table.md")


if __name__ == "__main__":
    main()
