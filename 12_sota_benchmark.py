"""
SOTA Benchmark: GCN vs GAT vs GraphSAGE vs GIN vs Graph Transformer vs MLP baseline.

Runs each model over N seeds on Cora and PubMed, reports mean +/- std accuracy
and macro F1, plus a paired t-test of the best GNN vs the MLP baseline to show
that graph structure provides statistically significant lift.

Outputs:
    processed/benchmark_results.json
    processed/benchmark_table.md
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINConv,
    SAGEConv,
    TransformerConv,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN = 64
DROPOUT = 0.5
EPOCHS = 200
LR = 0.005
WEIGHT_DECAY = 5e-4
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
DATASETS = ["Cora", "PubMed"]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #

class MLP(torch.nn.Module):
    """Graph-agnostic baseline. Quantifies the lift contributed by edges."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin1 = torch.nn.Linear(in_dim, HIDDEN)
        self.lin2 = torch.nn.Linear(HIDDEN, out_dim)

    def forward(self, x, edge_index):
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=DROPOUT, training=self.training)
        return self.lin2(x)


class GCN(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, HIDDEN)
        self.conv2 = GCNConv(HIDDEN, out_dim)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=DROPOUT, training=self.training)
        return self.conv2(x, edge_index)


class GAT(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv1 = GATConv(in_dim, 8, heads=8, dropout=DROPOUT)
        self.conv2 = GATConv(8 * 8, out_dim, heads=1, concat=False, dropout=DROPOUT)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=DROPOUT, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=DROPOUT, training=self.training)
        return self.conv2(x, edge_index)


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, HIDDEN)
        self.conv2 = SAGEConv(HIDDEN, out_dim)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=DROPOUT, training=self.training)
        return self.conv2(x, edge_index)


class GIN(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        nn1 = torch.nn.Sequential(
            torch.nn.Linear(in_dim, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, HIDDEN)
        )
        nn2 = torch.nn.Sequential(
            torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, out_dim)
        )
        self.conv1 = GINConv(nn1)
        self.conv2 = GINConv(nn2)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=DROPOUT, training=self.training)
        return self.conv2(x, edge_index)


class GraphTransformer(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv1 = TransformerConv(in_dim, HIDDEN // 4, heads=4, dropout=DROPOUT)
        self.conv2 = TransformerConv(HIDDEN, out_dim, heads=1, concat=False, dropout=DROPOUT)

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=DROPOUT, training=self.training)
        return self.conv2(x, edge_index)


MODELS = {
    "MLP (no graph)": MLP,
    "GCN": GCN,
    "GAT": GAT,
    "GraphSAGE": GraphSAGE,
    "GIN": GIN,
    "GraphTransformer": GraphTransformer,
}


# --------------------------------------------------------------------------- #
# Train / Eval
# --------------------------------------------------------------------------- #

@dataclass
class RunResult:
    accuracies: list[float] = field(default_factory=list)
    f1_macros: list[float] = field(default_factory=list)
    train_times: list[float] = field(default_factory=list)
    eces: list[float] = field(default_factory=list)
    n_params: int = 0


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Standard ECE: weighted gap between confidence and accuracy across confidence bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.mean()) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_eval(model_cls, data, num_classes: int, seed: int):
    set_seed(seed)
    model = model_cls(data.num_node_features, num_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n_params = count_parameters(model)

    t0 = time.time()
    model.train()
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
    train_time = time.time() - t0

    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs = F.softmax(logits, dim=1)
        pred = logits.argmax(dim=1)
    y_true = data.y[data.test_mask].cpu().numpy()
    y_pred = pred[data.test_mask].cpu().numpy()
    test_probs = probs[data.test_mask].cpu().numpy()
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    ece = expected_calibration_error(test_probs, y_true)
    return acc, f1, train_time, ece, n_params


def benchmark(dataset_name: str) -> dict[str, RunResult]:
    print(f"\n{'=' * 60}\nDataset: {dataset_name}\n{'=' * 60}")
    dataset = Planetoid(root="./data", name=dataset_name)
    data = dataset[0].to(DEVICE)
    num_classes = dataset.num_classes

    results: dict[str, RunResult] = {name: RunResult() for name in MODELS}

    for name, cls in MODELS.items():
        for seed in SEEDS:
            acc, f1, t, ece, n_params = train_eval(cls, data, num_classes, seed)
            results[name].accuracies.append(acc)
            results[name].f1_macros.append(f1)
            results[name].train_times.append(t)
            results[name].eces.append(ece)
            results[name].n_params = n_params
        accs = np.array(results[name].accuracies)
        f1s = np.array(results[name].f1_macros)
        eces = np.array(results[name].eces)
        print(f"  {name:20s}  acc={accs.mean():.4f}+-{accs.std():.4f}  "
              f"f1={f1s.mean():.4f}+-{f1s.std():.4f}  "
              f"ece={eces.mean():.4f}  params={results[name].n_params}")

    return results


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def build_markdown_table(all_results: dict[str, dict[str, RunResult]]) -> str:
    lines = ["# GNN Benchmark Results", ""]
    lines.append(f"_Configuration: {len(SEEDS)} seeds, {EPOCHS} epochs, "
                 f"hidden={HIDDEN}, dropout={DROPOUT}, lr={LR}._")
    lines.append("")

    for ds_name, ds_results in all_results.items():
        lines.append(f"## {ds_name}")
        lines.append("")
        lines.append("| Model | Accuracy | Macro F1 | ECE | Params | Train (s) |")
        lines.append("|---|---|---|---|---|---|")
        ranked = sorted(
            ds_results.items(),
            key=lambda kv: np.mean(kv[1].accuracies),
            reverse=True,
        )
        for name, r in ranked:
            accs = np.array(r.accuracies)
            f1s = np.array(r.f1_macros)
            ts = np.array(r.train_times)
            eces = np.array(r.eces)
            lines.append(
                f"| {name} | {accs.mean():.4f} +/- {accs.std():.4f} "
                f"| {f1s.mean():.4f} +/- {f1s.std():.4f} "
                f"| {eces.mean():.4f} "
                f"| {r.n_params:,} "
                f"| {ts.mean():.2f} |"
            )
        lines.append("")

        # Paired t-test: best GNN vs MLP baseline.
        best_name = ranked[0][0]
        if best_name != "MLP (no graph)":
            mlp_accs = np.array(ds_results["MLP (no graph)"].accuracies)
            best_accs = np.array(ds_results[best_name].accuracies)
            t_stat, p_val = stats.ttest_rel(best_accs, mlp_accs)
            lift = (best_accs.mean() - mlp_accs.mean()) * 100
            lines.append(
                f"**Statistical significance:** {best_name} vs MLP baseline -> "
                f"+{lift:.2f}pp accuracy, paired t={t_stat:.2f}, p={p_val:.2e}. "
                + ("Statistically significant (p<0.01)." if p_val < 0.01 else "Not significant.")
            )
            lines.append("")

    return "\n".join(lines)


def main():
    os.makedirs("processed", exist_ok=True)
    all_results: dict[str, dict[str, RunResult]] = {}
    for ds in DATASETS:
        all_results[ds] = benchmark(ds)

    serializable = {
        ds: {
            name: {
                "accuracies": r.accuracies,
                "f1_macros": r.f1_macros,
                "train_times": r.train_times,
                "eces": r.eces,
                "n_params": r.n_params,
                "acc_mean": float(np.mean(r.accuracies)),
                "acc_std": float(np.std(r.accuracies)),
                "f1_mean": float(np.mean(r.f1_macros)),
                "f1_std": float(np.std(r.f1_macros)),
                "ece_mean": float(np.mean(r.eces)),
            }
            for name, r in models.items()
        }
        for ds, models in all_results.items()
    }
    with open("processed/benchmark_results.json", "w") as f:
        json.dump(serializable, f, indent=2)

    md = build_markdown_table(all_results)
    with open("processed/benchmark_table.md", "w", encoding="utf-8") as f:
        f.write(md)

    print("\nSaved: processed/benchmark_results.json")
    print("Saved: processed/benchmark_table.md")
    print("\n" + md)


if __name__ == "__main__":
    main()
