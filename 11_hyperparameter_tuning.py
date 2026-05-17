import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.datasets import Planetoid
import optuna
import os

class GAT(torch.nn.Module):
    def __init__(self, num_node_features, num_classes, hidden_channels, heads, dropout):
        super(GAT, self).__init__()
        self.conv1 = GATConv(num_node_features, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, num_classes, heads=1, concat=False, dropout=dropout)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv1(x, edge_index).elu()
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

def objective(trial):
    # Hyperparameters to tune
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    hidden_channels = trial.suggest_categorical("hidden_channels", [8, 16, 32])
    heads = trial.suggest_categorical("heads", [1, 4, 8])
    dropout = trial.suggest_float("dropout", 0.3, 0.7)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)

    data = torch.load('processed/graph_data.pt', weights_only=False)
    num_classes = int(data.y.max().item()) + 1
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = GAT(data.num_node_features, num_classes, hidden_channels, heads, dropout).to(device)
    data = data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for epoch in range(100): # Fewer epochs for tuning speed
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
        correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
        acc = int(correct) / int(data.test_mask.sum())
    
    return acc

def run_tuning():
    print("Starting Hyperparameter Optimization with Optuna...")
    if not os.path.exists('processed/graph_data.pt'):
        print("Error: Run 01_data_preparation.py first.")
        return

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20) # 20 trials for demonstration

    print("\nOptimization Complete!")
    print(f"Best Trial Accuracy: {study.best_value:.4f}")
    print("Best Hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    # Save best params
    torch.save(study.best_params, 'processed/best_hyperparams.pt')
    print("\nBest hyperparameters saved to processed/best_hyperparams.pt")

if __name__ == "__main__":
    run_tuning()
