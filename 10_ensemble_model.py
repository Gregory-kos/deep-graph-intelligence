import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.datasets import Planetoid
import os
import numpy as np
from sklearn.metrics import accuracy_score

# 1. GCN Model
class GCN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(num_node_features, 16)
        self.conv2 = GCNConv(16, num_classes)
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

# 2. GAT Model
class GAT(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(GAT, self).__init__()
        self.conv1 = GATConv(num_node_features, 8, heads=8, dropout=0.6)
        self.conv2 = GATConv(8 * 8, num_classes, heads=1, concat=False, dropout=0.6)
    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.6, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

def train_individual_model(model, data, epochs=200):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
    model.eval()
    return model

def run_ensemble():
    print("Loading data for Ensemble training (PubMed)...")
    if not os.path.exists('processed/graph_data.pt'):
        dataset = Planetoid(root='./data', name='PubMed')
        data = dataset[0]
    else:
        data = torch.load('processed/graph_data.pt', weights_only=False)

    num_classes = int(data.y.max().item()) + 1
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)

    # Train GCN
    print("Training GCN component...")
    gcn_model = GCN(data.num_node_features, num_classes).to(device)
    gcn_model = train_individual_model(gcn_model, data)
    
    # Train GAT
    print("Training GAT component...")
    gat_model = GAT(data.num_node_features, num_classes).to(device)
    gat_model = train_individual_model(gat_model, data)

    # Soft Voting Ensemble
    print("Evaluating Ensemble (GCN + GAT)...")
    with torch.no_grad():
        gcn_out = F.softmax(gcn_model(data.x, data.edge_index), dim=1)
        gat_out = F.softmax(gat_model(data.x, data.edge_index), dim=1)
        
        # Average probabilities
        ensemble_out = (gcn_out + gat_out) / 2
        ensemble_preds = ensemble_out.argmax(dim=1)
        
        gcn_preds = gcn_out.argmax(dim=1)
        gat_preds = gat_out.argmax(dim=1)

    # Calculate Accuracies
    y_test = data.y[data.test_mask].cpu().numpy()
    gcn_acc = accuracy_score(y_test, gcn_preds[data.test_mask].cpu().numpy())
    gat_acc = accuracy_score(y_test, gat_preds[data.test_mask].cpu().numpy())
    ensemble_acc = accuracy_score(y_test, ensemble_preds[data.test_mask].cpu().numpy())

    print(f"\nResults on PubMed Test Set:")
    print(f"GCN Accuracy: {gcn_acc:.4f}")
    print(f"GAT Accuracy: {gat_acc:.4f}")
    print(f"Ensemble Accuracy: {ensemble_acc:.4f}")

    # Save ensemble stats
    ensemble_results = {
        'gcn_acc': gcn_acc,
        'gat_acc': gat_acc,
        'ensemble_acc': ensemble_acc
    }
    torch.save(ensemble_results, 'processed/ensemble_stats.pt')
    print("\nEnsemble stats saved to processed/ensemble_stats.pt")

if __name__ == "__main__":
    run_ensemble()
