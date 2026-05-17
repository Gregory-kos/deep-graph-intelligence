import torch
import matplotlib.pyplot as plt
from torch_geometric.explain import Explainer, GNNExplainer
import os
import sys

# Define GAT architecture for explanation
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class GAT(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(GAT, self).__init__()
        self.conv1 = GATConv(num_node_features, 8, heads=8, dropout=0.6)
        self.conv2 = GATConv(8 * 8, num_classes, heads=1, concat=False, dropout=0.6)

    def forward(self, x, edge_index):
        # Explainer requires forward to match its expectations
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

def run_explainer():
    print("Loading data and GAT model for explanation...")
    if not os.path.exists('processed/graph_data.pt') or not os.path.exists('processed/gnn_model.pth'):
        print("Error: Run 01_data_preparation.py and 03_gnn_model.py first.")
        return

    data = torch.load('processed/graph_data.pt', weights_only=False)
    num_classes = int(data.y.max().item()) + 1
    
    # Initialize model
    model = GAT(data.num_node_features, num_classes)
    model.load_state_dict(torch.load('processed/gnn_model.pth', weights_only=False))
    model.eval()

    # Initialize Explainer
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200),
        explanation_type='model',
        node_mask_type='attributes',
        edge_mask_type='object',
        model_config=dict(
            mode='multiclass_classification',
            task_level='node',
            return_type='log_probs',
        ),
    )

    # Pick a node to explain
    node_index = 10
    print(f"Generating GAT explanation for node {node_index}...")
    
    explanation = explainer(data.x, data.edge_index, index=node_index)

    print(f"Explanation generated.")

    # Visualize the explanation subgraph
    plt.figure(figsize=(10, 7))
    explanation.visualize_graph('processed/node_explanation_gat.png', backend='networkx')
    print("GAT Explanation subgraph saved to processed/node_explanation_gat.png")
    
    # Feature importance
    plt.figure(figsize=(10, 5))
    explanation.visualize_feature_importance('processed/feature_importance_gat.png', top_k=10)
    print("GAT Feature importance saved to processed/feature_importance_gat.png")

if __name__ == "__main__":
    run_explainer()
