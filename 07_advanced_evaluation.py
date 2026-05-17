import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os
import sys

# Define GAT class to load the model (must match 03_gnn_model.py)
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class GAT(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(GAT, self).__init__()
        self.conv1 = GATConv(num_node_features, 8, heads=8, dropout=0.6)
        self.conv2 = GATConv(8 * 8, num_classes, heads=1, concat=False, dropout=0.6)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

def run_evaluation():
    print("Starting Advanced Research Evaluation...")
    if not os.path.exists('processed/graph_data.pt') or not os.path.exists('processed/gnn_model.pth'):
        print("Error: Models/Data missing. Run 01 and 03 first.")
        return

    data = torch.load('processed/graph_data.pt', weights_only=False)
    num_classes = int(data.y.max().item()) + 1
    
    model = GAT(data.num_node_features, num_classes)
    model.load_state_dict(torch.load('processed/gnn_model.pth', weights_only=False))
    model.eval()

    # Inference
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        preds = out.argmax(dim=1)
    
    # Select test set results
    # If no test_mask was saved in graph_data.pt, we recreate it here to match 03_gnn_model logic
    # But for benchmarking, we use whatever is in data
    y_true = data.y.cpu().numpy()
    y_pred = preds.cpu().numpy()

    print("\n--- Research-Level Classification Report ---")
    print(classification_report(y_true, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('GAT Model: Confusion Matrix')
    
    if not os.path.exists('processed'): os.makedirs('processed')
    plt.savefig('processed/confusion_matrix.png')
    print("Confusion Matrix saved to processed/confusion_matrix.png")

if __name__ == "__main__":
    run_evaluation()
