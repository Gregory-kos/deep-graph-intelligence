import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import os

class GAT(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(GAT, self).__init__()
        self.conv1 = GATConv(num_node_features, 8, heads=8, dropout=0.6)
        self.conv2 = GATConv(8 * 8, num_classes, heads=1, concat=False, dropout=0.6)
    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        return x # Return embeddings for t-SNE

def run_tsne():
    print("Extracting embeddings for t-SNE (PubMed)...")
    if not os.path.exists('processed/graph_data.pt') or not os.path.exists('processed/gnn_model.pth'):
        print("Error: Missing data or model. Run 01 and 03 first.")
        return

    data = torch.load('processed/graph_data.pt', weights_only=False)
    num_classes = int(data.y.max().item()) + 1
    
    model = GAT(data.num_node_features, num_classes)
    # Load state dict but we only need the first layer for embeddings
    model.load_state_dict(torch.load('processed/gnn_model.pth', weights_only=False))
    model.eval()

    with torch.no_grad():
        embeddings = model(data.x, data.edge_index)
    
    # Use a subset for faster t-SNE (e.g., 2000 nodes)
    num_tsne_nodes = 2000
    indices = torch.randperm(data.num_nodes)[:num_tsne_nodes]
    x_emb = embeddings[indices].cpu().numpy()
    y_true = data.y[indices].cpu().numpy()

    print(f"Running t-SNE on {num_tsne_nodes} nodes...")
    tsne = TSNE(n_components=2, random_state=42)
    z = tsne.fit_transform(x_emb)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(z[:, 0], z[:, 1], c=y_true, cmap='Set2', s=20, alpha=0.7)
    plt.legend(*scatter.legend_elements(), title="Classes")
    plt.title("t-SNE Visualization of GAT Embeddings (PubMed)")
    plt.axis('off')
    
    plt.savefig('processed/tsne_embeddings.png')
    print("t-SNE visualization saved to processed/tsne_embeddings.png")

if __name__ == "__main__":
    run_tsne()
