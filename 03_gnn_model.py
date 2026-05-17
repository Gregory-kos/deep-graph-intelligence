import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.datasets import Planetoid
import os

class GAT(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(GAT, self).__init__()
        # 8 Attention heads for the first layer
        self.conv1 = GATConv(num_node_features, 8, heads=8, dropout=0.6)
        # Second layer: multi-head attention is averaged
        self.conv2 = GATConv(8 * 8, num_classes, heads=1, concat=False, dropout=0.6)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv2(x, edge_index)

        return F.log_softmax(x, dim=1)

def train_model():
    print("Loading data for GAT training (PubMed)...")
    if not os.path.exists('processed/graph_data.pt'):
        dataset = Planetoid(root='./data', name='PubMed')
        data = dataset[0]
    else:
        data = torch.load('processed/graph_data.pt', weights_only=False)

    num_classes = int(data.y.max().item()) + 1
    num_nodes = data.num_nodes
    
    # Create masks (Cora usually has them, but we create custom ones for consistency)
    indices = torch.randperm(num_nodes)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    
    train_size = int(0.8 * num_nodes)
    train_mask[indices[:train_size]] = True
    test_mask[indices[train_size:]] = True
    
    data.train_mask = train_mask
    data.test_mask = test_mask

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GAT(data.num_node_features, num_classes).to(device)
    data = data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)

    model.train()
    print("Starting training (GAT with Attention)...")
    for epoch in range(200):
        optimizer.zero_grad()
        out = model(data)
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            print(f'Epoch {epoch:03d}, Loss: {loss.item():.4f}')

    model.eval()
    pred = model(data).argmax(dim=1)
    correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
    acc = int(correct) / int(data.test_mask.sum())
    
    print(f'\nGAT Accuracy: {acc:.4f}')
    
    # Save the model
    if not os.path.exists('processed'): os.makedirs('processed')
    torch.save(model.state_dict(), 'processed/gnn_model.pth')
    print("GAT Model saved to processed/gnn_model.pth")

if __name__ == "__main__":
    train_model()
