import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.datasets import Planetoid
from sklearn.metrics import roc_auc_score, average_precision_score
import os

class GCNEncoder(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCNEncoder, self).__init__()
        self.conv1 = GCNConv(in_channels, 2 * out_channels)
        self.conv2 = GCNConv(2 * out_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        return self.conv2(x, edge_index)

class Net(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Net, self).__init__()
        self.encoder = GCNEncoder(in_channels, out_channels)

    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)

    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=-1)

def train(model, optimizer, data):
    model.train()
    optimizer.zero_grad()
    z = model.encode(data.x, data.train_pos_edge_index)
    pos_out = model.decode(z, data.train_pos_edge_index)
    
    neg_edge_index = torch.randint(0, data.num_nodes, data.train_pos_edge_index.size(), device=data.x.device)
    neg_out = model.decode(z, neg_edge_index)
    
    pos_loss = -torch.log(torch.sigmoid(pos_out) + 1e-15).mean()
    neg_loss = -torch.log(1 - torch.sigmoid(neg_out) + 1e-15).mean()
    loss = pos_loss + neg_loss
    loss.backward()
    optimizer.step()
    return loss.item()

@torch.no_grad()
def test(model, data, pos_edge_index, neg_edge_index):
    model.eval()
    z = model.encode(data.x, data.train_pos_edge_index)
    pos_out = model.decode(z, pos_edge_index)
    neg_out = model.decode(z, neg_edge_index)
    
    y_pred = torch.cat([pos_out, neg_out], dim=0).sigmoid().cpu().numpy()
    y_true = torch.cat([torch.ones(pos_out.size(0)), torch.zeros(neg_out.size(0))], dim=0).cpu().numpy()
    
    return roc_auc_score(y_true, y_pred), average_precision_score(y_true, y_pred)

def run_link_prediction():
    print("Loading data for Link Prediction (Cora)...")
    dataset = Planetoid(root='./data', name='Cora')
    data = dataset[0]

    print("Splitting edges...")
    num_nodes = data.num_nodes
    row, col = data.edge_index
    mask = row < col
    row, col = row[mask], col[mask]
    n_v = int(0.1 * row.size(0))
    n_t = int(0.1 * row.size(0))
    
    perm = torch.randperm(row.size(0))
    row, col = row[perm], col[perm]
    
    data.val_pos_edge_index = torch.stack([row[:n_v], col[:n_v]], dim=0)
    data.test_pos_edge_index = torch.stack([row[n_v:n_v+n_t], col[n_v:n_v+n_t]], dim=0)
    data.train_pos_edge_index = torch.stack([row[n_v+n_t:], col[n_v+n_t:]], dim=0)
    
    data.val_neg_edge_index = torch.randint(0, num_nodes, data.val_pos_edge_index.size())
    data.test_neg_edge_index = torch.randint(0, num_nodes, data.test_pos_edge_index.size())

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(data.num_node_features, 64).to(device)
    data = data.to(device)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=0.01)

    print("Training Link Predictor...")
    for epoch in range(1, 101):
        loss = train(model, optimizer, data)
        if epoch % 20 == 0:
            val_auc, val_ap = test(model, data, data.val_pos_edge_index, data.val_neg_edge_index)
            print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Val AUC: {val_auc:.4f}')

    test_auc, test_ap = test(model, data, data.test_pos_edge_index, data.test_neg_edge_index)
    print(f'\nFinal Test AUC: {test_auc:.4f}')
    
    if not os.path.exists('processed'): os.makedirs('processed')
    torch.save(model.state_dict(), 'processed/link_predictor.pth')
    print("Link Prediction model saved to processed/link_predictor.pth")

if __name__ == "__main__":
    run_link_prediction()
