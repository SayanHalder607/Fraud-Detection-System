# ml/gnn_fraud_detector.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import networkx as nx
import os

# Check if torch_geometric is available
try:
    from torch_geometric.nn import GCNConv, SAGEConv, GATConv
    from torch_geometric.data import Data
    HAS_GEOMETRIC = True
except ImportError:
    HAS_GEOMETRIC = False
    print("Warning: torch_geometric not installed. Using fallback GNN implementation.")

if HAS_GEOMETRIC:
    class FraudGNN(nn.Module):
        """Graph Neural Network for Fraud Detection"""
        def __init__(self, in_channels, hidden_channels, out_channels, conv_type='sage'):
            super().__init__()
            
            if conv_type == 'gcn':
                self.conv1 = GCNConv(in_channels, hidden_channels)
                self.conv2 = GCNConv(hidden_channels, out_channels)
            elif conv_type == 'sage':
                self.conv1 = SAGEConv(in_channels, hidden_channels)
                self.conv2 = SAGEConv(hidden_channels, out_channels)
            else:  # GAT
                self.conv1 = GATConv(in_channels, hidden_channels, heads=4)
                self.conv2 = GATConv(hidden_channels * 4, out_channels, heads=1)
            
            self.dropout = nn.Dropout(0.3)
        
        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)
            x = self.conv2(x, edge_index)
            return torch.sigmoid(x)
else:
    class FraudGNN(nn.Module):
        """Fallback simple GNN using linear layers"""
        def __init__(self, in_channels, hidden_channels, out_channels, conv_type='sage'):
            super().__init__()
            self.fc1 = nn.Linear(in_channels, hidden_channels)
            self.fc2 = nn.Linear(hidden_channels, out_channels)
            self.dropout = nn.Dropout(0.3)
        
        def forward(self, x, edge_index=None):
            x = self.fc1(x)
            x = F.relu(x)
            x = self.dropout(x)
            x = self.fc2(x)
            return torch.sigmoid(x)

def build_graph_data(transactions_df):
    """Convert transaction data to graph format"""
    
    # Build NetworkX graph first
    G = nx.DiGraph()
    
    # Add nodes (accounts) and edges (transactions)
    for _, row in transactions_df.iterrows():
        G.add_node(row['from_account'], fraud_label=row['is_fraud'])
        G.add_node(row['to_account'], fraud_label=row['is_fraud'])
        G.add_edge(row['from_account'], row['to_account'], 
                   amount=row['amount'], timestamp=row['timestamp'])
    
    # Create node features
    nodes = list(G.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    
    # Simple node features (degree, transaction count)
    node_features = []
    for node in nodes:
        features = [
            G.in_degree(node),
            G.out_degree(node),
            sum(G[node][neigh].get('amount', 0) for neigh in G.neighbors(node)),
            len(list(G.predecessors(node))),
            len(list(G.successors(node)))
        ]
        node_features.append(features)
    
    # Create edge index
    edge_index = []
    for u, v in G.edges():
        edge_index.append([node_to_idx[u], node_to_idx[v]])
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    node_features = torch.tensor(node_features, dtype=torch.float)
    
    if HAS_GEOMETRIC:
        return Data(x=node_features, edge_index=edge_index)
    else:
        return {'x': node_features, 'edge_index': edge_index}

# Train the GNN
def train_gnn(data, epochs=100):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FraudGNN(in_channels=5, hidden_channels=32, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.BCELoss()
    
    if HAS_GEOMETRIC:
        data = data.to(device)
        x, edge_index = data.x, data.edge_index
    else:
        x = data['x'].to(device)
        edge_index = data['edge_index'].to(device)
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index)
        # For demo, create dummy labels (replace with actual labels)
        loss = criterion(out, torch.ones_like(out) * 0.1)
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.4f}')
    
    return model

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    df = pd.read_csv(os.path.join(data_dir, 'transactions.csv'))
    data = build_graph_data(df.head(1000))  # Start with subset
    model = train_gnn(data)
    print("GNN Model Trained!")
