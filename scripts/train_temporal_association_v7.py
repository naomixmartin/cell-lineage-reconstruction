import torch
import torch.nn as nn
import train_temporal_association_v2 as v2
from train_temporal_association_v6 import run_experiment

GRAPH_DIM = 64
GRAPH_LAYERS = 2
EDGE_DIM = 4


class GraphMessageLayer(nn.Module):
    def __init__(self, node_dim, edge_dim):
        super().__init__()

        self.message = nn.Sequential(nn.Linear(2 * node_dim + edge_dim, node_dim), nn.ReLU(inplace=True), nn.Linear(node_dim, node_dim))
        self.update = nn.Sequential(nn.Linear(2 * node_dim, node_dim), nn.ReLU(inplace=True))
        self.normalization = nn.LayerNorm(node_dim)

    def forward(self, nodes, edge_features, adjacency, node_mask):
        num_nodes = nodes.shape[0]

        receiver = nodes[:, None, :].expand(-1, num_nodes, -1)
        sender = nodes[None, :, :].expand(num_nodes, -1, -1)

        messages = self.message(torch.cat([receiver, sender, edge_features], dim=-1))

        weights = adjacency.unsqueeze(-1).to(nodes.dtype)
        aggregated = (messages * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

        update = self.update(torch.cat([nodes, aggregated], dim=-1))
        nodes = self.normalization(nodes + update)

        return nodes * node_mask.unsqueeze(-1).to(nodes.dtype)


class CellGraphAssociationModel(v2.MotherCentricAssociationModel):
    def __init__(self, normalization="batchnorm", norm_groups=8, dropout=0.3):
        super().__init__(normalization, norm_groups, dropout)

        self.node_projection = nn.Sequential(nn.Linear(v2.EMBEDDING_DIM + 6, GRAPH_DIM), nn.ReLU(inplace=True))

        self.graph_layers = nn.ModuleList([GraphMessageLayer(GRAPH_DIM, EDGE_DIM) for _ in range(GRAPH_LAYERS)])

        self.classifier = nn.Sequential(nn.Linear(v2.HIDDEN_DIM + 3 * GRAPH_DIM, 64), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(64, 1))

    def encode_graph(self, tracks, geometry):
        visibility = geometry[..., 3]
        visible_count = visibility.sum(dim=0).unsqueeze(-1)
        denominator = visible_count.clamp_min(1.0)

        node_mask = visible_count.squeeze(-1) > 0

        mean_tracks = (tracks * visibility.unsqueeze(-1)).sum(dim=0) / denominator

        mean_geometry = (geometry[..., :3] * visibility.unsqueeze(-1)).sum(dim=0) / denominator

        visible_fraction = visibility.mean(dim=0).unsqueeze(-1)

        time_coordinates = torch.linspace(0.0, 1.0, steps=geometry.shape[0], device=geometry.device, dtype=geometry.dtype).unsqueeze(-1)

        mean_time = (visibility * time_coordinates).sum(dim=0).unsqueeze(-1) / denominator

        mother_flag = torch.zeros((tracks.shape[1], 1), device=tracks.device, dtype=tracks.dtype)
        mother_flag[0] = 1.0

        positions = torch.cat([mean_geometry, mean_time], dim=-1)

        node_features = torch.cat([mean_tracks, positions, visible_fraction, mother_flag], dim=-1)

        nodes = self.node_projection(node_features)
        nodes = nodes * node_mask.unsqueeze(-1).to(nodes.dtype)

        edge_features = positions[None, :, :] - positions[:, None, :]

        num_nodes = nodes.shape[0]
        adjacency = node_mask[:, None] & node_mask[None, :]
        adjacency = adjacency & ~torch.eye(num_nodes, device=nodes.device, dtype=torch.bool)

        for layer in self.graph_layers:
            nodes = layer(nodes, edge_features, adjacency, node_mask)

        return nodes

    def score_pairs(self, context, tracks, geometry, pairs, graph_nodes):
        daughter_a = tracks[:, pairs[:, 0]]
        daughter_b = tracks[:, pairs[:, 1]]

        mother = tracks[:, 0:1].expand(-1, len(pairs), -1)
        context = context[:, None].expand(-1, len(pairs), -1)

        geometry_a = geometry[:, pairs[:, 0]]
        geometry_b = geometry[:, pairs[:, 1]]

        pair_features = torch.cat([context, mother, daughter_a + daughter_b, torch.abs(daughter_a - daughter_b), geometry_a + geometry_b, torch.abs(geometry_a - geometry_b)], dim=-1)

        embeddings = self.pair_projection(pair_features).transpose(0, 1).contiguous()

        _, hidden = self.gru(embeddings)
        temporal_embedding = hidden[-1]

        graph_mother = graph_nodes[0:1].expand(len(pairs), -1)
        graph_a = graph_nodes[pairs[:, 0]]
        graph_b = graph_nodes[pairs[:, 1]]

        graph_embedding = torch.cat([graph_mother, graph_a + graph_b, torch.abs(graph_a - graph_b)], dim=-1)

        fused = torch.cat([temporal_embedding, graph_embedding], dim=-1)

        return self.classifier(fused).squeeze(-1)

    def forward(self, images, masks, geometry, pairs):
        features = self.encoder(images)
        context = self.context_projection(features)
        tracks = self.encode_tracks(features, masks, geometry)

        graph_nodes = self.encode_graph(tracks, geometry)

        scores = []

        for start in range(0, len(pairs), v2.PAIR_CHUNK_SIZE):
            chunk = pairs[start:start + v2.PAIR_CHUNK_SIZE]
            scores.append(self.score_pairs(context, tracks, geometry, chunk, graph_nodes))

        return torch.cat(scores)


if __name__ == "__main__":
    run_experiment(CellGraphAssociationModel, "v7", "mother_centric_cell_gnn_v7", {"graph_dim": GRAPH_DIM, "graph_layers": GRAPH_LAYERS, "edge_dim": EDGE_DIM, "graph_type": "fully_connected_visible_tracks", "message_aggregation": "mean", "candidate_temporal_encoder": "gru"})