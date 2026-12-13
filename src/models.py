import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GINEConv, global_add_pool


def mlp(sizes, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class KwhOutput(nn.Module):
    """softplus(z) * scale (kWh, >= 0), returned as log1p to match the training target."""

    def __init__(self, scale):
        super().__init__()
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, z):
        return torch.log1p(F.softplus(z) * self.scale)


class GINE(nn.Module):
    def __init__(self, in_dim, edge_dim, hidden=64, layers=3, out_dim=2, train_eps=True, residual=True,
                 pool_scale=0.01, out_scale=(1000.0, 100.0)):
        super().__init__()
        self.out = KwhOutput(out_scale[:out_dim])
        self.encode = mlp([in_dim, hidden, hidden], last_act=True)
        self.convs = nn.ModuleList(
            [GINEConv(mlp([hidden, hidden, hidden]), train_eps=train_eps, edge_dim=edge_dim) for _ in range(layers)])
        self.residual, self.pool_scale = residual, pool_scale
        self.head = mlp([hidden, hidden, out_dim])

    def forward(self, data):
        h = self.encode(data.x)
        for conv in self.convs:
            m = F.relu(conv(h, data.edge_index, data.edge_attr))
            h = h + m if self.residual else m
        g = global_add_pool(h, data.batch) * self.pool_scale   # sum over buses; fixed scale keeps sizes moderate
        return self.out(self.head(g))


class DeepSets(nn.Module):
    def __init__(self, in_dim, hidden=64, layers=3, out_dim=2, pool_scale=0.01, out_scale=(1000.0, 100.0)):
        super().__init__()
        self.out = KwhOutput(out_scale[:out_dim])
        self.phi = mlp([in_dim] + [hidden] * (layers + 1), last_act=True)   # same depth as encoder + 3 layers
        self.pool_scale = pool_scale
        self.head = mlp([hidden, hidden, out_dim])

    def forward(self, data):
        g = global_add_pool(self.phi(data.x), data.batch) * self.pool_scale
        return self.out(self.head(g))



def build_model(name, in_dim, edge_dim, cfg, out_dim, use_flag=True):
    m, t = cfg["model"], cfg["training"]
    kw = dict(hidden=m["hidden_dim"], layers=m["num_layers"], out_dim=out_dim, pool_scale=t["pool_scale"],
              out_scale=tuple(t["output_scale_kwh"]))
    if name == "gine":
        return GINE(in_dim, edge_dim, train_eps=m["train_eps"], residual=m["residual_connections"], **kw)
    if name == "deepsets":
        return DeepSets(in_dim, **kw)
    raise ValueError(f"unknown model {name}")


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
