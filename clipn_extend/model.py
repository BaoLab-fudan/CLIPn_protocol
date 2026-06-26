import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, x_dim, z_dim):
        # x_dim: dimension of the input feature
        # z_dim: dimension of the latent
        super(Encoder, self).__init__()
        self.z_dim = z_dim
        self.x_dim = x_dim

        # Vanilla MLP
        self.net = nn.Sequential(
            nn.Linear(self.x_dim, 1024),

            nn.Linear(1024, 512),

            nn.Linear(512, 128),

            nn.Linear(128, self.z_dim),

        )

    def forward(self, x):
        latent = self.net(x)

        return latent  # Return a factorized Normal distribution


class Decoder(nn.Module):
    def __init__(self, x_dim, z_dim):
        super(Decoder, self).__init__()
        self.x_dim = x_dim
        self.z_dim = z_dim

        # Vanilla MLP
        self.net = nn.Sequential(
            nn.Linear(self.z_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Linear(128, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),

            nn.Linear(1024, self.x_dim)
        )

    def forward(self, z):
        x = self.net(z)
        return x


class Encoder_transformer(nn.Module):
    """
    Encoders for input with nxp shape
    """

    def __init__(self, embed_dim=512, num_heads=8, output_dim=512, dropout=0.1):
        super(Encoder_transformer, self).__init__()

        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.linear1 = nn.Linear(embed_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(output_dim, embed_dim)

    def forward(self, src):
        src = src.transpose(0, 1)
        src = self.self_attn(src, src, src)[0]

        src = src.transpose(0, 1)
        src = self.linear1(src)
        src = self.dropout(src)
        src = self.linear2(src)

        return src


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)
