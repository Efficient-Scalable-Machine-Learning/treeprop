import torch
import torch.nn as nn

class PatchEmbed(nn.Module):
    def __init__(self, img_size, patch_size, in_chans, hidden_dim):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Sequential(
            nn.Linear(in_chans * patch_size * patch_size, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        if x.dtype != torch.float32:
            x = x.float() / 255.0
        p = self.patch_size
        # [B, C, H, W] -> [B, N, C*p*p]
        x = x.unfold(2, p, p).unfold(3, p, p)
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()
        x = x.view(x.size(0), -1, x.size(3) * p * p)
        # [B, N, E]
        x = self.proj(x)
        return x


class ViTBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, use_mlp=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(d_model)
        if use_mlp:
            self.mlp = nn.Sequential(
                nn.Linear(d_model, 2 * d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * d_model, d_model),
                nn.Dropout(dropout),
            )
        else:
            self.mlp = None

    def forward(self, x):
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        if self.mlp is not None:
            x = x + self.mlp(self.ln2(x))
        return x

class NormalViT(nn.Module):
    def __init__(
        self,
        img_size=32,
        patch_size=4,
        num_classes=10,
        n_layers=3,
        hidden_dim=128,
        n_heads=4,
        dropout=0.1,
    ):
        super().__init__()

        num_patches = (img_size // patch_size) ** 2

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            hidden_dim=hidden_dim,
        )

        self.pos_emb = nn.Parameter(torch.zeros(1, num_patches, hidden_dim))
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            ViTBlock(hidden_dim, n_heads, dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, images):
        x = self.patch_embed(images)
        x = x + self.pos_emb[:, :x.size(1), :]
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        pooled = x.mean(dim=1)
        logits = self.head(pooled)
        return logits