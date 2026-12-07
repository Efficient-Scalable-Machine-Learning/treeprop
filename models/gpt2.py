import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# Enable optimized attention without returning attention weights.
_FAST_ATTN = os.environ.get("TREEPROP_FAST_ATTN", "0") == "1"

class GPT2Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, use_mlp=True):
        super().__init__()
        self.use_mlp = use_mlp
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, bias=True, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        if use_mlp:
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout)
            )
        else:
            self.mlp = None
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        B, T, _ = x.shape
        causal_mask = torch.triu(
            torch.full((T, T), float('-inf'), device=x.device),
            diagonal=1
        )
        h = self.ln1(x)
        attn_out, _ = self.self_attn(h, h, h, attn_mask=causal_mask,
                                     need_weights=not _FAST_ATTN)
        x = x + self.dropout(attn_out)
        if self.use_mlp:
            x = x + self.mlp(self.ln2(x))
        return x

class GPT2TransformerLM(nn.Module):
    """
    Simple causal LM built from stacked GPT-2 blocks.
    Standard sequential Transformer language model.

    - token + position embeddings
    - N x GPT-2 Block
    - LayerNorm
    - LM head (optionally tied to embeddings)
    """

    def __init__(
        self,
        vocab_size: int,
        n_layers: int = 6,
        n_hidden: int = 512,
        n_heads: int = 8,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
        use_mlp: bool = True,
        tie_weights: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.n_hidden = n_hidden
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len

        # Embeddings
        self.tok_emb = nn.Embedding(vocab_size, n_hidden)
        self.pos_emb = nn.Embedding(max_seq_len, n_hidden)
        self.drop = nn.Dropout(dropout)
        self.emb_norm = nn.LayerNorm(n_hidden)

        # Stack of GPT2Blocks
        self.blocks = nn.ModuleList()

        for _ in range(n_layers):
            self.blocks.append(
                GPT2Block(
                    d_model=n_hidden,
                    n_heads=n_heads,
                    d_ff=4 * n_hidden,
                    dropout=dropout,
                    use_mlp=use_mlp,
                )
            )
        # Final layer norm
        self.ln_f = nn.LayerNorm(n_hidden)

        # LM head
        self.lm_head = nn.Linear(n_hidden, vocab_size, bias=False)

        # Optional weight tying
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, input_ids, labels=None, ignore_index: int = -100):
        """
        input_ids: [B, T]
        labels   : [B, T] or None
        """
        device = input_ids.device
        B, T = input_ids.shape
        assert (
            T <= self.max_seq_len
        ), f"Sequence length {T} exceeds max_seq_len {self.max_seq_len}"

        pos = torch.arange(0, T, device=device).unsqueeze(0)  # [1, T]
        h = self.tok_emb(input_ids) + self.pos_emb(pos)       # [B, T, H]
        h = self.emb_norm(self.drop(h))

        for block in self.blocks:
            h = block(h)
        h = self.ln_f(h)
        logits = self.lm_head(h)  # [B, T, V]

        loss = None
        if labels is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(
                logits.view(-1, V),
                labels.view(-1),
                ignore_index=ignore_index,
            )

        return logits, loss