"""PyTorch-only Part-Zoom modules, imported lazily for training and GPU inference."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class SpatialPartLocalizer(nn.Module):
    def __init__(self, in_dim: int = 768, hidden: int = 256, num_classes: int = 6):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Conv2d(in_dim, hidden, 1)
        self.dw_conv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.pw_conv = nn.Conv2d(hidden, hidden, 1)
        self.head = nn.Conv2d(hidden, num_classes, 1)

    def forward(self, x: torch.Tensor, g: int) -> torch.Tensor:
        b, _, d = x.shape
        h = F.gelu(self.in_proj(self.norm(x).transpose(1, 2).reshape(b, d, g, g)))
        h = h + F.gelu(self.pw_conv(F.gelu(self.dw_conv(h))))
        return self.head(h).flatten(2).transpose(1, 2)


class PartZoom5ChimeraNet(nn.Module):
    """5-stream [full, fg, head, body, append] anchored residual + Chimera consistency verifier."""

    def __init__(self, n_classes: int, dim: int = 768, hidden: int = 256, out_dim: int = 256):
        super().__init__()
        self.n_classes = n_classes
        make_adapter = lambda: nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.adapts = nn.ModuleList([make_adapter() for _ in range(5)])
        for adapter in self.adapts:
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)
        self.projs = nn.ModuleList([nn.Linear(dim, out_dim) for _ in range(5)])
        self.heads = nn.ParameterList(
            [nn.Parameter(torch.randn(n_classes, out_dim) * 0.05) for _ in range(5)]
        )
        self.scale = nn.Parameter(torch.tensor(16.0))
        self.stream_w = nn.Parameter(torch.tensor([1.0, 0.65, 0.75, 0.45, 0.40]))
        self.verifier = nn.Sequential(
            nn.Linear(22, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )

    def _embeddings(self, x5: torch.Tensor):
        ad = torch.stack(
            [
                F.normalize(x5[:, i] + 0.30 * self.adapts[i](x5[:, i]), dim=-1)
                for i in range(5)
            ],
            dim=1,
        )
        emb = torch.stack(
            [F.normalize(self.projs[i](ad[:, i]), dim=-1) for i in range(5)],
            dim=1,
        )
        return ad, emb

    def encode(self, x5: torch.Tensor):
        ad, emb = self._embeddings(x5)
        anchor = (1.0 - (ad * x5).sum(dim=-1)).mean()
        return ad, emb, anchor

    def _logits(self, emb, vis5, drop_mask=None):
        sc = self.scale.clamp(4.0, 32.0)
        all_l = torch.stack(
            [
                sc * (emb[:, i] @ F.normalize(self.heads[i], dim=-1).T)
                for i in range(5)
            ],
            dim=1,
        )
        eff_v = vis5 * drop_mask if drop_mask is not None else vis5
        sw = F.softplus(self.stream_w)[None, :] * eff_v
        j_l = (
            all_l
            * (sw / sw.sum(dim=1, keepdim=True).clamp_min(1e-6))[:, :, None]
        ).sum(dim=1)
        return all_l, j_l, sc

    def infer_logits(self, x5: torch.Tensor, vis5: torch.Tensor):
        """The fusion head consumes joint logits and derives its own confidence."""
        _, emb = self._embeddings(x5)
        return self._logits(emb, vis5)[1]

    def score(self, emb: torch.Tensor, vis5: torch.Tensor, drop_mask: torch.Tensor | None = None):
        all_l, j_l, sc = self._logits(emb, vis5, drop_mask)
        b = emb.shape[0]
        idx = torch.arange(b, device=emb.device)
        pred_c = j_l.argmax(dim=1)
        match_c = (all_l[idx, :, pred_c] / sc) * vis5
        top2 = all_l.topk(2, dim=-1).values
        margin = ((top2[:, :, 0] - top2[:, :, 1]) / sc) * vis5
        pn = F.normalize(all_l.softmax(dim=-1), dim=-1)
        agree_full = (pn[:, 1:] * pn[:, :1]).sum(dim=-1) * vis5[:, 1:]
        hb_agree = (pn[:, 2] * pn[:, 3]).sum(dim=-1, keepdim=True) * (
            vis5[:, 2:3] * vis5[:, 3:4]
        )
        jp = j_l.softmax(dim=-1)
        jent = -(jp * jp.clamp_min(1e-7).log()).sum(dim=-1, keepdim=True) / math.log(
            self.n_classes
        )
        jmax = j_l.max(dim=-1, keepdim=True).values / sc
        vf = torch.cat([vis5, match_c, margin, agree_full, hb_agree, jmax, jent], dim=-1)
        return all_l, j_l, self.verifier(vf).squeeze(-1)
