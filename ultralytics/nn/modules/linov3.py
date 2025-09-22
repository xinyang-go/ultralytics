import torch
import torch.nn as nn

from .head import Segment


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def sinkhorn_knopp(score, num_iters=100, epsilon=1e-6):
    for _ in range(num_iters):
        score = score - (torch.logsumexp(score, dim=-1, keepdim=True) + epsilon)
        score = score - (torch.logsumexp(score, dim=-2, keepdim=True) + epsilon)
    return torch.exp(score)


class RotaryPositionEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        tile_size: int = 8,
        base: float = 100.0,
        normalize_coords: str = "separate",
    ):
        super().__init__()
        assert embed_dim % (4 * num_heads) == 0
        head_dim = embed_dim // num_heads
        self.tile_size = tile_size
        self.base = base
        self.normalize_coords = normalize_coords
        self.register_buffer(
            "periods",
            torch.empty(head_dim // 4),
            persistent=True,
        )
        self.periods.data = self.base ** (
            2 * torch.arange(head_dim // 4) / (head_dim // 2)
        )  # [D//4]

    def forward(self, *, H: int, W: int):
        device = self.periods.device
        dtype = self.periods.dtype
        dd = {"device": device, "dtype": dtype}

        # Prepare coords in range [-1, +1]
        if self.normalize_coords == "max":
            max_HW = max(H, W)
            coords_h = torch.arange(0.5, H, **dd) / max_HW  # [H]
            coords_w = torch.arange(0.5, W, **dd) / max_HW  # [W]
        elif self.normalize_coords == "min":
            min_HW = min(H, W)
            coords_h = torch.arange(0.5, H, **dd) / min_HW  # [H]
            coords_w = torch.arange(0.5, W, **dd) / min_HW  # [W]
        elif self.normalize_coords == "separate":
            coords_h = torch.arange(0.5, H, **dd) / H  # [H]
            coords_w = torch.arange(0.5, W, **dd) / W  # [W]
        else:
            raise ValueError(f"Unknown normalize_coords: {self.normalize_coords}")
        coords = torch.stack(
            torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1
        )  # [H, W, 2]
        coords = coords.flatten(0, 1)  # [HW, 2]
        coords = 2.0 * coords - 1.0  # Shift range [0, 1] to [-1, +1]

        # Prepare angles and sin/cos
        angles = (
            2 * torch.pi * coords[:, :, None] / self.periods[None, None, :]
        )  # [HW, 2, D//4]
        angles = angles.flatten(1, 2)  # [HW, D//2]
        angles = angles.tile(2)  # [HW, D]
        cos = torch.cos(angles)  # [HW, D]
        sin = torch.sin(angles)  # [HW, D]
        rotary_emb = torch.stack((sin, cos), dim=0)  # [2, HW, D]
        # [2, tH, T, tW, T, D]
        rotary_emb = rotary_emb.reshape(
            2,
            H // self.tile_size,
            self.tile_size,
            W // self.tile_size,
            self.tile_size,
            -1,
        )
        # [2, tH * tW, T*T, D]
        rotary_emb = rotary_emb.permute(0, 1, 3, 2, 4, 5).reshape(
            2, -1, self.tile_size**2, rotary_emb.shape[-1]
        )
        return rotary_emb  # [2, N, T, D]


class LinoV3Block(nn.Module):
    def __init__(self, c1, cm, num_experts, num_heads, block_size=64, dropout_p=0.0):
        super().__init__()
        expert_dim = cm // num_experts
        self.num_experts = num_experts
        self.num_heads = num_heads
        self.dropout_p = dropout_p
        self.block_size = block_size
        self.router_w = nn.Parameter(torch.empty(c1, 2 * num_experts))
        self.qkv_proj_w = nn.Parameter(torch.empty(num_experts, 3 * expert_dim, c1))
        self.out_proj_w = nn.Parameter(torch.empty(num_experts, expert_dim, c1))
        self.up_proj_w = nn.Parameter(torch.empty(num_experts, expert_dim, c1))
        self.down_proj_w = nn.Parameter(torch.empty(num_experts, expert_dim, c1))
        nn.init.xavier_normal_(self.router_w)
        nn.init.xavier_normal_(self.qkv_proj_w)
        nn.init.xavier_normal_(self.out_proj_w)
        nn.init.xavier_normal_(self.up_proj_w)
        nn.init.xavier_normal_(self.down_proj_w)

    def forward(self, x, rotary_emb):
        """
        x: (B, N, T, C)
        rotary_emb: [sin,cos](2, N, T, D)
        """
        route_attn, route_ffn = self.route(x)
        x = x + self.attn(self.norm(x), rotary_emb, *route_attn)
        x = x + self.ffn(self.norm(x), *route_ffn)
        return x

    def norm(self, x, eps=1e-6):
        """
        x: (B, N, T, C)
        """
        x = x.reshape(*x.shape[:-1], -1, self.block_size)
        x = x * x.square().mean(-1, keepdim=True).add(eps).rsqrt()
        x = x.reshape(*x.shape[:-2], -1)
        return x

    def route(self, x):
        """
        x: (B, N, T, C)
        """
        # (B, N, T, E) -> (B, N, 2*E)
        logits = (x @ self.router_w).mean(dim=-2)
        # (B, N, 2, E)
        logits = logits.reshape(*logits.shape[:-1], 2, self.num_experts)
        # (B, N, E), (B, N, E)
        logits_attn, logits_ffn = logits.unbind(-2)
        # (B, N, E)
        scores_attn = sinkhorn_knopp(logits_attn)
        # (B, N, E)
        scores_ffn = sinkhorn_knopp(logits_ffn)
        # (B, N, H)
        return (
            torch.topk(scores_attn, self.num_heads, dim=-1, sorted=False),
            torch.topk(scores_ffn, self.num_heads, dim=-1, sorted=False),
        )

    def attn(self, x, rotary_emb, topk_values, topk_indices):
        """
        x: (B, N, T, C)
        rotary_emb: [sin,cos](N, T, D)
        topk_values: (B, N, H)
        topk_indices: (B, N, H)
        """
        # (B, N, H, 3*D, C)
        qkv_proj = self.qkv_proj_w[topk_indices]
        # (B, N, C, H*3*D)
        qkv_proj = qkv_proj.permute(0, 1, 4, 2, 3).flatten(-2, -1)
        # (B, N, T, H*3*D)
        qkv = x @ qkv_proj
        # (B, N, T, H, 3, D)
        qkv = qkv.reshape(*qkv.shape[:-1], self.num_heads, 3, -1)
        # (B, N, H, T, 3, D) -> 3 * (B, N, H, T, D)
        q, k, v = qkv.permute(0, 1, 3, 2, 4, 5).unbind(dim=-2)
        # (2, N, T, D) -> (2, N, 1, T, D) -> (N, 1, T, D)
        sin, cos = rotary_emb[:, :, None, ...].unbind(0)
        # (B, N, H, T, D)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        # (B, N, H, T, D)
        a = nn.functional.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p
        )
        # (B, N, H, T, D)
        a = a * topk_values[..., None, None]
        # (B, N, T, H*D)
        a = a.permute(0, 1, 3, 2, 4).flatten(-2, -1)
        # (B, N, H, D, C)
        out_proj = self.out_proj_w[topk_indices]
        # (B, N, H*D, C)
        out_proj = out_proj.flatten(-3, -2)
        # (B, N, T, C)
        return a @ out_proj

    def ffn(self, x, topk_values, topk_indices):
        """
        x: (B, N, T, C)
        topk_values: (B, N, H)
        topk_indices: (B, N, H)
        """
        # (B, N, H, D, C)
        up_proj = self.up_proj_w[topk_indices]
        # (B, N, C, H*D)
        up_proj = up_proj.permute(0, 1, 4, 2, 3).flatten(-2, -1)
        # (B, N, T, H*D)
        h = x @ up_proj
        # (B, N, T, H, D)
        h = h.reshape(*h.shape[:-1], self.num_heads, -1)
        # (B, N, T, H, D)
        h = h * topk_values[..., None, :, None]
        # (B, N, T, H*D)
        h = h.flatten(-2, -1)
        # (B, N, H, D, C)
        down_proj = self.down_proj_w[topk_indices]
        # (B, N, H*D, C)
        down_proj = down_proj.flatten(-3, -2)
        # (B, N, T, C)
        return h @ down_proj


class LinoV3(nn.Module):
    def __init__(self, c1, num_layers):
        super().__init__()
        assert num_layers % 2 == 0
        self.layers = nn.ModuleList(
            [
                LinoV3Block(256, 4096, num_experts=64, num_heads=4)
                for _ in range(num_layers)
            ]
        )
        self.rotary_emb = RotaryPositionEmbedding(256, num_heads=4)
        self.patch_emb = nn.Conv2d(c1, 256, kernel_size=16, stride=16)

    def forward(self, x):
        """
        x: (B, 3, H, W)
        """
        x = self.patch_emb(x)  # (B, 256, H/16, W/16)
        H, W = x.shape[-2:]
        assert H == 64 and W == 64
        x = x.reshape(-1, 256, 8, 8, 8, 8)  # (B, 256, tH, T, tW, T)
        x = x.permute(0, 2, 4, 3, 5, 1)  # (B, tH, tW, T, T, 256)
        x = x.reshape(-1, 64, 64, 256)  # (B, N, T, C)
        rotary_emb = self.rotary_emb(H=H, W=W)  # [2, N, T, D]
        for layer in self.layers:
            x = layer(x, rotary_emb)
            x = x.transpose(1, 2)
        x = x.reshape(-1, 8, 8, 8, 8, 256)  # (B, tH, tW, T, T, 256)
        x = x.permute(0, 5, 1, 3, 2, 4)  # (B, 256, tH, T, tW, T)
        x = x.reshape(-1, 256, H, W)  # (B, 256, H, W)
        return x
