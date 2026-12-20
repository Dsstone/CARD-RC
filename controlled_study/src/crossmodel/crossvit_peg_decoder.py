"""
crossvit_peg_decoder.py
=======================
CrossViT-PEG 解碼器（學生）—— 反向蒸餾的核心，含消融開關。

消融開關（預設皆為完整 CARD 行為，與 v2 結果一致）：
  - single_branch=False : True 時只用粗分支（消融雙分支設計）
  - fusion="cross"      : "cross"=雙向 cross-attention（預設）、"concat"=拼接融合、"none"=兩分支獨立
  - use_peg=True        : False 時改用可學習的絕對位置編碼（消融 PEG）
  - pe_type="peg"       : "peg"=單尺度 PEG（預設）、"mscpe"=多尺度 MS-CPE
"""
from typing import Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# --------------------------------------------------------------------------- #
#  共用元件
# --------------------------------------------------------------------------- #
class PositionalEncodingGenerator(nn.Module):
    """以 depthwise convolution 產生位置編碼（PEG），殘差加回。"""

    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        self.pos_conv = nn.Conv2d(dim, dim, kernel_size, 1, kernel_size // 2, groups=dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, L, C = x.shape
        x_2d = x.transpose(1, 2).reshape(B, C, H, W)
        pos = self.pos_conv(x_2d).reshape(B, C, H * W).transpose(1, 2)
        return x + pos


class MultiScaleCPE(nn.Module):
    """多尺度條件位置編碼（MS-CPE）：多 dilation depthwise conv 並聯相加。"""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 3,
        dilations: Sequence[int] = (1, 2, 5),
    ):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(
                dim, dim, kernel_size, stride=1,
                padding=dilation * (kernel_size // 2),
                dilation=dilation, groups=dim,
            )
            for dilation in dilations
        ])

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, L, C = x.shape
        x_2d = x.transpose(1, 2).reshape(B, C, H, W)
        pos = sum(branch(x_2d) for branch in self.branches)
        pos = pos.reshape(B, C, H * W).transpose(1, 2)
        return x + pos


def _make_pos_encoder(
    pe_type: str,
    dim: int,
    peg_kernel: int,
    mscpe_dilations: Sequence[int],
) -> nn.Module:
    """依 pe_type 建立 PEG 或 MS-CPE（use_peg=False 時不呼叫）。"""
    if pe_type == "mscpe":
        return MultiScaleCPE(dim, peg_kernel, mscpe_dilations)
    if pe_type != "peg":
        raise ValueError(f"未知 pe_type={pe_type!r}，請用 'peg' 或 'mscpe'")
    return PositionalEncodingGenerator(dim, peg_kernel)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, drop=0.):
        super().__init__()
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class CrossAttention(nn.Module):
    def __init__(self, dim_q, dim_kv, num_heads=8, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim_q // num_heads) ** -0.5
        self.q = nn.Linear(dim_q, dim_q, bias=qkv_bias)
        self.k = nn.Linear(dim_kv, dim_q, bias=qkv_bias)
        self.v = nn.Linear(dim_kv, dim_q, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim_q, dim_q)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x_q, x_kv):
        B, Nq, Cq = x_q.shape
        Nkv = x_kv.shape[1]
        h = self.num_heads
        q = self.q(x_q).reshape(B, Nq, h, Cq // h).permute(0, 2, 1, 3)
        k = self.k(x_kv).reshape(B, Nkv, h, Cq // h).permute(0, 2, 1, 3)
        v = self.v(x_kv).reshape(B, Nkv, h, Cq // h).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(B, Nq, Cq)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, True, drop, drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class CrossBlock(nn.Module):
    """雙向 cross-attention（完整 CARD 的融合方式）。"""

    def __init__(self, dim_small, dim_large, heads_small, heads_large, mlp_ratio=4., drop=0.):
        super().__init__()
        self.norm_l = nn.LayerNorm(dim_large)
        self.attn_l = CrossAttention(dim_large, dim_small, heads_large, True, drop, drop)
        self.mlp_l_norm = nn.LayerNorm(dim_large)
        self.mlp_l = Mlp(dim_large, int(dim_large * mlp_ratio), drop)
        self.norm_s = nn.LayerNorm(dim_small)
        self.attn_s = CrossAttention(dim_small, dim_large, heads_small, True, drop, drop)
        self.mlp_s_norm = nn.LayerNorm(dim_small)
        self.mlp_s = Mlp(dim_small, int(dim_small * mlp_ratio), drop)

    def forward(self, x_small, x_large, *args):
        xl = x_large + self.attn_l(self.norm_l(x_large), x_small)
        xl = xl + self.mlp_l(self.mlp_l_norm(xl))
        xs = x_small + self.attn_s(self.norm_s(x_small), x_large)
        xs = xs + self.mlp_s(self.mlp_s_norm(xs))
        return xs, xl


class ConcatFusion(nn.Module):
    """消融用：以『拼接 + 線性投影』取代 cross-attention 來交換兩分支資訊。

    粗分支上採樣到細網格後與細分支拼接投影（殘差更新細分支），反之亦然。
    """

    def __init__(self, dim_small, dim_large, drop=0.):
        super().__init__()
        self.norm_s = nn.LayerNorm(dim_small)
        self.norm_l = nn.LayerNorm(dim_large)
        self.proj_s = nn.Linear(dim_small + dim_large, dim_small)
        self.proj_l = nn.Linear(dim_large + dim_small, dim_large)
        self.mlp_s_norm = nn.LayerNorm(dim_small)
        self.mlp_s = Mlp(dim_small, int(dim_small * 4), drop)
        self.mlp_l_norm = nn.LayerNorm(dim_large)
        self.mlp_l = Mlp(dim_large, int(dim_large * 4), drop)

    def forward(self, x_small, x_large, Hs, Ws, Hl, Wl):
        B = x_small.shape[0]
        dim_s = x_small.shape[-1]; dim_l = x_large.shape[-1]
        # 粗 → 細：上採樣
        xl_map = x_large.transpose(1, 2).reshape(B, dim_l, Hl, Wl)
        xl_up = F.interpolate(xl_map, size=(Hs, Ws), mode="bilinear", align_corners=False)
        xl_up = xl_up.flatten(2).transpose(1, 2)                       # (B, Ls, dim_l)
        xs = x_small + self.proj_s(torch.cat([self.norm_s(x_small), xl_up], dim=-1))
        xs = xs + self.mlp_s(self.mlp_s_norm(xs))
        # 細 → 粗：下採樣
        xs_map = x_small.transpose(1, 2).reshape(B, dim_s, Hs, Ws)
        xs_dn = F.interpolate(xs_map, size=(Hl, Wl), mode="bilinear", align_corners=False)
        xs_dn = xs_dn.flatten(2).transpose(1, 2)                       # (B, Ll, dim_s)
        xl = x_large + self.proj_l(torch.cat([self.norm_l(x_large), xs_dn], dim=-1))
        xl = xl + self.mlp_l(self.mlp_l_norm(xl))
        return xs, xl


# --------------------------------------------------------------------------- #
#  CrossViT-PEG 解碼器
# --------------------------------------------------------------------------- #
class CrossViTPEGDecoder(nn.Module):
    """從 bottleneck (Cb,16,16) 解碼出三尺度學生特徵 S1/S2/S3，含消融開關。"""

    def __init__(
        self,
        bottleneck_ch: int = 2048,
        embed_small: int = 384,
        embed_large: int = 512,
        depth: int = 3,
        heads_small: int = 6,
        heads_large: int = 8,
        mlp_ratio: float = 4.0,
        peg_kernel: int = 3,
        drop: float = 0.0,
        teacher_ch: Tuple[int, int, int] = (256, 512, 1024),
        teacher_strides: Tuple[int, int, int] = (4, 8, 16),
        img_size: int = 256,
        # ---- 消融開關 ----
        single_branch: bool = False,
        fusion: str = "cross",          # "cross" | "concat" | "none"
        use_peg: bool = True,
        pe_type: str = "peg",           # "peg" | "mscpe"
        mscpe_dilations: Sequence[int] = (1, 2, 5),
    ):
        super().__init__()
        assert fusion in ("cross", "concat", "none")
        assert pe_type in ("peg", "mscpe")
        self.depth = depth
        # 訓練時對 transformer block 做 activation checkpointing（只省顯存、數學完全相同；
        # block 內只有 LayerNorm、無 dropout，重算結果與原本一致）。RRA 的 320 尺度需要。
        self.grad_checkpoint = False
        self.single_branch = single_branch
        self.fusion = fusion
        self.use_peg = use_peg
        self.pe_type = pe_type
        c1, c2, c3 = teacher_ch

        coarse_grid = img_size // teacher_strides[2]   # 16 (for 256)
        fine_grid = img_size // teacher_strides[1]     # 32

        # ---- 粗分支（一定有） ----
        self.in_large = nn.Sequential(
            nn.Conv2d(bottleneck_ch, embed_large, 3, padding=1, bias=False),
            nn.BatchNorm2d(embed_large), nn.ReLU(inplace=True),
        )
        self.blocks_large = nn.ModuleList(
            [Block(embed_large, heads_large, mlp_ratio, drop) for _ in range(depth)])
        self.norm_large = nn.LayerNorm(embed_large)
        if use_peg:
            self.peg_large = _make_pos_encoder(
                pe_type, embed_large, peg_kernel, mscpe_dilations)
        else:
            self.pos_large = nn.Parameter(torch.zeros(1, coarse_grid * coarse_grid, embed_large))
            nn.init.trunc_normal_(self.pos_large, std=0.02)
        self.head3 = nn.Conv2d(embed_large, c3, 1)

        if not single_branch:
            # ---- 細分支 ----
            self.in_small = nn.Sequential(
                nn.ConvTranspose2d(
                    bottleneck_ch, embed_small, 3, stride=2,
                    padding=1, output_padding=1, bias=False,
                ),
                nn.BatchNorm2d(embed_small), nn.ReLU(inplace=True),
            )
            self.blocks_small = nn.ModuleList(
                [Block(embed_small, heads_small, mlp_ratio, drop) for _ in range(depth)])
            self.norm_small = nn.LayerNorm(embed_small)
            if use_peg:
                self.peg_small = _make_pos_encoder(
                    pe_type, embed_small, peg_kernel, mscpe_dilations)
            else:
                self.pos_small = nn.Parameter(torch.zeros(1, fine_grid * fine_grid, embed_small))
                nn.init.trunc_normal_(self.pos_small, std=0.02)
            # 融合模組
            if fusion == "cross":
                self.cross_blocks = nn.ModuleList(
                    [CrossBlock(embed_small, embed_large, heads_small, heads_large, mlp_ratio, drop)
                     for _ in range(depth)])
            elif fusion == "concat":
                self.cross_blocks = nn.ModuleList(
                    [ConcatFusion(embed_small, embed_large, drop) for _ in range(depth)])
            else:  # none
                self.cross_blocks = None
            # 重建頭（細分支）
            self.head2 = nn.Conv2d(embed_small, c2, 1)
            self.head1 = nn.Sequential(
                nn.ConvTranspose2d(embed_small, embed_small // 2, 2, 2, bias=False),
                nn.BatchNorm2d(embed_small // 2), nn.ReLU(inplace=True),
                nn.Conv2d(embed_small // 2, c1, 1),
            )
        else:
            # ---- 單分支：S2/S1 由粗分支上採樣導出 ----
            self.head2 = nn.Sequential(
                nn.ConvTranspose2d(embed_large, embed_large // 2, 2, 2, bias=False),  # 16→32
                nn.BatchNorm2d(embed_large // 2), nn.ReLU(inplace=True),
                nn.Conv2d(embed_large // 2, c2, 1),
            )
            self.head1 = nn.Sequential(
                nn.ConvTranspose2d(embed_large, embed_large // 2, 2, 2, bias=False),       # 16→32
                nn.BatchNorm2d(embed_large // 2), nn.ReLU(inplace=True),
                nn.ConvTranspose2d(embed_large // 2, embed_large // 4, 2, 2, bias=False),  # 32→64
                nn.BatchNorm2d(embed_large // 4), nn.ReLU(inplace=True),
                nn.Conv2d(embed_large // 4, c1, 1),
            )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)

    @staticmethod
    def _flatten(x):
        B, C, H, W = x.shape
        return x.flatten(2).transpose(1, 2), H, W

    @staticmethod
    def _unflatten(x, H, W):
        B, L, C = x.shape
        return x.transpose(1, 2).reshape(B, C, H, W)

    @staticmethod
    def _interp_pos(pos: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Bicubic interpolation of absolute position embeddings for cross-resolution inference.

        pos: (1, N, C), N = h0 * w0 fixed at training img_size.
        At inference with different resolution, H*W != N → interpolate.
        """
        _, N, C = pos.shape
        h0 = w0 = int(N ** 0.5)
        if h0 == H and w0 == W:
            return pos
        p = pos.reshape(1, h0, w0, C).permute(0, 3, 1, 2)
        p = F.interpolate(p, size=(H, W), mode='bicubic', align_corners=False)
        return p.permute(0, 2, 3, 1).reshape(1, H * W, C)

    def _blk(self, blk, *args):
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(blk, *args, use_reentrant=False)
        return blk(*args)

    def forward(self, bottleneck):
        # 粗分支
        xl_map = self.in_large(bottleneck)
        xl, Hl, Wl = self._flatten(xl_map)
        xl = self.peg_large(xl, Hl, Wl) if self.use_peg else (xl + self._interp_pos(self.pos_large, Hl, Wl))

        if self.single_branch:
            for blk_l in self.blocks_large:
                xl = self._blk(blk_l, xl)
            xl = self.norm_large(xl)
            xl_map = self._unflatten(xl, Hl, Wl)
            s3 = self.head3(xl_map)
            s2 = self.head2(xl_map)
            s1 = self.head1(xl_map)
            return s1, s2, s3

        # 雙分支
        xs_map = self.in_small(bottleneck)
        xs, Hs, Ws = self._flatten(xs_map)
        xs = self.peg_small(xs, Hs, Ws) if self.use_peg else (xs + self._interp_pos(self.pos_small, Hs, Ws))

        for i in range(self.depth):
            xs = self._blk(self.blocks_small[i], xs)
            xl = self._blk(self.blocks_large[i], xl)
            if self.fusion == "cross":
                xs, xl = self._blk(self.cross_blocks[i], xs, xl)
            elif self.fusion == "concat":
                xs, xl = self._blk(self.cross_blocks[i], xs, xl, Hs, Ws, Hl, Wl)
            # "none": 兩分支不交換

        xs = self.norm_small(xs); xl = self.norm_large(xl)
        xs_map = self._unflatten(xs, Hs, Ws)
        xl_map = self._unflatten(xl, Hl, Wl)
        s3 = self.head3(xl_map)
        s2 = self.head2(xs_map)
        s1 = self.head1(xs_map)
        return s1, s2, s3
