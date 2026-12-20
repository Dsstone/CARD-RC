# -*- coding: utf-8 -*-
"""CrossViT-PEG 學生解碼器（CARD 的創新點）。

雙分支多尺度 Vision Transformer：
- 粗分支（coarse / large）：16×16 解析度運作，token 維度 512，8 個 head，
  負責重建 S3（對齊教師 T3）。
- 細分支（fine / small）：32×32 解析度運作，token 維度 384，6 個 head，
  負責重建 S2（對齊 T2）與 S1（對齊 T1，再上採樣一次）。

每一層（共 depth 層）流程：
1. 每分支先做 PEG（條件位置編碼，殘差）。
2. 每分支各自做標準多頭自注意力 + MLP（皆殘差，含 LayerNorm）。
3. 視窗式雙向 cross-attention（window cross-attention）：把兩分支切成空間對齊
   的局部視窗（粗視窗 ws、細視窗 2·ws），只在同一視窗內互相 attend——粗分支當
   query、細分支當 key/value 更新粗分支；反向同理更新細分支。各自接 MLP 殘差。

含消融開關：single_branch / fusion / use_peg，與視窗大小 window_size。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# token <-> 2D 特徵圖互轉的小工具
# --------------------------------------------------------------------------- #
def tokens_to_map(tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """[B, N, C] -> [B, C, H, W]。"""
    b, n, c = tokens.shape
    assert n == h * w, f"token 數 {n} 與 H×W={h * w} 不符"
    return tokens.transpose(1, 2).reshape(b, c, h, w)


def map_to_tokens(x: torch.Tensor) -> torch.Tensor:
    """[B, C, H, W] -> [B, N, C]。"""
    b, c, h, w = x.shape
    return x.flatten(2).transpose(1, 2)


def window_partition(x_map: torch.Tensor, ws: int):
    """[B, C, H, W] -> 視窗序列 [B*nWin, ws*ws, C]，並回傳 (nh, nw)。

    要求 H、W 已是 ws 的倍數（呼叫端負責 padding）。視窗以 row-major 排列。
    """
    b, c, h, w = x_map.shape
    nh, nw = h // ws, w // ws
    x = x_map.reshape(b, c, nh, ws, nw, ws)
    x = x.permute(0, 2, 4, 3, 5, 1)            # [B, nh, nw, ws, ws, C]
    windows = x.reshape(b * nh * nw, ws * ws, c)
    return windows, nh, nw


def window_reverse(windows: torch.Tensor, ws: int, nh: int, nw: int) -> torch.Tensor:
    """視窗序列 [B*nWin, ws*ws, C] -> [B, C, nh*ws, nw*ws]（window_partition 的逆操作）。"""
    c = windows.shape[-1]
    b = windows.shape[0] // (nh * nw)
    x = windows.reshape(b, nh, nw, ws, ws, c)
    x = x.permute(0, 5, 1, 3, 2, 4)            # [B, C, nh, ws, nw, ws]
    return x.reshape(b, c, nh * ws, nw * ws)


# --------------------------------------------------------------------------- #
# 基本元件
# --------------------------------------------------------------------------- #
class PEG(nn.Module):
    """條件位置編碼（Conditional Positional Encoding）。

    把 token 序列 reshape 回 2D，過 depthwise 3×3 conv，再 flatten 加回（殘差）。
    因為是卷積，對任意輸入解析度都適用（不綁死 token 數）。
    """

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,
                              groups=dim, bias=True)

    def forward(self, tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = tokens_to_map(tokens, h, w)
        x = self.proj(x)
        return tokens + map_to_tokens(x)  # 殘差


class Mlp(nn.Module):
    """Transformer 的前饋網路（expansion ratio 預設 4）。"""

    def __init__(self, dim: int, ratio: int = 4):
        super().__init__()
        hidden = dim * ratio
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class SelfAttention(nn.Module):
    """標準多頭自注意力。"""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0, f"dim {dim} 須能被 heads {heads} 整除"
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class CrossAttention(nn.Module):
    """跨分支注意力：query 來自一分支，key/value 來自另一分支。

    注意力在 query 分支的維度（dim_q）下運作；key/value 先投影到 dim_q。
    兩分支 token 數可不同（粗 256、細 1024），注意力矩陣為 [Nq, Nk]。
    """

    def __init__(self, dim_q: int, dim_kv: int, heads: int):
        super().__init__()
        assert dim_q % heads == 0, f"dim_q {dim_q} 須能被 heads {heads} 整除"
        self.heads = heads
        self.head_dim = dim_q // heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim_q, dim_q, bias=True)
        self.k = nn.Linear(dim_kv, dim_q, bias=True)
        self.v = nn.Linear(dim_kv, dim_q, bias=True)
        self.proj = nn.Linear(dim_q, dim_q)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
        b, nq, cq = x_q.shape
        nk = x_kv.shape[1]
        q = self.q(x_q).reshape(b, nq, self.heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k(x_kv).reshape(b, nk, self.heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v(x_kv).reshape(b, nk, self.heads, self.head_dim).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, nq, cq)
        return self.proj(out)


class WindowCrossAttention(nn.Module):
    """視窗式跨分支注意力（plain window，不做位移）。

    把 query 分支與 key/value 分支各自切成空間對齊的視窗，只在「同一個視窗內」
    做 cross-attention。因為本架構中細分支空間恆為粗分支的 2 倍，只要 query 視窗
    為 ws_q、kv 視窗為 ws_kv=2·ws_q，兩邊視窗數即一致、且一一對應。

    為支援任意輸入解析度（含 RCL 的 192/320/384），forward 會先 pad 到視窗倍數，
    注意力後再裁回原尺寸。
    """

    def __init__(self, dim_q: int, dim_kv: int, heads: int, ws_q: int, ws_kv: int):
        super().__init__()
        self.attn = CrossAttention(dim_q, dim_kv, heads)
        self.ws_q = ws_q
        self.ws_kv = ws_kv

    @staticmethod
    def _pad_to(x_map: torch.Tensor, ws: int):
        """把 [B,C,H,W] 在右/下 pad 到 ws 的倍數，回傳 (padded, H, W)。"""
        _, _, h, w = x_map.shape
        ph = (ws - h % ws) % ws
        pw = (ws - w % ws) % ws
        if ph or pw:
            x_map = F.pad(x_map, (0, pw, 0, ph))
        return x_map, h, w

    def forward(self, q_map: torch.Tensor, kv_map: torch.Tensor) -> torch.Tensor:
        """q_map/kv_map: [B,C,H,W]；回傳 query 分支的更新量（token 形式 [B,Nq,Cq]）。"""
        qm, hq, wq = self._pad_to(q_map, self.ws_q)
        km, _, _ = self._pad_to(kv_map, self.ws_kv)

        q_win, nh_q, nw_q = window_partition(qm, self.ws_q)      # [B*nW, ws_q^2, Cq]
        kv_win, nh_k, nw_k = window_partition(km, self.ws_kv)    # [B*nW, ws_kv^2, Ckv]
        assert (nh_q, nw_q) == (nh_k, nw_k), (
            f"視窗數不一致：query {(nh_q, nw_q)} vs kv {(nh_k, nw_k)}；"
            f"請確認細分支空間為粗分支 2 倍、ws_kv=2·ws_q。")

        out_win = self.attn(q_win, kv_win)                       # [B*nW, ws_q^2, Cq]
        out_map = window_reverse(out_win, self.ws_q, nh_q, nw_q)  # [B, Cq, Hq', Wq']
        out_map = out_map[:, :, :hq, :wq]                         # 裁回原尺寸
        return map_to_tokens(out_map)


class SelfBlock(nn.Module):
    """單分支的「PEG -> 自注意力 -> MLP」區塊（皆殘差、含 LayerNorm）。"""

    def __init__(self, dim: int, heads: int, mlp_ratio: int, use_peg: bool):
        super().__init__()
        self.use_peg = use_peg
        self.peg = PEG(dim) if use_peg else None
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        if self.use_peg:
            x = self.peg(x, h, w)  # 1) 條件位置編碼（殘差在 PEG 內部）
        x = x + self.attn(self.norm1(x))  # 2) 自注意力（殘差）
        x = x + self.mlp(self.norm2(x))   # 3) MLP（殘差）
        return x


class CrossViTLayer(nn.Module):
    """一層 CrossViT：兩分支各自 SelfBlock，再做分支間融合。"""

    def __init__(
        self,
        dim_c: int,
        dim_f: int,
        heads_c: int,
        heads_f: int,
        mlp_ratio: int,
        fusion: str,
        use_peg: bool,
        single_branch: bool,
        window_size: int = 8,
    ):
        super().__init__()
        self.fusion = fusion
        self.single_branch = single_branch
        self.window_size = window_size

        # 粗分支自注意力區塊（永遠存在）
        self.self_c = SelfBlock(dim_c, heads_c, mlp_ratio, use_peg)
        if single_branch:
            return  # 單分支模式：不建立細分支與任何融合模組

        # 細分支自注意力區塊
        self.self_f = SelfBlock(dim_f, heads_f, mlp_ratio, use_peg)

        if fusion == "cross":
            # 視窗式雙向 cross-attention：query/kv 各自 LayerNorm，後接 MLP 殘差。
            # 粗分支視窗 = window_size、細分支視窗 = 2·window_size（空間 2 倍對齊）。
            self.norm_qc = nn.LayerNorm(dim_c)   # 粗當 query
            self.norm_kvf = nn.LayerNorm(dim_f)  # 細當 kv
            self.cross_c = WindowCrossAttention(
                dim_c, dim_f, heads_c, ws_q=window_size, ws_kv=2 * window_size)
            self.norm_mc = nn.LayerNorm(dim_c)
            self.mlp_c = Mlp(dim_c, mlp_ratio)

            self.norm_qf = nn.LayerNorm(dim_f)   # 細當 query
            self.norm_kvc = nn.LayerNorm(dim_c)  # 粗當 kv
            self.cross_f = WindowCrossAttention(
                dim_f, dim_c, heads_f, ws_q=2 * window_size, ws_kv=window_size)
            self.norm_mf = nn.LayerNorm(dim_f)
            self.mlp_f = Mlp(dim_f, mlp_ratio)
        elif fusion == "concat":
            # 拼接融合取代注意力：把另一分支 resize 後沿通道拼接，線性投影回本維度
            self.norm_ac = nn.LayerNorm(dim_c)
            self.norm_bc = nn.LayerNorm(dim_f)
            self.fuse_c = nn.Linear(dim_c + dim_f, dim_c)
            self.norm_mc = nn.LayerNorm(dim_c)
            self.mlp_c = Mlp(dim_c, mlp_ratio)

            self.norm_af = nn.LayerNorm(dim_f)
            self.norm_bf = nn.LayerNorm(dim_c)
            self.fuse_f = nn.Linear(dim_f + dim_c, dim_f)
            self.norm_mf = nn.LayerNorm(dim_f)
            self.mlp_f = Mlp(dim_f, mlp_ratio)
        elif fusion == "none":
            pass  # 兩分支不交換
        else:
            raise ValueError(f"未知的 fusion 模式：{fusion}")

    def forward(
        self,
        coarse: torch.Tensor,
        fine: Optional[torch.Tensor],
        hc: int, wc: int,
        hf: int, wf: int,
    ):
        # 步驟 1+2：兩分支各自 PEG + 自注意力 + MLP
        coarse = self.self_c(coarse, hc, wc)
        if self.single_branch:
            return coarse, None
        fine = self.self_f(fine, hf, wf)

        # 步驟 3：分支間融合
        if self.fusion == "cross":
            c_in, f_in = coarse, fine  # 快照，雙向同時以更新前的值計算
            # 視窗式 cross-attention：先轉回 2D 特徵圖，由 WindowCrossAttention 內部切窗
            cq = tokens_to_map(self.norm_qc(c_in), hc, wc)
            fk = tokens_to_map(self.norm_kvf(f_in), hf, wf)
            coarse = c_in + self.cross_c(cq, fk)  # 粗：query 視窗 ws、kv 視窗 2ws

            fq = tokens_to_map(self.norm_qf(f_in), hf, wf)
            ck = tokens_to_map(self.norm_kvc(c_in), hc, wc)
            fine = f_in + self.cross_f(fq, ck)    # 細：query 視窗 2ws、kv 視窗 ws

            coarse = coarse + self.mlp_c(self.norm_mc(coarse))
            fine = fine + self.mlp_f(self.norm_mf(fine))
        elif self.fusion == "concat":
            c_in, f_in = coarse, fine
            # 細 -> 粗：把細分支特徵圖 resize 到粗分支空間大小
            f_map = tokens_to_map(f_in, hf, wf)
            f_to_c = map_to_tokens(F.interpolate(f_map, size=(hc, wc),
                                                 mode="bilinear", align_corners=False))
            coarse = c_in + self.fuse_c(
                torch.cat([self.norm_ac(c_in), self.norm_bc(f_to_c)], dim=-1))
            # 粗 -> 細
            c_map = tokens_to_map(c_in, hc, wc)
            c_to_f = map_to_tokens(F.interpolate(c_map, size=(hf, wf),
                                                 mode="bilinear", align_corners=False))
            fine = f_in + self.fuse_f(
                torch.cat([self.norm_af(f_in), self.norm_bf(c_to_f)], dim=-1))
            coarse = coarse + self.mlp_c(self.norm_mc(coarse))
            fine = fine + self.mlp_f(self.norm_mf(fine))
        # fusion == "none"：不做任何交換

        return coarse, fine


# --------------------------------------------------------------------------- #
# 主解碼器
# --------------------------------------------------------------------------- #
class CrossViTPEGDecoder(nn.Module):
    """雙分支 CrossViT-PEG 學生解碼器。"""

    def __init__(
        self,
        bottleneck_ch: int = 2048,
        embed_small: int = 384,
        embed_large: int = 512,
        depth: int = 3,
        heads_small: int = 6,
        heads_large: int = 8,
        mlp_ratio: int = 4,
        out_channels: Tuple[int, int, int] = (256, 512, 1024),  # (S1, S2, S3)
        img_size: int = 256,
        single_branch: bool = False,
        fusion: str = "cross",
        use_peg: bool = True,
        window_size: int = 8,
    ):
        super().__init__()
        self.embed_small = embed_small
        self.embed_large = embed_large
        self.depth = depth
        self.img_size = img_size
        self.single_branch = single_branch
        self.fusion = fusion
        self.use_peg = use_peg
        self.window_size = window_size  # 粗分支視窗大小（細分支自動為 2 倍）
        c1, c2, c3 = out_channels  # S1/S2/S3 目標通道

        # --- 輸入投影（卷積式 patch embedding） ---
        # 粗分支：bottleneck -> 3×3 conv -> embed_large，維持 16×16
        self.embed_c = nn.Sequential(
            nn.Conv2d(bottleneck_ch, embed_large, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_large),
            nn.ReLU(inplace=True),
        )
        if not single_branch:
            # 細分支：bottleneck -> 3×3 轉置卷積（stride2,pad1,outpad1）-> embed_small，上採樣到 32×32
            self.embed_f = nn.Sequential(
                nn.ConvTranspose2d(bottleneck_ch, embed_small, kernel_size=3,
                                   stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(embed_small),
                nn.ReLU(inplace=True),
            )

        # --- 絕對位置編碼（僅在 use_peg=False 時使用，會綁死解析度） ---
        if not use_peg:
            n_c = (img_size // 16) ** 2          # 粗分支 token 數
            self.pos_c = nn.Parameter(torch.zeros(1, n_c, embed_large))
            nn.init.trunc_normal_(self.pos_c, std=0.02)
            if not single_branch:
                n_f = (img_size // 8) ** 2       # 細分支 token 數
                self.pos_f = nn.Parameter(torch.zeros(1, n_f, embed_small))
                nn.init.trunc_normal_(self.pos_f, std=0.02)

        # --- Transformer 層堆疊 ---
        self.layers = nn.ModuleList([
            CrossViTLayer(embed_large, embed_small, heads_large, heads_small,
                          mlp_ratio, fusion, use_peg, single_branch, window_size)
            for _ in range(depth)
        ])

        # --- 重建頭 ---
        if not single_branch:
            # S3：粗分支 -> 1×1 conv -> c3，16×16
            self.head_s3 = nn.Conv2d(embed_large, c3, kernel_size=1)
            # S2：細分支 -> 1×1 conv -> c2，32×32
            self.head_s2 = nn.Conv2d(embed_small, c2, kernel_size=1)
            # S1：細分支 -> 轉置卷積上採樣 -> 1×1 conv -> c1，64×64
            self.head_s1 = nn.Sequential(
                nn.ConvTranspose2d(embed_small, embed_small, kernel_size=3,
                                   stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(embed_small),
                nn.ReLU(inplace=True),
                nn.Conv2d(embed_small, c1, kernel_size=1),
            )
        else:
            # 單分支模式：S2/S1 由粗分支上採樣導出
            self.head_s3 = nn.Conv2d(embed_large, c3, kernel_size=1)
            self.head_s2 = nn.Sequential(
                nn.ConvTranspose2d(embed_large, embed_large, kernel_size=3,
                                   stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(embed_large),
                nn.ReLU(inplace=True),
                nn.Conv2d(embed_large, c2, kernel_size=1),
            )
            self.head_s1 = nn.Sequential(
                nn.ConvTranspose2d(embed_large, embed_large, kernel_size=3,
                                   stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(embed_large),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(embed_large, embed_large, kernel_size=3,
                                   stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(embed_large),
                nn.ReLU(inplace=True),
                nn.Conv2d(embed_large, c1, kernel_size=1),
            )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        """權重初始化：Linear/LayerNorm 用 trunc_normal/常規，Conv 用 kaiming。"""
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, bottleneck: torch.Tensor):
        """bottleneck [B,2048,Hb,Wb] -> (s1, s2, s3)。

        標準 256 輸入時 Hb=Wb=16，s3=16×16、s2=32×32、s1=64×64。
        其他解析度時各尺度等比例縮放（PEG 模式可運作；絕對位置編碼模式會報錯）。
        """
        # 粗分支 patch embedding
        cmap = self.embed_c(bottleneck)        # [B, embed_large, Hb, Wb]
        hc, wc = cmap.shape[-2:]
        coarse = map_to_tokens(cmap)           # [B, Hb*Wb, embed_large]

        if not self.single_branch:
            fmap = self.embed_f(bottleneck)    # [B, embed_small, 2Hb, 2Wb]
            hf, wf = fmap.shape[-2:]
            fine = map_to_tokens(fmap)
        else:
            fine, hf, wf = None, 0, 0

        # 絕對位置編碼（會驗證 token 數，非預設解析度將報錯——這是預期行為）
        if not self.use_peg:
            if coarse.shape[1] != self.pos_c.shape[1]:
                raise ValueError(
                    f"絕對位置編碼綁死解析度：粗分支 token 數 {coarse.shape[1]} "
                    f"與 pos_c {self.pos_c.shape[1]} 不符（請改用 use_peg=True 或 256 輸入）。")
            coarse = coarse + self.pos_c
            if not self.single_branch:
                if fine.shape[1] != self.pos_f.shape[1]:
                    raise ValueError(
                        f"絕對位置編碼綁死解析度：細分支 token 數 {fine.shape[1]} "
                        f"與 pos_f {self.pos_f.shape[1]} 不符。")
                fine = fine + self.pos_f

        # 逐層 Transformer
        for layer in self.layers:
            coarse, fine = layer(coarse, fine, hc, wc, hf, wf)

        # 重建頭
        if not self.single_branch:
            s3 = self.head_s3(tokens_to_map(coarse, hc, wc))  # [B, c3, Hb, Wb]
            fine_map = tokens_to_map(fine, hf, wf)            # [B, embed_small, 2Hb, 2Wb]
            s2 = self.head_s2(fine_map)                        # [B, c2, 2Hb, 2Wb]
            s1 = self.head_s1(fine_map)                        # [B, c1, 4Hb, 4Wb]
        else:
            cmap_out = tokens_to_map(coarse, hc, wc)           # [B, embed_large, Hb, Wb]
            s3 = self.head_s3(cmap_out)
            s2 = self.head_s2(cmap_out)
            s1 = self.head_s1(cmap_out)

        return s1, s2, s3
