"""
Facial Query Cross-Attention Module for Emotion Recognition.

Nâng cấp Hướng A (DETR-style Learnable Facial Keypoint Queries Cross-Attention):
- 32 Learnable Queries bao phủ chi tiết toàn bộ các vùng cơ mặt.
- Stack 2 tầng Transformer Decoder:
  + Self-Attention giữa các Queries: Học quan hệ không gian/hình học tương quan giữa các vùng biểu cảm.
  + Cross-Attention vào CLIP Patch Tokens: Truy vấn thông tin biến dạng biểu cảm từ 49 (ViT-B/32) hoặc 196 (ViT-B/16) patches của CLIP.
  + Feed-Forward Network (FFN) với GELU activation.
- Kiến trúc Pre-LN (LayerNorm trước Attention/FFN) đảm bảo gradient flow cực kỳ ổn định, chống triệt để NaN overflow.
- Attentive Query Pooling: Học trọng số quan trọng động của từng query thay vì mean pooling đơn thuần.
- Chiếu ra 128D biểu diễn cấu trúc vi biểu cảm sâu (Deep Facial Deformation Representation), mở rộng nút thắt cổ chai 25D trước đây.
- Tổng kích thước đặc trưng chuẩn 647D (512D Visual + 7D Text + 128D Facial CA), trực tiếp làm đầu vào cho Classifier Head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, List


def extract_clip_visual_and_patches(visual_encoder: nn.Module, images: torch.Tensor):
    """
    Trích xuất đồng thời Global Visual Feature (512D) và 49 Spatial Patch Tokens (768D)
    từ CLIP VisionTransformer (ViT-B/32) trong 1 forward pass duy nhất.

    Args:
        visual_encoder: clip_model.visual (clip.model.VisionTransformer)
        images: Tensor ảnh [B, 3, 224, 224]

    Returns:
        global_feature: Tensor [B, 512] đã qua ln_post và projection
        patch_tokens: Tensor [B, 49, 768] đặc trưng không gian của 49 patches đã qua ln_post
    """
    v = visual_encoder
    x = images.type(v.conv1.weight.dtype)

    # 1. Patch embedding qua Conv2d (stride 32x32)
    x = v.conv1(x)  # [B, width, 7, 7]
    x = x.reshape(x.shape[0], x.shape[1], -1)  # [B, width, 49]
    x = x.permute(0, 2, 1)  # [B, 49, width]

    # 2. Thêm CLS token
    cls_token = v.class_embedding.to(x.dtype) + torch.zeros(
        x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
    )
    x = torch.cat([cls_token, x], dim=1)  # [B, 50, width]

    # 3. Positional embedding & ln_pre
    x = x + v.positional_embedding.to(x.dtype)
    x = v.ln_pre(x)

    # 4. ViT Transformer Blocks
    x = x.permute(1, 0, 2)  # [50, B, width]
    x = v.transformer(x)
    x = x.permute(1, 0, 2)  # [B, 50, width]

    # 5. Global CLS vector (512D)
    cls_out = v.ln_post(x[:, 0, :])
    if v.proj is not None:
        global_feature = cls_out @ v.proj
    else:
        global_feature = cls_out

    # 6. Spatial Patch Tokens (49 tokens, width=768)
    patch_tokens = v.ln_post(x[:, 1:, :])

    return global_feature.float(), patch_tokens.float()


class FacialDecoderLayer(nn.Module):
    """
    Một tầng Transformer Decoder hoàn chỉnh cho Facial Queries (Pre-LN):
    1. Multi-Head Self-Attention: Các facial queries tương tác với nhau để học
       quan hệ tương quan giữa các nhóm cơ mặt (khóe miệng, chân mày, gò má).
    2. Multi-Head Cross-Attention: Facial queries truy vấn vào 49 Patch Tokens
       để trích xuất thông tin biến dạng biểu cảm từ ảnh khuôn mặt.
    3. Feed-Forward Network: Chiếu phi tuyến 2 tầng với GELU và Dropout.
    """
    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 8,
        dim_feedforward: int = 1536,
        dropout: float = 0.1,
    ):
        super().__init__()
        # Self-Attention giữa các queries
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_self = nn.LayerNorm(embed_dim)

        # Cross-Attention truy vấn vào patch tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)

        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)

    def forward(self, queries: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        # 1. Pre-LN Self-Attention + Residual
        q_norm = self.norm_self(queries)
        sa_out, _ = self.self_attn(q_norm, q_norm, q_norm)
        queries = queries + sa_out

        # 2. Pre-LN Cross-Attention + Residual
        q_norm = self.norm_q(queries)
        kv_norm = self.norm_kv(patch_tokens)
        ca_out, _ = self.cross_attn(q_norm, kv_norm, kv_norm)
        queries = queries + ca_out

        # 3. Pre-LN FFN + Residual
        queries = queries + self.ffn(self.norm_ffn(queries))
        return queries


class FacialQueryCrossAttention(nn.Module):
    """
    Learnable Facial Keypoint Queries Cross-Attention Module (DETR-Style Decoder Stack).

    32 Learnable Queries truy vấn vào 49/196 Patch Tokens của CLIP ViT để học
    sự biến dạng của các vùng cơ mặt (chân mày, mắt, rãnh cười, môi, cằm)
    mà không cần bất kỳ điểm landmark thủ công nào từ MediaPipe.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_queries: int = 32,
        num_heads: int = 8,
        num_layers: int = 2,
        out_dim: int = 128,
        dropout: float = 0.1,
        decoder_dim: Optional[int] = None,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim if decoder_dim is not None else embed_dim
        self.num_layers = num_layers
        self.out_dim = out_dim

        # Chiếu nút thắt cổ chai nếu decoder_dim < embed_dim (Ví dụ: 768 -> 256)
        if self.decoder_dim != self.embed_dim:
            self.in_proj = nn.Sequential(
                nn.Linear(embed_dim, self.decoder_dim),
                nn.LayerNorm(self.decoder_dim),
            )
        else:
            self.in_proj = nn.Identity()

        # 32 Learnable Queries đại diện tiềm ẩn cho các vùng giải phẫu cơ mặt
        self.queries = nn.Parameter(torch.randn(1, num_queries, self.decoder_dim) * 0.02)

        # Transformer Decoder Layers
        self.layers = nn.ModuleList([
            FacialDecoderLayer(
                embed_dim=self.decoder_dim,
                num_heads=num_heads,
                dim_feedforward=self.decoder_dim * 2,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.norm_out = nn.LayerNorm(self.decoder_dim)

        # Attentive Query Pooling: Học trọng số quan trọng của từng query
        self.pool_attn = nn.Linear(self.decoder_dim, 1)

        # Chiếu xuống out_dim (128D) với LayerNorm cuối cùng để cân bằng phân phối với VisualProjection (512D)
        proj_hidden_dim = 256 if (out_dim >= 64 and self.decoder_dim > 256) else min(self.decoder_dim, 256)
        self.proj_head = nn.Sequential(
            nn.Linear(self.decoder_dim, proj_hidden_dim),
            nn.LayerNorm(proj_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    @classmethod
    def from_state_dict(cls, state_dict: dict, **kwargs):
        """Tự động nhận diện out_dim từ checkpoint (hỗ trợ cả 128D mới và 25D cũ)."""
        if "proj_head.4.weight" in state_dict:
            out_dim = int(state_dict["proj_head.4.weight"].shape[0])
        else:
            out_dim = kwargs.pop("out_dim", 128)
        model = cls(out_dim=out_dim, **kwargs)
        model.load_state_dict(state_dict)
        return model

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            patch_tokens: Tensor [B, N_patches, 768] từ CLIP ViT

        Returns:
            facial_features: Tensor [B, out_dim] (mặc định 128D)
        """
        B = patch_tokens.shape[0]

        # 0. Chiếu đặc trưng patch tokens nếu decoder_dim < embed_dim
        kv = self.in_proj(patch_tokens)  # [B, N_patches, decoder_dim]

        # 1. Expand Learnable Queries cho toàn bộ batch
        q = self.queries.expand(B, -1, -1)  # [B, 32, decoder_dim]

        # 2. Chuyển tiếp qua các tầng Decoder (Self-Attention + Cross-Attention + FFN)
        for layer in self.layers:
            q = layer(q, kv)

        q = self.norm_out(q)  # [B, 32, decoder_dim]

        # 3. Attentive Pooling qua 32 queries
        attn_weights = F.softmax(self.pool_attn(q), dim=1)  # [B, 32, 1]
        x_pooled = torch.sum(q * attn_weights, dim=1)        # [B, decoder_dim]

        # 4. Chiếu về out_dim (mặc định 128D)
        facial_features = self.proj_head(x_pooled)  # [B, 128]
        return facial_features


class CrossModalPatchAttention(nn.Module):
    """
    Text-Guided Cross-Modal Patch Attention (Nhẹ ~1.4M params, thay thế 32 queries dò mù):
    - Query (Q): Nhúng văn bản mô tả Action Units của các lớp cảm xúc [num_classes, 512] -> [B, num_classes, decoder_dim]
    - Key/Value (K, V): Patch Tokens không gian của CLIP ViT [B, N_patches, 768] -> [B, N_patches, decoder_dim]
    - Cho phép từng lớp cảm xúc chủ động truy vấn các vùng cơ mặt cục bộ tương ứng với mô tả FACS,
      đồng thời hỗ trợ trả về Attention Map [B, num_classes, N_patches] để trực quan hóa.
    """

    def __init__(
        self,
        visual_dim: int = 768,
        text_dim: int = 512,
        num_classes: int = 7,
        decoder_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        out_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.visual_dim = visual_dim
        self.text_dim = text_dim
        self.num_classes = num_classes
        self.decoder_dim = decoder_dim
        self.num_layers = num_layers
        self.out_dim = out_dim

        # Chiếu Patch Tokens (768 -> 256) và Text Embeddings (512 -> 256) về cùng không gian
        self.kv_proj = nn.Sequential(
            nn.Linear(visual_dim, decoder_dim),
            nn.LayerNorm(decoder_dim),
        )
        self.q_proj = nn.Sequential(
            nn.Linear(text_dim, decoder_dim),
            nn.LayerNorm(decoder_dim),
        )
        # Độ lệch thích ứng nhỏ giúp Query văn bản điều chỉnh nhẹ sang miền khuôn mặt
        self.query_bias = nn.Parameter(torch.zeros(1, num_classes, decoder_dim))

        # Các tầng Cross-Attention + FFN (Pre-LN)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm_q": nn.LayerNorm(decoder_dim),
                "norm_kv": nn.LayerNorm(decoder_dim),
                "cross_attn": nn.MultiheadAttention(
                    embed_dim=decoder_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                ),
                "norm_ffn": nn.LayerNorm(decoder_dim),
                "ffn": nn.Sequential(
                    nn.Linear(decoder_dim, decoder_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(decoder_dim * 2, decoder_dim),
                    nn.Dropout(dropout),
                ),
            })
            for _ in range(num_layers)
        ])

        self.norm_out = nn.LayerNorm(decoder_dim)
        self.pool_attn = nn.Linear(decoder_dim, 1)

        proj_hidden_dim = min(decoder_dim, 256)
        self.proj_head = nn.Sequential(
            nn.Linear(decoder_dim, proj_hidden_dim),
            nn.LayerNorm(proj_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,
        text_embeds: torch.Tensor,
        return_attn: bool = False,
    ):
        """
        Args:
            patch_tokens: [B, N_patches, 768]
            text_embeds:  [num_classes, 512] hoặc [B, num_classes, 512]
            return_attn:  Nếu True, trả về thêm attn_weights [B, num_classes, N_patches]
        """
        B = patch_tokens.shape[0]
        kv = self.kv_proj(patch_tokens)  # [B, N_patches, decoder_dim]

        if text_embeds.dim() == 2:
            t_in = text_embeds.unsqueeze(0).expand(B, -1, -1)
        else:
            t_in = text_embeds
        q = self.q_proj(t_in.to(device=patch_tokens.device, dtype=patch_tokens.dtype))
        q = q + self.query_bias

        last_attn = None
        for layer in self.layers:
            q_norm = layer["norm_q"](q)
            kv_norm = layer["norm_kv"](kv)
            ca_out, attn_w = layer["cross_attn"](
                q_norm,
                kv_norm,
                kv_norm,
                need_weights=True,
                average_attn_weights=True,
            )
            q = q + ca_out
            q = q + layer["ffn"](layer["norm_ffn"](q))
            last_attn = attn_w

        q = self.norm_out(q)  # [B, num_classes, decoder_dim]
        pool_w = F.softmax(self.pool_attn(q), dim=1)  # [B, num_classes, 1]
        x_pooled = torch.sum(q * pool_w, dim=1)       # [B, decoder_dim]
        facial_features = self.proj_head(x_pooled)    # [B, out_dim]

        if return_attn:
            return facial_features, last_attn
        return facial_features


def get_fca_ablation_variants() -> List[Dict[str, Any]]:
    """
    Sinh bảng đối chiếu các cấu hình Ablation của Facial Cross-Attention Module:
    - Base (Mặc định hiện tại: 14.44M params, chiếm 90.5% trainable params).
    - Medium (1 Layer: 7.35M params, giảm 49.1%).
    - Compact (Bottleneck 384D, 2 Layers: 3.88M params, giảm 73.1%).
    - Lightweight (Bottleneck 256D, 2 Layers: 1.82M params, giảm 87.4%).
    - Tiny (Bottleneck 256D, 1 Layer: 1.03M params, giảm 92.9%).
    """
    variants_cfg = [
        {"name": "FCA-Base (Hiện tại)", "embed_dim": 768, "decoder_dim": None, "num_layers": 2, "num_heads": 8, "out_dim": 128, "note": "Checkpoint đang dùng"},
        {"name": "FCA-Medium (1 Layer)", "embed_dim": 768, "decoder_dim": None, "num_layers": 1, "num_heads": 8, "out_dim": 128, "note": "Giảm 1 tầng decoder"},
        {"name": "FCA-Compact (Bottleneck 384D)", "embed_dim": 768, "decoder_dim": 384, "num_layers": 2, "num_heads": 6, "out_dim": 128, "note": "Nút thắt 384D"},
        {"name": "FCA-Lightweight (Bottleneck 256D)", "embed_dim": 768, "decoder_dim": 256, "num_layers": 2, "num_heads": 4, "out_dim": 128, "note": "Khuyến nghị cân bằng"},
        {"name": "FCA-Tiny (Bottleneck 256D, 1 Layer)", "embed_dim": 768, "decoder_dim": 256, "num_layers": 1, "num_heads": 4, "out_dim": 128, "note": "Bản siêu nhẹ"},
    ]

    results = []
    for cfg in variants_cfg:
        m = FacialQueryCrossAttention(
            embed_dim=cfg["embed_dim"],
            decoder_dim=cfg["decoder_dim"],
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
            out_dim=cfg["out_dim"],
        )
        total_p = sum(p.numel() for p in m.parameters())
        size_fp32 = round(total_p * 4 / (1024 * 1024), 2)
        size_fp16 = round(total_p * 2 / (1024 * 1024), 2)
        results.append({
            "name": cfg["name"],
            "decoder_dim": cfg["decoder_dim"] or cfg["embed_dim"],
            "num_layers": cfg["num_layers"],
            "num_heads": cfg["num_heads"],
            "total_params": total_p,
            "size_fp32_mb": size_fp32,
            "size_fp16_mb": size_fp16,
            "reduction_vs_base": round((1.0 - total_p / 14442369) * 100, 1),
            "note": cfg["note"],
        })
    return results
