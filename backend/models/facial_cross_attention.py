import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, List


def extract_clip_visual_and_patches(
    visual_encoder: nn.Module,
    images: torch.Tensor,
    capture_layers: Optional[List[int]] = None,
):
    """
    Trích xuất đồng thời Global Visual Feature (512D) và Spatial Patch Tokens (768D)
    từ CLIP VisionTransformer trong 1 forward pass duy nhất.

    Args:
        visual_encoder: clip_model.visual (clip.model.VisionTransformer)
        images: Tensor ảnh [B, 3, 224, 224]
        capture_layers: Nếu truyền danh sách tầng (VD: [7, 9, 11]), trả về thêm
            patch_tokens đa tầng shape [B, L, N_patches, 768] đã qua ln_post;
            nếu None (mặc định), trả về patch_tokens tầng cuối [B, N_patches, 768].

    Returns:
        global_feature: Tensor [B, 512] đã qua ln_post và projection
        patch_tokens:   Tensor [B, N_patches, 768] hoặc [B, L, N_patches, 768]
    """
    v = visual_encoder
    x = images.type(v.conv1.weight.dtype)

    # 1. Patch embedding qua Conv2d
    x = v.conv1(x)  # [B, width, G, G]
    x = x.reshape(x.shape[0], x.shape[1], -1)  # [B, width, N_patches]
    x = x.permute(0, 2, 1)  # [B, N_patches, width]

    # 2. Thêm CLS token
    cls_token = v.class_embedding.to(x.dtype) + torch.zeros(
        x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
    )
    x = torch.cat([cls_token, x], dim=1)  # [B, 1 + N_patches, width]

    # 3. Positional embedding & ln_pre
    x = x + v.positional_embedding.to(x.dtype)
    x = v.ln_pre(x)

    # 4. ViT Transformer Blocks (chạy tuần tự từng block để giữ thông tin đa tầng không tốn thêm FLOPs)
    x = x.permute(1, 0, 2)  # [1 + N_patches, B, width]
    if capture_layers:
        capture_set = set(capture_layers)
        captured = {}
        for idx, block in enumerate(v.transformer.resblocks):
            x = block(x)
            if idx in capture_set:
                # Chuyển tạm sang [B, N_patches, width] và qua ln_post
                captured[idx] = v.ln_post(x[1:, :, :].permute(1, 0, 2)).float()
        x = x.permute(1, 0, 2)
        ordered = [captured[i] for i in capture_layers if i in captured]
        patch_tokens = torch.stack(ordered, dim=1) if ordered else v.ln_post(x[:, 1:, :]).float()
    else:
        x = v.transformer(x)
        x = x.permute(1, 0, 2)  # [B, 1 + N_patches, width]
        patch_tokens = v.ln_post(x[:, 1:, :]).float()

    # 5. Global CLS vector (512D)
    cls_out = v.ln_post(x[:, 0, :])
    if v.proj is not None:
        global_feature = cls_out @ v.proj
    else:
        global_feature = cls_out

    return global_feature.float(), patch_tokens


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

        if self.decoder_dim != self.embed_dim:
            self.in_proj = nn.Sequential(
                nn.Linear(embed_dim, self.decoder_dim),
                nn.LayerNorm(self.decoder_dim),
            )
        else:
            self.in_proj = nn.Identity()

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
    Text-Guided Cross-Modal Patch Attention (v2 — giữ nguyên không gian 512D của CLIP & danh tính lớp):
    1. Nhận patch_tokens_512 đã được chiếu qua chính `clip.visual.proj` (768 -> 512) và L2-normalize,
       nên Patch Tokens [B, N, 512] và Text Embeddings [C, 512] nằm CÙNG không gian căn chỉnh ảnh-chữ của CLIP.
    2. Thực hiện Cross-Attention trực tiếp trong không gian 512D (không dùng kv_proj/q_proj ngẫu nhiên).
    3. KHÔNG gộp chung `sum(q * pool_w)` làm mất danh tính lớp:
       - Mỗi query lớp c xuất ra 1 logit cục bộ riêng (Query2Label-style): `local_logits [B, C]`.
       - Chiếu gọn từng lớp [B, C, per_cls_dim] rồi flatten giữ nguyên thứ tự lớp -> [B, C * per_cls_dim].
       - Ghép [local_logits, flattened_cls_feats] -> [B, C * (per_cls_dim + 1)].
    """

    def __init__(
        self,
        embed_dim: int = 512,
        num_classes: int = 7,
        num_heads: int = 8,
        per_cls_dim: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.per_cls_dim = per_cls_dim
        self.out_dim = num_classes * (per_cls_dim + 1)

        # Độ lệch thích ứng nhỏ khởi tạo 0 để giữ nguyên điểm neo ngữ nghĩa CLIP ban đầu
        self.query_bias = nn.Parameter(torch.zeros(1, num_classes, embed_dim))

        # 1 tầng Cross-Attention + FFN trực tiếp trong không gian 512D (Pre-LN)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm_out = nn.LayerNorm(embed_dim)

        # Query2Label-style per-class logit head (giữ riêng trọng số cho từng lớp c)
        self.cls_weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.normal_(self.cls_weight, std=0.02)
        self.cls_bias = nn.Parameter(torch.zeros(num_classes))

        # Chiếu gọn từng lớp rồi flatten giữ nguyên danh tính từng lớp
        self.per_cls_proj = nn.Sequential(
            nn.Linear(embed_dim, per_cls_dim),
            nn.LayerNorm(per_cls_dim),
            nn.GELU(),
        )

    def forward(
        self,
        patch_tokens_512: torch.Tensor,
        text_embeds: torch.Tensor,
        return_logits: bool = False,
        return_attn: bool = False,
    ):
        """
        Args:
            patch_tokens_512: [B, N_patches, 512] (đã chiếu qua clip.visual.proj)
            text_embeds:      [num_classes, 512] hoặc [B, num_classes, 512] (đã L2-normalize)
            return_logits:    Nếu True, trả về thêm local_logits [B, num_classes]
            return_attn:      Nếu True, trả về thêm attn_weights [B, num_classes, N_patches]
        """
        B = patch_tokens_512.shape[0]
        kv = F.normalize(patch_tokens_512.float(), dim=-1, eps=1e-6)  # [B, N_patches, 512]

        if text_embeds.dim() == 2:
            t_in = text_embeds.unsqueeze(0).expand(B, -1, -1)
        else:
            t_in = text_embeds
        t_in = F.normalize(t_in.to(device=kv.device, dtype=kv.dtype), dim=-1, eps=1e-6)

        q = t_in + self.query_bias  # [B, C, 512]

        q_norm = self.norm_q(q)
        kv_norm = self.norm_kv(kv)
        ca_out, attn_w = self.cross_attn(
            q_norm,
            kv_norm,
            kv_norm,
            need_weights=True,
            average_attn_weights=True,
        )
        q = q + ca_out
        q = q + self.ffn(self.norm_ffn(q))
        q = self.norm_out(q)  # [B, C, 512]

        # 1. Per-class local logits [B, C]
        local_logits = (q * self.cls_weight.unsqueeze(0)).sum(dim=-1) + self.cls_bias

        # 2. Identity-preserving flattened class features [B, C * per_cls_dim]
        cls_feats = self.per_cls_proj(q).reshape(B, -1)

        # 3. Ghép [local_logits, cls_feats] giữ nguyên danh tính từng lớp
        facial_features = torch.cat([local_logits, cls_feats], dim=1)  # [B, C * (per_cls_dim + 1)]

        outputs = [facial_features]
        if return_logits:
            outputs.append(local_logits)
        if return_attn:
            outputs.append(attn_w)
        return tuple(outputs) if len(outputs) > 1 else facial_features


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
