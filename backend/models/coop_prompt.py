"""
CoOp-Style Learnable Context Prompt Learner cho OpenAI CLIP (Zhou et al., IJCV 2022).
Học trực tiếp các context token vectors `self.ctx` ([n_ctx, 512]) đặt trước tên lớp cảm xúc:
    [SOS] [CTX_1 ... CTX_n] [CLASS_NAME] face. [EOS] ...
Backbone CLIP Text Encoder giữ đóng băng 100%; gradient chảy ngược từ loss phân loại qua
Text Encoder về `self.ctx` để tối ưu mỏ neo ngữ nghĩa 512D cho cả Cosine Similarity và
CrossModalPatchAttention v2.
"""

from typing import List, Optional
import torch
import torch.nn as nn


class CoOpPromptLearner(nn.Module):
    """
    Học context prompt mềm dùng chung cho các lớp cảm xúc (chỉ n_ctx * 512 tham số trainable).
    Mặc định khởi tạo từ cụm từ `"a photo of a"` (n_ctx = 4) hoặc `"a close up photo of a"` (n_ctx = 6)
    để bắt đầu đúng tại không gian pretrain của CLIP thay vì nhiễu ngẫu nhiên.
    """

    def __init__(
        self,
        classnames: List[str],
        clip_model: nn.Module,
        n_ctx: int = 8,
        ctx_init: Optional[str] = "a real-world close-up photo of a",
    ):
        super().__init__()
        import clip

        self.classnames = list(classnames)
        self.num_classes = len(self.classnames)

        # Dùng tên tính từ tự nhiên khớp với pretrain CLIP (tương tự fer_templates.json)
        adj_map = {
            "angry": "angry",
            "disgust": "disgusted",
            "fear": "fearful",
            "happy": "happy",
            "neutral": "neutral",
            "sad": "sad",
            "surprise": "surprised",
            "contempt": "contemptuous",
        }
        natural_names = [adj_map.get(c.lower(), c) for c in self.classnames]

        device = next(clip_model.parameters()).device
        dtype = clip_model.token_embedding.weight.dtype
        ctx_dim = int(clip_model.ln_final.weight.shape[0])

        # Khởi tạo context vectors từ cụm từ có nghĩa nếu có
        if ctx_init:
            ctx_init_clean = ctx_init.replace("_", " ").strip()
            init_tok = clip.tokenize(ctx_init_clean).to(device)
            # Số token thực (không tính SOS và EOS)
            n_words = int((init_tok[0] != 0).sum().item()) - 2
            n_ctx_actual = max(1, n_words)
            with torch.no_grad():
                init_emb = clip_model.token_embedding(init_tok).type(dtype)
            ctx_vectors = init_emb[0, 1 : 1 + n_ctx_actual, :].clone().float()
            self.n_ctx = n_ctx_actual
        else:
            self.n_ctx = n_ctx
            ctx_vectors = torch.empty(self.n_ctx, ctx_dim, dtype=torch.float32)
            nn.init.normal_(ctx_vectors, std=0.02)

        self.ctx = nn.Parameter(ctx_vectors)  # [n_ctx, 512] — tham số duy nhất trainable

        # Tạo prompt khung để tách SOS (prefix) và [CLASS_NAME] face. EOS (suffix)
        prompt_prefix = " ".join(["X"] * self.n_ctx)
        prompts = [f"{prompt_prefix} {name} face." for name in natural_names]
        tokenized_prompts = clip.tokenize(prompts).to(device)  # [C, 77]

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(torch.float32)

        self.register_buffer("tokenized_prompts", tokenized_prompts)
        self.register_buffer("token_prefix", embedding[:, :1, :])  # [C, 1, 512]
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx :, :])  # [C, 77-1-n_ctx, 512]

        # Vị trí token EOS của mỗi lớp để rút text feature cuối
        eos_indices = tokenized_prompts.argmax(dim=-1)
        self.register_buffer("eos_indices", eos_indices)

        print(
            f"[CoOp] Đã khởi tạo CoOpPromptLearner: {self.num_classes} lớp, n_ctx={self.n_ctx} "
            f"({self.ctx.numel():,} tham số học được, init='{ctx_init or 'random'}')."
        )

    def forward(self, clip_model: nn.Module) -> torch.Tensor:
        """
        Trả về text embeddings đã chuẩn hóa L2 shape [num_classes, 512] (float32),
        có giữ đồ thị gradient về `self.ctx`.
        """
        dev = self.ctx.device
        prefix = self.token_prefix.to(device=dev)
        suffix = self.token_suffix.to(device=dev)
        ctx = self.ctx.unsqueeze(0).expand(self.num_classes, -1, -1)  # [C, n_ctx, 512]

        prompts = torch.cat([prefix, ctx, suffix], dim=1)  # [C, 77, 512]
        clip_dtype = clip_model.transformer.resblocks[0].attn.in_proj_weight.dtype

        x = (prompts.to(dtype=clip_dtype) + clip_model.positional_embedding.to(device=dev, dtype=clip_dtype))
        x = x.permute(1, 0, 2)  # [77, C, 512]
        x = clip_model.transformer(x)
        x = x.permute(1, 0, 2)  # [C, 77, 512]
        x = clip_model.ln_final(x)

        eos_idx = self.eos_indices.to(device=dev)
        text_features = x[torch.arange(self.num_classes, device=dev), eos_idx] @ clip_model.text_projection.to(device=dev, dtype=x.dtype)
        text_features = text_features.float()
        text_features = text_features / (text_features.norm(dim=-1, keepdim=True) + 1e-6)
        return text_features
