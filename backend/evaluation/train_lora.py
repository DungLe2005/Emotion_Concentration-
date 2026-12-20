"""
Huấn luyện CLIP Fine-tuning với LoRA (Low-Rank Adaptation)
Áp dụng LoRA vào các Transformer Blocks 4 -> 11 của CLIP ViT-B/16 (hoặc ViT-B/32).
Đóng băng 100% Backbone gốc (W0) và Text Encoder.
Tối ưu hóa liên kết: LoRA (Visual) + VisualProjection (512D) + FacialQueryCrossAttention (128D) + Baseline EmotionMLP Head.
Tự động merge LoRA weights vào clip_finetuned_best.pth đảm bảo tương thích 100% downstream pipeline.
"""

import sys
import os
import time
import json
import math
import argparse
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple, Optional, Iterable

# Cấu hình cache an toàn cho matplotlib trên Windows
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".tmp_mpl"),
)

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

import cv2
from torchvision import transforms
from tqdm import tqdm

# Thiết lập đường dẫn gốc backend
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

# Thư mục quản lý tập trung trọng số (weights) và báo cáo (reports)
WEIGHTS_DIR = os.path.join(BACKEND_DIR, "weights")
REPORTS_DIR = os.path.join(BACKEND_DIR, "reports")
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

import clip
from dataset.dataset_loader import (
    DatasetRegistry,
    AutoBenchmarkDatasetReader,
    RAFDBDatasetReader,
    STANDARD_EMOTIONS,
    FERPLUS_8_EMOTIONS,
    STANDARD_LABEL_TO_IDX,
    get_emotion_centroid_embeddings,
)
from models.mlp import EmotionMLP
from models.facial_cross_attention import (
    FacialQueryCrossAttention,
    CrossModalPatchAttention,
    extract_clip_visual_and_patches,
)
from models.visual_projection import VisualProjection
from models.clip_lora import (
    apply_lora_to_clip_visual,
    merge_lora_weights,
    unmerge_lora_weights,
    get_lora_parameters,
    get_clean_clip_state_dict,
    extract_lora_state_dict,
    load_lora_state_dict,
)
from models.coop_prompt import CoOpPromptLearner

# CLIP Chuẩn hóa hình ảnh (Normalizing constants)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def safe_tqdm(iterable, **kwargs):
    """Wrapper an toàn cho tqdm tránh lỗi [WinError 6] trên Windows PowerShell."""
    try:
        return tqdm(iterable, **kwargs, dynamic_ncols=False)
    except Exception:
        return iterable


def safe_torch_save(obj, fpath: str, max_retries: int = 10) -> bool:
    """Hàm lưu checkpoint an toàn chống lỗi File Lock trên Windows."""
    os.makedirs(os.path.dirname(os.path.abspath(fpath)), exist_ok=True)
    tmp_path = f"{fpath}.{os.getpid()}_{int(time.time() * 1000)}.tmp"
    try:
        torch.save(obj, tmp_path)
    except KeyboardInterrupt:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        raise
    except Exception as e:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        try:
            torch.save(obj, fpath)
            return True
        except Exception as e2:
            print(f"  ⚠️ Không thể lưu {os.path.basename(fpath)}: {e2}")
            return False

    for retry in range(max_retries):
        try:
            if os.path.exists(fpath) and sys.platform.startswith("win"):
                try:
                    os.remove(fpath)
                except Exception:
                    pass
            os.replace(tmp_path, fpath)
            return True
        except Exception:
            time.sleep(0.5 + 0.3 * retry)

    if os.path.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except Exception:
            pass
    try:
        torch.save(obj, fpath)
        return True
    except Exception as final_e:
        print(f"  ⚠️ Chưa thể ghi đè {os.path.basename(fpath)} ({final_e})")
        return False


def get_train_transform():
    """Augmentation chuyên biệt cho vi biểu cảm khuôn mặt."""
    return transforms.Compose(
        [
            transforms.Resize(240, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomResizedCrop(
                224,
                scale=(0.85, 1.0),
                ratio=(0.95, 1.05),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
            transforms.RandomErasing(
                p=0.25, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0
            ),
        ]
    )


def get_val_transform():
    """Transform tĩnh chuẩn của CLIP cho tập validation và test."""
    return transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )


class FocalLoss(nn.Module):
    """Focal Loss đa lớp kết hợp Class Weights và Label Smoothing."""

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.05,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = inputs.size(-1)
        with torch.no_grad():
            smooth_targets = torch.full_like(
                inputs, self.label_smoothing / (num_classes - 1)
            )
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        log_p = F.log_softmax(inputs, dim=-1)
        p = torch.exp(log_p)
        focal_weight = (1.0 - p) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device)[targets].unsqueeze(1)
            focal_weight = focal_weight * alpha_t

        loss = -torch.sum(focal_weight * smooth_targets * log_p, dim=-1)
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class LogitAdjustedLoss(nn.Module):
    """
    Logit-Adjusted Cross-Entropy Loss (Menon et al., ICLR 2021)
    cho dữ liệu lệch lớp (Long-Tail) như AffectNet-7 và FERPlus.
    """

    def __init__(
        self,
        log_priors: torch.Tensor,
        tau: float = 1.0,
        label_smoothing: float = 0.05,
    ):
        super().__init__()
        self.register_buffer("log_priors", log_priors.float())
        self.tau = tau
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adjusted_logits = logits + self.tau * self.log_priors.to(
            device=logits.device, dtype=logits.dtype
        )
        return F.cross_entropy(
            adjusted_logits,
            targets,
            label_smoothing=self.label_smoothing,
        )


class MultimodalEmotionDataset(Dataset):
    """Dataset nạp ảnh khuôn mặt cho mô hình Multimodal CLIP LoRA."""

    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        transform=None,
        preload_ram: bool = False,
    ):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.preload_ram = preload_ram
        self.cached_images = None
        if self.preload_ram and len(image_paths) > 0:
            print(f"  ⚡ Đang nạp trước {len(image_paths):,} ảnh vào RAM (Preload RAM)...")
            self.cached_images = []
            for p in safe_tqdm(image_paths, desc="Preload RAM"):
                try:
                    with Image.open(p) as f:
                        img = f.convert("RGB")
                except Exception:
                    img = Image.new("RGB", (224, 224), (128, 128, 128))
                self.cached_images.append(img)
            print("  ✅ Đã nạp xong toàn bộ ảnh vào RAM!")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        if self.cached_images is not None:
            image = self.cached_images[idx]
        else:
            img_path = self.image_paths[idx]
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception:
                image = Image.new("RGB", (224, 224), (128, 128, 128))

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(self.labels[idx], dtype=torch.long)


class MultimodalLoRAModel(nn.Module):
    """
    Mô hình tích hợp End-to-End CLIP LoRA (Blocks 4 -> 11):
    1. CLIP Visual Transformer (W0 frozen, LoRA blocks 4..11 trainable) -> 512D Global + 196/49 Patch Tokens (768D)
    2. Visual Projection -> 512D (Trainable)
    3. CLIP Text Prompts -> 7D Cosine Similarity (Frozen & Cached)
    4. Facial Query Cross-Attention -> 32 Learnable Queries x 2 Decoders -> 128D (Trainable)
    5. Ghép nối thành 647D -> Classifier Head (Baseline EmotionMLP) -> 7 Logits (Trainable)
    """

    def __init__(
        self,
        clip_model: nn.Module,
        target_blocks: Iterable[int] = range(4, 12),
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        num_classes: int = 7,
        facial_out_dim: int = 128,
        emotions: Optional[List[str]] = None,
        fca_variant: str = "base",
        prompt_file: Optional[str] = None,
        use_coop: bool = False,
        upgrade_patches: bool = False,
    ):
        super().__init__()
        self.clip = clip_model
        self.emotions = emotions or (FERPLUS_8_EMOTIONS if num_classes == 8 else STANDARD_EMOTIONS)
        self.num_classes = len(self.emotions)
        self.fca_variant = fca_variant.lower()
        self.use_coop = use_coop
        self.upgrade_patches = upgrade_patches
        self.capture_layers = [7, 9, 11] if upgrade_patches else None
        self.facial_out_dim = 0 if self.fca_variant == "none" else facial_out_dim

        # Nâng cấp Patch Tokens: trọng số hợp nhất đa tầng [7, 9, 11] + Logit Fusion có nhiệt độ học được
        if self.upgrade_patches:
            self.patch_layer_weights = nn.Parameter(torch.tensor([0.25, 0.35, 0.40], dtype=torch.float32))
            self.logit_scale = nn.Parameter(torch.tensor(math.log(15.0), dtype=torch.float32))
            self.clip_logit_weight = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
            self.local_logit_weight = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        else:
            self.patch_layer_weights = None
            self.logit_scale = None
            self.clip_logit_weight = None
            self.local_logit_weight = None

        # Tiêm LoRA vào nhánh Visual của CLIP
        self.lora_info = apply_lora_to_clip_visual(
            clip_model=self.clip,
            target_blocks=target_blocks,
            r=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            enable_mlp_lora=True,
        )

        # Tiền mã hóa ngữ nghĩa (cố định) HOẶC dùng CoOpPromptLearner (học được)
        if self.use_coop:
            self.prompt_learner = CoOpPromptLearner(
                classnames=self.emotions,
                clip_model=self.clip,
            )
            self.register_buffer("cached_text_norm", torch.zeros(self.num_classes, 512))
        else:
            self.prompt_learner = None
            with torch.no_grad():
                dev = next(clip_model.parameters()).device
                t_norm = get_emotion_centroid_embeddings(
                    clip_model,
                    device=dev,
                    desc_path=prompt_file,
                    emotions=self.emotions,
                )
                self.register_buffer("cached_text_norm", t_norm)

        # Tầng chiếu tuyến tính riêng biệt cho nhánh Visual (512D -> 512D)
        self.visual_proj = VisualProjection(in_dim=512, out_dim=512, dropout=0.1)

        # Facial Query Cross-Attention / Cross-Modal Patch Attention (v2)
        if self.fca_variant == "none":
            self.facial_cross_attn = None
        elif self.fca_variant == "cross_modal":
            self.facial_cross_attn = CrossModalPatchAttention(
                embed_dim=512,
                num_classes=self.num_classes,
                num_heads=8,
                per_cls_dim=16,
                dropout=0.1,
            )
            self.facial_out_dim = self.facial_cross_attn.out_dim
        elif self.fca_variant == "lightweight":
            self.facial_cross_attn = FacialQueryCrossAttention(
                embed_dim=768,
                decoder_dim=256,
                num_queries=32,
                num_heads=4,
                num_layers=2,
                out_dim=self.facial_out_dim,
                dropout=0.1,
            )
        else:
            self.facial_cross_attn = FacialQueryCrossAttention(
                embed_dim=768,
                num_queries=32,
                num_heads=8,
                num_layers=2,
                out_dim=self.facial_out_dim,
                dropout=0.1,
            )

        # Classifier Head nhận vector: [512D Visual + num_classes Text (+ facial_out_dim)]
        total_dim = 512 + self.num_classes + self.facial_out_dim
        self.head = EmotionMLP(input_dim=total_dim, num_classes=self.num_classes)

    def forward(self, images: torch.Tensor, return_aux: bool = False):
        # 1. Trích xuất đồng thời global visual (512D) và spatial patch tokens (đơn tầng hoặc đa tầng [7, 9, 11])
        img_feats, patch_tokens = extract_clip_visual_and_patches(
            self.clip.visual, images, capture_layers=self.capture_layers
        )
        if self.upgrade_patches and patch_tokens.dim() == 4:
            # Hợp nhất có trọng số 3 tầng [B, 3, N, 768] -> [B, N, 768]
            lw = F.softmax(self.patch_layer_weights, dim=0).view(1, -1, 1, 1)
            patch_tokens = torch.sum(patch_tokens * lw, dim=1)
        img_norm = img_feats / (img_feats.norm(dim=-1, keepdim=True) + 1e-5)

        # 2. Chiếu tuyến tính nhánh Visual (512D)
        h_vis = self.visual_proj(img_feats)

        # 3. Tính tương đồng ngữ nghĩa với Prompt Text (động nếu dùng CoOp, tĩnh nếu không)
        if self.prompt_learner is not None:
            text_norm = self.prompt_learner(self.clip).to(
                device=img_norm.device, dtype=img_norm.dtype
            )
        else:
            text_norm = self.cached_text_norm.to(
                device=img_norm.device, dtype=img_norm.dtype
            )

        prompt_sims = img_norm @ text_norm.T

        # 4. Facial / Cross-Modal Patch Attention (nếu bật)
        aux_logits = None
        if self.facial_cross_attn is not None:
            if self.fca_variant == "cross_modal":
                # Chiếu patch_tokens qua chính clip.visual.proj (768 -> 512) để cùng không gian với text
                v_proj = getattr(self.clip.visual, "proj", None)
                if v_proj is not None:
                    patch_512 = patch_tokens @ v_proj.to(
                        device=patch_tokens.device, dtype=patch_tokens.dtype
                    )
                else:
                    patch_512 = patch_tokens
                h_facial, aux_logits = self.facial_cross_attn(
                    patch_512, text_norm, return_logits=True
                )
            else:
                h_facial = self.facial_cross_attn(patch_tokens)
            combined = torch.cat([h_vis, prompt_sims, h_facial], dim=1)
        else:
            combined = torch.cat([h_vis, prompt_sims], dim=1)

        # 5. Dự đoán logits qua Baseline EmotionMLP (+ Logit Fusion nếu bật --upgrade_patches)
        logits = self.head(combined)
        if self.upgrade_patches:
            clip_scale = self.logit_scale.exp().clamp(max=100.0)
            logits = logits + self.clip_logit_weight * (clip_scale * prompt_sims)
            if aux_logits is not None:
                logits = logits + self.local_logit_weight * aux_logits
        if return_aux:
            return logits, aux_logits
        return logits


def set_seed(seed: int = 42):
    """Khóa toàn bộ random, numpy, torch, cuda và cuDNN để tái lập thực nghiệm."""
    import random

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    """Khởi tạo seed tất định cho từng DataLoader worker (torchvision transforms)."""
    import random

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class ModelEMA:
    """
    Exponential Moving Average (EMA) chỉ cho các tham số trainable (nhẹ ~6-12 MB),
    giúp làm mượt dao động trọng số và cải thiện khả năng tổng quát hóa trên Test Set.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            name: p.detach().clone().float()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self.backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def apply_shadow(self, model: nn.Module):
        self.backup = {}
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.shadow:
                self.backup[name] = p.data.clone()
                p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))

    def restore(self, model: nn.Module):
        for name, p in model.named_parameters():
            if name in self.backup:
                p.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> Dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Dict):
        self.decay = state.get("decay", self.decay)
        self.num_updates = state.get("num_updates", 0)
        loaded = state.get("shadow", {})
        for k, v in loaded.items():
            if k in self.shadow:
                self.shadow[k] = v.to(device=self.shadow[k].device, dtype=torch.float32)


def make_warmup_cosine_scheduler(
    optimizer: optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    eta_min_ratio: float = 0.02,
) -> optim.lr_scheduler.LambdaLR:
    """Tạo bộ lập lịch học kết hợp Warmup tuyến tính và Cosine Decay."""
    warmup_steps = max(1, warmup_steps)
    total_steps = max(warmup_steps + 1, total_steps)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return max(0.05, float(current_step + 1) / float(warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return eta_min_ratio + (1.0 - eta_min_ratio) * cosine_decay

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def load_clip_backbone(
    variant: str = "ViT-B/16",
    device: str = "cuda",
    use_local_clip: bool = False,
) -> nn.Module:
    """
    Nạp CLIP ViT an toàn:
    - Mặc định gọi clip.load() để lấy backbone gốc W0 sạch (tránh nhiễu từ checkpoint của dataset khác).
    - Nếu bật use_local_clip=True (hoặc offline): ưu tiên nạp từ clip_finetuned_best.pth nếu khớp kiến trúc.
    """
    expected_patch_size = 16 if "16" in variant else 32
    if use_local_clip:
        local_pth = os.path.join(WEIGHTS_DIR, "clip_finetuned_best.pth")
        if not os.path.exists(local_pth):
            local_pth = os.path.join(BACKEND_DIR, "models", "clip_finetuned_best.pth")
        if os.path.exists(local_pth):
            try:
                sd = torch.load(local_pth, map_location=device, weights_only=False)
                patch_w = sd.get("visual.conv1.weight", None)
                if patch_w is not None and patch_w.shape[-1] == expected_patch_size:
                    print(
                        f"  -> Nạp CLIP ViT ({variant}) từ checkpoint local có sẵn: {local_pth}"
                    )
                    model = clip.model.build_model(sd).to(device)
                    return model.float()
                else:
                    curr_size = patch_w.shape[-1] if patch_w is not None else "Unknown"
                    print(
                        f"  ℹ️ Checkpoint local có patch size {curr_size}, khác với yêu cầu {expected_patch_size}. Chuyển sang clip.load('{variant}')..."
                    )
            except Exception as e:
                print(f"  ⚠️ Nạp checkpoint local thất bại ({e}), chuyển sang clip.load...")

    print(f"  -> Nạp CLIP ViT gốc W0 thông qua clip.load('{variant}')...")
    model, _ = clip.load(variant, device=device, jit=False)
    return model.float()


def run_training(args):
    seed = getattr(args, "seed", 42)
    set_seed(seed)

    print("=" * 80)
    print("🚀 BẮT ĐẦU HUẤN LUYỆN CLIP VỚI LoRA (LOW-RANK ADAPTATION)")
    print("=" * 80)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"  - Random Seed (Khóa toàn cục): {seed}")
    print(f"  - Thiết bị tính toán: {device}")
    print(f"  - Tập dữ liệu mục tiêu: {args.dataset}")
    print(f"  - LoRA Target Blocks: {args.lora_blocks}")
    print(f"  - LoRA Rank r: {args.lora_rank}, Alpha: {args.lora_alpha}")
    print(f"  - Tổng số Epochs: {args.epochs}")
    print(f"  - Batch Size: {args.batch_size}")
    print(f"  - FP16 (AMP): {args.fp16}")

    # 1. Nạp Dataset
    data_dir = getattr(args, "data_dir", None)
    if data_dir:
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {data_dir}")
        ds_lower = args.dataset.lower()
        if ds_lower == "rafdb":
            reader = RAFDBDatasetReader("rafdb", data_dir)
        else:
            reader = AutoBenchmarkDatasetReader(args.dataset, data_dir)
    else:
        reader = DatasetRegistry.get_reader(args.dataset)
    splits = reader.get_splits()
    emotions = getattr(reader, "emotions", STANDARD_EMOTIONS)
    num_classes = len(emotions)
    print(f"  - Số lớp cảm xúc ({num_classes}): {emotions}")
    if "train" not in splits or ("val" not in splits and "test" not in splits):
        raise ValueError(
            f"Dataset '{args.dataset}' không có đủ splits 'train' và 'val'/'test'!"
        )

    raw_train_paths, raw_train_labels = splits["train"]

    # Kiểm tra xem dataset có sẵn tập validation độc lập không
    if "val" in splits and len(splits["val"][0]) > 0:
        train_paths, train_labels = raw_train_paths, raw_train_labels
        val_paths, val_labels = splits["val"]
        test_paths, test_labels = splits.get("test", ([], []))
        print(f"  - Cơ chế Split: Sử dụng tập 'val' có sẵn của dataset.")
    elif args.dataset.lower() == "rafdb" or args.val_ratio <= 0:
        # RAF-DB: giữ nguyên 100% tập Train (12,271 ảnh), không tách Val, dùng Test để theo dõi & đánh giá
        test_paths, test_labels = splits.get("test", ([], []))
        train_paths, train_labels = raw_train_paths, raw_train_labels
        val_paths, val_labels = test_paths, test_labels
        print(f"  - Cơ chế Split ({args.dataset.upper()}): Không chia Val, dùng 100% Train ({len(train_paths):,} ảnh) và Test ({len(test_paths):,} ảnh).")
    else:
        # Các dataset khác không có 'val' (VD: AffectNet-7, KMUFED):
        # Dùng Stratified Split để tách tập Validation sạch từ Train,
        # giữ tập TEST cách ly 100% để chống triệt để rò rỉ dữ liệu (Zero Data Leakage).
        test_paths, test_labels = splits.get("test", ([], []))
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            raw_train_paths,
            raw_train_labels,
            test_size=args.val_ratio,
            stratify=raw_train_labels,
            random_state=seed,
        )
        print(
            f"  - Cơ chế Split: Stratified Split {args.val_ratio * 100:.1f}% từ Train sang Validation (Chống rò rỉ 100%):"
        )
        print(f"    + Train sạch (Cập nhật Weights)       : {len(train_paths):,} ảnh")
        print(f"    + Validation (Early Stopping & Best F1): {len(val_paths):,} ảnh")
        print(f"    + Test Set (Cách ly 100% tuyệt đối)    : {len(test_paths):,} ảnh")

    if args.dry_run:
        print("\n⚡ [DRY-RUN] Giới hạn dữ liệu để kiểm thử nhanh quy trình...")
        train_paths, train_labels = train_paths[:32], train_labels[:32]
        val_paths, val_labels = val_paths[:16], val_labels[:16]
        test_paths, test_labels = test_paths[:16], test_labels[:16]
        args.epochs = 2

    print(
        f"  - Tổng số mẫu nạp: Train={len(train_paths)} | Val={len(val_paths)} | Test={len(test_paths)}"
    )

    preload = getattr(args, "preload_ram", False)
    MAX_PRELOAD_IMAGES = 30000
    preload_train = preload and len(train_paths) <= MAX_PRELOAD_IMAGES
    if preload and not preload_train:
        print(
            f"  ⚠️ Tập Train có {len(train_paths):,} ảnh (> {MAX_PRELOAD_IMAGES:,}), tự động tắt preload_ram cho Train để tránh tràn RAM!"
        )
    preload_eval = preload and len(val_paths) <= MAX_PRELOAD_IMAGES

    train_ds = MultimodalEmotionDataset(
        train_paths,
        train_labels,
        transform=get_train_transform(),
        preload_ram=preload_train,
    )
    val_ds = MultimodalEmotionDataset(
        val_paths,
        val_labels,
        transform=get_val_transform(),
        preload_ram=preload_eval,
    )
    if test_paths and test_paths == val_paths:
        test_ds = val_ds
    else:
        test_ds = (
            MultimodalEmotionDataset(
                test_paths,
                test_labels,
                transform=get_val_transform(),
                preload_ram=(preload and len(test_paths) <= MAX_PRELOAD_IMAGES),
            )
            if test_paths
            else None
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        worker_init_fn=seed_worker,
        pin_memory=True,
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            worker_init_fn=seed_worker,
            pin_memory=True,
        )
        if test_ds
        else None
    )

    # 2. Phân tích blocks mục tiêu LoRA
    if args.lora_blocks == "4-11" or args.lora_blocks == "4..11":
        target_blocks = list(range(4, 12))
    elif args.lora_blocks == "top4":
        target_blocks = list(range(8, 12))
    elif args.lora_blocks == "top6":
        target_blocks = list(range(6, 12))
    elif args.lora_blocks == "all":
        target_blocks = list(range(0, 12))
    else:
        # Danh sách phân tách dấu phẩy (vd: "4,5,6,7,8,9,10,11")
        try:
            target_blocks = [int(b.strip()) for b in args.lora_blocks.split(",")]
        except Exception:
            target_blocks = list(range(4, 12))

    # 3. Khởi tạo mô hình
    print("\n[1/4] Khởi tạo OpenAI CLIP Backbone & Tiêm LoRA...")
    base_clip = load_clip_backbone(
        args.clip_variant,
        device=str(device),
        use_local_clip=getattr(args, "use_local_clip", False),
    )
    model = MultimodalLoRAModel(
        clip_model=base_clip,
        target_blocks=target_blocks,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        num_classes=num_classes,
        emotions=emotions,
        fca_variant=getattr(args, "fca_variant", "base"),
        prompt_file=getattr(args, "prompt_file", None),
        use_coop=getattr(args, "use_coop", False),
        upgrade_patches=getattr(args, "upgrade_patches", False),
    ).to(device)

    print(f"  - Các Blocks đã tiêm LoRA: {model.lora_info['target_blocks']}")
    print(f"  - Tổng số tham số LoRA: {model.lora_info['total_lora_params']:,}")
    print(
        f"  - Biến thể FCA: {model.fca_variant} (out_dim={model.facial_out_dim}) | "
        f"CoOp: {model.use_coop} | Upgrade Patches: {model.upgrade_patches}"
    )

    # Đếm số tham số trainable
    lora_params = get_lora_parameters(model.clip)
    adapter_params = list(model.visual_proj.parameters()) + list(model.head.parameters())
    if model.facial_cross_attn is not None:
        adapter_params += list(model.facial_cross_attn.parameters())
    if model.prompt_learner is not None:
        adapter_params += list(model.prompt_learner.parameters())
    if model.upgrade_patches:
        adapter_params += [
            model.patch_layer_weights,
            model.logit_scale,
            model.clip_logit_weight,
            model.local_logit_weight,
        ]
    all_trainable_params = lora_params + adapter_params
    num_trainable_params = sum(p.numel() for p in all_trainable_params)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"  - Tham số Trainable: {num_trainable_params:,} / {total_params:,} ({num_trainable_params / total_params * 100:.2f}%)"
    )

    # 4. Thiết lập Optimizer & Scheduler
    is_large_imbalanced = any(k in args.dataset.lower() for k in ("affectnet", "ferplus"))
    eff_lora_lr = args.lora_lr if args.lora_lr is not None else (5e-5 if is_large_imbalanced else 2e-4)
    eff_head_lr = args.head_lr if args.head_lr is not None else (3e-4 if is_large_imbalanced else 1e-3)
    eff_weight_power = getattr(args, "weight_power", None)
    if eff_weight_power is None:
        eff_weight_power = 0.5 if is_large_imbalanced else 1.0

    print(
        f"  - Learning Rate: LoRA={eff_lora_lr:.2e}, Head={eff_head_lr:.2e} | Weight Power={eff_weight_power}"
    )

    optimizer = optim.AdamW(
        [
            {
                "params": lora_params,
                "lr": eff_lora_lr,
                "weight_decay": 1e-2,
                "name": "lora",
            },
            {
                "params": adapter_params,
                "lr": eff_head_lr,
                "weight_decay": 1e-4,
                "name": "adapter",
            },
        ]
    )

    scheduler_type = getattr(args, "scheduler", "cosine")
    if scheduler_type == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-6
        )
        print("  - LR Scheduler: ReduceLROnPlateau (mode=max trên Val F1, factor=0.5, patience=4)")
    else:
        warmup_steps = max(1, args.warmup_epochs)
        scheduler = make_warmup_cosine_scheduler(
            optimizer=optimizer,
            total_steps=args.epochs,
            warmup_steps=warmup_steps,
            eta_min_ratio=0.02,
        )
        print(f"  - LR Scheduler: Warmup ({warmup_steps} ep) + Cosine Decay ({args.epochs} ep)")

    use_ema = getattr(args, "use_ema", False)
    ema = ModelEMA(model, decay=0.999) if use_ema else None
    if ema is not None:
        print("  - Model EMA: BẬT (decay=0.999)")
    mixup_alpha = float(getattr(args, "mixup_alpha", 0.0))
    if mixup_alpha > 0:
        print(f"  - Mixup: BẬT (alpha={mixup_alpha}, prob=0.5)")

    # 5. Class Weights & Loss
    class_counts = np.bincount(train_labels, minlength=num_classes)
    total_samples = len(train_labels)

    if is_large_imbalanced:
        priors = np.maximum(class_counts, 1).astype(np.float32) / float(total_samples)
        log_priors = torch.tensor(np.log(priors), dtype=torch.float32, device=device)
        criterion = LogitAdjustedLoss(
            log_priors=log_priors,
            tau=1.0,
            label_smoothing=0.05,
        )
        print("  - Cơ chế cân bằng lớp: LogitAdjustedLoss (tau=1.0, shuffle=True không lặp ảnh)")
    else:
        raw_weights = total_samples / (
            num_classes * np.maximum(class_counts, 1).astype(float)
        )
        if eff_weight_power != 1.0:
            class_weights_np = np.power(raw_weights, eff_weight_power)
            class_weights_np = class_weights_np / np.mean(class_weights_np)
            class_weights_np = np.clip(class_weights_np, 0.3, 4.0)
        else:
            class_weights_np = raw_weights
        print(f"  - Class Weights: {[round(float(w), 2) for w in class_weights_np]}")
        class_weights = torch.tensor(class_weights_np, dtype=torch.float, device=device)
        criterion = FocalLoss(alpha=class_weights, gamma=2.0, label_smoothing=0.05)

    scaler = (
        torch.amp.GradScaler("cuda", init_scale=args.init_scale)
        if args.fp16 and device.type == "cuda"
        else None
    )

    # Resume checkpoint nếu được yêu cầu
    start_epoch = 1
    start_step = 0
    best_val_f1 = 0.0
    patience_counter = 0
    if args.resume or args.resume_file:
        resume_candidates = []
        if args.resume_file:
            # 1. Đường dẫn trực tiếp nếu tồn tại
            if os.path.exists(args.resume_file):
                resume_candidates.append(os.path.abspath(args.resume_file))
            # 2. Thử ghép với resume_dir nếu có
            if args.resume_dir:
                resume_candidates.append(os.path.join(args.resume_dir, args.resume_file))
            # 3. Tìm trong các thư mục chuẩn
            resume_candidates.extend([
                os.path.join(WEIGHTS_DIR, args.resume_file),
                os.path.join(args.save_dir, args.resume_file),
                os.path.join(BACKEND_DIR, "..", "resume", args.resume_file),
                os.path.join("/content/drive/MyDrive/edufocus_weights_rafdb", args.resume_file),
            ])
        else:
            if args.resume_dir:
                resume_candidates.extend(
                    [
                        os.path.join(args.resume_dir, "lora_last.pth"),
                        os.path.join(args.resume_dir, "lora_best.pth"),
                    ]
                )
            is_custom_save_dir = os.path.abspath(args.save_dir) != os.path.abspath(WEIGHTS_DIR)
            resume_candidates.extend(
                [
                    os.path.join(args.save_dir, "lora_last.pth"),
                    os.path.join(args.save_dir, "lora_best.pth"),
                    os.path.join(
                        f"/content/drive/MyDrive/edufocus_weights_{args.dataset.lower()}",
                        "lora_last.pth",
                    ),
                    os.path.join(
                        f"/content/drive/MyDrive/edufocus_weights_{args.dataset.lower()}",
                        "lora_best.pth",
                    ),
                ]
            )
            if not is_custom_save_dir:
                resume_candidates.extend(
                    [
                        os.path.join(WEIGHTS_DIR, "lora_last.pth"),
                        os.path.join(WEIGHTS_DIR, "lora_best.pth"),
                        os.path.join(BACKEND_DIR, "..", "resume", "lora_last.pth"),
                        os.path.join(BACKEND_DIR, "..", "resume", "lora_best.pth"),
                    ]
                )

        found_ckpt = None
        for p in resume_candidates:
            if p and os.path.exists(p):
                found_ckpt = p
                break

        if found_ckpt:
            print(f"\n🔄 Tiến hành Resume từ Checkpoint: {found_ckpt}")
            try:
                ckpt = torch.load(found_ckpt, map_location=device, weights_only=False)
                ckpt_n_cls = ckpt.get("num_classes")
                if ckpt_n_cls is None and "head" in ckpt and "fc3.weight" in ckpt["head"]:
                    ckpt_n_cls = int(ckpt["head"]["fc3.weight"].shape[0])
                ckpt_ds = ckpt.get("dataset")
                if (ckpt_n_cls is not None and ckpt_n_cls != num_classes) or (
                    ckpt_ds is not None and ckpt_ds.lower() != args.dataset.lower()
                ):
                    print(
                        f"  ⚠️ Checkpoint không tương thích (dataset={ckpt_ds}, num_classes={ckpt_n_cls} != {args.dataset}/{num_classes}). Bỏ qua resume và huấn luyện mới từ Epoch 1!"
                    )
                    ckpt = None

                if ckpt is not None and "lora_state_dict" in ckpt:
                    load_lora_state_dict(model.clip, ckpt["lora_state_dict"])
                    print("  ✅ Đã phục hồi LoRA weights.")
                elif ckpt is not None and "model_state_dict" in ckpt:
                    print(
                        "  ⚠️ Cảnh báo: Checkpoint chứa 'model_state_dict' (phiên bản cũ sequential unfreeze), không phải LoRA!"
                    )

                if ckpt is not None:
                    if "visual_proj" in ckpt:
                        try:
                            model.visual_proj.load_state_dict(ckpt["visual_proj"])
                            print("  ✅ Đã phục hồi VisualProjection.")
                        except Exception as e:
                            print(f"  ⚠️ Không thể nạp VisualProjection ({e})")
                    if "facial_cross_attn" in ckpt:
                        try:
                            model.facial_cross_attn.load_state_dict(
                                ckpt["facial_cross_attn"]
                            )
                            print("  ✅ Đã phục hồi FacialQueryCrossAttention.")
                        except Exception as e:
                            print(
                                f"  ⚠️ Checkpoint có kích thước FacialCrossAttn cũ không khớp kiến trúc 128D ({e})"
                            )
                    if ckpt.get("prompt_learner") is not None and model.prompt_learner is not None:
                        try:
                            model.prompt_learner.load_state_dict(ckpt["prompt_learner"])
                            print("  ✅ Đã phục hồi CoOpPromptLearner.")
                        except Exception as e:
                            print(f"  ⚠️ Không thể nạp CoOpPromptLearner ({e})")
                    if model.upgrade_patches and ckpt.get("patch_fuse_state"):
                        try:
                            pfs = ckpt["patch_fuse_state"]
                            for k in ("patch_layer_weights", "logit_scale", "clip_logit_weight", "local_logit_weight"):
                                if k in pfs and getattr(model, k, None) is not None:
                                    getattr(model, k).data.copy_(pfs[k].to(device))
                            print("  ✅ Đã phục hồi Patch Fusion & Logit Scale weights.")
                        except Exception as e:
                            print(f"  ⚠️ Không thể nạp patch_fuse_state ({e})")
                    if "head" in ckpt:
                        try:
                            model.head.load_state_dict(ckpt["head"])
                            print("  ✅ Đã phục hồi EmotionMLP Head.")
                        except Exception as e:
                            print(
                                f"  ⚠️ Checkpoint có kích thước Head cũ không khớp ({e})"
                            )
                    if "optimizer" in ckpt:
                        try:
                            optimizer.load_state_dict(ckpt["optimizer"])
                            print("  ✅ Đã phục hồi Optimizer state.")
                        except Exception as opt_e:
                            print(f"  ⚠️ Bỏ qua nạp Optimizer state ({opt_e})")
                    if "scheduler" in ckpt and ckpt["scheduler"]:
                        try:
                            scheduler.load_state_dict(ckpt["scheduler"])
                            print("  ✅ Đã phục hồi LR Scheduler state.")
                        except Exception:
                            pass
                    if ckpt.get("scaler") is not None and ckpt["scaler"] and scaler is not None:
                        try:
                            scaler.load_state_dict(ckpt["scaler"])
                            print("  ✅ Đã phục hồi GradScaler FP16 state.")
                        except Exception:
                            pass
                    if ema is not None and ckpt.get("ema_state") is not None:
                        try:
                            ema.load_state_dict(ckpt["ema_state"])
                            print("  ✅ Đã phục hồi Model EMA state.")
                        except Exception:
                            pass

                    saved_step = int(ckpt.get("step_in_epoch", 0))
                    if saved_step > 0:
                        start_epoch = ckpt.get("epoch", 1)
                        start_step = saved_step
                    else:
                        start_epoch = ckpt.get("epoch", 0) + 1
                        start_step = 0
                    best_val_f1 = ckpt.get("best_val_f1", ckpt.get("val_f1", 0.0))
                    patience_counter = ckpt.get("patience_counter", 0)
                    print(
                        f"  🎉 Nạp thành công! Tiếp tục từ Epoch {start_epoch} (Step {start_step}), Best Val F1 hiện tại: {best_val_f1:.4f}"
                    )
            except Exception as e:
                print(f"  ❌ Lỗi khi nạp checkpoint {found_ckpt}: {e}")
                print("  ⚠️ Bắt đầu huấn luyện từ Epoch 1.")
        else:
            print(
                f"\n⚠️ [RESUME CẢNH BÁO] Không tìm thấy file checkpoint nào trong các vị trí tìm kiếm:"
            )
            for p in resume_candidates[:4]:
                print(f"    - {p}")
            print(f"  ➡️ Huấn luyện sẽ bắt đầu từ Epoch 1.")

    # 6. Vòng lặp huấn luyện
    print("\n[2/4] Bắt đầu quá trình Huấn Luyện LoRA...")
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    resume_root_dir = os.path.join(BACKEND_DIR, "..", "resume")
    os.makedirs(resume_root_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    drive_sync_dir = None
    if os.path.exists("/content/drive/MyDrive"):
        drive_sync_dir = f"/content/drive/MyDrive/edufocus_weights_{args.dataset.lower()}"
        os.makedirs(drive_sync_dir, exist_ok=True)
        print(f"  ☁️ Đã bật đồng bộ checkpoint tự động lên Google Drive: {drive_sync_dir}")

    is_custom_save_dir = os.path.abspath(args.save_dir) != os.path.abspath(WEIGHTS_DIR)

    def _build_ckpt(ep: int, step_ep: int, v_f1: float, v_acc: float) -> Dict:
        return {
            "dataset": args.dataset.lower(),
            "epoch": ep,
            "step_in_epoch": step_ep,
            "num_classes": num_classes,
            "emotions": emotions,
            "val_f1": v_f1,
            "val_acc": v_acc,
            "best_val_f1": best_val_f1,
            "patience_counter": patience_counter,
            "lora_info": model.lora_info,
            "lora_state_dict": extract_lora_state_dict(model.clip),
            "visual_proj": model.visual_proj.state_dict(),
            "facial_cross_attn": model.facial_cross_attn.state_dict() if model.facial_cross_attn is not None else None,
            "fca_variant": model.fca_variant,
            "use_coop": model.use_coop,
            "upgrade_patches": model.upgrade_patches,
            "patch_fuse_state": (
                {
                    "patch_layer_weights": model.patch_layer_weights.detach().cpu(),
                    "logit_scale": model.logit_scale.detach().cpu(),
                    "clip_logit_weight": model.clip_logit_weight.detach().cpu(),
                    "local_logit_weight": model.local_logit_weight.detach().cpu(),
                }
                if model.upgrade_patches
                else None
            ),
            "prompt_learner": model.prompt_learner.state_dict() if model.prompt_learner is not None else None,
            "head": model.head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "scaler": scaler.state_dict() if scaler else None,
            "ema_state": ema.state_dict() if ema is not None else None,
        }

    def _save_last_checkpoint(ckpt_obj: Dict):
        safe_torch_save(ckpt_obj, os.path.join(args.save_dir, "lora_last.pth"))
        if not is_custom_save_dir:
            safe_torch_save(ckpt_obj, os.path.join(WEIGHTS_DIR, "lora_last.pth"))
            safe_torch_save(ckpt_obj, os.path.join(resume_root_dir, "lora_last.pth"))
        if drive_sync_dir:
            try:
                import shutil
                shutil.copy2(
                    os.path.join(args.save_dir, "lora_last.pth"),
                    os.path.join(drive_sync_dir, "lora_last.pth"),
                )
            except Exception:
                pass

    save_every_steps = getattr(args, "save_every_steps", 0)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        total_train_loss = 0.0
        batches_run = 0

        # Dùng generator cố định theo seed + epoch để tái lập & resume đúng step giữa chừng
        ep_generator = torch.Generator()
        ep_generator.manual_seed(seed + epoch)
        epoch_train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            generator=ep_generator,
            num_workers=args.workers,
            worker_init_fn=seed_worker,
            pin_memory=True,
        )

        pbar = safe_tqdm(
            epoch_train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d} [Train]"
        )
        for batch_idx, (imgs, lbls) in enumerate(pbar):
            if epoch == start_epoch and start_step > 0 and batch_idx < start_step:
                continue

            imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(
                device, non_blocking=True
            )
            use_batch_mixup = (mixup_alpha > 0.0) and (np.random.rand() < 0.5) and (imgs.size(0) > 1)
            if use_batch_mixup:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(imgs.size(0), device=device)
                imgs = lam * imgs + (1.0 - lam) * imgs[perm]
                lbls_b = lbls[perm]

            def _compute_loss(out_logits, out_aux):
                if use_batch_mixup:
                    l_main = lam * criterion(out_logits, lbls) + (1.0 - lam) * criterion(out_logits, lbls_b)
                    if out_aux is not None:
                        l_aux = lam * criterion(out_aux, lbls) + (1.0 - lam) * criterion(out_aux, lbls_b)
                        return l_main + 0.3 * l_aux
                    return l_main
                l_main = criterion(out_logits, lbls)
                if out_aux is not None:
                    return l_main + 0.3 * criterion(out_aux, lbls)
                return l_main

            optimizer.zero_grad()

            if scaler is not None:
                prev_scale = scaler.get_scale()
                with torch.amp.autocast("cuda"):
                    logits, aux_logits = model(imgs, return_aux=True)
                    loss = _compute_loss(logits, aux_logits)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                if ema is not None and scaler.get_scale() >= prev_scale:
                    ema.update(model)
            else:
                logits, aux_logits = model(imgs, return_aux=True)
                loss = _compute_loss(logits, aux_logits)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=1.0)
                optimizer.step()
                if ema is not None:
                    ema.update(model)

            total_train_loss += loss.item()
            batches_run += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            if save_every_steps > 0 and (batch_idx + 1) % save_every_steps == 0:
                mid_ckpt = _build_ckpt(epoch, batch_idx + 1, best_val_f1, 0.0)
                _save_last_checkpoint(mid_ckpt)
                print(f"\n  💾 [Checkpoint giữa Epoch {epoch}] Đã lưu tại step {batch_idx + 1}/{len(epoch_train_loader)}")

        start_step = 0
        avg_train_loss = total_train_loss / max(1, batches_run)

        # Đánh giá trên Validation (nếu bật EMA thì dùng trọng số EMA để đánh giá)
        if ema is not None:
            ema.apply_shadow(model)
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for imgs, lbls in safe_tqdm(
                val_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d} [Val]"
            ):
                imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(
                    device, non_blocking=True
                )
                if scaler is not None:
                    with torch.amp.autocast("cuda"):
                        logits = model(imgs)
                        loss = criterion(logits, lbls)
                else:
                    logits = model(imgs)
                    loss = criterion(logits, lbls)

                val_loss += loss.item()
                preds = torch.argmax(logits, dim=-1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(lbls.cpu().numpy())

        avg_val_loss = val_loss / max(1, len(val_loader))
        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds, average="macro")
        elapsed = time.time() - t0

        if scheduler_type == "plateau":
            scheduler.step(val_f1)
        else:
            scheduler.step()

        curr_lora_lr = optimizer.param_groups[0]["lr"]
        curr_head_lr = optimizer.param_groups[1]["lr"]

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | "
            f"LR (LoRA/Head): {curr_lora_lr:.2e}/{curr_head_lr:.2e} | "
            f"Time: {elapsed:.1f}s"
        )

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        # Kiểm tra lưu checkpoint tốt nhất (lưu trọng số đang đánh giá — tức EMA nếu bật)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            best_ckpt_data = _build_ckpt(epoch, 0, val_f1, val_acc)
            best_ckpt_data["best_val_f1"] = best_val_f1
            best_ckpt_data["patience_counter"] = patience_counter
            print(
                f"  ⭐ [KỶ LỤC MỚI] Đạt Best Val F1: {best_val_f1:.4f}! Đang lưu toàn bộ trọng số vào '{os.path.relpath(WEIGHTS_DIR, BACKEND_DIR)}/'..."
            )

            # 1. Lưu checkpoint lora_best.pth
            safe_torch_save(
                best_ckpt_data, os.path.join(args.save_dir, "lora_best.pth")
            )
            if not is_custom_save_dir:
                safe_torch_save(best_ckpt_data, os.path.join(WEIGHTS_DIR, "lora_best.pth"))
                safe_torch_save(
                    best_ckpt_data, os.path.join(resume_root_dir, "lora_best.pth")
                )
            if drive_sync_dir and os.path.exists(drive_sync_dir):
                try:
                    import shutil

                    shutil.copy2(
                        os.path.join(args.save_dir, "lora_best.pth"),
                        os.path.join(drive_sync_dir, "lora_best.pth"),
                    )
                except Exception:
                    pass

            # 2. Lưu module con vào save_dir (nếu dùng save_dir mặc định thì đồng bộ thêm sang models/backend)
            models_dir = os.path.join(BACKEND_DIR, "models")
            os.makedirs(models_dir, exist_ok=True)
            if is_custom_save_dir:
                sub_target_dirs = [args.save_dir]
                head_target_dirs = [args.save_dir]
            else:
                sub_target_dirs = list({os.path.abspath(d): d for d in [WEIGHTS_DIR, models_dir, args.save_dir]}.values())
                head_target_dirs = list({os.path.abspath(d): d for d in [WEIGHTS_DIR, BACKEND_DIR, args.save_dir]}.values())

            for target_dir in sub_target_dirs:
                safe_torch_save(
                    model.visual_proj.state_dict(),
                    os.path.join(target_dir, "visual_proj_best.pth"),
                )
                if model.facial_cross_attn is not None:
                    safe_torch_save(
                        model.facial_cross_attn.state_dict(),
                        os.path.join(target_dir, "facial_cross_attn_best.pth"),
                    )



            # Lưu trọng số Baseline EmotionMLP
            for target_dir in head_target_dirs:
                safe_torch_save(
                    model.head.state_dict(),
                    os.path.join(target_dir, "emotion_mlp_weights.pth"),
                )
                safe_torch_save(
                    model.head.state_dict(),
                    os.path.join(
                        target_dir, f"emotion_mlp_weights_{args.dataset.lower()}.pth"
                    ),
                )
                safe_torch_save(
                    model.head.state_dict(),
                    os.path.join(target_dir, "emotion_resmlp_weights.pth"),
                )

            print(f"  ✅ Đã lưu trọng số vào thư mục: {args.save_dir}")

            # 3. MERGE LORA WEIGHTS VÀO CLIP ĐỂ XUẤT CHUẨN OPENAI CLIP (302 keys)
            print(
                "  🔄 Đang Merge LoRA weights vào bản sao CLIP ViT để xuất 'clip_finetuned_best.pth'..."
            )
            merge_lora_weights(model.clip)
            clean_clip_sd = get_clean_clip_state_dict(model.clip)
            for target_dir in sub_target_dirs:
                safe_torch_save(
                    clean_clip_sd, os.path.join(target_dir, "clip_finetuned_best.pth")
                )
            unmerge_lora_weights(model.clip)
            print(
                "  ✅ Đã xuất 'clip_finetuned_best.pth' chuẩn OpenAI CLIP (302 keys) tương thích 100% downstream!"
            )
        else:
            patience_counter += 1

        # Khôi phục trọng số train gốc sau khi đánh giá EMA, rồi lưu lora_last.pth
        if ema is not None:
            ema.restore(model)
        _save_last_checkpoint(_build_ckpt(epoch, 0, val_f1, val_acc))

        if patience_counter > 0 and args.patience > 0 and patience_counter >= args.patience:
            print(
                f"\n🛑 Kích hoạt Early Stopping: Val F1 không cải thiện sau {args.patience} epochs."
            )
            break

    # 7. Đánh giá cuối cùng trên Test Set
    if test_loader:
        print("\n[3/4] Đánh giá mô hình tốt nhất trên Test Set...")
        # Nạp lại weights tốt nhất từ thư mục save_dir (ưu tiên) hoặc WEIGHTS_DIR
        best_pth = os.path.join(args.save_dir, "lora_best.pth")
        if not os.path.exists(best_pth):
            best_pth = os.path.join(WEIGHTS_DIR, "lora_best.pth")
        if os.path.exists(best_pth):
            ckpt = torch.load(best_pth, map_location=device, weights_only=False)
            if "lora_state_dict" in ckpt:
                load_lora_state_dict(model.clip, ckpt["lora_state_dict"])
            if "visual_proj" in ckpt:
                try:
                    model.visual_proj.load_state_dict(ckpt["visual_proj"])
                except Exception:
                    pass
            if ckpt.get("facial_cross_attn") is not None and model.facial_cross_attn is not None:
                try:
                    model.facial_cross_attn.load_state_dict(ckpt["facial_cross_attn"])
                except Exception:
                    pass
            if ckpt.get("prompt_learner") is not None and model.prompt_learner is not None:
                try:
                    model.prompt_learner.load_state_dict(ckpt["prompt_learner"])
                except Exception:
                    pass
            if model.upgrade_patches and ckpt.get("patch_fuse_state"):
                pfs = ckpt["patch_fuse_state"]
                for k in ("patch_layer_weights", "logit_scale", "clip_logit_weight", "local_logit_weight"):
                    if k in pfs and getattr(model, k, None) is not None:
                        getattr(model, k).data.copy_(pfs[k].to(device))
            if "head" in ckpt:
                try:
                    model.head.load_state_dict(ckpt["head"])
                except Exception:
                    pass

        model.eval()
        use_tta = getattr(args, "tta", False)
        test_preds, test_targets = [], []
        with torch.no_grad():
            for imgs, lbls in safe_tqdm(test_loader, desc=f"Testing{'+TTA' if use_tta else ''}"):
                imgs = imgs.to(device, non_blocking=True)
                if scaler is not None:
                    with torch.amp.autocast("cuda"):
                        logits = model(imgs)
                        if use_tta:
                            logits_flip = model(torch.flip(imgs, dims=[3]))
                else:
                    logits = model(imgs)
                    if use_tta:
                        logits_flip = model(torch.flip(imgs, dims=[3]))

                if use_tta:
                    probs = 0.5 * (
                        F.softmax(logits.float(), dim=-1)
                        + F.softmax(logits_flip.float(), dim=-1)
                    )
                    preds = torch.argmax(probs, dim=-1)
                else:
                    preds = torch.argmax(logits, dim=-1)
                test_preds.extend(preds.cpu().numpy())
                test_targets.extend(lbls.numpy())

        test_acc = accuracy_score(test_targets, test_preds)
        test_f1 = f1_score(test_targets, test_preds, average="macro", zero_division=0)
        print("\n" + "=" * 60)
        print(f"📊 KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST ({args.dataset.upper()}):")
        print(f"  - Test Accuracy : {test_acc * 100:.2f}%")
        print(f"  - Test Macro-F1 : {test_f1 * 100:.2f}%")
        print("=" * 60)
        print("\nBáo cáo chi tiết theo từng lớp cảm xúc:")
        print(
            classification_report(
                test_targets,
                test_preds,
                labels=list(range(num_classes)),
                target_names=emotions,
                digits=4,
                zero_division=0,
            )
        )

        # Lưu kết quả Test vào JSON
        test_report = {
            "dataset": args.dataset,
            "num_classes": num_classes,
            "emotions": emotions,
            "num_samples": len(test_targets),
            "test_accuracy": float(test_acc * 100.0),
            "test_macro_f1": float(test_f1 * 100.0),
            "checkpoint": best_pth,
        }
        report_json_path = os.path.join(REPORTS_DIR, f"test_report_{args.dataset.lower()}.json")
        with open(report_json_path, "w", encoding="utf-8") as rf:
            json.dump(test_report, rf, indent=2, ensure_ascii=False)
        print(f"  ✅ Đã lưu báo cáo Test tại: {report_json_path}")

    # 8. Lưu lịch sử huấn luyện vào thư mục reports tập trung
    print("\n[4/4] Lưu lịch sử huấn luyện...")
    hist_path = os.path.join(REPORTS_DIR, "training_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    # Lưu thêm bản sao tại save_dir nếu save_dir khác reports
    if args.save_dir and args.save_dir != REPORTS_DIR:
        safe_copy_path = os.path.join(args.save_dir, "training_history.json")
        try:
            with open(safe_copy_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
        except Exception:
            pass
    print(f"  ✅ Lịch sử huấn luyện đã ghi vào: {hist_path}")
    print("\n🎉 HUẤN LUYỆN LoRA HOÀN TẤT THÀNH CÔNG!")


def main():
    parser = argparse.ArgumentParser(
        description="Huấn Luyện CLIP Fine-Tuning với LoRA"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="rafdb",
        help="Tên dataset: rafdb, affectnet, affectnet7, ferplus, kmufed",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Đường dẫn thư mục dữ liệu trực tiếp (VD: đường dẫn tải từ kagglehub)",
    )
    parser.add_argument(
        "--use_local_clip",
        action="store_true",
        help="Dùng lại clip_finetuned_best.pth cục bộ làm backbone khởi tạo thay vì tải CLIP gốc W0",
    )
    parser.add_argument(
        "--epochs", type=int, default=70, help="Tổng số epoch tối đa (Mặc định: 70)"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Số epochs không cải thiện trước khi Early Stopping (Mặc định: 20)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size (Mặc định: 16)",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.10,
        help="Tỷ lệ tách tập Validation từ Train khi dataset chỉ có Train/Test (Mặc định: 0.10 tức 10%%)",
    )
    parser.add_argument(
        "--clip_variant",
        type=str,
        default="ViT-B/16",
        help="Biến thể CLIP: ViT-B/16 (Khuyến nghị, 196 tokens) hoặc ViT-B/32 (49 tokens)",
    )
    parser.add_argument(
        "--lora_blocks",
        type=str,
        default="4-11",
        help="Khối blocks tiêm LoRA: 4-11, top4, top6, all hoặc danh sách phân tách dấu phẩy (Mặc định: 4-11)",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=8,
        help="Hạng LoRA Rank r (Mặc định: 8)",
    )
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=16.0,
        help="Hệ số scale LoRA alpha (Mặc định: 16.0)",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="Dropout cho LoRA (Mặc định: 0.05)",
    )
    parser.add_argument(
        "--lora_lr",
        type=float,
        default=None,
        help="Learning rate cho LoRA (Mặc định: 2e-4 cho RAF-DB, tự hạ 5e-5 cho AffectNet/FERPlus)",
    )
    parser.add_argument(
        "--head_lr",
        type=float,
        default=None,
        help="Learning rate cho Projections + Cross-Attention + Head (Mặc định: 1e-3 cho RAF-DB, tự hạ 3e-4 cho AffectNet/FERPlus)",
    )
    parser.add_argument(
        "--weight_power",
        type=float,
        default=None,
        help="Số mũ làm mượt class weights (Mặc định: 1.0 cho RAF-DB, 0.5 [sqrt] cho AffectNet/FERPlus)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0", help="Thiết bị: cuda:0 hoặc cpu"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Số worker nạp dữ liệu (Mặc định: 0 cho Windows)",
    )
    parser.add_argument(
        "--preload_ram",
        action="store_true",
        help="Nạp trước toàn bộ ảnh vào RAM để triệt tiêu thời gian I/O đĩa (Khuyên dùng cho Colab)",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=WEIGHTS_DIR,
        help="Thư mục lưu weights tập trung (Mặc định: backend/weights)",
    )
    parser.add_argument(
        "--dry_run", action="store_true", help="Chế độ test nhanh pipeline"
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Kích hoạt chế độ huấn luyện nửa độ chính xác FP16 (AMP)",
    )
    parser.add_argument(
        "--init_scale",
        type=float,
        default=1024.0,
        help="Hệ số scale ban đầu cho GradScaler FP16 (Mặc định: 1024.0)",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=2,
        help="Số epoch Warmup học tăng dần ở đầu (Mặc định: 2)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Bật chế độ tiếp tục huấn luyện (resume)",
    )
    parser.add_argument(
        "--resume_dir",
        type=str,
        default=None,
        help="Đường dẫn thư mục chứa checkpoint resume",
    )
    parser.add_argument(
        "--resume_file",
        type=str,
        default=None,
        help="Tên file checkpoint cụ thể trong folder resume",
    )
    parser.add_argument(
        "--save_every_steps",
        type=int,
        default=0,
        help="Lưu checkpoint giữa epoch sau mỗi N bước (khuyên dùng 500 cho AffectNet-7)",
    )
    parser.add_argument(
        "--fca_variant",
        type=str,
        default="base",
        choices=["base", "lightweight", "none", "cross_modal"],
        help="Biến thể nhánh Patch Attention: base (14.4M), lightweight (1.89M), cross_modal (Text-Guided ~1.4M), none (bỏ FCA)",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="Đường dẫn file JSON prompt (Mặc định: backend/fer_descriptions.json)",
    )
    parser.add_argument(
        "--use_coop",
        action="store_true",
        help="Bật CoOp-style learnable context prompts (khởi tạo từ cụm từ tự nhiên, tối ưu qua CLIP Text Encoder đóng băng)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed cố định cho random, numpy, torch, cuda và DataLoader (Mặc định: 42)",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Bật Horizontal Flip Test-Time Augmentation khi đánh giá cuối trên Test Set",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["cosine", "plateau"],
        help="Bộ lập lịch LR: cosine (mặc định) hoặc plateau (ReduceLROnPlateau theo Val F1)",
    )
    parser.add_argument(
        "--mixup_alpha",
        type=float,
        default=0.0,
        help="Hệ số Mixup (0.0 = tắt, khuyến nghị 0.2 khi train dài để chống học vẹt)",
    )
    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="Bật Model EMA (decay=0.999) cho các tham số trainable",
    )
    parser.add_argument(
        "--upgrade_patches",
        action="store_true",
        help="Nâng cấp Patch Tokens đa tầng [7,9,11] + Logit Fusion với logit_scale học được",
    )
    args = parser.parse_args()

    run_training(args)


if __name__ == "__main__":
    main()
