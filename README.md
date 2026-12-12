# 🎓 EduFocus AI — Hệ Thống Nhận Diện Cảm Xúc Đa Mô Thức & Đánh Giá Độ Tập Trung

> **Hệ thống nhận diện cảm xúc khuôn mặt (FER) dựa trên OpenAI CLIP ViT-B/16 + LoRA + Text-Guided Cross-Modal Patch Attention (v2), kết hợp theo dõi đa khuôn mặt và đánh giá mức độ tập trung trong lớp học.**

---

## 📌 Mục Lục
1. [Tổng Quan & Mục Tiêu](#1-tổng-quan--mục-tiêu)
2. [Kiến Trúc Mô Hình Hiện Tại (`cross_modal` v2)](#2-kiến-trúc-mô-hình-hiện-tại-cross_modal-v2)
3. [Kết Quả Thực Nghiệm & Bảng Ablation](#3-kết-quả-thực-nghiệm--bảng-ablation)
4. [Cấu Trúc Hệ Thống Thời Gian Thực & Đánh Giá Tập Trung](#4-cấu-trúc-hệ-thống-thời-gian-thực--đánh-giá-tập-trung)
5. [Cấu Trúc Thư Mục Dự Án](#5-cấu-trúc-thư-mục-dự-án)
6. [Cài Đặt & Huấn Luyện](#6-cài-đặt--huấn-luyện)
7. [Vận Hành Backend / Frontend & API](#7-vận-hành-backend--frontend--api)
8. [Hạn Chế Hiện Tại & Hướng Cải Tiến](#8-hạn-chế-hiện-tại--hướng-cải-tiến)
9. [Tài Liệu Tham Khảo](#9-tài-liệu-tham-khảo)

---

## 1. Tổng Quan & Mục Tiêu

**EduFocus AI** giải quyết bài toán **nhận diện cảm xúc khuôn mặt (FER)** 7 lớp cơ bản (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`) — đồng thời hỗ trợ **8 lớp** cho **FERPlus** (thêm `contempt`) — và theo dõi **độ tập trung (Concentration Index)** của học sinh theo thời gian thực.

Các thành phần kỹ thuật cốt lõi hiện có trong mã nguồn:
- **Backbone**: OpenAI **CLIP ViT-B/16** (196 patch tokens `14 × 14`, đóng băng `W0`), tiêm **LoRA** (`r=8, α=16`) vào **Attention (QKV/Out) + MLP (`c_fc`, `c_proj`)** của các blocks **4–11**.
- **Prompt Text**: Mẫu câu thống nhất **`"a photo of a {emotion} face"`** mã hóa qua CLIP Text Encoder đóng băng (tiền tính 1 lần).
- **Nhánh Patch Attention (`CrossModalPatchAttention` v2)**: Chiếu `patch_tokens` qua chính **`clip.visual.proj`** (`768 → 512`) để giữ nguyên không gian ảnh–chữ 512D của CLIP; dùng Text Embeddings làm Query truy vấn 196 patch tokens; giữ nguyên **danh tính từng lớp (Query2Label-style)** kèm **auxiliary loss (`0.3 ×`)**.
- **Cân bằng lớp dữ liệu lớn (Long-Tail)**: Tự động áp dụng **`LogitAdjustedLoss`** (Menon et al., *ICLR 2021*) với `shuffle=True` cho `affectnet` và `ferplus`.
- **Hỗ trợ đa phiên trên Google Colab**: Lưu checkpoint giữa epoch (`--save_every_steps`), tự động đồng bộ Google Drive (`MyDrive/edufocus_weights_<dataset>/`), tách biệt `--save_dir` và kiểm tra tương thích `dataset`/`num_classes` khi `--resume`.

---

## 2. Kiến Trúc Mô Hình Hiện Tại (`cross_modal` v2)

```mermaid
flowchart TD
    IMG["Ảnh khuôn mặt [B, 3, 224, 224]"] --> CLIP["CLIP ViT-B/16 (W0 frozen, LoRA blocks 4-11)"]
    CLIP --> CLS["Global CLS [B, 512]"]
    CLIP --> PATCH["Patch Tokens (ln_post) [B, 196, 768]"]

    CLS --> VPROJ["VisualProjection (Residual + LN)<br/>h_vis: [B, 512]"]
    CLS --> TSIM["Cosine Similarity với Text<br/>('a photo of a {emotion} face')<br/>prompt_sims: [B, C]"]

    PATCH --> P512["Chiếu qua clip.visual.proj (768 → 512)<br/>L2 Normalize [B, 196, 512]"]
    P512 --> CMA["CrossModalPatchAttention v2 (512D, 1.60M params)<br/>Text Query [B, C, 512] ↔ Patches [B, 196, 512]<br/>Per-class local_logits [B, C] + Flatten [B, C×16]"]

    CMA -. "Aux Loss (0.3×)" .-> L_AUX["Loss phụ trên local_logits"]
    VPROJ --> CAT["Concat [B, 512 + C + C×17]<br/>(638D cho 7 lớp | 656D cho 8 lớp)"]
    TSIM --> CAT
    CMA --> CAT

    CAT --> MLP["EmotionMLP (Linear → BN → LeakyReLU → Dropout 0.3)<br/>→ Logits [B, C]"]
    MLP --> L_MAIN["Main Loss (FocalLoss / LogitAdjustedLoss)"]
```

### Chi tiết các nhánh
| Thành phần | File mã nguồn | Đầu vào → Đầu ra | Vai trò |
| :--- | :--- | :--- | :--- |
| **CLIP ViT-B/16 + LoRA (4–11)** | [clip_lora.py](file:///D:/Emotion_Concentration/backend/models/clip_lora.py) | `[B, 3, 224, 224]` → CLS `512D` + Patches `196×768D` | Self-Attention 12 tầng; LoRA tinh chỉnh blocks 4–11 mà không ghi đè `W0`. |
| **`VisualProjection`** | [visual_projection.py](file:///D:/Emotion_Concentration/backend/models/visual_projection.py) | `[B, 512]` → `[B, 512]` | Khối Residual + `LayerNorm` + `GELU` + `Dropout(0.1)`. |
| **Text Prompts** | [dataset_loader.py](file:///D:/Emotion_Concentration/backend/dataset/dataset_loader.py) | `C` lớp → `[C, 512]` (L2-norm) | Mã hóa `"a photo of a {emotion} face"` 1 lần rồi lưu buffer. |
| **`CrossModalPatchAttention` v2** | [facial_cross_attention.py](file:///D:/Emotion_Concentration/backend/models/facial_cross_attention.py) | `196×512D` + `C×512D` → `[B, C×17]` | **1,595,447** tham số (~1.60M). Giữ chung không gian 512D CLIP và danh tính từng lớp (không dùng pooling gộp chung). Hỗ trợ `return_attn=True` xuất `[B, C, 196]`. |
| **`EmotionMLP`** | [mlp.py](file:///D:/Emotion_Concentration/backend/models/mlp.py) | `638D` (7 lớp) / `656D` (8 lớp) → `[B, C]` | `Linear → 512 → 256 → C` với `BatchNorm1d`, `LeakyReLU(0.1)`, `Dropout(0.3)`. |

> **Các biến thể `--fca_variant` có sẵn trong `train_lora.py` phục vụ Ablation:**
> - `none`: bỏ nhánh Patch Attention (`519D` cho 7 lớp).
> - `lightweight`: `FacialQueryCrossAttention` với bottleneck `256D` (**1,888,385** tham số, `647D`).
> - `base`: `FacialQueryCrossAttention` bản gốc `768D`, 2 layers (**14,442,369** tham số, `647D`).
> - `cross_modal` (**tốt nhất hiện tại**): `CrossModalPatchAttention` v2 (**1,595,447** tham số, `638D` cho 7 lớp / `656D` cho 8 lớp).

---

## 3. Kết Quả Thực Nghiệm & Bảng Ablation

### 3.1. Ablation trên **RAF-DB** (Test Set: 3,068 ảnh — Bước 1 `train_lora.py`)

*Cấu hình chung: ViT-B/16, LoRA blocks 4–11 (`r=8, α=16`), `batch_size=64`, `fp16`, train 100% tập Train (12,271 ảnh), đánh giá trên 3,068 ảnh Test.*

| Biến thể (`--fca_variant`) | Tham số nhánh Patch | Accuracy | Macro-F1 | Macro P / R | `disgust` F1 | `fear` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` (`519D`) | 0 | 89.24% | 83.16% | 83.88% / 82.62% | 0.6601 | 0.7000 |
| `lightweight` (`FCA-256D`, `647D`) | 1,888,385 | 89.28% | 83.33% | 84.14% / 82.69% | 0.6599 | 0.7183 |
| `base` (`FCA-768D`, `647D`) | 14,442,369 | 88.62% | 83.06% | 84.41% / 81.91% | 0.7006 | 0.7092 |
| `cross_modal` v1 (`768→256`, pooling gộp) | 1,486,465 | 88.72% | 83.73% | 83.46% / 84.30% | 0.7049 | **0.7376** |
| **`cross_modal` v2 (`512D` CLIP + Q2L, 35 ep)** | **1,595,447** | **89.34%** | **83.87%** | **84.11% / 83.85%** | **0.7075** | 0.7190 |

#### Chi tiết từng lớp — `cross_modal` v2 trên RAF-DB (Epoch 28/35)
| Cảm xúc | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `angry` | 0.8424 | 0.8580 | 0.8502 | 162 |
| `disgust` | 0.7761 | 0.6500 | 0.7075 | 160 |
| `fear` | 0.6962 | 0.7432 | 0.7190 | 74 |
| `happy` | 0.9654 | 0.9418 | 0.9534 | 1,185 |
| `neutral` | 0.8586 | 0.8838 | 0.8710 | 680 |
| `sad` | 0.8569 | 0.9142 | 0.8846 | 478 |
| `surprise` | 0.8920 | 0.8784 | 0.8851 | 329 |
| **Accuracy / Macro avg** | **0.8411** | **0.8385** | **89.34% / 83.87%** | **3,068** |

> [!NOTE]
> - Về **lịch học LR**: trên RAF-DB (12k ảnh), `--epochs 35` với Cosine Decay cho kết quả tốt hơn `--epochs 100` (vì với 100 epochs, LR còn giữ quá cao ở giai đoạn hội tụ epoch 10–25).
> - Về **giao thức RAF-DB**: khi chạy `rafdb` không tách `val`, tập Test (3,068 ảnh) được dùng theo dõi mỗi epoch để chọn `lora_best.pth`. Nếu cần tách biệt tuyệt đối, truyền `--val_ratio 0.1`.

### 3.2. Kết quả trên **AffectNet-7** (In-Domain, Validation chuẩn: 3,499 ảnh)
*(Chạy trên bản `FCA-Base` cũ trước khi chuyển sang `cross_modal` v2 và `LogitAdjustedLoss`)*

| Cơ chế cân bằng lớp | Test Accuracy | Test Macro-F1 | `disgust` Recall | `fear` Recall | `happy` Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FocalLoss` (`weight_power=0.5`) | 62.85% | 61.95% | 35.07% | 49.80% | 92.00% |
| `WeightedRandomSampler` (`alpha=None`) | 63.85% | 63.39% | 41.28% | 51.80% | 89.00% |
| `LogitAdjustedLoss` (`tau=1.0`, đã tích hợp) | *Chưa chạy lại* | — | — | — | — |

### 3.3. Đối chiếu Cross-Domain (GFER, ECCV 2024 — Table 1)
*(Train trên RAF-DB → đánh giá Zero-Shot trên FERPlus và AffectNet-7)*

| Mô hình | Hội nghị | RAF-DB | FERPlus | AffectNet-7 |
| :--- | :---: | :---: | :---: | :---: |
| SCN | CVPR 2020 | 87.32% | 58.37% | 42.85% |
| EAC | ECCV 2022 | 89.54% | 54.38% | 43.91% |
| OFER | ICCV 2023 | 89.07% | 53.90% | 42.73% |
| CAFE | ECCV 2024 | 88.72% | 73.16% | 45.86% |
| **EduFocus AI (bản cũ 88.53%)** | 2026 | 88.53% | 76.14% *(7 lớp)* | *Cần chạy lại* |

*(Lưu ý: Lần chạy AffectNet Cross-Domain 7.12% trước đó do lỗi ánh xạ thứ tự nhãn số 0–6 giữa FER2013 và AffectNet; lỗi đã được sửa trong `evaluate_cross_domain.py` và `dataset_loader.py` nhưng chưa có log chạy lại từ checkpoint `cross_modal` v2 mới.)*

---

## 4. Cấu Trúc Hệ Thống Thời Gian Thực & Đánh Giá Tập Trung

- **Phát hiện & theo dõi khuôn mặt** ([temporal_tracker.py](file:///D:/Emotion_Concentration/backend/temporal_tracker.py)): MediaPipe `FaceLandmarker` (tối đa 20 khuôn mặt, fallback RetinaFace), ghép ID theo IoU, làm mượt xác suất bằng EMA (`α = 0.35`) và ngưỡng trễ Hysteresis chống nhấp nháy nhãn.
- **Phát hiện nói (Speaking Detection)** ([landmark_features.py](file:///D:/Emotion_Concentration/backend/features/landmark_features.py)): theo dõi MAR (Mouth Aspect Ratio) để hạ ảnh hưởng cử động miệng khi học sinh phát biểu.
- **Tính điểm tập trung (`Concentration Index`, 0–100)** ([session_tracker.py](file:///D:/Emotion_Concentration/backend/session_tracker.py)): tổ hợp xác suất 7 cảm xúc theo trọng số tham chiếu (Sharma et al., 2019), lưu lịch sử JSON và tự động xuất báo cáo Excel (`.xlsx`).

---

## 5. Cấu Trúc Thư Mục Dự Án

```
Emotion_Concentration/
├── README.md
├── train_rafdb_colab.ipynb                 # Notebook huấn luyện & đánh giá trên Google Colab
├── backend/
│   ├── main.py                             # FastAPI server & REST endpoints
│   ├── pipeline.py                         # EmotionPipeline inference thời gian thực
│   ├── session_tracker.py                  # Ghi nhận phiên học & xuất báo cáo Excel
│   ├── temporal_tracker.py                 # IoU tracking, EMA & Hysteresis
│   ├── fer_descriptions.json               # 8 lớp × 10 mô tả FACS sạch (lưu trữ tham khảo)
│   ├── weights/                            # Checkpoints tách biệt theo thư mục từng dataset
│   ├── cache/                              # Cache đặc trưng (.npz)
│   ├── reports/                            # Báo cáo JSON / Markdown / Confusion Matrix
│   ├── dataset/
│   │   ├── dataset_loader.py               # Readers: RAF-DB, FERPlus (8 lớp), AffectNet-7 + Prompt
│   │   └── dataset_preprocessor.py         # Trích xuất & lưu cache đặc trưng
│   ├── models/
│   │   ├── clip_lora.py                    # Tiêm LoRA vào CLIP ViT blocks 4–11 + Merge/Unmerge
│   │   ├── facial_cross_attention.py       # FacialQueryCrossAttention & CrossModalPatchAttention v2
│   │   ├── visual_projection.py            # Residual VisualProjection 512D
│   │   └── mlp.py                          # EmotionMLP classifier
│   ├── features/
│   │   └── landmark_features.py            # EAR, MAR, Head Pose
│   └── evaluation/
│       ├── train_lora.py                   # Script train chính (--fca_variant, --resume, --save_every_steps)
│       ├── evaluate_cross_domain.py        # Eval In-Domain / Cross-Domain (tự nhận diện 7/8 lớp & fca_variant)
│       ├── run_complete_pipeline.py        # Pipeline 3 bước (LoRA → Cache → EmotionMLP)
│       ├── train_ensemble.py               # Train riêng EmotionMLP trên cache .npz
│       ├── download_benchmarks.py          # Tải FERPlus & AffectNet-7 qua KaggleHub
│       └── model_profiler.py               # Đo tham số, FLOPs/MACs, độ trễ & FPS
└── frontend/                               # React 18 + Vite + Tailwind Dashboard
```

---

## 6. Cài Đặt & Huấn Luyện

### 6.1. Cài đặt môi trường
```bash
# Backend
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows PowerShell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# Frontend (Node.js >= 18)
cd ../frontend
npm install
```

### 6.2. Huấn luyện trên RAF-DB (`cross_modal` v2 — cấu hình tốt nhất)
```bash
python -u backend/evaluation/train_lora.py \
  --dataset rafdb \
  --fca_variant cross_modal \
  --save_dir backend/weights/rafdb_cross_modal_v2 \
  --clip_variant ViT-B/16 --batch_size 64 --workers 2 --preload_ram \
  --epochs 35 --patience 15 --fp16
```

### 6.3. Huấn luyện In-Domain trên FERPlus (8 lớp) & AffectNet-7 (Auto-Resume)
```bash
# FERPlus (8 lớp gồm contempt, tự động bật LogitAdjustedLoss + LR 5e-5/3e-4)
python -u backend/evaluation/train_lora.py \
  --dataset ferplus --data_dir "<ferplus_path>" \
  --fca_variant cross_modal --save_dir backend/weights/ferplus \
  --clip_variant ViT-B/16 --epochs 30 --patience 8 --batch_size 64 --workers 2 --preload_ram --fp16 --resume

# AffectNet-7 (lưu checkpoint giữa epoch mỗi 500 steps, đồng bộ Google Drive)
python -u backend/evaluation/train_lora.py \
  --dataset affectnet --data_dir "<affectnet_path>" \
  --fca_variant cross_modal --save_dir backend/weights/affectnet \
  --clip_variant ViT-B/16 --epochs 15 --patience 5 --batch_size 128 --workers 2 --fp16 \
  --save_every_steps 500 --resume
```

### 6.4. Đánh giá In-Domain / Cross-Domain
```bash
# Cross-Domain (từ checkpoint RAF-DB cross_modal v2)
python backend/evaluation/evaluate_cross_domain.py \
  --checkpoint backend/weights/rafdb_cross_modal_v2/lora_best.pth \
  --dataset all --rafdb_dir "<rafdb_path>" --ferplus_dir "<ferplus_path>" --affectnet_dir "<affectnet_path>" \
  --batch_size 64 --fp16
```

---

## 7. Vận Hành Backend / Frontend & API

```bash
# Terminal 1 — FastAPI Backend (http://localhost:8000)
cd backend && python main.py

# Terminal 2 — React Frontend (http://localhost:5173)
cd frontend && npm run dev
```

| Phương thức | Endpoint | Chức năng |
| :--- | :--- | :--- |
| `POST` | `/analyze_emotion` | Phân tích cảm xúc & độ tập trung từ khung hình video (có lưu phiên). |
| `POST` | `/analyze_single_frame` | Phân tích 1 ảnh tĩnh độc lập. |
| `POST` | `/session/start` | Bắt đầu phiên học mới. |
| `GET` | `/session/current` | Thống kê phần trăm cảm xúc & điểm tập trung hiện tại. |
| `GET` | `/session/history` | Lịch sử snapshot theo từng phút. |
| `GET` | `/session/score` | Điểm tổng kết buổi học. |
| `POST` | `/session/end` | Chốt phiên học và lưu lịch sử. |
| `GET` | `/session/export_excel` | Xuất báo cáo `.xlsx`. |
| `GET` | `/session/past_sessions` | Danh sách các phiên học đã lưu. |

---

## 8. Hạn Chế Hiện Tại & Hướng Cải Tiến

### Hạn chế cần khắc phục / hoàn thiện thực nghiệm
1. **Đồng bộ `pipeline.py` (inference thời gian thực) với `cross_modal` v2**: Backend hiện tại cần được cập nhật nạp checkpoint `CrossModalPatchAttention` v2 (`638D`) và prompt `"a photo of a {emotion} face"` khi bạn chốt thay thế bộ trọng số `647D` cũ.
2. **Thiếu số liệu thực nghiệm mới sau khi sửa**:
   - Chưa chạy lại **Cross-Domain** (RAF-DB `cross_modal` v2 → FERPlus & AffectNet-7) sau khi sửa lỗi map nhãn AffectNet.
   - Chưa chạy lại **AffectNet-7 In-Domain** với `cross_modal` v2 + `LogitAdjustedLoss`.
   - Chưa có log kết quả cuối cùng của **FERPlus 8 lớp In-Domain**.
3. **Thiếu bằng chứng trực quan & phân tích lỗi**:
   - Chưa xuất **Confusion Matrix** và **Attention Heatmap** (`[7, 14, 14]`) từ checkpoint `cross_modal` v2 (`89.34%`) trên ảnh test RAF-DB để kiểm chứng Query của từng cảm xúc đang bám đúng vùng cơ mặt nào.
4. **Khoảng cách với SOTA chuyên biệt khuôn mặt**:
   - Trên **RAF-DB**, bản `cross_modal` v2 (`89.34%`) còn cách **EAC** (`89.54%`) **0.20%**, và thấp hơn các phương pháp prompt learning gần đây như **MPA-FER** (`92.51%` với ViT-B/16).
   - Trên **AffectNet-7**, giới hạn chính đến từ việc CLIP ViT-B/16 pretrain trên ảnh tổng quát web (khác với IR50 pretrain trên MS-Celeb-1M trong POSTER++).

### Hướng cải tiến ưu tiên
1. **Chốt `cross_modal` v2 làm mặc định** trong `train_lora.py` và đồng bộ `pipeline.py` + `dataset_preprocessor.py`.
2. **Xuất Confusion Matrix + Attention Heatmap `[7, 14, 14]`** trên checkpoint RAF-DB `89.34%`.
3. **Thử nghiệm thêm trên RAF-DB**: Horizontal Flip TTA khi suy luận, thử **prompt ensembling sạch** từ `fer_descriptions.json` (so sánh trực tiếp với `"a photo of a {emotion} face"` trên đúng kiến trúc v2), hoặc **learnable text prompts (CoOp-style)** trên 512D.
4. **Hoàn thiện bảng Cross-Domain (GFER)** và **AffectNet-7 / FERPlus** bằng checkpoint `cross_modal` v2 để báo cáo đầy đủ.
5. **Đánh giá lại nhánh đo độ tập trung**: Tách bạch rõ phần đóng góp của mô hình FER với các trọng số $\omega_k$ đặt tay trong công thức tính điểm tập trung, tránh đưa ra tuyên bố vượt quá bằng chứng thực nghiệm.

---

## 9. Tài Liệu Tham Khảo

1. **Dosovitskiy, A., et al. (2021).** *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
2. **Radford, A., et al. (2021).** *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
3. **Hu, E. J., et al. (2022).** *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
4. **Menon, A. K., et al. (2021).** *Long-Tail Learning via Logit Adjustment.* ICLR 2021. [arXiv:2007.07314](https://arxiv.org/abs/2007.07314)
5. **Ridnik, T., et al. (2023).** *ML-Decoder: Scalable and Versatile Classification Head.* WACV 2023. [arXiv:2111.12933](https://arxiv.org/abs/2111.12933)
6. **Lin, T. Y., et al. (2017).** *Focal Loss for Dense Object Detection.* ICCV 2017. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)
7. **Lugaresi, C., et al. (2019).** *MediaPipe: A Framework for Building Perception Pipelines.* CVPR Workshop 2019. [arXiv:1906.08172](https://arxiv.org/abs/1906.08172)
