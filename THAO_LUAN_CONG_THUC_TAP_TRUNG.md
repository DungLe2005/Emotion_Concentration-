# Thảo luận chỉnh sửa Công thức & Trọng số Tính Độ Tập Trung

Tài liệu này tổng hợp hiện trạng trong codebase, các vấn đề cần xử lý (cả về mặt **toán học** lẫn **trích dẫn khoa học**), và các phương án đề xuất để cùng thống nhất trước khi sửa code và cập nhật slide/báo cáo.

---

## 1. Hiện trạng trong hệ thống

### 1.1. Công thức đang chạy
Trong `backend/session_tracker.py` (`calculate_concentration_score`, dòng 118–142):

$$\text{Score} = \text{clip}\left(\frac{\sum_{i=1}^{7} w_i \cdot P_i - \min(w)}{\max(w) - \min(w)} \times 100,\ 0,\ 100\right)$$

- $P_i \in [0, 1]$: xác suất (ở cấp độ frame) hoặc tỷ lệ trung bình cả buổi (`emotions_percent / 100`) của 7 cảm xúc.
- Ngoài ra, trong `compute_score()` (dòng 469–476) còn tính thêm:
  $$\text{raw\_score} = \frac{\sum_{i=1}^7 w_i P_i}{\sum_{i=1}^7 w_i}$$

### 1.2. Hai bộ trọng số đang tồn tại
| Cảm xúc | `DEFAULT_WEIGHTS` (`session_tracker.py`) | Calibrated (`emotion_config.json`) | Ghi chú |
| :--- | :---: | :---: | :--- |
| `neutral` | `+0.30` | `+19.0667` | Cao nhất |
| `surprise` | `+0.15` | `+11.5384` | Tò mò / chú ý |
| `happy` | `+0.10` | `+1.1681` | **Bị rất thấp ở bản calibrated** |
| `sad` | `-0.05` | `-4.7819` | Tiêu cực |
| `disgust` | `-0.05` | `-2.5308` | Tiêu cực |
| `angry` | `-0.10` | `-9.0782` | Tiêu cực |
| `fear` | `-0.20` | `-15.3834` | Thấp nhất |

> `emotion_config.json` được calibrate trên `num_samples = 60` (`pearson_r = 0.9426`, `p_value = 4.44e-06`).

### 1.3. Các vấn đề của hiện trạng
1. **Lệch trích dẫn khoa học trong comment/docstring (`session_tracker.py`):**
   - Đang ghi cơ sở là *Whitehill et al. (2014)*, *Fredricks et al. (2004)*, *Likert (1932)*.
   - Thực tế: *Whitehill et al. (2014)* dùng SVM-Gabor và Logistic Regression trên 20 Action Units + Head Pose, **không** đề xuất công thức 7 cảm xúc $\sum w_i P_i$. *Fredricks (2004)* và *Likert (1932)* cũng không có công thức toán học này.
2. **Trọng số `happy` trong `emotion_config.json` bị lệch bất thường (`1.1681`):**
   - Trong `emotion_config.json`, `max(w) = 19.0667`, `min(w) = -15.3834` (biên độ `34.45`).
   - Nếu một học sinh cười/hào hứng (`happy = 1.0`), điểm tập trung chỉ đạt:
     $$\frac{1.1681 - (-15.3834)}{19.0667 - (-15.3834)} \times 100 \approx 48.0\% \quad (\text{mức Trung bình})$$
   - Con số `48%` cho trạng thái `happy = 100%` là hơi thấp về mặt trực quan sư phạm (do overfitting trên 60 mẫu calibration).
3. **Biến `raw_score = sum_w_p / sum_w` dễ bị méo:**
   - Trong `emotion_config.json`, $\sum w_i = 19.0667 + 1.1681 + 11.5384 - 4.7819 - 15.3834 - 9.0782 - 2.5308 = -0.0011 \approx 0$.
   - Chia cho `-0.0011` khiến `raw_score` bị phóng đại hàng nghìn lần và đổi dấu vô nghĩa (may mắn là UI dùng `score` Min–Max, không dùng `raw_score`).

---

## 2. Các phương án chỉnh sửa để lựa chọn

### Phương án A: Tham chiếu chuẩn **Sharma et al.** + Tổ hợp xác suất toàn phần
Nhóm tác giả **Prabin Sharma et al.** có **2 bài báo liên tiếp** với 2 bộ trọng số `EW` khác nhau (cần tách bạch rõ để không trích dẫn nhầm tên bài):

1. **Bài 1 (TECH-EDU 2018/2019):** *"Student Concentration Evaluation Index in an E-learning Context Using Facial Emotion Analysis"* (8 cảm xúc từ Microsoft Azure Emotion API, gồm cả `Contempt`):
   - `Neutral`: **1.0**
   - `Happiness`: **0.2**
   - `Surprise`, `Sadness`, `Fear`, `Disgust`, `Anger`, `Contempt`: **0.1** (một số biến thể gán `-0.1` cho Anger/Contempt).
   - *Nhận xét cho hệ thống của ta:* Bộ này phân biệt rất gắt (`Neutral = 1.0`, mọi cảm xúc khác tụt mạnh xuống `0.2` hoặc `0.1`). Nếu áp dụng, khi lớp học có nhiều `Happy` hoặc `Surprise` (ví dụ học sinh hào hứng thảo luận, tò mò), điểm tập trung sẽ tụt rất sâu (~11%–20%).

2. **Bài 2 (2019):** *"Student Engagement Detection Using Emotion Analysis, Eye Tracking and Head Movement with Machine Learning"* (7 cảm xúc cơ bản — khớp đúng 7 lớp của hệ thống ta):
   - `Neutral`: **0.9**
   - `Happy`: **0.6**
   - `Surprise`: **0.6** *(một số phiên bản trong bài là 0.5–0.6)*
   - `Sad`: **0.3**
   - `Fear (Scared)`: **0.3**
   - `Angry`: **0.25**
   - `Disgust`: **0.2**

Thay vì dùng công thức gốc $\text{CI} = \text{DEP} \times \text{EW}$ (bị lỗi tụt điểm khi phân vân 2 nhãn tích cực và nhảy cóc khi lật nhãn), ta mở rộng thành **kỳ vọng tuyến tính trên cả 7 xác suất**:

- **Biến thể A1 (Không Min–Max, dùng trọng số Bài 2 — 7 cảm xúc):**
  $$\text{Score} = \left(\sum_{i=1}^{7} P_i \cdot \text{EW}_i\right) \times 100$$
  - *Ưu:* Trung thành nhất với bảng số của Sharma et al. (2019 - Bài 2).
  - *Nhược:* Điểm bị bó trong dải **20% – 90%** (100% `neutral` cũng chỉ đạt 90%, 100% `disgust` vẫn còn 20%), chưa khớp hoàn toàn với thang Likert 0–100%.

- **Biến thể A2 (Có chuẩn hóa Min–Max, dùng trọng số Bài 2 — Đề xuất ưu tiên):**
  $$\text{Score} = \frac{\sum_{i=1}^{7} P_i \cdot \text{EW}_i - 0.2}{0.9 - 0.2} \times 100$$
  - *Ưu:*
    - Có nguồn trích dẫn học thuật rõ ràng, đúng tên bài (**Sharma et al., 2019** — *"Student Engagement Detection Using Emotion Analysis, Eye Tracking and Head Movement with Machine Learning"*).
    - Trải đều đúng toàn dải **0% – 100%** (`neutral=100%` $\rightarrow$ `100%`, `happy/surprise=100%` $\rightarrow$ `57.1%`, `sad/fear=100%` $\rightarrow$ `14.3%`, `angry=100%` $\rightarrow$ `7.1%`, `disgust=100%` $\rightarrow$ `0%`), khớp với thang 5 bậc Likert.
    - Mượt, liên tục, không bị lỗi winner-take-all của `DEP × EW`.

- **Biến thể A3 (Nếu muốn dùng đúng bộ số Bài 1: `1.0, 0.2, 0.1` + Min–Max):**
  $$\text{Score} = \frac{\sum_{i=1}^{7} P_i \cdot \text{EW}_i - 0.1}{1.0 - 0.1} \times 100$$
  - *Đặc điểm:* `Neutral = 100%`, `Happy = 11.1%`, các cảm xúc còn lại (`Surprise, Sad, Fear, Angry, Disgust`) đều `0%`. Rất khắt khe, gần như chỉ coi `Neutral` là tập trung.

---

### Phương án B: Giữ mô hình trọng số âm/dương (`DEFAULT_WEIGHTS`), bỏ bản calibrated 60 mẫu
Giữ nguyên ý tưởng phân cực tích cực ($+$) / tiêu cực ($-$) theo *Fredricks et al. (2004)*, sử dụng bộ trọng số cân đối và trực quan hơn (hoặc giữ `DEFAULT_WEIGHTS` hiện tại):
- Ví dụ `DEFAULT_WEIGHTS`: `neutral: 0.30, surprise: 0.15, happy: 0.10, sad: -0.05, disgust: -0.05, angry: -0.10, fear: -0.20`
  - Với Min–Max (`min = -0.20`, `max = 0.30`, biên độ `0.50`):
    - `neutral = 100%` $\rightarrow$ `100%`
    - `surprise = 100%` $\rightarrow$ `70%`
    - `happy = 100%` $\rightarrow$ `60%`
    - `sad / disgust = 100%` $\rightarrow$ `30%`
    - `angry = 100%` $\rightarrow$ `20%`
    - `fear = 100%` $\rightarrow$ `0%`
- *Ưu:* Rất dễ hiểu về mặt trực giác (`happy = 60%`, `surprise = 70%`, `neutral = 100%`), không cần sửa logic Min–Max.
- *Nhược:* Trọng số là do nhóm tự thiết lập (heuristic), không lấy trực tiếp số từ một bài báo cụ thể; khi bảo vệ cần nói rõ đây là trọng số thiết kế dựa trên phân cực *Emotional Engagement* (Fredricks et al., 2004).

---

### Phương án C: Giữ cơ chế Calibration nhưng thêm ràng buộc (Constrained Optimization)
Nếu bạn vẫn muốn giữ điểm nhấn *"trọng số được hiệu chỉnh thực nghiệm"* (`pearson_r`):
- Cần giữ lại ý tưởng hồi quy trên dữ liệu thực tế nhưng **ép ràng buộc**:
  - $w_{\text{neutral}} > w_{\text{surprise}} \approx w_{\text{happy}} > 0 > w_{\text{sad}}, w_{\text{disgust}}, w_{\text{angry}}, w_{\text{fear}}$
  - Ví dụ ràng buộc `happy >= 0.4 * neutral` để tránh `happy` tụt xuống `48%` như hiện tại.
- *Nhược:* Cần có bộ dữ liệu đánh giá thực tế đủ tốt để fit lại; với 60 mẫu cũ thì dễ bị hỏi về tính tổng quát (generalization).

---

## 3. Bảng so sánh điểm số giữa các phương án (Ví dụ minh họa)

| Kịch bản (100% cảm xúc hoặc hỗn hợp) | Hiện tại (`emotion_config.json`) | Phương án A2 (Sharma Bài 2 + Min-Max) | Phương án A3 (Sharma Bài 1 + Min-Max) | Phương án B (`DEFAULT_WEIGHTS`) |
| :--- | :---: | :---: | :---: | :---: |
| 100% `Neutral` | 100.0% | 100.0% | 100.0% | 100.0% |
| 100% `Surprise` | 78.1% | 57.1% | **0.0%** | 70.0% |
| 100% `Happy` | **48.0%** *(hơi thấp)* | 57.1% | **11.1%** | 60.0% |
| 50% `Neutral` + 50% `Happy` | 74.0% | 78.6% | 55.6% | 80.0% |
| 100% `Sad` | 30.8% | 14.3% | 0.0% | 30.0% |
| 100% `Angry` | 18.3% | 7.1% | 0.0% | 20.0% |
| 100% `Fear` | 0.0% | 14.3% | 0.0% | 0.0% |
| 100% `Disgust` | 37.3% | 0.0% | 0.0% | 30.0% |

---

## 4. Các việc cần làm thêm khi đã chốt phương án
1. **Dọn dẹp `compute_score()` trong `backend/session_tracker.py`:** Bỏ hoặc sửa `raw_score = sum_w_p / sum_w` để tránh lỗi chia cho số gần 0.
2. **Chuẩn hóa trích dẫn trong code & slide:**
   - Gỡ/sửa ghi chú gán nhầm công thức cho *Whitehill et al. (2014)*.
   - Ghi đúng nguồn theo phương án đã chọn (ví dụ *Sharma et al., 2019* cho Phương án A2; *Fredricks et al., 2004* cho phân nhóm tích cực/tiêu cực; *Likert, 1932* cho thang 5 bậc).
3. **Đồng bộ với `KICH_BAN_THUYET_TRINH_VA_PHAN_TICH_SLIDE.md`** (nếu trong kịch bản thuyết trình có nhắc tới công thức hoặc trọng số).

---

## 5. Chốt hướng đi (Đã chốt & triển khai)
- [x] **Chọn Phương án A — Biến thể A2** (Sharma et al. 2019 mở rộng trên toàn bộ phân phối + Min–Max 0–100%).
- [ ] **Chọn Phương án B** (Dùng `DEFAULT_WEIGHTS` cân đối, bỏ `emotion_config.json` 60 mẫu).
- [ ] **Chọn Phương án C** (Hiệu chỉnh lại trọng số với ràng buộc hoặc tự điều chỉnh tay các mức điểm cụ thể).
- [ ] **Ý kiến khác / tinh chỉnh thêm:** *(ghi chú thêm tại đây nếu bạn muốn thay đổi mức điểm của cảm xúc nào)*

---

## 6. Các hướng chứng minh & kiểm chứng công thức (Phục vụ báo cáo & phản biện)

Để bảo vệ công thức:
$$\text{Score} = \frac{\sum_{i=1}^{7} P_i \cdot \text{EW}_i - 0.20}{0.90 - 0.20} \times 100$$
một cách thuyết phục trước hội đồng, cần kết hợp **3 trụ cột chứng minh**:

### 6.1. Chứng minh về mặt Toán học (Định tính & Hình thức)
Có thể viết thành 4 tính chất ngắn gọn trong báo cáo:
1. **Tính bị chặn chặt (Strict Boundedness):** Vì $P_i \ge 0$ và $\sum_{i=1}^7 P_i = 1$, tổng $\sum P_i \cdot \text{EW}_i$ là tổ hợp lồi của các trọng số nên luôn nằm trong $[\min(\text{EW}), \max(\text{EW})] = [0.20, 0.90]$. Do đó sau chuẩn hóa Min–Max, $\text{Score} \in [0, 100]$ tuyệt đối (hàm `clip` chỉ đóng vai trò chống sai số dấu phẩy động).
2. **Tính liên tục & ổn định (Continuity):** Khác với công thức gốc $\text{CI} = \text{DEP} \times \text{EW}$ dùng toán tử $\arg\max$ (bị gián đoạn nhảy cóc khi xác suất 2 lớp xấp xỉ nhau, ví dụ `Neutral = 0.49` vs `Sad = 0.51` làm điểm rớt đột ngột từ `44.1%` xuống `15.3%`), công thức mở rộng là hàm tuyến tính liên tục theo vector xác suất $P$, không có điểm gián đoạn.
3. **Tính đơn điệu (Monotonicity):** Khi một phần xác suất dịch chuyển từ cảm xúc có trọng số thấp (`Disgust=0.20`, `Angry=0.25`, `Sad=0.30`) sang cảm xúc tập trung (`Neutral=0.90`), điểm số tăng đơn điệu nghiêm ngặt.
4. **Khắc phục nghịch lý "Winner-take-all":** Với trường hợp `Neutral=0.45, Happy=0.40, Surprise=0.15` (100% cảm xúc tích cực), `DEP × EW` cho $0.45 \times 0.9 = 40.5\%$ (bị xếp mức Trung bình/Yếu), trong khi công thức A2 cho $\frac{0.735 - 0.20}{0.70} \times 100 = 76.4\%$ (mức Tốt — phản ánh đúng thực tế).

### 6.2. Chứng minh bằng Thực nghiệm So sánh (Ablation / Stability trên Video)
*Dễ làm nhất, không cần nhãn người chấm mới:*
- Chạy cùng 1–3 video lớp học thực tế (ví dụ `20260821_073440.mp4`) qua 2 công thức:
  1. **Baseline:** $\text{CI} = \text{DEP} \times \text{EW}$ (Sharma et al. gốc).
  2. **Đề xuất (A2):** $\frac{\sum P_i \cdot \text{EW}_i - 0.20}{0.70} \times 100$.
- **Chỉ số đo lường:**
  - Độ dao động tức thời giữa các khung hình liên tiếp (Mean Absolute Difference: $\frac{1}{T-1}\sum |S_t - S_{t-1}|$ và $\max |S_t - S_{t-1}|$).
  - Vẽ biểu đồ đường theo thời gian để chỉ ra các điểm mà công thức gốc bị sụt áp đột ngột khi mô hình phân vân nhãn, còn công thức A2 giữ đường cong mượt mà.

### 6.3. Chứng minh bằng Đối chiếu Ground Truth (Tương quan với đánh giá con người)
*Sức nặng học thuật cao nhất:*
- **Cách 1 — Dùng bộ dữ liệu chuẩn công khai (ví dụ DAiSEE):**
  - DAiSEE có sẵn video sinh viên học trực tuyến kèm nhãn **Engagement** (4 mức: `0, 1, 2, 3`).
  - Chạy model + công thức A2 lên tập test/validation của DAiSEE $\rightarrow$ tính hệ số tương quan **Pearson $r$** và **Spearman $\rho$** giữa điểm dự đoán và nhãn Engagement thật, đồng thời so sánh trực tiếp với $\text{CI} = \text{DEP} \times \text{EW}$ gốc.
- **Cách 2 — Thực nghiệm nội bộ (Human Evaluation / Giảng viên chấm điểm):**
  - Chọn khoảng **30–60 đoạn clip/khung hình** đại diện cho các mức tập trung khác nhau (từ rất tập trung đến mất tập trung/buồn ngủ/nói chuyện).
  - Nhờ **2–3 người đánh giá độc lập** (hoặc giảng viên) chấm điểm mức độ tập trung (thang 1–5 hoặc 0–100).
  - Đo độ đồng thuận giữa người chấm (ICC / Krippendorff's $\alpha$), sau đó tính **Pearson $r$**, **Spearman $\rho$**, và **MAE / RMSE** giữa điểm của công thức A2 với điểm trung bình của người chấm.

### 6.4. Khoanh vùng giới hạn (Để trả lời câu hỏi phản biện)
- Hội đồng thường sẽ hỏi: *"Tại sao chỉ dùng biểu cảm khuôn mặt mà chưa đưa góc quay đầu (Head Pose) hay ánh nhìn (Gaze) vào công thức?"*
- **Cách trả lời chuẩn:** Thừa nhận công thức hiện tại đánh giá **Emotional Engagement** dựa trên 7 biểu cảm khuôn mặt (kế thừa Sharma et al., 2019). Việc tách riêng biến cảm xúc giúp kiểm soát tốt hơn độ chính xác của mô hình FER (CLIP + Cross-Attention + MLP). Trong hướng phát triển tiếp theo, có thể nhân thêm hệ số phạt hành vi $\Phi(\text{HeadPose}) \cdot \Psi(\text{EAR})$ (từ MediaPipe Landmarks sẵn có) để xử lý trường hợp học sinh quay mặt đi hoặc gục đầu ngủ.
