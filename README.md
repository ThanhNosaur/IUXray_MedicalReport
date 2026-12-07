# IUXray_MedicalReport — Cải tiến PromptMRG (AAAI 2024) cho Sinh Báo cáo X-quang Ngực

Đồ án môn học: **Sinh báo cáo X-quang ngực tự động trên tập dữ liệu IU X-Ray** phát triển trực tiếp từ mã nguồn chính chủ của bài báo **PromptMRG (Jin et al., AAAI 2024)**.

---

## 1. Bài báo gốc & Mã nguồn tham chiếu
- **Bài báo gốc:** Haibo Jin, Haoxuan Che, Yi Lin, Hao Chen, *"PromptMRG: Diagnosis-Driven Prompts for Medical Report Generation"*, **AAAI 2024**.
- **Mã nguồn chính chủ:** [github.com/jhb86253817/PromptMRG](https://github.com/jhb86253817/PromptMRG) *(lưu nguyên bản tham chiếu trong thư mục `promptmrg_official/`)*.
- **Dữ liệu:** Indiana University Chest X-Ray (**IU X-Ray**, `2,780` ca đủ cặp ảnh *Frontal + Lateral*, chia `1,945 Train / 417 Val / 418 Test`, `seed=42`, đích `Findings + Impression`).

---

## 2. Ba cải tiến đề xuất (`PromptMRG++`)

| Thành phần | `PromptMRG` Gốc (AAAI 2024) | `PromptMRG++` Đề xuất | Lý do khoa học |
| :--- | :--- | :--- | :--- |
| **1. Vision Backbone** | `ResNet-101` (pretrain ImageNet) | **`TorchXRayVision DenseNet-121 (all)` + 18 xác suất bệnh lý** | Đặc trưng chuyên sâu X-quang ngực đa bệnh viện giúp nhận diện tốt hơn các tổn thương tim phổi hiếm. |
| **2. Trộn 2 góc chụp** | Trung bình đơn giản `(Frontal + Lateral) / 2` | **`Pathology-Guided Dual-View Gate`** $\alpha = \sigma(W_g[p_f; p_l; |p_f - p_l|])$ | Phân bổ trọng số thích ứng giữa phim thẳng và phim nghiêng theo chênh lệch xác suất bệnh lý từng ca. |
| **3. Hàm mất mát & Giải mã** | Cross-Entropy đồng đều + Beam mặc định | **`Polarity-Aware Entity-Assertion Loss`** (`w_pos=3.0, w_neg=2.0, w_anat=1.5`) + **Val-Calib** | Chống mất cân bằng lớp dương tính/âm tính (~85% âm tính trên IU X-Ray) và giảm phạt độ dài (BP). |

---

## 3. Cấu trúc Thư mục
```text
IUXray_MedicalReport/
├── README.md
├── promptmrg_official/                                         # Mã nguồn chính chủ PromptMRG (AAAI 2024)
├── src/
│   └── build_colab_promptmrg_exp.py                            # Script sinh notebook thực nghiệm tự chứa
└── notebooks/
    └── 01_PromptMRG_Baseline_vs_PromptMRGPlus_ColabL4.ipynb    # Notebook Colab Pro L4 chạy đối chứng 2 nhánh
```

---

## 4. Hướng dẫn chạy thực nghiệm (Colab Pro L4 — ~20–30 phút)
1. Mở [notebooks/01_PromptMRG_Baseline_vs_PromptMRGPlus_ColabL4.ipynb](notebooks/01_PromptMRG_Baseline_vs_PromptMRGPlus_ColabL4.ipynb) trên Google Colab.
2. Chọn **`Runtime → Change runtime type → L4 GPU`** (hoặc A100/T4).
3. Bấm **`Run all`**:
   - Tự mount Google Drive và lưu kết quả trực tiếp vào `/content/drive/MyDrive/IUXray_PromptMRG/`.
   - Tự tải IU X-Ray qua `kagglehub`, trích xuất nhãn CheXbert 14 bệnh lý và bộ nhớ truy hồi CLIP (thuần trên tập Train, 0% data leakage).
   - Huấn luyện và đánh giá công bằng cả 2 nhánh (`PromptMRG_Baseline` vs `PromptMRG_Plus`) trên cùng 418 ca Test bằng trọn bộ: **Strict `BLEU-1..4`, `ROUGE-L`, `METEOR`, `RadGraph-XL (RG_E, RG_ER, RG_ER_bar)`, `BERTScore`, `RaTEScore`, `CheXbert-14/5`, `Unique/418`, và `Paired Bootstrap 95% CI`**.
