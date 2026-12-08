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
├── notebooks/
│   └── 01_PromptMRG_Baseline_vs_PromptMRGPlus_ColabL4.ipynb    # Notebook Colab Pro L4 chạy đối chứng 2 nhánh
└── results/
    ├── promptmrg_comparison_summary.csv                        # Bảng tổng hợp NLP + RadGraph-XL
    ├── promptmrg_extended_metrics.csv                          # Bảng tổng hợp ReXrank (BERTScore, RaTEScore, CheXbert-14/5)
    ├── promptmrg_bootstrap_ci.json                             # Kiểm định Paired Bootstrap 95% CI (2,000 lần)
    ├── PromptMRG_Baseline_AAAI2024.json                        # Dự đoán chi tiết 418 ca Test (Baseline)
    └── PromptMRG_Plus_TXRV_DVGate_PolLoss.json                 # Dự đoán chi tiết 418 ca Test (PromptMRG++)
```

---

## 4. Kết quả Thực nghiệm (418 ca Test IU X-Ray, `seed=42`, GPU L4)

### 4.1. Chỉ số NLP (Strict) & RadGraph-XL
| Nhánh | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | METEOR | BP | RG_E | RG_ER | RG_ER_bar | Unique |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PromptMRG_Baseline` (AAAI 2024) | 0.3057 | 0.1909 | 0.1308 | 0.0932 | 0.2999 | 0.2962 | 0.6688 | 0.3685 | 0.3346 | 0.2407 | 71 |
| **`PromptMRG_Plus` (Đề xuất)** | **0.3612** | **0.2251** | **0.1511** | **0.1037** | **0.3162** | **0.3429** | **0.7772** | **0.4035** | **0.3678** | **0.2891** | 23 |
| **Chênh lệch ($\Delta$)** | **+0.0555** | **+0.0342** | **+0.0203** | **+0.0105** | **+0.0163** | **+0.0467** | **+0.1084** | **+0.0350** | **+0.0332** | **+0.0484** | — |

### 4.2. Chỉ số ReXrank mở rộng (Semantic & Clinical)
| Nhánh | BERTScore_F1 | RaTEScore | CheXbert_Acc | CheXbert14_uF1 | CheXbert5_uF1 | CheXbert5_mF1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PromptMRG_Baseline` (AAAI 2024) | 0.4544 | **0.6025** | 0.7775 | 0.3641 | 0.0153 | 0.0078 |
| **`PromptMRG_Plus` (Đề xuất)** | **0.4932** | 0.5961 | **0.7775** | 0.3638 | **0.0876 (×5.7)** | **0.0421 (×5.4)** |

### 4.3. Kiểm định thống kê Paired Bootstrap 95% CI (2.000 lần lấy mẫu)
| Chỉ số RadGraph-XL | $\Delta$ (`PromptMRG++` − `Baseline`) | 95% CI | `p-value` |
| :--- | :---: | :---: | :---: |
| **`RG_E`** | **+0.0350** | `[+0.0196, +0.0498]` | **`0.000`** |
| **`RG_ER`** | **+0.0332** | `[+0.0180, +0.0477]` | **`0.000`** |
| **`RG_ER_bar`** | **+0.0484** | `[+0.0305, +0.0651]` | **`0.000`** |

### 4.4. Minh họa định tính (Case Studies)
- **Ca `ID=1100`:**
  - *Bác sĩ (REF):* *"heart is large... bibasilar interstitial infiltrates and bilateral costophrenic blunting are present..."*
  - *Baseline:* *"heart size and mediastinal contours appear within normal limits..."* *(bỏ sót)*
  - *`PromptMRG++`:* *"the heart is enlarged... the lungs are hypoinflated with flattening of the bilateral costophrenic..."* *(phát hiện đúng tim to & tù góc sườn hoành)*
- **Ca `ID=1112`:**
  - *Bác sĩ (REF):* *"there is moderate cardiomegaly identified..."*
  - *Baseline:* *"heart size within normal limits..."* *(bỏ sót)*
  - *`PromptMRG++`:* *"the heart is enlarged..."* *(phát hiện đúng tim to)*

---

## 5. Hướng dẫn chạy lại thực nghiệm (Colab Pro L4 — ~10–15 phút)
1. Mở [notebooks/01_PromptMRG_Baseline_vs_PromptMRGPlus_ColabL4.ipynb](notebooks/01_PromptMRG_Baseline_vs_PromptMRGPlus_ColabL4.ipynb) trên Google Colab.
2. Chọn **`Runtime → Change runtime type → L4 GPU`** (hoặc A100/T4).
3. Bấm **`Run all`**:
   - Tự mount Google Drive và lưu kết quả trực tiếp vào `/content/drive/MyDrive/IUXray_PromptMRG/`.
   - Tự tải IU X-Ray qua `kagglehub`, trích xuất nhãn CheXbert 14 bệnh lý và bộ nhớ truy hồi CLIP (thuần trên tập Train, 0% data leakage).
   - Huấn luyện và đánh giá công bằng cả 2 nhánh (`PromptMRG_Baseline` vs `PromptMRG_Plus`) trên cùng 418 ca Test bằng trọn bộ: **Strict `BLEU-1..4`, `ROUGE-L`, `METEOR`, `RadGraph-XL (RG_E, RG_ER, RG_ER_bar)`, `BERTScore`, `RaTEScore`, `CheXbert-14/5`, `Unique/418`, và `Paired Bootstrap 95% CI`**.

---

## 6. Hạn chế & Hướng phát triển (Limitations & Future Work)
- **Mất cân bằng lớp trên tập nhỏ:** IU X-Ray chỉ có `1,945` ca train với ~85% mẫu âm tính nên `CheXbert5_uF1` vẫn còn thấp (`0.0876`, dù đã tăng ×5.7 so với Baseline) và còn hiện tượng lặp mẫu ở các ca bình thường (`Unique = 23/418`).
- **Hướng mở rộng:** Pretrain trước trên tập lớn **MIMIC-CXR** (hoặc unfreeze các block cuối của `DenseNet-121`) và bổ sung **Ablation Study** tách riêng từng cải tiến (1 → 1+2 → 1+2+3).
