# IUXray_MedicalReport — Cải tiến PromptMRG (AAAI 2024) với **Rad-DINO** cho Sinh Báo cáo X-quang Ngực

Đồ án môn học (**CS232 – Tính toán đa phương tiện, UIT**): Xây dựng hệ thống **Sinh báo cáo X-quang ngực tự động đa phương thức (Ảnh 2 góc chụp + Truy hồi xuyên phương thức CLIP + Sinh ngôn ngữ)** trên tập **IU X-Ray**, phát triển từ mã nguồn chính chủ **PromptMRG (Jin et al., AAAI 2024)**.

---

## 1. Tổng quan Bài toán & Bài báo gốc
- **Bài báo gốc:** Haibo Jin, Haoxuan Che, Yi Lin, Hao Chen, *"PromptMRG: Diagnosis-Driven Prompts for Medical Report Generation"*, **AAAI 2024** ([github.com/jhb86253817/PromptMRG](https://github.com/jhb86253817/PromptMRG), lưu tham chiếu tại `promptmrg_official/`).
- **Dữ liệu:** Indiana University Chest X-Ray (**IU X-Ray**), `2,780` ca đủ cặp ảnh **Frontal + Lateral**, chia theo bệnh nhân (`seed=42`, 0% data leakage): `1,945 Train / 417 Val / 418 Test`, đích `Findings + Impression`.

---

## 2. Kiến trúc & 3 Cải tiến đề xuất (`PromptMRG_RadDINO`)

| Thành phần | `PromptMRG` Gốc (AAAI 2024) | `PromptMRG_RadDINO` Đề xuất | Vai trò & Lý do đặt kỹ thuật tại vị trí đó |
| :--- | :--- | :--- | :--- |
| **1. Vision Backbone** | `ResNet-101` (pretrain ImageNet) | **`microsoft/rad-dino`** (DINOv2 ViT-B/14 chuyên X-quang ngực) + `AdaptiveAvgPool2d(7×7)` | Học sẵn cấu trúc giải phẫu tim–phổi trên ảnh X-quang xám; gom 1.369 patch về `7×7=49` vùng không gian giúp Cross-Attention gọn và tránh overfit. |
| **2. Trộn 2 góc chụp** | Trung bình `(Frontal + Lateral) / 2` | **`Semantic Dual-View Gate`** $\alpha = \sigma(W_g[v_f; v_l; |v_f - v_l|])$ | Nhiều tổn thương chỉ thấy rõ ở 1 trong 2 góc chụp; cổng $\alpha$ tự điều phối trọng số Frontal/Lateral riêng cho từng ca bệnh thay vì pha loãng 50/50. |
| **3. Truy hồi & Chẩn đoán** | `CLIP Memory (Top-16)` + `cls_head` (14×4) + `Logit Adjustment` | Giữ `CLIP Memory` + nối thêm $|v_f - v_l|$ vào `cls_head`; bật `Logit Adjustment` **chỉ lúc Train**, tắt lúc Inference | Truy hồi 16 hồ sơ Train tương tự hỗ trợ chẩn đoán 14 bệnh lý làm prompt mồi `[DEC] [BLA] [POS]...`; đặt rào cản `log(base_probs)` lúc train để chống lệch lớp dài đuôi. |
| **4. Giải mã & Hàm mất mát** | `BERT-base` Cross-Attention + Cross-Entropy đồng đều | `CrossAttnBertLMHeadModel` + **`Polarity-Aware Loss`** (`w_pos=3.0, w_neg=2.0, w_anat=1.5`) + **Differential LR** + **Val-Calib** | Đánh trọng số cao cho từ bệnh lý khẳng định & từ phủ định thay vì để ~75% từ nối chi phối gradient; Differential LR (`5e-5` BERT / `2e-4` lớp mới) giúp lớp mới hội tụ tốt. |

---

## 3. Phân công gợi ý cho nhóm 2 người
- **Thành viên 1 (Nhánh Thị giác, Truy hồi Đa phương tiện & Gộp 2 góc chụp):** Tiền xử lý IU X-Ray, trích xuất đặc trưng `Rad-DINO`, xây dựng `CLIP Cross-Modal Retrieval Memory`, phân tích cơ chế `Semantic Dual-View Gate`.
- **Thành viên 2 (Nhánh Chẩn đoán, Sinh báo cáo & Đánh giá ReXrank):** Gắn nhãn CheXbert 14×4, `cls_head` + Logit Adjustment, `CrossAttnBertLMHeadModel` + `Polarity-Aware Loss` + `Val-Calib`, đánh giá toàn bộ chỉ số & phân tích định tính.

---

## 4. Kết quả Thực nghiệm (`PromptMRG_Baseline` vs `PromptMRG_RadDINO`, 418 ca Test, Kaggle GPU T4)

### 4.1. Chỉ số NLP (Strict) & RadGraph-XL
| Nhánh | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | METEOR | Unique | BP | RG_E | RG_ER | RG_ER_bar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PromptMRG_Baseline` (AAAI 2024) | 0.3290 | 0.1990 | 0.1320 | 0.0897 | 0.2939 | 0.3078 | 26 | 0.7302 | 0.3564 | 0.3237 | 0.2135 |
| **`PromptMRG_RadDINO` (Đề xuất)** | **0.3602** | **0.2256** | **0.1535** | **0.1085** | **0.2990** | **0.3319** | **63 (×2.4)** | **0.8675** | **0.3604** | **0.3297** | **0.2361** |
| **Chênh lệch ($\Delta$)** | **+0.0312** | **+0.0266** | **+0.0215** | **+0.0188** | **+0.0051** | **+0.0241** | **+37** | **+0.1373** | +0.0040 | +0.0060 | **+0.0226** |

### 4.2. Chỉ số ReXrank mở rộng (Semantic & Clinical)
| Nhánh | BERTScore_F1 | RaTEScore | CheXbert_Acc | CheXbert14_uF1 | CheXbert5_uF1 | CheXbert5_mF1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PromptMRG_Baseline` (AAAI 2024) | 0.4597 | 0.6106 | 0.7703 | 0.3293 | **0.0292** | **0.0140** |
| **`PromptMRG_RadDINO` (Đề xuất)** | **0.4707** | **0.6322** | **0.7799** | **0.3698** | 0.0150 | 0.0075 |

### 4.3. Kiểm định thống kê Paired Bootstrap 95% CI (2.000 lần lấy mẫu)
- **`RG_ER_bar` (đầy đủ Thực thể + Quan hệ + Khẳng định/Phủ định):** $\Delta = +0.0226$, 95% CI `[+0.0063, +0.0397]`, **`p = 0.010`** *(có ý nghĩa thống kê, $p < 0.05$)*.
- **`RG_E` / `RG_ER`:** $\Delta = +0.0040$ (`p = 0.625`) / $\Delta = +0.0060$ (`p = 0.440`).

---

## 5. Cấu trúc Thư mục
```text
IUXray_MedicalReport/
├── README.md
├── promptmrg_official/                                         # Mã nguồn chính chủ PromptMRG (AAAI 2024)
├── src/
│   ├── build_kaggle_raddino_exp.py                             # Script sinh notebook Rad-DINO (Kaggle GPU/TPU & Colab)
│   └── build_colab_promptmrg_exp.py                            # Script bản thử nghiệm trước (TXRV DenseNet-121)
├── notebooks/
│   ├── 02_PromptMRG_Baseline_vs_RadDINO_Kaggle.ipynb           # Notebook chính: PromptMRG Baseline vs Rad-DINO
│   └── 01_PromptMRG_Baseline_vs_PromptMRGPlus_ColabL4.ipynb    # Notebook bản thử nghiệm trước (Colab L4)
├── results_raddino/                                            # Kết quả chính thức của phiên bản Rad-DINO
│   ├── promptmrg_raddino_comparison_summary.csv
│   ├── promptmrg_raddino_extended_metrics.csv
│   ├── promptmrg_raddino_bootstrap_ci.json
│   ├── PromptMRG_Baseline_AAAI2024.json
│   └── PromptMRG_RadDINO_DVGate_PolLoss.json
└── results/                                                    # Kết quả lưu trữ bản thử nghiệm trước
```

---

## 6. Hướng dẫn chạy lại trên Kaggle / Colab
1. Mở [notebooks/02_PromptMRG_Baseline_vs_RadDINO_Kaggle.ipynb](notebooks/02_PromptMRG_Baseline_vs_RadDINO_Kaggle.ipynb) trên **Kaggle** (khuyên dùng **GPU T4 x2**, gắn dataset `raddar/chest-xrays-indiana-university`, bật **Internet On**) hoặc **Google Colab**.
2. Bấm **Run All** (~30–40 phút trên T4, ~15 phút trên L4). Kết quả tự động lưu vào `/kaggle/working/results/` và nén thành `iuxray_promptmrg_raddino_results.zip`.

---

## 7. Hạn chế & Hướng phát triển
- **Tập dữ liệu nhỏ & backbone đóng băng:** IU X-Ray chỉ có `1,945` ca train (~85% bình thường) nên `CheXbert5_uF1` trên 5 bệnh hiếm vẫn còn thấp khi giữ đóng băng `Rad-DINO`.
- **Hướng mở rộng:** Fine-tune 1–2 block cuối của `Rad-DINO`, pretrain trước trên `MIMIC-CXR`, và bổ sung **Ablation Study** tách riêng từng cải tiến.
