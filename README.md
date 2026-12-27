# Fisher-Flow Matching Reproduction — Group 5 (Advanced Machine Learning, HCMUE)

Kho lưu trữ mã nguồn thực nghiệm và kết quả tái lập bài báo **Fisher Flow Matching for Generative Modeling over Discrete Data** (Davis et al., NeurIPS 2024) cho đồ án môn **Học máy Nâng cao** — Khoa Công nghệ Thông tin, Trường Đại học Sư phạm TP. Hồ Chí Minh (HCMUE).

- **Giảng viên hướng dẫn:** Th.S. Nguyễn Quốc Trung
- **Nhóm thực hiện (Nhóm 5):**
  - `49.01.104.126` — Trần Nguyễn Anh Tài
  - `49.01.104.079` — Phang Anh Kỳ
  - `49.01.104.110` — Ngô Thanh Phong

> **Ghi chú bản quyền & nguồn gốc:** Toàn bộ thuật toán cốt lõi thuộc về kho mã nguồn chính thức của nhóm tác giả tại [`olsdavis/fisher-flow`](https://github.com/olsdavis/fisher-flow) (Davis et al., NeurIPS 2024, [`arXiv:2405.14664`](https://arxiv.org/abs/2405.14664)). Kho lưu trữ này **không tái phân phối** mã nguồn gốc hay dữ liệu thô; thay vào đó, mỗi notebook sẽ tự động `git clone` từ `olsdavis/fisher-flow` khi thực thi trên Kaggle và áp dụng các bản vá tương thích môi trường (2024 → 2026).

---

## Cấu trúc thư mục

```text
fisher-flow-repro-group5/
├── README.md
├── .gitignore
├── notebooks/
│   ├── 01_Fisher_Flow_1_Synthetic_Kaggle.ipynb         # 3.1A Mặt Cười 2D & 3.1B Đa chiều (17/20 lượt)
│   ├── 01b_Fisher_Flow_Smiley_PaperStyle.ipynb         # 3.1A Mặt Cười 2D (split-KDE) & Figure 3(a) chuẩn bài báo
│   ├── 02_Fisher_Flow_1B_LinearFM_3runs_Kaggle.ipynb   # 3.1B Chạy bù 3 lượt cuối & hợp nhất đủ 20/20
│   ├── 03_Fisher_Flow_2_DNA_Enhancer_Kaggle.ipynb      # 3.2 Thiết kế chuỗi DNA Enhancer (MEL2 & FlyBrain)
│   ├── 04_Fisher_Flow_3_QM9_DeNovo_Kaggle.ipynb        # 3.3 Tạo sinh phân tử 3D trên tập QM9
│   └── 05_Fisher_Flow_4_Promoter_Kaggle.ipynb          # 3.2 Thiết kế chuỗi DNA Promoter người (GRCh38 + Sei)
└── results/
    ├── metrics/
    │   ├── ablation_kl_20runs.csv                      # Kết quả Test KL (512,000 mẫu) đủ 20/20 cấu hình
    │   ├── dna_enhancer_summary.csv                    # Kết quả Test FBD trên MEL2 & FlyBrain
    │   ├── qm9_metrics.csv                             # Kết quả kiểm thử 1,000 phân tử QM9
    │   └── promoter_metrics.csv                        # Kết quả Test SP-MSE trên 7,497 chuỗi chr8, chr9
    └── figures/
        ├── fig2_smiley_face_kaggle.png
        ├── fig2_smiley_paperstyle.png
        ├── fig3_ablation_kl_20runs.png
        ├── fig3_ablation_paperstyle.png
        ├── fig4_dna_enhancer_curves.png
        ├── fig5_qm9_loss.png
        ├── fig5_qm9_generated_mols.png
        └── fig6_promoter_curves.png
```

---

## Tổng hợp kết quả thực nghiệm (Kaggle `2 × NVIDIA Tesla T4`)

### 1. Dữ liệu tổng hợp đa chiều $(\Delta^K)^4$ — `250 epochs`, `1 seed`, `512,000` mẫu test
*(Xem chi tiết tại [`results/metrics/ablation_kl_20runs.csv`](results/metrics/ablation_kl_20runs.csv))*

| Phương pháp | `K = 20` | `K = 40` | `K = 80` | `K = 120` | `K = 160` | Thời gian / lượt |
|---|---:|---:|---:|---:|---:|---:|
| **Fisher-Flow (OT, Sphere)** | **0.000340** | **0.019683** | 0.053494 | **0.032432** | 0.032090 | 86.6–117.0 phút |
| Fisher-Flow (No OT, Sphere) | 0.000854 | 0.040719 | **0.051080** | 0.035753 | **0.029523** | 40.0–56.3 phút |
| Fisher-Flow (OT, Simplex) | 0.070241 | 0.134694 | 0.057204 | 0.089736 | 0.085474 | 86.8–135.9 phút |
| Linear FM (Simplex) | 0.046473 | 0.136039 | 0.085923 | 0.149286 | 0.328029 | 40.0–61.8 phút |

### 2. Thiết kế chuỗi DNA Promoter người (`1,024 bp`, `25 epochs`, `DDP 2 × T4`)
*(Xem chi tiết tại [`results/metrics/promoter_metrics.csv`](results/metrics/promoter_metrics.csv))*

| Mô hình / Mốc đánh giá | Quy mô huấn luyện | Test / Val Loss | SP-MSE (↓) |
|---|---|---:|---:|
| Nhóm — Kiểm định tốt nhất (Epoch 25) | 25 epochs (2 × T4, 279.3 phút) | 367.97 | 0.0334 |
| **Nhóm — Kiểm thử cuối (`chr8`, `chr9`, 7,497 chuỗi)** | **25 epochs (FP32, 88.2 phút)** | **358.99** | **0.0342** |
| Bài báo gốc — Fisher-Flow (Bảng 1) | 200 epochs (4 GPU × 23 giờ) | — | 0.029 ± 0.001 |
| Bài báo gốc — Dirichlet FM / Language Model | Đầy đủ | — | 0.034 |
| Bài báo gốc — D3PM / Bit Diffusion | Đầy đủ | — | 0.038 / 0.040–0.041 |

### 3. Thiết kế chuỗi DNA Enhancer (`500 bp`, `200 epochs`, `DDP 2 × T4`)
*(Xem chi tiết tại [`results/metrics/dna_enhancer_summary.csv`](results/metrics/dna_enhancer_summary.csv))*

| Tập dữ liệu | Cấu hình tái lập | Val FBD (↓) | Test FBD (↓) | Bài báo gốc (Test FBD ↓) | Thời gian |
|---|---|---:|---:|---:|---:|
| **Melanoma (MEL2)** | Không OT (`epoch_129.ckpt`) | 24.44 | **22.47** | 27.5 ± 2.6 | 227.9 phút |
| **FlyBrain** | OT chính xác (`epoch_073.ckpt`) | 19.50 | **16.58** | 3.8 ± 0.3 | 285.4 phút |

### 4. Tạo sinh phân tử 3D trên tập QM9 (`25 epochs`, `1 × T4`, `1,000` phân tử kiểm thử)
*(Xem chi tiết tại [`results/metrics/qm9_metrics.csv`](results/metrics/qm9_metrics.csv))*

| Nguồn | Chu kỳ | Atoms Stable (%) | Mols Valid (%) | Mols Stable (%) |
|---|---:|---:|---:|---:|
| **Nhóm (`epoch_022.ckpt`, 1,000 phân tử)** | **25** | **93.69%** | **47.70%** | **33.50%** |
| Bài báo gốc — Fisher-Flow (Bảng 3) | 500 | 98.6% | 95.3% | 88.2% |
| Bài báo gốc — JODO / EquiFM / FlowMol | Đầy đủ | 99.4% / 99.4% / 98.9% | 98.9% / 94.4% / 96.9% | 98.7% / 93.2% / 84.2% |

---

## Hướng dẫn chạy lại trên Kaggle Notebooks

Tất cả các notebook được thiết kế chạy trực tiếp trên **Kaggle Notebooks** với cấu hình **Accelerator: GPU T4 x2** và **Internet: On**:

1. **NB1 & NB2 (`01_...` và `02_...` — Dữ liệu tổng hợp):** Không cần gắn dataset ngoài; bấm **Save & Run All** để tự cài gói, clone `olsdavis/fisher-flow`, áp bản vá và chạy.
2. **NB1b (`01b_...` — Mặt Cười 2D bản split-KDE & Figure 3(a) chuẩn bài báo):** Hoàn toàn độc lập (không cần dataset ngoài hay clone repo, tự cài `POT` nếu thiếu), chạy được cả trên **Kaggle** lẫn **máy cục bộ** (< 1 phút trên GPU); đường dẫn đầu ra (`OUT_DIR`, `METRICS_DIR`) tự nhận diện tương đối (`results/figures/` và `results/metrics/`).
3. **NB3 (`03_...` — DNA Enhancer):**
   - Tải `DeepMEL2_data.pkl` và `DeepFlyBrain_data.pkl` từ [Zenodo 10184648](https://zenodo.org/records/10184648), tải lên Private Kaggle Dataset rồi gắn vào **Input** của notebook (bộ phân loại FBD `workdir.zip` được notebook tự tải từ AWS S3).
4. **NB4 (`04_...` — QM9 De Novo):**
   - Không cần gắn dataset ngoài; notebook tự tạo môi trường `micromamba` cô lập trong `/tmp/qm9_env` (Python 3.11 + PyTorch 2.4.0+cu121 + DGL 2.4.0 + RDKit), tải `qm9.zip` & `uncharacterized.txt`, tiền xử lý và huấn luyện.
5. **NB5 (`05_...` — DNA Promoter):**
   - Tải `data.tar.gz` (9.46 GB) và `best_models.tar.gz` (0.19 GB) từ [Zenodo 7943307](https://zenodo.org/records/7943307), tải lên Private Kaggle Dataset rồi gắn vào **Input**. Notebook tự tạo môi trường `micromamba` sinh tin học trong `/tmp/prom_env` (Python 3.10 + PyTorch 2.3.1+cu121 + `selene-sdk=0.6.0` từ `bioconda`) và tạo `GRCh38.fa.mmap` trong `/tmp`.

---

## Tài liệu tham khảo gốc

- Davis, O., Kessler, S., Petrache, M., Ceylan, İ. İ., Bronstein, M., & Bose, A. J. (2024). *Fisher Flow Matching for Generative Modeling over Discrete Data*. Advances in Neural Information Processing Systems (NeurIPS 2024), [`arXiv:2405.14664v4`](https://arxiv.org/abs/2405.14664). Mã nguồn gốc: https://github.com/olsdavis/fisher-flow.
