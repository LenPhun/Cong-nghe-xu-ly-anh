# Nhận diện trạng thái cảm xúc của người dùng từ khuôn mặt để tương tác người máy(RAF-DB)

## Nguồn gốc dataset

- **Dataset**: RAF-DB (Real-world Affective Faces Database) – subset cảm xúc cơ bản (basic emotions).
- **Nguồn bạn tải**: Kaggle (RAF-DB).
- **Trang chính thức**: http://www.whdeng.cn/RAF/model1.html
- **Mapping label tham chiếu**: https://github.com/yaoing/DAN/blob/main/rafdb.py

## Cấu trúc project

```
camxuc\
├── camxuc.ipynb
├── dataset\
│   ├── train_labels.csv
│   ├── test_labels.csv
│   └── aligned\
│       ├── train\train_images\*.jpg
│       └── test\test_images\*.jpg
├── confusion_matrix.png
└── classification_report.csv
```

`confusion_matrix.png` và `classification_report.csv` là các file kết quả xuất ra sau khi chạy đánh giá.

## Quy ước label (quan trọng)

- **Trong CSV**: label nằm trong khoảng `1..7`.
- **Khi train**: cần convert về `0..6` bằng `label = label - 1`.

Mapping label gốc của RAF-DB (trước khi trừ 1):

| CSV | Emotion |
|-----|---------|
| 1 | Surprise |
| 2 | Fear |
| 3 | Disgust |
| 4 | Happiness |
| 5 | Sadness |
| 6 | Anger |
| 7 | Neutral |

## Cách chạy

Project hiện tại chạy chủ yếu bằng notebook `camxuc.ipynb` (PyTorch).

### 1) Chạy trên Kaggle (đúng như notebook đang viết)

- Mở `camxuc.ipynb`.
- Kiểm tra biến `BASE_PATH` trỏ đúng tới thư mục dataset trong Kaggle (`/kaggle/input/.../dataset`).
- Chạy lần lượt các cell:
  - Load CSV + trừ label về `0..6`.
  - Tạo `Dataset`/`DataLoader`.
  - Train ResNet18 + lưu model tốt nhất.
  - Đánh giá và xuất `confusion_matrix.png`, `classification_report.csv`.

### 2) Chạy trên máy local (Windows)

Notebook đang dùng đường dẫn kiểu Kaggle. Để chạy local:

- Sửa `BASE_PATH` thành đường dẫn local của bạn:
  - Ví dụ: `BASE_PATH = r"d:\Thue\camxuc\dataset"`
- Đảm bảo các đường dẫn:
  - `train_csv = f"{BASE_PATH}/train_labels.csv"`
  - `train_img_dir = f"{BASE_PATH}/aligned/train/train_images"`
  - `test_img_dir = f"{BASE_PATH}/aligned/test/test_images"`

## Ghi chú

- Dataset RAF-DB thường **mất cân bằng lớp** (một số lớp rất ít). Nếu accuracy thấp hoặc model bị thiên lệch, cần xử lý imbalance (ví dụ class weights hoặc sampling).
