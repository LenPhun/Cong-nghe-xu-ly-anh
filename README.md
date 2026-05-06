# Dự án AI Nhận Diện Cảm Xúc (RAF-DB)

Dự án gồm 2 phần:

- `trainAI/`: Notebook huấn luyện/đánh giá mô hình ResNet18 trên dataset RAF-DB (7 cảm xúc cơ bản).
- `he_thong_ai_cam_xuc/`: Ứng dụng demo chạy local (FastAPI backend + HTML/JS frontend) để upload ảnh hoặc lấy webcam và trả về kết quả cảm xúc.

## Cấu trúc thư mục

```
camxuc\
├── trainAI\
│   ├── camxuc.ipynb
│   ├── README.md
│   ├── classification_report.csv
│   └── dataset\
│       ├── train_labels.csv
│       ├── test_labels.csv
│       └── aligned\...
└── he_thong_ai_cam_xuc\
    ├── models\
    │   └── best_model.pth
    ├── backend\
    │   ├── main.py
    │   └── xu_ly_ai.py
    ├── frontend\
    │   └── trang_chu.html
    ├── requirements.txt
    └── README.md
```

## Dataset RAF-DB và mapping label

Dataset RAF-DB (basic emotions) trong các file CSV `train_labels.csv` / `test_labels.csv` đang dùng label theo chuẩn:

- **Trong CSV**: label nằm trong khoảng `1..7`
- **Khi train**: cần convert về `0..6` bằng `label = label - 1`

Mapping gốc (trong CSV, trước khi trừ 1):

| CSV | Emotion |
|-----|---------|
| 1 | Surprise |
| 2 | Fear |
| 3 | Disgust |
| 4 | Happiness |
| 5 | Sadness |
| 6 | Anger |
| 7 | Neutral |

Sau khi trừ 1 (label `0..6` mà model output):

| Class ID | Emotion |
|---------:|---------|
| 0 | Surprise |
| 1 | Fear |
| 2 | Disgust |
| 3 | Happiness |
| 4 | Sadness |
| 5 | Anger |
| 6 | Neutral |

## Phần 1: Huấn luyện / đánh giá (`trainAI/`)

- Mở notebook: `trainAI/camxuc.ipynb`
- Dataset labels nằm ở: `trainAI/dataset/train_labels.csv`, `trainAI/dataset/test_labels.csv`

Kết quả đánh giá mẫu (đã xuất sẵn trong repo):

- `trainAI/classification_report.csv`

## Phần 2: Chạy demo web (`he_thong_ai_cam_xuc/`)

### Yêu cầu

- Python 3.9+ (khuyến nghị)
- Cài dependencies:

```bash
pip install -r he_thong_ai_cam_xuc/requirements.txt
```

### Chuẩn bị model

Đặt file model vào đúng đường dẫn:

- `he_thong_ai_cam_xuc/models/best_model.pth`

### Chạy server

Chạy tại thư mục `he_thong_ai_cam_xuc/`:

```bash
uvicorn backend.main:app --reload
```

Sau đó mở trình duyệt:

- `http://localhost:8000`

### API

- `POST /api/predict`
  - Request: `multipart/form-data` với field `file`
  - Response:

```json
{
  "predictions": [
    {"emotion": "Vui vẻ", "confidence": 80.12},
    {"emotion": "Bình thường", "confidence": 10.33},
    {"emotion": "Ngạc nhiên", "confidence": 5.44}
  ]
}
```

## Ghi chú

- Backend có bước phát hiện khuôn mặt (OpenCV Haar cascade). Nếu phát hiện được, hệ thống sẽ cắt khuôn mặt trước khi đưa vào model.
- Nếu bạn thay model khác hoặc thay cách encode label khi train, cần đảm bảo phần mapping tên lớp trong backend khớp với output của model.
