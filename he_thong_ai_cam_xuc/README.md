# Hệ thống AI Nhận Diện Cảm Xúc (RAF-DB)

Dự án này sử dụng mô hình ResNet18 huấn luyện trên tập dữ liệu RAF-DB, đạt độ chính xác 82%. Hệ thống được xây dựng Backend bằng FastAPI và Frontend bằng HTML/JS thuần.

## Cấu trúc
- `models/`: Chứa file `.pth` đã train.
- `backend/`: Logic xử lý và API.
- `frontend/`: Giao diện Web.

## API

- `POST /api/predict`
  - **Body**: `multipart/form-data` với field `file` (ảnh)
  - **Response**: JSON dạng:
    - `{"predictions": [{"emotion": "...", "confidence": 0.0}, ...]}`

## Cách chạy (Local)
1. Cài đặt thư viện:
   - `pip install -r requirements.txt`
2. Đặt file model:
   - Copy `best_model.pth` vào thư mục `models/` (đường dẫn: `models/best_model.pth`)
3. Chạy server:
   - `uvicorn backend.main:app --reload`
4. Mở trình duyệt:
   - `http://localhost:8000`