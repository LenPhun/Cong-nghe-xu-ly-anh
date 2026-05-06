from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# Import hàm dự đoán từ file xu_ly_ai
from backend.xu_ly_ai import predict_image

app = FastAPI(title="Hệ Thống AI Cảm Xúc")

# ==========================================
# THÊM SỰ KIỆN LÚC KHỞI ĐỘNG MÁY CHỦ
# ==========================================
@app.on_event("startup")
async def startup_event():
    print("\n" + "="*60)
    print("🚀 MÁY CHỦ AI ĐÃ KHỞI ĐỘNG THÀNH CÔNG!")
    print("👉 Hãy giữ nguyên cửa sổ này để hệ thống chạy ngầm.")
    print("👉 BẤM VÀO LINK SAU ĐỂ MỞ GIAO DIỆN WEB: http://localhost:8000")
    print("="*60 + "\n")

# Cấp quyền cho máy chủ đọc thư mục frontend
app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    # Mở giao diện trang chủ khi người dùng truy cập link
    with open("frontend/trang_chu.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/api/predict")
async def predict_api(file: UploadFile = File(...)):
    # Lấy file ảnh người dùng gửi lên và dịch sang byte
    image_bytes = await file.read()
    # Chuyển vào AI phân tích
    result = predict_image(image_bytes)
    return result