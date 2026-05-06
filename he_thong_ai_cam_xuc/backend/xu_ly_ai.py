import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import io
import cv2
import numpy as np

# ==========================================
# 1. CẤU HÌNH CƠ BẢN
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Thứ tự CHUẨN XÁC 100% của tập dữ liệu RAF-DB (Xếp theo bảng chữ cái tiếng Anh)
# Anger (0), Disgust (1), Fear (2), Happiness (3), Neutral (4), Sadness (5), Surprise (6)
CLASS_NAMES = ["Ngạc nhiên", "Sợ hãi", "Ghê tởm", "Vui vẻ", "Buồn bã", "Tức giận", "Bình thường"]

MODEL_PATH = "models/best_model.pth" 

# Khởi tạo công cụ tìm khuôn mặt của OpenCV (Rất nhẹ và nhanh)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ==========================================
# 2. KHỞI TẠO VÀ NẠP MÔ HÌNH AI
# ==========================================
def load_model():
    print("Đang tải AI Cảm xúc và AI Cắt mặt...")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model

ai_model = load_model()

# ==========================================
# 3. BỘ LỌC ẢNH CHUẨN
# ==========================================
val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# 4. HÀM PHÂN TÍCH LÕI (CÓ NHẬN DIỆN KHUÔN MẶT)
# ==========================================
def predict_image(image_bytes):
    try:
        # Bước 1: Đọc ảnh bằng PIL và chuyển sang dạng mảng của OpenCV (Numpy)
        img_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_cv = np.array(img_pil)
        
        # Bước 2: Chuyển ảnh sang trắng đen để OpenCV tìm khuôn mặt cho nhanh
        gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)
        
        # Công cụ tìm mặt bắt đầu quét
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        
        img_to_analyze = img_pil # Mặc định là dùng cả ảnh nếu không thấy mặt

        # Bước 3: Nếu tìm thấy ít nhất 1 khuôn mặt
        if len(faces) > 0:
            # Nếu có nhiều người trong ảnh, ưu tiên người có khuôn mặt to nhất (ở gần cam nhất)
            faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
            x, y, w, h = faces[0]
            
            # Cắt lấy đúng vùng khuôn mặt (Có mở rộng ra 10% để lấy trọn phần cằm và tóc)
            pad = int(w * 0.1)
            y1, y2 = max(0, y - pad), min(img_cv.shape[0], y + h + pad)
            x1, x2 = max(0, x - pad), min(img_cv.shape[1], x + w + pad)
            
            face_crop = img_cv[y1:y2, x1:x2]
            
            # Chuyển ngược lại khuôn mặt đã cắt thành chuẩn PIL để đưa cho AI Cảm xúc
            img_to_analyze = Image.fromarray(face_crop)
            print("Đã tìm thấy và cắt khuôn mặt!") # In ra terminal để bạn dễ theo dõi

        # Bước 4: Đưa khuôn mặt (hoặc toàn bộ ảnh nếu không tìm thấy mặt) vào AI phân tích
        img_tensor = val_tf(img_to_analyze).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            outputs = ai_model(img_tensor)
            probs = F.softmax(outputs[0], dim=0)
            top_probs, top_classes = torch.topk(probs, 3)
            
            results = []
            for i in range(3):
                results.append({
                    "emotion": CLASS_NAMES[top_classes[i].item()],
                    "confidence": round(top_probs[i].item() * 100, 2)
                })
            
        return {"predictions": results}
        
    except Exception as e:
        return {"error": f"Lỗi xử lý: {str(e)}"}