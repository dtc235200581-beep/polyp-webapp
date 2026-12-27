import os

files = {
    "polyp-webapp/requirements.txt": """fastapi
uvicorn
python-multipart
torch
torchvision
segmentation-models-pytorch
opencv-python
numpy
pillow
""",
    "polyp-webapp/.gitignore": """venv/
__pycache__/
*.pyc
.DS_Store
models/*.pth
""",
    "polyp-webapp/README.md": """# Polyp Segmentation WebApp

He thong phan doan polyp noi soi su dung 3 mo hinh Deep Learning voi Backbone ResNet34:
- U-Net (Baseline)
- U-Net++
- Attention U-Net (SCSE)

## Cai dat & Chay thu
1. python -m venv venv
2. venv\\Scripts\\activate
3. pip install -r requirements.txt
4. uvicorn main:app --reload
5. Mo trinh duyet tai: [http://127.0.0.1:8000](http://127.0.0.1:8000)
""",
    "polyp-webapp/main.py": '''import io
import base64
import cv2
import numpy as np
from PIL import Image
import torch
import segmentation_models_pytorch as smp
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Polyp Segmentation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 256  # Chinh lai theo kich thuoc TV1 dung de train (thuong la 256 hoac 352)

def load_model(model_name: str, weight_path: str):
    if model_name == "unet":
        model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    elif model_name == "unetplusplus":
        model = smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    elif model_name == "attention_unet":
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1,
            decoder_attention_type="scse",
        )
    else:
        raise ValueError("Model khong hop le")

    try:
        state_dict = torch.load(weight_path, map_location=DEVICE)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            model.load_state_dict(state_dict["state_dict"])
        elif isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            model.load_state_dict(state_dict["model_state_dict"])
        else:
            model.load_state_dict(state_dict)
        print(f"[OK] Da nap trong so {model_name} tu {weight_path}")
    except Exception as e:
        print(f"[CANH BAO] Chua nap duoc {weight_path} ({e}). Dung trong so ngau nhien de test UI.")

    model.to(DEVICE)
    model.eval()
    return model

MODELS = {
    "unet": load_model("unet", "models/U-Net_best.pth"),
    "unetplusplus": load_model("unetplusplus", "models/U-Net++_best.pth"),
    "attention_unet": load_model("attention_unet", "models/Attention_U-Net_best.pth"),
}

def preprocess_image(image_pil: Image.Image):
    img_np = np.array(image_pil.convert("RGB"))
    orig_h, orig_w = img_np.shape[:2]

    img_resized = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_norm - mean) / std

    tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    return img_np, tensor, (orig_w, orig_h)

def postprocess_and_visualize(orig_img: np.ndarray, prob_mask: np.ndarray, threshold: float = 0.5):
    orig_h, orig_w = orig_img.shape[:2]
    prob_resized = cv2.resize(prob_mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    binary_mask = (prob_resized > threshold).astype(np.uint8)

    polyp_pixels = int(np.sum(binary_mask))
    total_pixels = orig_h * orig_w
    area_percent = (polyp_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0
    confidence = float(np.mean(prob_resized[binary_mask == 1])) * 100.0 if polyp_pixels > 0 else 0.0

    result_img = orig_img.copy()
    red_overlay = np.zeros_like(orig_img, dtype=np.uint8)
    red_overlay[:, :, 0] = 255

    mask_bool = binary_mask == 1
    result_img[mask_bool] = (0.6 * result_img[mask_bool] + 0.4 * red_overlay[mask_bool]).astype(np.uint8)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result_img, contours, -1, (0, 255, 0), 2)

    result_bgr = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode(".png", result_bgr)
    img_base64 = base64.b64encode(buffer).decode("utf-8")

    return img_base64, round(area_percent, 2), round(confidence, 2), len(contours)

@app.get("/")
def read_root():
    return FileResponse("static/index.html")

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("attention_unet"),
    threshold: float = Form(0.5),
):
    if model_name not in MODELS:
        return JSONResponse(status_code=400, content={"error": "Mo hinh khong ton tai."})

    contents = await file.read()
    image_pil = Image.open(io.BytesIO(contents))
    orig_img, input_tensor, _ = preprocess_image(image_pil)

    with torch.no_grad():
        logits = MODELS[model_name](input_tensor)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()

    img_b64, area_pct, conf_pct, num_regions = postprocess_and_visualize(orig_img, probs, threshold)

    return {
        "model": model_name,
        "result_image": f"data:image/png;base64,{img_b64}",
        "polyp_area_percent": area_pct,
        "confidence_percent": conf_pct,
        "num_regions": num_regions,
    }
''',
    "polyp-webapp/static/index.html": """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Phân đoạn Polyp Nội soi - Deep Learning</title>
  <style>
    :root {
      --primary: #0f766e; --primary-hover: #0d9488;
      --bg: #f1f5f9; --card: #ffffff;
      --text: #1e293b; --muted: #64748b; --border: #e2e8f0;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
    body { background: var(--bg); color: var(--text); padding: 24px; line-height: 1.5; }
    .container { max-width: 1100px; margin: 0 auto; }
    header { text-align: center; margin-bottom: 24px; }
    header h1 { font-size: 1.8rem; color: var(--primary); margin-bottom: 6px; }
    header p { color: var(--muted); font-size: 0.95rem; }
    .controls {
      background: var(--card); padding: 20px; border-radius: 12px;
      border: 1px solid var(--border); display: flex; flex-wrap: wrap;
      gap: 16px; align-items: end; margin-bottom: 24px;
    }
    .field { display: flex; flex-direction: column; gap: 6px; flex: 1; min-width: 180px; }
    .field label { font-size: 0.85rem; font-weight: 600; }
    select, input[type="file"] {
      padding: 9px 12px; border: 1px solid var(--border); border-radius: 8px; background: #fff;
    }
    button {
      background: var(--primary); color: #fff; border: none; padding: 11px 22px;
      border-radius: 8px; font-weight: 600; cursor: pointer;
    }
    button:hover { background: var(--primary-hover); }
    button:disabled { background: #94a3b8; cursor: not-allowed; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }
    @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); padding: 16px; border-radius: 12px;
      border: 1px solid var(--border); text-align: center;
    }
    .card h3 { font-size: 1rem; margin-bottom: 12px; }
    .img-box {
      width: 100%; height: 340px; background: #f8fafc; border-radius: 8px;
      border: 1px dashed #cbd5e1; display: flex; align-items: center;
      justify-content: center; overflow: hidden; color: var(--muted);
    }
    .img-box img { max-width: 100%; max-height: 100%; object-fit: contain; }
    .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
    .metric-card {
      background: var(--card); padding: 16px; border-radius: 12px;
      border: 1px solid var(--border); text-align: center;
    }
    .metric-card .value { font-size: 1.6rem; font-weight: 700; color: var(--primary); }
    .metric-card .label { font-size: 0.85rem; color: var(--muted); margin-top: 4px; }
    .legend { font-size: 0.82rem; color: var(--muted); margin-top: 8px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Hệ thống Phân đoạn Polyp Nội soi</h1>
      <p>So sánh trực quan 3 kiến trúc: U-Net, U-Net++ và Attention U-Net (ResNet34)</p>
    </header>
    <div class="controls">
      <div class="field">
        <label for="imageInput">1. Chọn ảnh nội soi (JPG/PNG)</label>
        <input type="file" id="imageInput" accept="image/*" />
      </div>
      <div class="field">
        <label for="modelSelect">2. Chọn mô hình suy luận</label>
        <select id="modelSelect">
          <option value="attention_unet">Attention U-Net (ResNet34 + SCSE)</option>
          <option value="unetplusplus">U-Net++ (ResNet34)</option>
          <option value="unet">U-Net Baseline (ResNet34)</option>
        </select>
      </div>
      <div class="field" style="max-width: 180px;">
        <label for="thresholdInput">Ngưỡng (Threshold): <span id="threshVal">0.50</span></label>
        <input type="range" id="thresholdInput" min="0.1" max="0.9" step="0.05" value="0.5" />
      </div>
      <button id="predictBtn" onclick="runPredict()">Phân tích ảnh</button>
    </div>
    <div class="grid">
      <div class="card">
        <h3>Ảnh nội soi gốc</h3>
        <div class="img-box" id="originalBox">Chưa chọn ảnh</div>
      </div>
      <div class="card">
        <h3>Kết quả phân đoạn</h3>
        <div class="img-box" id="resultBox">Chờ chạy phân tích...</div>
        <div class="legend">🔴 Lớp phủ đỏ: Vùng polyp &nbsp;|&nbsp; 🟢 Viền xanh lá: Đường bao (Contour)</div>
      </div>
    </div>
    <div class="metrics">
      <div class="metric-card"><div class="value" id="areaVal">--</div><div class="label">Tỷ lệ diện tích Polyp (%)</div></div>
      <div class="metric-card"><div class="value" id="confVal">--</div><div class="label">Độ tin cậy trung bình (%)</div></div>
      <div class="metric-card"><div class="value" id="regionVal">--</div><div class="label">Số vùng nghi ngờ phát hiện</div></div>
    </div>
  </div>
  <script>
    const imageInput = document.getElementById("imageInput");
    const thresholdInput = document.getElementById("thresholdInput");
    const threshVal = document.getElementById("threshVal");
    const originalBox = document.getElementById("originalBox");
    const resultBox = document.getElementById("resultBox");
    const predictBtn = document.getElementById("predictBtn");

    thresholdInput.addEventListener("input", () => {
      threshVal.textContent = parseFloat(thresholdInput.value).toFixed(2);
    });
    imageInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => { originalBox.innerHTML = `<img src="${ev.target.result}" alt="Original" />`; };
      reader.readAsDataURL(file);
    });
    async function runPredict() {
      const file = imageInput.files[0];
      if (!file) { alert("Vui lòng chọn một ảnh nội soi trước!"); return; }
      const formData = new FormData();
      formData.append("file", file);
      formData.append("model_name", document.getElementById("modelSelect").value);
      formData.append("threshold", thresholdInput.value);
      predictBtn.disabled = true;
      predictBtn.textContent = "Đang xử lý...";
      resultBox.textContent = "Đang chạy suy luận mô hình...";
      try {
        const res = await fetch("/predict", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Có lỗi xảy ra trên server");
        resultBox.innerHTML = `<img src="${data.result_image}" alt="Segmentation Result" />`;
        document.getElementById("areaVal").textContent = `${data.polyp_area_percent}\%`; document.getElementById("confVal").textContent = `${data.confidence_percent}%`;
        document.getElementById("regionVal").textContent = data.num_regions;
      } catch (err) {
        resultBox.textContent = "Lỗi: " + err.message;
      } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Phân tích ảnh";
      }
    }
  </script>
</body>
</html>
""",
}

os.makedirs("polyp-webapp/models", exist_ok=True)
for path, content in files.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

print("Đã tạo xong toàn bộ thư mục polyp-webapp/!")