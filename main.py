import io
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
