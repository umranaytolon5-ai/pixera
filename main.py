import os
import io
import gc
import uuid
import zipfile
import base64
import smtplib
from email.message import EmailMessage
from pathlib import Path
from datetime import datetime
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from database import (
    init_db,
    create_user,
    verify_user,
    create_email_reset_code,
    verify_and_reset_password,
    get_connection,
)

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

try:
    from simple_lama_inpainting import SimpleLama
    LAMA_AVAILABLE = True
except Exception:
    LAMA_AVAILABLE = False

try:
    from google import genai
    from google.genai import types
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False


# --- GMAIL SMTP AYARLARI ---
SENDER_EMAIL = os.getenv("PIXERA_EMAIL", os.getenv("LUMINA_EMAIL", "seninmailin@gmail.com"))
SENDER_APP_PASSWORD = os.getenv("PIXERA_EMAIL_PASSWORD", os.getenv("LUMINA_EMAIL_PASSWORD", "buraya16hanelisifre"))

# --- SUNUCU RAM VE YÜKLEME LİMİTLERİ ---
MAX_BATCH_FILES = 20
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_IMAGE_DIM = 1800


def send_reset_email(to_email: str, username: str, code: str) -> bool:
    if "seninmailin@gmail.com" in SENDER_EMAIL or "buraya16hanelisifre" in SENDER_APP_PASSWORD:
        print(f"\n[Pixera Mail Test Modu] Alıcı: {to_email} | Kullanıcı: {username} | Doğrulama Kodu: {code}\n")
        return False

    msg = EmailMessage()
    msg["Subject"] = "Pixera - Şifre Sıfırlama Kodun"
    msg["From"] = f"Pixera <{SENDER_EMAIL}>"
    msg["To"] = to_email
    msg.set_content(
        f"Merhaba {username},\n\n"
        f"Pixera hesabın için şifre yenileme doğrulama kodun: {code}\n"
        f"Bu kod 15 dakika boyunca geçerlidir.\n\n"
        f"Eğer bu isteği sen yapmadıysan bu e-postayı görmezden gelebilirsin."
    )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(SENDER_EMAIL, SENDER_APP_PASSWORD.replace(" ", ""))
        smtp.send_message(msg)
    return True


app = FastAPI(title="Pixera", description="Yapay Zeka Görüntü Bulanıklık Analizi ve Netleştirme Stüdyosu")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR = BASE_DIR / "models"

STATIC_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
init_db()


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": "Eksik veya hatalı veri gönderildi. Lütfen seçtiğin dosyayı ve alanları kontrol et."},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": f"Sunucu işlem hatası: {str(exc)}"},
    )


# --- AI MODELLERİ ---
cnn_model = None
CNN_MODEL_PATH = MODELS_DIR / "blur_classifier.keras"
if not CNN_MODEL_PATH.exists():
    CNN_MODEL_PATH = BASE_DIR / "blur_classifier.keras"
if TF_AVAILABLE and CNN_MODEL_PATH.exists():
    try:
        cnn_model = tf.keras.models.load_model(str(CNN_MODEL_PATH))
    except Exception:
        cnn_model = None

fsrcnn_model = None
FSRCNN_PATH = MODELS_DIR / "FSRCNN_x2.pb"
if not FSRCNN_PATH.exists():
    FSRCNN_PATH = BASE_DIR / "FSRCNN_x2.pb"
if FSRCNN_PATH.exists() and hasattr(cv2, "dnn_superres"):
    try:
        fsrcnn_model = cv2.dnn_superres.DnnSuperResImpl_create()
        fsrcnn_model.readModel(str(FSRCNN_PATH))
        fsrcnn_model.setModel("fsrcnn", 2)
    except Exception:
        fsrcnn_model = None

lama_model = None
if LAMA_AVAILABLE:
    try:
        lama_model = SimpleLama()
    except Exception:
        lama_model = None

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")


class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str


class LoginRequest(BaseModel):
    username: str
    password: str


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    email: str
    code: str
    new_password: str


def read_image_from_bytes(data: bytes, max_dim: int = MAX_IMAGE_DIM) -> np.ndarray:
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Dosya boyutu 15 MB sınırını aşıyor.")
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Görüntü dosyası okunamadı veya bozuk.")
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def decode_mask_from_bytes(mask_bytes: bytes, target_w: int, target_h: int) -> np.ndarray:
    arr = np.frombuffer(mask_bytes, np.uint8)
    raw_mask = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if raw_mask is None:
        raise ValueError("Maske verisi okunamadı.")

    if len(raw_mask.shape) == 3 and raw_mask.shape[2] == 4:
        alpha = raw_mask[:, :, 3]
        gray_rgb = cv2.cvtColor(raw_mask[:, :, :3], cv2.COLOR_BGR2GRAY)
        mask_gray = alpha if np.min(alpha) < 250 else gray_rgb
    elif len(raw_mask.shape) == 3:
        mask_gray = cv2.cvtColor(raw_mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = raw_mask

    if mask_gray.shape[:2] != (target_h, target_w):
        mask_gray = cv2.resize(mask_gray, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    _, binary_mask = cv2.threshold(mask_gray, 10, 255, cv2.THRESH_BINARY)
    return binary_mask


def encode_image_to_base64(img: np.ndarray, quality: int = 96) -> str:
    success, buffer = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        raise ValueError("Görüntü JPEG formatına kodlanamadı.")
    b64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def create_db_thumbnail(img: np.ndarray, max_dim: int = 360) -> str:
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        thumb = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        thumb = img
    return encode_image_to_base64(thumb, quality=72)


def calculate_blur_score(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)


def predict_cnn_blur(img: np.ndarray) -> Optional[dict]:
    if cnn_model is None:
        return None
    try:
        resized = cv2.resize(img, (128, 128))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = np.expand_dims(rgb.astype("float32") / 255.0, axis=0)
        pred = float(cnn_model.predict(tensor, verbose=0)[0][0])
        is_blurry = pred >= 0.5
        confidence = pred if is_blurry else (1.0 - pred)
        return {
            "label": "Bulanık (CNN)" if is_blurry else "Net (CNN)",
            "confidence": round(confidence * 100, 1),
        }
    except Exception:
        return None


def adaptive_restore_image(img: np.ndarray, mode: str = "auto", user_strength: int = 3) -> tuple[np.ndarray, str]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    before_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_ratio = float(np.clip(1.0 - (before_score / 180.0), 0.0, 1.0))
    blur_pct = int(round(blur_ratio * 100))

    dose = max(1, min(user_strength, 5))
    work = img.copy()
    used_fsrcnn = False

    if fsrcnn_model is not None and max(work.shape[:2]) <= 1200:
        try:
            upscaled = fsrcnn_model.upsample(work)
            work = cv2.resize(upscaled, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
            used_fsrcnn = True
        except Exception:
            work = img.copy()

    amount_fine = 0.65 + (dose - 1) * 0.35
    amount_mid = 0.25 + (dose - 1) * 0.15

    blur_fine = cv2.GaussianBlur(work, (0, 0), sigmaX=1.0)
    blur_mid = cv2.GaussianBlur(work, (0, 0), sigmaX=2.2)

    sharp1 = cv2.addWeighted(work, 1.0 + amount_fine, blur_fine, -amount_fine, 0)
    restored = cv2.addWeighted(sharp1, 1.0 + amount_mid, blur_mid, -amount_mid, 0)

    strategy_name = "FSRCNN AI + Adaptif Netleştirme" if used_fsrcnn else "Adaptif Kenar Netleştirme"
    return restored, f"{strategy_name} • Bulanıklık: %{blur_pct} • Güç: {dose}/5"


def progressive_inpaint_and_blend(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Çok ölçekli piramit onarımı + komşu doku greni eşleştirme + Poisson kenar kaynaştırma.
    Geniş alanlarda bile çamurlaşma ve dikdörtgen iz bırakmadan arka planı örer.
    """
    h, w = img.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return img.copy()

    # 1. Çok Ölçekli Piramit Onarımı (Kaba yapıdan ince detaya kademeli doldurma)
    scales = [0.25, 0.5, 1.0]
    current_img = img.copy()

    for sc in scales:
        if sc < 1.0:
            sh, sw = max(16, int(h * sc)), max(16, int(w * sc))
            s_img = cv2.resize(current_img, (sw, sh), interpolation=cv2.INTER_AREA)
            s_mask = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
            _, s_mask = cv2.threshold(s_mask, 10, 255, cv2.THRESH_BINARY)

            ns = cv2.inpaint(s_img, s_mask, inpaintRadius=5, flags=cv2.INPAINT_NS)
            telea = cv2.inpaint(s_img, s_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            s_filled = cv2.addWeighted(ns, 0.5, telea, 0.5, 0)

            up_filled = cv2.resize(s_filled, (w, h), interpolation=cv2.INTER_CUBIC)
            alpha_sc = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (11, 11), 3.0)[:, :, None]
            current_img = np.clip(
                current_img.astype(np.float32) * (1.0 - alpha_sc) + up_filled.astype(np.float32) * alpha_sc,
                0, 255
            ).astype(np.uint8)
        else:
            # Tam çözünürlükte çift geçişli kenar yönlü tamamlama
            ns = cv2.inpaint(current_img, mask, inpaintRadius=4, flags=cv2.INPAINT_NS)
            telea = cv2.inpaint(current_img, mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
            base_res = cv2.addWeighted(ns, 0.55, telea, 0.45, 0)

    # 2. Çevre Dokusundan Doğal Gren (Noise/Texture) Sentezi (Plastik görünümü yok eder)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    ring_mask = cv2.subtract(cv2.dilate(mask, ring_kernel, iterations=1), mask)
    if np.count_nonzero(ring_mask) > 30:
        blurred_orig = cv2.GaussianBlur(img.astype(np.float32), (5, 5), 1.2)
        high_freq = img.astype(np.float32) - blurred_orig
        ring_pixels = high_freq[ring_mask > 0]
        noise_std = np.clip(np.std(ring_pixels, axis=0), 1.0, 9.0)

        rng = np.random.default_rng(42)
        synth_grain = rng.normal(0.0, noise_std, size=(h, w, 3)).astype(np.float32)
        synth_grain = cv2.GaussianBlur(synth_grain, (3, 3), 0.6)
        base_res = np.clip(base_res.astype(np.float32) + synth_grain, 0, 255).astype(np.uint8)

    # 3. Seamless Poisson Blending ile Işık ve Renk Geçişini Kilitle
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    try:
        # Sınıra çok yakın değilse Poisson kaynak kullan
        if x1 > 4 and y1 > 4 and x2 < w - 5 and y2 < h - 5:
            poisson_out = cv2.seamlessClone(base_res, img, mask, center, cv2.NORMAL_CLONE)
            base_res = cv2.addWeighted(poisson_out, 0.65, base_res, 0.35, 0)
    except Exception:
        pass

    # 4. Yumuşak Alfa Geçişi
    soft_alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (9, 9), 2.2)[:, :, None]
    out = img.astype(np.float32) * (1.0 - soft_alpha) + base_res.astype(np.float32) * soft_alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def smart_remove_object(img: np.ndarray, binary_mask: np.ndarray, mode: str = "auto") -> tuple[np.ndarray, str]:
    h, w = img.shape[:2]
    if binary_mask.shape[:2] != (h, w):
        binary_mask = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    if np.count_nonzero(binary_mask) == 0:
        return img.copy(), "Maske alanı seçilmedi"

    # Fırça kenarındaki gölgeleri yakalamak için dengeli genişletme
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilated_mask = cv2.dilate(binary_mask, kernel, iterations=1)

    ys, xs = np.where(dilated_mask > 0)
    edge_margin = 14
    if xs.min() <= edge_margin:
        dilated_mask[ys.min():ys.max() + 1, 0:xs.min() + 1] = 255
    if xs.max() >= w - 1 - edge_margin:
        dilated_mask[ys.min():ys.max() + 1, xs.max():w] = 255
    if ys.min() <= edge_margin:
        dilated_mask[0:ys.min() + 1, xs.min():xs.max() + 1] = 255
    if ys.max() >= h - 1 - edge_margin:
        dilated_mask[ys.max():h, xs.min():xs.max() + 1] = 255

    masked_pixels = int(np.count_nonzero(dilated_mask))
    area_pct = round((masked_pixels / max(h * w, 1)) * 100.0, 2)

    if lama_model is not None and mode != "opencv":
        try:
            from PIL import Image
            rgb_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            pil_mask = Image.fromarray(dilated_mask)
            result_pil = lama_model(rgb_img, pil_mask)
            result_bgr = cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)
            if result_bgr.shape[:2] != (h, w):
                result_bgr = cv2.resize(result_bgr, (w, h))
            soft_alpha = cv2.GaussianBlur(dilated_mask.astype(np.float32) / 255.0, (7, 7), 2.0)[:, :, None]
            blended = img.astype(np.float32) * (1.0 - soft_alpha) + result_bgr.astype(np.float32) * soft_alpha
            return np.clip(blended, 0, 255).astype(np.uint8), f"Alan: %{area_pct} → LaMa AI"
        except Exception:
            pass

    cleaned = progressive_inpaint_and_blend(img, dilated_mask)
    return cleaned, f"Alan: %{area_pct} → Piramit Doku & Kusursuz Tamamlama"


def save_history_record(
    user_id: Optional[int],
    filename: str,
    blur_score: float,
    status: str,
    sharpness_change: float = 0.0,
    preview_data: Optional[str] = None,
):
    try:
        conn = get_connection()
        cursor = conn.cursor()
        target_user_id = user_id
        if not target_user_id:
            cursor.execute("SELECT id FROM users WHERE username = ?", ("umran",))
            founder = cursor.fetchone()
            target_user_id = founder["id"] if founder else 1

        cursor.execute(
            """
            INSERT INTO history (user_id, filename, blur_score, status, sharpness_change, preview_data, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (target_user_id, filename, blur_score, status, sharpness_change, preview_data, datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>index.html bulunamadı!</h1>", status_code=404)
    return HTMLResponse(
        content=index_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.post("/api/register")
async def register(data: RegisterRequest):
    if len(data.username.strip()) < 3 or len(data.password) < 4:
        raise HTTPException(status_code=400, detail="Kullanıcı adı en az 3, şifre en az 4 karakter olmalıdır.")
    if "@" not in data.email or "." not in data.email:
        raise HTTPException(status_code=400, detail="Geçerli bir e-posta adresi gir.")

    result = create_user(data.username, data.email, data.password)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return {"message": "Kayıt başarılı!", "user": result}


@app.post("/api/login")
async def login(data: LoginRequest):
    user = verify_user(data.username, data.password)
    if not user:
        raise HTTPException(status_code=401, detail="Kullanıcı adı veya şifre hatalı.")
    return {
        "message": "Giriş başarılı!",
        "user": {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"] or "",
            "is_founder": bool(user["is_founder"]),
        },
    }


@app.post("/api/forgot-password")
async def forgot_password(data: ForgotPasswordRequest):
    reset_info = create_email_reset_code(data.email)
    if not reset_info:
        raise HTTPException(status_code=404, detail="Bu e-posta adresine kayıtlı bir hesap bulunamadı.")

    try:
        mail_sent = send_reset_email(data.email.strip(), reset_info["username"], reset_info["code"])
        if mail_sent:
            return {"message": "6 haneli doğrulama kodu e-posta adresine gönderildi!"}
        else:
            return {
                "message": f"Gmail SMTP ayarlı olmadığı için test kodu üretildi: {reset_info['code']} (Bu kodu aşağıya girebilirsin)"
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gmail bağlantı hatası: {str(e)}")


@app.post("/api/reset-password")
async def reset_password(data: ResetPasswordRequest):
    if len(data.new_password) < 4:
        raise HTTPException(status_code=400, detail="Yeni şifre en az 4 karakter olmalıdır.")

    result = verify_and_reset_password(data.email, data.code, data.new_password)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return result


@app.get("/api/admin/users")
async def admin_list_users(requester: str):
    if requester.strip().lower() != "umran":
        raise HTTPException(status_code=403, detail="Sadece kurucu (umran) görebilir.")
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, email, is_founder, created_at FROM users ORDER BY id ASC")
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return {"users": rows}


@app.get("/api/admin/photos")
async def admin_list_photos(requester: str):
    if requester.strip().lower() != "umran":
        raise HTTPException(status_code=403, detail="Sadece kurucu (umran) görebilir.")
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT h.id, h.user_id, COALESCE(u.username, 'misafir') AS username,
               h.filename, h.blur_score, h.status, h.preview_data, h.created_at
        FROM history h
        LEFT JOIN users u ON h.user_id = u.id
        WHERE h.preview_data IS NOT NULL
        ORDER BY h.id DESC
        LIMIT 60
    """)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return {"photos": rows}


@app.get("/api/history/{user_id}")
async def get_user_history(user_id: int):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, user_id, filename, blur_score, status, sharpness_change, created_at FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 30",
        (user_id,),
    )
    items = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return {"history": items}


@app.post("/api/analyze")
async def analyze_images(files: List[UploadFile] = File(...), threshold: float = Form(100.0), user_id: Optional[int] = Form(None)):
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Tek seferde en fazla {MAX_BATCH_FILES} fotoğraf yükleyebilirsin.")

    results = []
    for file in files:
        content = await file.read()
        try:
            img = read_image_from_bytes(content)
        except ValueError:
            continue
        score = calculate_blur_score(img)
        is_blurry = score < threshold
        status = "Bulanık" if is_blurry else "Net"
        thumb_b64 = create_db_thumbnail(img)
        save_history_record(user_id, file.filename, score, status, preview_data=thumb_b64)
        results.append({
            "filename": file.filename,
            "blur_score": score,
            "is_blurry": is_blurry,
            "status": status,
            "cnn": predict_cnn_blur(img),
            "preview": encode_image_to_base64(img),
        })
        del img
        gc.collect()
    return {"results": results}


@app.post("/api/sharpen")
async def sharpen_image(
    file: UploadFile = File(...),
    method: str = Form("auto"),
    strength: int = Form(3),
    threshold: float = Form(100.0),
    user_id: Optional[int] = Form(None),
):
    content = await file.read()
    try:
        img = read_image_from_bytes(content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    before_score = calculate_blur_score(img)
    restored, strategy_used = adaptive_restore_image(img, mode=method, user_strength=strength)
    after_score = calculate_blur_score(restored)
    change_pct = round(((after_score - before_score) / before_score) * 100, 1) if before_score > 0 else 0.0
    new_status = "Net" if after_score >= threshold else "Bulanık (İyileştirildi)"
    thumb_b64 = create_db_thumbnail(img)
    save_history_record(user_id, file.filename, after_score, new_status, change_pct, preview_data=thumb_b64)
    res = {
        "filename": file.filename,
        "before_score": before_score,
        "after_score": after_score,
        "sharpness_change": change_pct,
        "strategy": strategy_used,
        "before_preview": encode_image_to_base64(img),
        "after_preview": encode_image_to_base64(restored),
    }
    del img, restored
    gc.collect()
    return res


@app.post("/api/remove-object")
async def remove_object_endpoint(
    file: UploadFile = File(...),
    mask: UploadFile = File(...),
    mode: str = Form("auto"),
    user_id: Optional[int] = Form(None),
):
    img_bytes = await file.read()
    mask_bytes = await mask.read()
    try:
        img = read_image_from_bytes(img_bytes)
        h, w = img.shape[:2]
        binary_mask = decode_mask_from_bytes(mask_bytes, target_w=w, target_h=h)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    cleaned_img, strategy_used = smart_remove_object(img, binary_mask, mode=mode)
    final_score = calculate_blur_score(cleaned_img)
    thumb_b64 = create_db_thumbnail(img)
    save_history_record(user_id, file.filename, final_score, "Nesne Silindi", preview_data=thumb_b64)

    res = {
        "filename": file.filename,
        "strategy": strategy_used,
        "before_preview": encode_image_to_base64(img),
        "after_preview": encode_image_to_base64(cleaned_img),
    }
    del img, cleaned_img
    gc.collect()
    return res


@app.post("/api/test-blur")
@app.post("/test-bulaniklastir")
async def test_blur_image(file: UploadFile = File(...), kernel_size: int = Form(15)):
    content = await file.read()
    try:
        img = read_image_from_bytes(content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    k = max(3, min(kernel_size if kernel_size % 2 == 1 else kernel_size + 1, 51))
    blurred = cv2.GaussianBlur(img, (k, k), 0)
    return {
        "filename": f"pixera_blurred_{file.filename}",
        "before_score": calculate_blur_score(img),
        "after_score": calculate_blur_score(blurred),
        "before_preview": encode_image_to_base64(img),
        "after_preview": encode_image_to_base64(blurred),
    }


@app.post("/api/ai-diagnose")
async def ai_diagnose(file: UploadFile = File(...)):
    if not GEMINI_AVAILABLE or not GEMINI_API_KEY:
        raise HTTPException(status_code=400, detail="google-genai kurulu değil veya API anahtarı eksik.")

    content = await file.read()
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                "Bu fotoğrafın bulanıklık türünü, ışık/kontrast durumunu ve nasıl netleştirileceğini kısa maddelerle Türkçe açıkla.",
                types.Part.from_bytes(
                    data=content,
                    mime_type=file.content_type or "image/jpeg",
                ),
            ],
        )
        return {"diagnosis": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini Hatası: {str(e)}")


@app.post("/api/export-zip")
async def export_clean_zip(files: List[UploadFile] = File(...), threshold: float = Form(100.0)):
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Tek seferde en fazla {MAX_BATCH_FILES} fotoğraf seçebilirsin.")

    zip_buffer = io.BytesIO()
    added_count = 0
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in files:
            content = await file.read()
            try:
                img = read_image_from_bytes(content)
            except ValueError:
                continue
            if calculate_blur_score(img) >= threshold:
                zf.writestr(file.filename, content)
                added_count += 1
            del img
            gc.collect()
    if added_count == 0:
        raise HTTPException(status_code=400, detail="Net fotoğraf bulunamadı.")
    zip_buffer.seek(0)
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=pixera_net_{uuid.uuid4().hex[:6]}.zip"},
    )
