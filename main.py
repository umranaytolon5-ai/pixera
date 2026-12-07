import os
import io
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
    from nafnet_restorer import NAFNetDeblurrer
    NAFNET_AVAILABLE = True
except Exception:
    NAFNET_AVAILABLE = False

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


def send_reset_email(to_email: str, username: str, code: str) -> bool:
    """Kayıtlı kullanıcının e-posta adresine 6 haneli doğrulama kodu gönderir."""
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


# --- GLOBAL HATA YAKALAYICILAR ---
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


# --- AI MODELLERİNİ YÜKLEME ---
cnn_model = None
CNN_MODEL_PATH = MODELS_DIR / "blur_classifier.keras"
if TF_AVAILABLE and CNN_MODEL_PATH.exists():
    try:
        cnn_model = tf.keras.models.load_model(str(CNN_MODEL_PATH))
        print("[Pixera] CNN bulanıklık sınıflandırıcı aktif.")
    except Exception as e:
        print(f"[Pixera] CNN yükleme hatası: {e}")

nafnet_model = None
if NAFNET_AVAILABLE:
    try:
        nafnet_model = NAFNetDeblurrer()
        print("[Pixera] NAFNet AI Deblur motoru aktif.")
    except Exception as e:
        print(f"[Pixera] NAFNet yükleme hatası: {e}")

fsrcnn_model = None
FSRCNN_PATH = MODELS_DIR / "FSRCNN_x2.pb"
if FSRCNN_PATH.exists() and hasattr(cv2, "dnn_superres"):
    try:
        fsrcnn_model = cv2.dnn_superres.DnnSuperResImpl_create()
        fsrcnn_model.readModel(str(FSRCNN_PATH))
        fsrcnn_model.setModel("fsrcnn", 2)
        print("[Pixera] FSRCNN x2 süper çözünürlük modeli aktif.")
    except Exception as e:
        print(f"[Pixera] FSRCNN yükleme hatası: {e}")
        fsrcnn_model = None

lama_model = None
if LAMA_AVAILABLE:
    try:
        lama_model = SimpleLama()
        print("[Pixera] LaMa AI derin doku tamamlama aktif.")
    except Exception as e:
        print(f"[Pixera] LaMa AI yükleme hatası: {e}")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# --- PYDANTIC İSTEK MODELLERİ ---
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


# --- YARDIMCI GÖRÜNTÜ İŞLEME FONKSİYONLARI ---
def read_image_from_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Görüntü dosyası okunamadı veya bozuk.")
    return img


def encode_image_to_base64(img: np.ndarray) -> str:
    success, buffer = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    if not success:
        raise ValueError("Görüntü JPEG formatına kodlanamadı.")
    b64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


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


def build_soft_edge_mask(l_float: np.ndarray) -> np.ndarray:
    """Düz yüzeylerde (cilt/gökyüzü) gren oluşumunu önleyip kenarları hedefleyen yumuşak maske."""
    gx = cv2.Sobel(l_float, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_float, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    max_val = np.percentile(grad_mag, 88)
    if max_val < 1e-3:
        return np.full_like(l_float, 0.65)
    norm_grad = np.clip(grad_mag / max_val, 0.0, 1.0)
    smooth_mask = cv2.GaussianBlur(norm_grad, (0, 0), sigmaX=1.8)
    return 0.30 + (0.70 * smooth_mask)


def richardson_lucy_l_channel(l_float: np.ndarray, psf_size: int, sigma: float, iterations: int) -> np.ndarray:
    """Parlaklık (L) kanalı üzerinde renk kayması yaratmayan Richardson-Lucy ters evrişimi."""
    kernel_1d = cv2.getGaussianKernel(psf_size, sigma)
    psf = kernel_1d @ kernel_1d.T
    psf /= psf.sum()
    psf_flipped = cv2.flip(psf, -1)

    observed = np.maximum(l_float / 255.0, 1e-4)
    estimate = observed.copy()

    for _ in range(iterations):
        conv = cv2.filter2D(estimate, -1, psf, borderType=cv2.BORDER_REFLECT)
        relative_blur = observed / np.maximum(conv, 1e-4)
        estimate *= cv2.filter2D(relative_blur, -1, psf_flipped, borderType=cv2.BORDER_REFLECT)
        estimate = np.clip(estimate, 0.0, 1.0)

    return estimate * 255.0


def apply_fsrcnn_detail_boost(img: np.ndarray, strength_ratio: float) -> np.ndarray:
    """FSRCNN x2 modeliyle mikro doku ve kenar keskinliğini destekler."""
    if fsrcnn_model is None:
        return img
    h, w = img.shape[:2]
    if max(h, w) > 1600:
        return img
    try:
        upscaled = fsrcnn_model.upsample(img)
        downscaled = cv2.resize(upscaled, (w, h), interpolation=cv2.INTER_AREA)
        alpha = float(np.clip(0.35 + 0.45 * strength_ratio, 0.35, 0.80))
        return cv2.addWeighted(downscaled, alpha, img, 1.0 - alpha, 0)
    except Exception:
        return img


def preserve_natural_tone(original: np.ndarray, processed: np.ndarray) -> np.ndarray:
    """Netleştirme sonrası görüntünün aşırı kararmasını veya renk sapmasını dengeler."""
    orig_lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)
    proc_lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB).astype(np.float32)

    orig_mean = np.mean(orig_lab[:, :, 0])
    proc_mean = np.mean(proc_lab[:, :, 0])
    if proc_mean > 1.0:
        diff = orig_mean - proc_mean
        proc_lab[:, :, 0] = np.clip(proc_lab[:, :, 0] + diff * 0.85, 0, 255)

    # Renk kanallarını orijinale yakın tut
    proc_lab[:, :, 1] = orig_lab[:, :, 1] * 0.65 + proc_lab[:, :, 1] * 0.35
    proc_lab[:, :, 2] = orig_lab[:, :, 2] * 0.65 + proc_lab[:, :, 2] * 0.35
    return cv2.cvtColor(proc_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def adaptive_restore_image(img: np.ndarray, mode: str = "auto", user_strength: int = 3) -> tuple[np.ndarray, str]:
    """
    Bulanıklık oranına göre NAFNet AI, Ters Evrişim (Richardson-Lucy),
    Çift Ölçekli Kenar Netleştirme ve FSRCNN x2 adımlarını otomatik birleştirir.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    initial_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    target_sharp_score = 185.0
    blur_ratio = float(np.clip(1.0 - (initial_score / target_sharp_score), 0.0, 1.0))
    blur_pct = int(round(blur_ratio * 100))

    median = cv2.medianBlur(gray, 3)
    noise_level = float(np.std(gray.astype(np.float32) - median.astype(np.float32)))

    working_img = img.copy()
    actions = [f"Bulanıklık Oranı: %{blur_pct}"]

    if noise_level > 9.5:
        working_img = cv2.bilateralFilter(working_img, d=5, sigmaColor=18, sigmaSpace=18)
        actions.append("Gürültü temizlendi")

    dose = max(1, min(user_strength, 5))
    dose_factor = 0.90 + (dose - 1) * 0.1875

    use_nafnet = (mode == "nafnet") or (mode == "auto" and blur_ratio >= 0.55)
    if use_nafnet and nafnet_model is not None:
        try:
            restored = nafnet_model.deblur(working_img)
            working_img = preserve_natural_tone(working_img, restored)
            actions.append("NAFNet AI Deblur uygulandı")
        except Exception:
            actions.append("NAFNet atlandı, yüksek yarıçaplı motora geçildi")

    lab = cv2.cvtColor(working_img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_orig = l_channel.astype(np.float32)
    l_float = l_orig.copy()
    edge_mask = build_soft_edge_mask(l_orig)

    if mode == "deconv" or blur_ratio >= 0.40:
        if blur_ratio >= 0.85:
            psf_size, sigma, base_iter = 17, 2.6, 22
            tier_name = "Ekstrem Odak Geri Kazanımı (17x17)"
        elif blur_ratio >= 0.70:
            psf_size, sigma, base_iter = 13, 2.1, 18
            tier_name = "Yoğun Odak Geri Kazanımı (13x13)"
        elif blur_ratio >= 0.55:
            psf_size, sigma, base_iter = 9, 1.65, 14
            tier_name = "Güçlü Ters Evrişim (9x9)"
        else:
            psf_size, sigma, base_iter = 7, 1.35, 10
            tier_name = "Dengeli Ters Evrişim (7x7)"

        iterations = max(8, min(int(round(base_iter * dose_factor)), 28))
        deconv_l = richardson_lucy_l_channel(l_float, psf_size=psf_size, sigma=sigma, iterations=iterations)

        blend_alpha = min(0.98, (0.72 + 0.26 * blur_ratio) * min(dose_factor, 1.15))
        l_float = l_orig * (1.0 - blend_alpha * edge_mask) + deconv_l * (blend_alpha * edge_mask)

        fine_gain = (0.85 + 0.85 * blur_ratio) * dose_factor
        mid_gain = (0.40 + 0.45 * blur_ratio) * dose_factor
        d_fine = l_float - cv2.GaussianBlur(l_float, (0, 0), sigmaX=0.85)
        d_mid = l_float - cv2.GaussianBlur(l_float, (0, 0), sigmaX=1.8)
        l_float = l_float + ((d_fine * fine_gain) + (d_mid * mid_gain)) * edge_mask

        if blur_ratio >= 0.60:
            clahe = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(8, 8))
            l_clahe = clahe.apply(np.clip(l_float, 0, 255).astype(np.uint8)).astype(np.float32)
            l_float = l_float * 0.75 + l_clahe * 0.25

        actions.append(f"{tier_name} • {iterations} iterasyon")

    elif blur_ratio >= 0.15:
        scale = blur_ratio / 0.40
        fine_gain = (0.70 + 0.75 * scale) * dose_factor
        mid_gain = (0.35 + 0.40 * scale) * dose_factor
        d_fine = l_float - cv2.GaussianBlur(l_float, (0, 0), sigmaX=0.9)
        d_mid = l_float - cv2.GaussianBlur(l_float, (0, 0), sigmaX=2.0)
        l_float = l_float + ((d_fine * fine_gain) + (d_mid * mid_gain)) * edge_mask
        actions.append("Orantılı Çift Ölçekli Netleştirme")

    else:
        d_fine = l_float - cv2.GaussianBlur(l_float, (0, 0), sigmaX=0.8)
        l_float = l_float + (d_fine * 0.45 * dose_factor * edge_mask)
        actions.append("Yüksek Netlik → Doğal Mikro-Detay")

    sharpened_l = np.clip(l_float, 0, 255).astype(np.uint8)
    restored_bgr = cv2.cvtColor(cv2.merge([sharpened_l, a_channel, b_channel]), cv2.COLOR_LAB2BGR)

    if blur_ratio >= 0.55 and fsrcnn_model is not None:
        restored_bgr = apply_fsrcnn_detail_boost(restored_bgr, blur_ratio)
        actions.append("FSRCNN x2 Doku Takviyesi")

    restored_bgr = preserve_natural_tone(img, restored_bgr)
    return restored_bgr, " • ".join(actions)


def smart_remove_object(img: np.ndarray, mask: np.ndarray, mode: str = "auto") -> tuple[np.ndarray, str]:
    """
    Maskelenen nesnenin boyutuna ve kenara yakınlığına göre karar verir;
    kenara yaklaşan maskeleri otomatik olarak en dış sınıra kadar uzatarak
    kenar kalıntılarının (gri şerit/buğu) oluşmasını engeller.
    """
    h, w = img.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    _, binary_mask = cv2.threshold(mask, 30, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilated_mask = cv2.dilate(binary_mask, kernel, iterations=2)

    ys, xs = np.where(dilated_mask > 0)
    if len(xs) == 0:
        return img.copy(), "Maske alanı seçilmedi"

    # Kenar Snap: Çizim kenara 25 pikselden fazla yakınsa en dış sınıra kadar tamamla
    edge_margin = 25
    if xs.min() <= edge_margin:
        dilated_mask[ys.min():ys.max() + 1, 0:xs.min() + 1] = 255
    if xs.max() >= w - 1 - edge_margin:
        dilated_mask[ys.min():ys.max() + 1, xs.max():w] = 255
    if ys.min() <= edge_margin:
        dilated_mask[0:ys.min() + 1, xs.min():xs.max() + 1] = 255
    if ys.max() >= h - 1 - edge_margin:
        dilated_mask[ys.max():h, xs.min():xs.max() + 1] = 255

    ys, xs = np.where(dilated_mask > 0)
    masked_pixels = int(np.count_nonzero(dilated_mask))
    total_pixels = h * w
    area_pct = round((masked_pixels / max(total_pixels, 1)) * 100.0, 2)

    span_h = (ys.max() - ys.min()) / max(h, 1)
    span_w = (xs.max() - xs.min()) / max(w, 1)
    touches_edge = (xs.min() == 0) or (xs.max() == w - 1) or (ys.min() == 0) or (ys.max() == h - 1)

    use_lama = False
    if mode == "lama":
        use_lama = True
    elif mode == "auto" and (area_pct >= 1.5 or touches_edge or span_h >= 0.22 or span_w >= 0.22):
        use_lama = True

    if use_lama and lama_model is not None:
        try:
            from PIL import Image
            rgb_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            pil_mask = Image.fromarray(dilated_mask)
            result_pil = lama_model(rgb_img, pil_mask)
            result_bgr = cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)
            if result_bgr.shape[:2] != (h, w):
                result_bgr = cv2.resize(result_bgr, (w, h))
            return result_bgr, f"Alan: %{area_pct} (Kenar Hizalı) → LaMa AI Derin Doku Tamamlama"
        except Exception:
            pass

    if not use_lama and mode != "lama":
        cleaned = cv2.inpaint(img, dilated_mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
        return cleaned, f"Alan: %{area_pct} (Noktasal Küçük Nesne) → Hızlı OpenCV Telea"
    else:
        cleaned = cv2.inpaint(img, dilated_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        note = "LaMa AI kurulu değil, OpenCV kullanıldı" if use_lama else "OpenCV"
        return cleaned, f"Alan: %{area_pct} → {note}"


def save_history_record(user_id: Optional[int], filename: str, blur_score: float, status: str, sharpness_change: float = 0.0):
    if not user_id:
        return
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO history (user_id, filename, blur_score, status, sharpness_change, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, filename, blur_score, status, sharpness_change, datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


# --- ANA SAYFA ---
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>static/index.html bulunamadı!</h1>", status_code=404)
    return HTMLResponse(
        content=index_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


# --- KİMLİK DOĞRULAMA & E-POSTA İLE ŞİFRE SIFIRLAMA ---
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


# --- KURUCU PANELİ ---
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


# --- ANALİZ GEÇMİŞİ ---
@app.get("/api/history/{user_id}")
async def get_user_history(user_id: int):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 30", (user_id,))
    items = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return {"history": items}


# --- BULANIKLIK ANALİZİ ---
@app.post("/api/analyze")
async def analyze_images(files: List[UploadFile] = File(...), threshold: float = Form(100.0), user_id: Optional[int] = Form(None)):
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
        save_history_record(user_id, file.filename, score, status)
        results.append({
            "filename": file.filename,
            "blur_score": score,
            "is_blurry": is_blurry,
            "status": status,
            "cnn": predict_cnn_blur(img),
            "preview": encode_image_to_base64(img),
        })
    return {"results": results}


# --- ADAPTİF GÖRÜNTÜ NETLEŞTİRME ---
@app.post("/api/sharpen")
async def sharpen_image(
    file: UploadFile = File(...),
    method: str = Form("auto"),
    strength: int = Form(3),
    threshold: float = Form(100.0),
    user_id: Optional[int] = Form(None),
):
    content = await file.read()
    img = read_image_from_bytes(content)
    before_score = calculate_blur_score(img)
    restored, strategy_used = adaptive_restore_image(img, mode=method, user_strength=strength)
    after_score = calculate_blur_score(restored)
    change_pct = round(((after_score - before_score) / before_score) * 100, 1) if before_score > 0 else 0.0
    new_status = "Net" if after_score >= threshold else "Bulanık (İyileştirildi)"
    save_history_record(user_id, file.filename, after_score, new_status, change_pct)
    return {
        "filename": file.filename,
        "before_score": before_score,
        "after_score": after_score,
        "sharpness_change": change_pct,
        "strategy": strategy_used,
        "before_preview": encode_image_to_base64(img),
        "after_preview": encode_image_to_base64(restored),
    }


# --- AKILLI HİBRİT NESNE SİLME (OpenCV Telea + LaMa AI) ---
@app.post("/api/remove-object")
async def remove_object_endpoint(
    file: UploadFile = File(...),
    mask: UploadFile = File(...),
    mode: str = Form("auto"),
    user_id: Optional[int] = Form(None),
):
    img_bytes = await file.read()
    mask_bytes = await mask.read()
    img = read_image_from_bytes(img_bytes)

    mask_arr = np.frombuffer(mask_bytes, np.uint8)
    mask_img = cv2.imdecode(mask_arr, cv2.IMREAD_GRAYSCALE)
    if mask_img is None:
        raise HTTPException(status_code=400, detail="Maske verisi okunamadı.")

    cleaned_img, strategy_used = smart_remove_object(img, mask_img, mode=mode)
    final_score = calculate_blur_score(cleaned_img)
    save_history_record(user_id, file.filename, final_score, "Nesne Silindi")

    return {
        "filename": file.filename,
        "strategy": strategy_used,
        "before_preview": encode_image_to_base64(img),
        "after_preview": encode_image_to_base64(cleaned_img),
    }


# --- TEST BULANIKLAŞTIRMA ---
@app.post("/api/test-blur")
@app.post("/test-bulaniklastir")
async def test_blur_image(file: UploadFile = File(...), kernel_size: int = Form(15)):
    content = await file.read()
    img = read_image_from_bytes(content)
    k = max(3, min(kernel_size if kernel_size % 2 == 1 else kernel_size + 1, 51))
    blurred = cv2.GaussianBlur(img, (k, k), 0)
    return {
        "filename": f"pixera_blurred_{file.filename}",
        "before_score": calculate_blur_score(img),
        "after_score": calculate_blur_score(blurred),
        "before_preview": encode_image_to_base64(img),
        "after_preview": encode_image_to_base64(blurred),
    }


# --- GEMINI AI GÖRSEL TEŞHİS ---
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


# --- NET FOTOĞRAFLARI ZIP İNDİR ---
@app.post("/api/export-zip")
async def export_clean_zip(files: List[UploadFile] = File(...), threshold: float = Form(100.0)):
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
    if added_count == 0:
        raise HTTPException(status_code=400, detail="Net fotoğraf bulunamadı.")
    zip_buffer.seek(0)
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=pixera_net_{uuid.uuid4().hex[:6]}.zip"},
    )