import os
import urllib.request
import cv2
import numpy as np

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except Exception:
    ORT_AVAILABLE = False

LAMA_MODEL_PATH = os.path.join("models", "lama_fp16.onnx")
LAMA_MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp16.onnx"


class LamaInpainterONNX:
    def __init__(self):
        self.session = None
        if not ORT_AVAILABLE:
            return

        os.makedirs("models", exist_ok=True)
        if not os.path.exists(LAMA_MODEL_PATH) or os.path.getsize(LAMA_MODEL_PATH) < 10_000_000:
            try:
                print("[Pixera] LaMa AI modeli indiriliyor (~50 MB)...")
                urllib.request.urlretrieve(LAMA_MODEL_URL, LAMA_MODEL_PATH)
                print("[Pixera] LaMa AI modeli başarıyla indirildi.")
            except Exception as e:
                print(f"[Pixera] LaMa indirme hatası: {e}")
                return

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.enable_mem_pattern = False
            self.session = ort.InferenceSession(
                LAMA_MODEL_PATH,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            print("[Pixera] LaMa ONNX Nesne Silme AI motoru aktif.")
        except Exception as e:
            print(f"[Pixera] LaMa oturum hatası: {e}")
            self.session = None

    def inpaint(self, bgr_image: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise RuntimeError("LaMa ONNX oturumu hazır değil.")

        h, w = bgr_image.shape[:2]

        # LaMa ONNX sabit 512x512 çözünürlükte çalışır ve sonucu orijinal boyuta uygular
        img_512 = cv2.resize(bgr_image, (512, 512), interpolation=cv2.INTER_AREA)
        mask_512 = cv2.resize(binary_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        _, mask_512 = cv2.threshold(mask_512, 10, 255, cv2.THRESH_BINARY)

        rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, :, :, :]
        mask_tensor = (mask_512.astype(np.float32) / 255.0)[np.newaxis, np.newaxis, :, :]

        inputs = {
            self.session.get_inputs()[0].name: img_tensor,
            self.session.get_inputs()[1].name: mask_tensor,
        }
        output = self.session.run(None, inputs)[0]

        out_rgb = np.transpose(output[0], (1, 2, 0))
        # Çıktı aralığını otomatik algıla ([0,1] veya [0,255])
        if float(np.max(out_rgb)) <= 1.5:
            out_rgb = np.clip(out_rgb * 255.0, 0, 255).astype(np.uint8)
        else:
            out_rgb = np.clip(out_rgb, 0, 255).astype(np.uint8)

        out_bgr_512 = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        out_bgr = cv2.resize(out_bgr_512, (w, h), interpolation=cv2.INTER_LANCZOS4)

        # Sadece boyanan alanın içine yumuşak geçişle yerleştir (dışarıdaki alanlara dokunma)
        soft_alpha = cv2.GaussianBlur(binary_mask.astype(np.float32) / 255.0, (7, 7), 1.8)[:, :, None]
        blended = bgr_image.astype(np.float32) * (1.0 - soft_alpha) + out_bgr.astype(np.float32) * soft_alpha
        return np.clip(blended, 0, 255).astype(np.uint8)
