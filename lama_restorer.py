import os
import cv2
import numpy as np

try:
    import requests
    REQ_AVAILABLE = True
except Exception:
    REQ_AVAILABLE = False

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except Exception:
    ORT_AVAILABLE = False

LAMA_MODEL_PATH = os.path.join("models", "lama_fp16.onnx")
LAMA_MODEL_URLS = [
    "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp16.onnx",
    "https://huggingface.co/akhaliq/lama/resolve/main/lama.onnx",
    "https://huggingface.co/spaces/fffiloni/LaMa-Inpainting/resolve/main/lama_fp16.onnx",
    "https://huggingface.co/lxfater/inpaint-web/resolve/main/migan.onnx",
]


class LamaInpainterONNX:
    def __init__(self):
        self.session = None
        self.status_reason = "Hazır değil"

        if not ORT_AVAILABLE:
            self.status_reason = "onnxruntime yüklü değil"
            return

        os.makedirs("models", exist_ok=True)
        if not os.path.exists(LAMA_MODEL_PATH) or os.path.getsize(LAMA_MODEL_PATH) < 5_000_000:
            if not REQ_AVAILABLE:
                self.status_reason = "requests yüklü değil"
                return
            downloaded = False
            last_err = "Link bulunamadı"
            for url in LAMA_MODEL_URLS:
                try:
                    print(f"[Pixera] AI Inpainting modeli deneniyor: {url}")
                    headers = {"User-Agent": "Mozilla/5.0"}
                    with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=60) as r:
                        r.raise_for_status()
                        with open(LAMA_MODEL_PATH, "wb") as f:
                            for chunk in r.iter_content(chunk_size=1024 * 1024):
                                if chunk:
                                    f.write(chunk)
                    if os.path.exists(LAMA_MODEL_PATH) and os.path.getsize(LAMA_MODEL_PATH) > 5_000_000:
                        downloaded = True
                        break
                except Exception as e:
                    last_err = f"{url.split('/')[3]}: {str(e)[:28]}"
                    if os.path.exists(LAMA_MODEL_PATH):
                        os.remove(LAMA_MODEL_PATH)
            if not downloaded:
                self.status_reason = f"İndirme hatası ({last_err})"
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
            self.status_reason = "Aktif"
            print("[Pixera] LaMa/MI-GAN ONNX AI motoru başarıyla yüklendi.")
        except Exception as e:
            self.status_reason = f"ONNX hatası: {str(e)[:35]}"
            self.session = None

    def inpaint(self, bgr_image: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise RuntimeError(self.status_reason)

        h, w = bgr_image.shape[:2]

        img_512 = cv2.resize(bgr_image, (512, 512), interpolation=cv2.INTER_AREA)
        mask_512 = cv2.resize(binary_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        _, mask_512 = cv2.threshold(mask_512, 10, 255, cv2.THRESH_BINARY)

        rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, :, :, :]
        mask_tensor = (mask_512.astype(np.float32) / 255.0)[np.newaxis, np.newaxis, :, :]

        inp_info = self.session.get_inputs()
        inputs = {}
        for inp in inp_info:
            dtype = np.float16 if "float16" in inp.type else (np.uint8 if "uint8" in inp.type else np.float32)
            if len(inp.shape) == 4 and (inp.shape[1] == 3 or "img" in inp.name or "image" in inp.name):
                if dtype == np.uint8:
                    inputs[inp.name] = np.transpose(img_512[:, :, ::-1], (2, 0, 1))[np.newaxis, :, :, :].astype(np.uint8)
                else:
                    inputs[inp.name] = img_tensor.astype(dtype)
            else:
                if dtype == np.uint8:
                    inputs[inp.name] = mask_512[np.newaxis, np.newaxis, :, :].astype(np.uint8)
                else:
                    inputs[inp.name] = mask_tensor.astype(dtype)

        output = self.session.run(None, inputs)[0]
        out_rgb = np.transpose(output[0].astype(np.float32), (1, 2, 0))

        if float(np.max(out_rgb)) <= 1.5:
            out_rgb = np.clip(out_rgb * 255.0, 0, 255).astype(np.uint8)
        else:
            out_rgb = np.clip(out_rgb, 0, 255).astype(np.uint8)

        out_bgr_512 = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        out_bgr = cv2.resize(out_bgr_512, (w, h), interpolation=cv2.INTER_LANCZOS4)

        soft_alpha = cv2.GaussianBlur(binary_mask.astype(np.float32) / 255.0, (7, 7), 1.8)[:, :, None]
        blended = bgr_image.astype(np.float32) * (1.0 - soft_alpha) + out_bgr.astype(np.float32) * soft_alpha
        return np.clip(blended, 0, 255).astype(np.uint8)
