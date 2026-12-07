import os
import cv2
import numpy as np

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except Exception:
    ORT_AVAILABLE = False

ONNX_MODEL_PATH = os.path.join("models", "nafnet_w32.onnx")


class NAFNetDeblurrer:
    def __init__(self):
        self.session = None
        self.input_dtype = np.float32
        if ORT_AVAILABLE and os.path.exists(ONNX_MODEL_PATH):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.enable_mem_pattern = False
            self.session = ort.InferenceSession(
                ONNX_MODEL_PATH,
                sess_options=opts,
                providers=["CPUExecutionProvider"]
            )
            inp_type = self.session.get_inputs()[0].type
            if "float16" in inp_type:
                self.input_dtype = np.float16

    def deblur(self, bgr_image: np.ndarray, passes: int = 1) -> np.ndarray:
        if self.session is None:
            return bgr_image

        h, w = bgr_image.shape[:2]
        # Render 512 MB RAM sınırını aşmamak için güvenli boyut
        max_dim = 768
        scale = 1.0
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            work_img = cv2.resize(bgr_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            work_img = bgr_image.copy()

        # NAFNet 16'nın katı boyutlar bekler
        wh, ww = work_img.shape[:2]
        pad_h = (16 - wh % 16) % 16
        pad_w = (16 - ww % 16) % 16
        if pad_h > 0 or pad_w > 0:
            work_img = cv2.copyMakeBorder(work_img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

        rgb = cv2.cvtColor(work_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, :, :, :].astype(self.input_dtype)

        for _ in range(passes):
            out = self.session.run(["output"], {"input": tensor})[0]
            tensor = np.clip(out, 0.0, 1.0).astype(self.input_dtype)

        out_rgb = np.transpose(tensor[0].astype(np.float32), (1, 2, 0))[:wh, :ww, :]
        out_bgr = cv2.cvtColor((out_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

        if scale != 1.0:
            out_bgr = cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)

        return out_bgr
