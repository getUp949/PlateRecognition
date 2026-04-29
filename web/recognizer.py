import os
import cv2
import time
import numpy as np
import torch
from ultralytics import YOLO

from models import build_lprnet
from config import (
    YOLO_MODEL_PATH, LPRNET_MODEL_PATH,
    CHARS, DEVICE, LPR_MAX_LEN, CLASS_NUM, DROPOUT_RATE,
    CROP_PAD_MODE, CROP_PAD_VALUE_X, CROP_PAD_VALUE_Y
)


def _apply_padding(x1, y1, x2, y2, img_shape, pad_mode=CROP_PAD_MODE, pad_x=CROP_PAD_VALUE_X, pad_y=CROP_PAD_VALUE_Y):
    """
    对检测框应用padding，确保不超出图像边界
    
    Args:
        x1, y1, x2, y2: 原始边界框坐标
        img_shape: 原始图像shape (H, W, C)
        pad_mode: 'ratio' 或 'fixed'
        pad_x: 左右 padding 值
        pad_y: 上下 padding 值
    
    Returns:
        (x1, y1, x2, y2): 应用padding后的边界框坐标
    """
    h, w = img_shape[:2]
    
    bbox_width = x2 - x1
    bbox_height = y2 - y1
    
    if pad_mode == 'ratio':
        pad_x_px = int(bbox_width * pad_x)
        pad_y_px = int(bbox_height * pad_y)
    else:
        pad_x_px = int(pad_x)
        pad_y_px = int(pad_y)
    
    new_x1 = max(0, x1 - pad_x_px)
    new_y1 = max(0, y1 - pad_y_px)
    new_x2 = min(w, x2 + pad_x_px)
    new_y2 = min(h, y2 + pad_y_px)
    
    return new_x1, new_y1, new_x2, new_y2


class PlateRecognizer:
    def __init__(self, save_crop_dir: str = "crop_plates"):
        self.yolo_model = None
        self.lprnet_model = None
        self.save_crop_dir = save_crop_dir
        self._save_count = 0
        self._ensure_save_dir()
        self._load_models()

    def _load_models(self):
        self.yolo_model = YOLO(YOLO_MODEL_PATH)
        self.lprnet_model = build_lprnet(
            lpr_max_len=LPR_MAX_LEN,
            phase=False,
            class_num=CLASS_NUM,
            dropout_rate=DROPOUT_RATE
        )
        self.lprnet_model.load_state_dict(torch.load(LPRNET_MODEL_PATH, map_location=DEVICE))
        self.lprnet_model.to(DEVICE)
        self.lprnet_model.eval()

    def _ensure_save_dir(self):
        if self.save_crop_dir:
            os.makedirs(self.save_crop_dir, exist_ok=True)

    def _save_crop_img(self, crop_img: np.ndarray, plate_text: str = "") -> str:
        if not self.save_crop_dir:
            return ""
        self._save_count += 1
        timestamp = int(time.time() * 1000) % 1000000
        filename = f"plate_{self._save_count:04d}_{timestamp}"
        if plate_text:
            filename += f"_{plate_text}"
        filepath = os.path.join(self.save_crop_dir, filename + ".jpg")
        cv2.imwrite(filepath, crop_img)
        return filepath

    def _recognize_plate(self, crop_img: np.ndarray) -> str:
        img = cv2.resize(crop_img, (94, 24))
        img = img.astype('float32')
        img -= 127.5
        img *= 0.0078125
        img = np.transpose(img, (2, 0, 1))
        img = torch.from_numpy(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            preds = self.lprnet_model(img)
            preds = preds.cpu().numpy()  # (1, 68, class_num)

        pred = preds[0, :, :]  # (68, class_num)
        pred_label = [np.argmax(pred[:, j]) for j in range(pred.shape[1])]

        no_repeat_blank_label = []
        pre_c = pred_label[0]
        if pre_c != len(CHARS) - 1:
            no_repeat_blank_label.append(pre_c)
        for c in pred_label[1:]:
            if pre_c == c:
                continue
            if c == len(CHARS) - 1:
                pre_c = c
                continue
            no_repeat_blank_label.append(c)
            pre_c = c

        return ''.join(CHARS[i] for i in no_repeat_blank_label)

    def recognize(self, image: np.ndarray) -> list[dict]:
        results = self.yolo_model.predict(source=image, save=False)
        plates = []

        for r in results:
            img = r.orig_img
            boxes = r.boxes
            for idx, box in enumerate(boxes.xyxy):
                x1, y1, x2, y2 = map(int, box)
                conf = float(boxes.conf[idx]) if idx < len(boxes.conf) else 0.95
                
                # 应用padding扩展边界
                x1, y1, x2, y2 = _apply_padding(x1, y1, x2, y2, img.shape)
                
                crop_img = img[y1:y2, x1:x2]

                if crop_img.size == 0:
                    continue

                plate_text = self._recognize_plate(crop_img)
                saved_path = self._save_crop_img(crop_img, plate_text)
                plates.append({
                    "plate": plate_text,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": round(conf, 4),
                    "crop_path": saved_path
                })

        return plates
