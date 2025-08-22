#python src/segmenter.py --input_dir data/generated --output_dir results --model_path models/yolov8n-seg.pt

from tqdm import tqdm
from ultralytics import YOLO
import numpy as np
import cv2
import os

class SheepSegmenter:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)
        self.class_id = 21  # Ajuste conforme sua classe de interesse

    def segment_frame(self, image: np.ndarray) -> np.ndarray:
        results = self.model(image)
        result = results[0]
        if result.masks is None or result.masks.data is None or len(result.masks.data) == 0:
            return np.zeros(image.shape[:2], dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for i, cls in enumerate(result.boxes.cls):
            if int(cls) == self.class_id:
                pred_mask = result.masks.data[i].cpu().numpy().astype(np.uint8) * 255
                pred_mask = cv2.resize(pred_mask, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
                mask = np.maximum(mask, pred_mask)
        return mask

def process_frames(input_dir: str, output_dir: str, model_path: str):
    rgb_root = os.path.join(input_dir, "generatedRGB")
    os.makedirs(os.path.join(output_dir, "masks"), exist_ok=True)

    segmenter = SheepSegmenter(model_path)

    for bag_subdir in sorted(os.listdir(rgb_root)):
        bag_rgb_dir = os.path.join(rgb_root, bag_subdir)
        if not os.path.isdir(bag_rgb_dir):
            continue

        out_mask_dir = os.path.join(output_dir, "masks", bag_subdir)
        os.makedirs(out_mask_dir, exist_ok=True)

        img_files = sorted([f for f in os.listdir(bag_rgb_dir) if f.endswith('.png')])
        frames_proc = 0
        masks_saved = 0

        for img_file in tqdm(img_files, desc=f"Segmentando {bag_subdir}"):
            frame_id = os.path.splitext(img_file)[0]
            img = cv2.imread(os.path.join(bag_rgb_dir, img_file), cv2.IMREAD_COLOR)
            if img is None:
                continue

            mask = segmenter.segment_frame(img)
            cv2.imwrite(os.path.join(out_mask_dir, f"{frame_id}_mask.png"), mask)
            masks_saved += 1
            frames_proc += 1

        print(f"Sucesso: {bag_subdir} | Frames processados: {frames_proc} | Máscaras salvas: {masks_saved}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Diretório de entrada dos frames")
    parser.add_argument("--output_dir", required=True, help="Diretório de saída das máscaras")
    parser.add_argument("--model_path", required=True, help="Caminho do modelo YOLOv8")
    args = parser.parse_args()
    process_frames(args.input_dir, args.output_dir, args.model_path)