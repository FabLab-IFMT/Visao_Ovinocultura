#python src/bag_processor.py --input_dir data/raw_bags --output data/generated --interval 2

import pyrealsense2 as rs
import numpy as np
import cv2
from pathlib import Path
import os

def process_bag(bags_dir: str, output_dir: str, interval: int = 1):
    bags_dir = Path(bags_dir)
    output_dir = Path(output_dir)
    generated_rgb_dir = output_dir / "generatedRGB"
    generated_rgb_dir.mkdir(parents=True, exist_ok=True)

    bag_files = sorted(bags_dir.glob("*.bag"))
    if not bag_files:
        print("Nenhum arquivo .bag encontrado em", bags_dir)
        return

    for bag_path in bag_files:
        print(f"Processando {bag_path.name}...")
        bag_subdir = generated_rgb_dir / bag_path.stem
        bag_subdir.mkdir(parents=True, exist_ok=True)

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device_from_file(str(bag_path), repeat_playback=False)
        config.enable_stream(rs.stream.color)
        pipeline.start(config)

        align = rs.align(rs.stream.color)
        rgb_idx = 0
        frame_idx = 0

        try:
            while True:
                frames = pipeline.wait_for_frames()
                aligned_frames = align.process(frames)
                color_frame = aligned_frames.get_color_frame()
                if color_frame:
                    if frame_idx % interval == 0:
                        color_img = np.asanyarray(color_frame.get_data())
                        color_img_bgr = cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR)
                        filename = f"{rgb_idx:06d}.png"
                        cv2.imwrite(str(bag_subdir / filename), color_img_bgr)
                        rgb_idx += 1
                    frame_idx += 1
        except RuntimeError:
            pass
        finally:
            pipeline.stop()
        print(f"Sucesso: {bag_path.name} | Frames processados: {frame_idx} | Frames salvos: {rgb_idx}")

def export_rgb_video(output_dir: str, video_filename: str = "rgb_video.mp4", fps: int = 30):
    generated_rgb_dir = Path(output_dir) / "generatedRGB"
    for bag_subdir in sorted(generated_rgb_dir.iterdir()):
        if not bag_subdir.is_dir():
            continue
        img_files = sorted([f for f in os.listdir(bag_subdir) if f.endswith('.png')])
        if not img_files:
            print(f"Nenhum frame RGB encontrado em {bag_subdir}.")
            continue
        first_frame = cv2.imread(str(bag_subdir / img_files[0]))
        height, width, _ = first_frame.shape
        out = cv2.VideoWriter(str(bag_subdir / video_filename), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        for img_file in img_files:
            frame = cv2.imread(str(bag_subdir / img_file))
            out.write(frame)
        out.release()
        print(f"Vídeo salvo em {bag_subdir / video_filename}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Processa todos os arquivos .bag em uma pasta para extrair apenas frames RGB.")
    parser.add_argument("--input_dir", required=True, help="Pasta com arquivos .bag (ex: data/raw_bags)")
    parser.add_argument("--output", required=True, help="Diretório de saída dos frames RGB")
    parser.add_argument("--interval", type=int, default=1, help="Intervalo entre frames salvos (ex: 2 salva um a cada dois frames)")
    args = parser.parse_args()

    process_bag(args.input_dir, args.output, args.interval)
    export_rgb_video(args.output)