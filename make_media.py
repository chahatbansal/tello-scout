"""Turn a run's annotated camera frames into a GIF (for the README) and an MP4 (for the video).

Run:  python make_media.py out/runs/<stamp>/run1
"""
import glob
import os
import sys

import cv2
from PIL import Image


def main(run_dir, fps=3, gif_width=480):
    paths = sorted(glob.glob(os.path.join(run_dir, "frame_*.jpg")))
    if not paths:
        sys.exit(f"no frames in {run_dir}")
    frames = [cv2.imread(p) for p in paths]
    h, w = frames[0].shape[:2]

    os.makedirs("docs", exist_ok=True)
    mp4 = "docs/tello_scout_sim.mp4"
    writer = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()

    gif_h = int(h * gif_width / w)
    imgs = [Image.fromarray(cv2.cvtColor(cv2.resize(f, (gif_width, gif_h)), cv2.COLOR_BGR2RGB)) for f in frames]
    imgs[0].save("docs/tello_scout_sim.gif", save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0, optimize=True)
    print(f"{len(frames)} frames -> {mp4} and docs/tello_scout_sim.gif")


if __name__ == "__main__":
    main(sys.argv[1])
