import os
import sys
import glob
from pathlib import Path

import cv2
import numpy as np
from v2ecore.emulator import EventEmulator

#Event stream to event frame converter, used for visualization
def events_to_frame(events, h, w):
    img = np.full((h, w), 127, dtype=np.uint8)
    if events is None or len(events) == 0:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    x = events[:, 1].astype(np.int32)
    y = events[:, 2].astype(np.int32)
    p = events[:, 3]

    m = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y, p = x[m], y[m], p[m]

    pos = p > 0
    img[y[pos], x[pos]] = 255
    img[y[~pos], x[~pos]] = 0

    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


#Convert input video to event stream using V2E
def convert_video_to_event_mp4(video_path, output_path, write_fps=None, write_video=True):
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed opening video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    out_fps = float(write_fps) if write_fps is not None else float(fps)

    if write_video:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, out_fps, (w, h), True)
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter: {output_path}")

    delta_t = 1.0 / float(fps)
    current_time = 0.0
    idx = 0
    eps_target = 0.5
    tau = delta_t / eps_target
    cutoff = 1.0 / (2.0 * np.pi * tau) 
    emulator = EventEmulator(
        pos_thres=0.2,
        neg_thres=0.2,
        sigma_thres=0.03,
        cutoff_hz=cutoff,
        leak_rate_hz=1,
        shot_noise_rate_hz=2,
        device="cuda",  # change to "cpu" if needed
    )
    event_arr  = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        luma_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        events = emulator.generate_events(luma_frame, current_time)
        if events is not None:
            event_arr.append(np.array(events))

        if write_video:
            event_vis_bgr = events_to_frame(events, h, w)
            writer.write(event_vis_bgr)

        current_time += delta_t
        idx += 1

    writer.release()
    cap.release()

    #the first frame is always empty so there should be idx-1 frames
    print(len(event_arr))
    print(idx)
    return event_arr

#Convert folder of videos to event streams, takes in mp4 videos only
def convert_folder(input_dir, output_dir):
    input_dir = os.path.abspath(input_dir)
    output_dir = os.path.abspath(output_dir)
    #this overwrites the output folder if it exists, be careful...
    os.makedirs(output_dir, exist_ok=True)

    mp4s = sorted(glob.glob(os.path.join(input_dir, "*.mp4")))
    if not mp4s:
        print(f"no mp4 files found in {input_dir}")
        return

    for vp in mp4s:
        stem = Path(vp).stem
        out_path = os.path.join(output_dir, f"{stem}_eventvideo.mp4")
        print(f"converting {vp} and saving to {out_path}")
        convert_video_to_event_mp4(vp, out_path)

    print("done")


if __name__ == "__main__":

    #first argument is the folder of videos to convert, second argument is the folder to save the event streams to
    
    in_dir = sys.argv[1]
    out_dir = sys.argv[2]
    convert_folder(input_dir=in_dir, output_dir=out_dir)
