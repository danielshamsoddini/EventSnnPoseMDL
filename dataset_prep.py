import os
os.environ["DISPLAY"] = ""          # suppress cv2 window attempts on headless systems
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import cv2
import json
import torch
import numpy as np
import sys
from v2e.v2ecore.emulator import EventEmulator

#Code to convert [t,x,y,p] event stream to event frames in the shape of [2,h,w] numpy array
def event_stream_to_frames(events, H=512, W=512):
    frame = np.zeros((2, H, W), dtype=np.int8)

    t = events[:, 0]
    x = events[:, 1].astype(np.int64)
    y = events[:, 2].astype(np.int64)
    p = events[:, 3]

    # mask to keep only in-bounds events
    m = (0 <= x) & (x < W) & (0 <= y) & (y < H)
    x, y, p = x[m], y[m], p[m]

    pos = p > 0
    neg = ~pos

    np.add.at(frame[0], (y[pos], x[pos]), 1)
    np.add.at(frame[1], (y[neg], x[neg]), 1)

    return frame


#takes in a directory of images and jsons from issaacsim formatted 000xxx.png and 000xxx.json
#and converts them to event frames and cuboids
#saves them as event_tensor_indx_indx2.pt and cuboid_tensor_indx_indx2.pt
#indx and indx2 are the start and end indices of the frames to be converted, passed in as cmd line arguments
#ex. python dataset_prep.py experiment_evaluate_dataset/0_base_dope 0 18000
def make_dataset(directory, indx, indx2):

    frames_per_example = 6 # must be factor of whatever number of frames per video is
    example_events = []
    example_cuboids = []
    fps = 30
    num_fails = 0
    a = indx 
    while a < indx2:

        #initialize V2E event emulator, adjust these parameters as needed, these were their parameters from their example code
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
            device="cpu",  # change to "cpu" if needed
            show_dvs_model_state=None
        )


        event_arr  = []
        cuboids = []
        for b in range(frames_per_example):
            f_idx = f"{(a + b):06d}"
            print(f_idx)
            frame = cv2.imread(f"{directory}/{f_idx}.png")
            luma_frame = cv2.cvtColor(np.array(frame), cv2.COLOR_BGR2GRAY)

            # IMPORTANT: timestamp passed in seconds, float units
            events = emulator.generate_events(luma_frame, current_time)

            current_time += delta_t
            
                
            if b >= 2:
                event_arr.append(event_stream_to_frames(np.array(events)))
                with open(f"{directory}/{f_idx}.json","r") as f:
                    data = json.load(f)
                for obj in data["objects"]:
                    if obj["class"] == "_35_power_drill" or obj["class"] == "_05_tomato_soup_can":
                        cuboids.append(np.array(obj["projected_cuboid"]))
                        break
        a = a + b + 1
        emulator.cleanup()
        del emulator

        if len(cuboids) < 4 or len(event_arr) < 4:
            num_fails = num_fails + 1
            print("failure")
            continue
            

        example_events.append(event_arr)
        example_cuboids.append(cuboids)

    print(num_fails)
    event_tensor_attempt = torch.tensor(np.array(example_events), dtype= torch.int8)
    cuboid_tensor_attempt = torch.tensor(np.array(example_cuboids), dtype= torch.int)

    torch.save(event_tensor_attempt, f"{directory}/event_tensor_{indx}_{indx2}.pt")
    torch.save(cuboid_tensor_attempt, f"{directory}/cuboid_tensor_{indx}_{indx2}.pt")
    
if __name__ == "__main__":        
    target_dir = sys.argv[1]
    start_idx = int(sys.argv[2])
    end_idx = int(sys.argv[3])
    
    make_dataset(target_dir, start_idx, end_idx)
