# SPDX-FileCopyrightText: Copyright (c) 2021-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Generate a [DOPE, CenterPose, YCBVideo] synthetic datasets"""


#A modified version of the original pose generation script from NVIDIA's IsaacSim that outputs video clips instead of individual frames
#generates x number of clips each with y frames, that are clip_seconds long
#This modified version requires ffmpeg to be installed and on the system PATH
#Credit to https://ffmpeg.org/ffmpeg.html for ffmpeg and its documentation for help

import argparse
import datetime
import os
import re
import shutil
import signal
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from isaacsim import SimulationApp


parser = argparse.ArgumentParser("Pose Generation data generator (video clips)")
def get_dynamic_object_bounds_prim_path(obj) -> str:
    if hasattr(obj, "mesh_prim_path"):
        return obj.mesh_prim_path
    if hasattr(obj, "mesh_path"):
        return obj.mesh_path
    if hasattr(obj, "prim_path"):

        return obj.prim_path
    if hasattr(obj, "prims") and obj.prims:
        try:
            return str(obj.prims[0].GetPath())
        except Exception:
            pass
    raise RuntimeError("Could not determine prim path for DynamicObject bounds")
parser.add_argument("--fps", type=int, default=30, help="Frames per second for the output videos.")
parser.add_argument("--clip_seconds", type=float, default=3, help="Seconds per clip.")
parser.add_argument("--num_clips", type=int, default=150, help="Number of clips to generate.")
parser.add_argument(
    "--randomize_pose_per_frame",
    action="store_true",
    help="If set, randomizes pose every frame (jittery). Default is randomize once per clip.", # DO NOT USE THIS FLAG
)

# some original argument flags are still used 
parser.add_argument("--num_mesh", type=int, default=30, help="(legacy) ignored for video sizing unless --use_legacy_counts")
parser.add_argument("--num_dome", type=int, default=30, help="(legacy) ignored for video sizing unless --use_legacy_counts")
parser.add_argument(
    "--use_legacy_counts",
    action="store_true",
    help="Use num_mesh+num_dome as total frames (original behavior). If set, videos may be partial.",
)

parser.add_argument(
    "--dome_interval",
    type=int,
    default=1,
    help="Number of frames to capture before switching DOME background.",
)
parser.add_argument("--output_folder", "-o", type=str, default="output", help="Output directory.")
parser.add_argument("--use_s3", action="store_true", help="Saves output to s3 bucket. Only supported by DOPE writer.")
parser.add_argument("--bucket", type=str, default=None, help="Bucket name to store output in.")
parser.add_argument("--s3_region", type=str, default="us-east-1", help="s3 region.")
parser.add_argument("--endpoint", "--endpoint_url", type=str, default=None, help="s3 endpoint to write to.")
parser.add_argument(
    "--writer",
    type=str,
    default="dope",
    help="Which writer to use to output data. Choose between: [DOPE, CenterPose, YCBVideo]",
)
parser.add_argument("--debug", action="store_true", help="Write debug images for the writer.")
parser.add_argument(
    "--test",
    action="store_true",
    help="Generates data for testing. Hardcodes the pose of the object to compare output data with expected data.",
)
parser.add_argument("--config", type=str, default="config/dope_config.yaml", help="Path to config file.")

args, unknown_args = parser.parse_known_args()

# Do not write to s3 if in test mode
if args.test:
    args.use_s3 = False

if args.use_s3 and (args.endpoint is None or args.bucket is None):
    raise Exception("To use s3, --endpoint and --bucket must be specified.")

CONFIG_FILES = {
    "dope": "config/dope_config.yaml",
    "ycbvideo": "config/ycb_config.yaml",
    "centerpose": "config/centerpose_config.yaml",
    "base_dope": "config/base_dope_config.yaml",
    "crowded_dope": "config/crowded_dope_config.yaml",
    "round_object_dope": "config/round_object_dope_config.yaml",
    "moving_objects_dope": "config/moving_objects_dope_config.yaml",
    "2_object_dope": "config/2_object_dope.yaml",
    "round_base_dope": "config/round_base_dope.yaml",
    "round_2_object_dope": "config/round_2_object_dope.yaml",
}
TEST_CONFIG_FILES = {
    "dope": "pose_tests/dope/test_dope_config.yaml",
    "ycbvideo": "pose_tests/ycbvideo/test_ycb_config.yaml",
}
cf_map = TEST_CONFIG_FILES if args.test else CONFIG_FILES
CONFIG_FILE = CONFIG_FILES[args.config]
CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG_FILE)

with open(CONFIG_FILE_PATH) as f:
    config_data = yaml.full_load(f)

OBJECTS_TO_GENERATE = config_data["OBJECTS_TO_GENERATE"]

kit = SimulationApp(launch_config=config_data["CONFIG"])

import math
import carb
import omni.replicator.core as rep
from isaacsim.core.api import World
from isaacsim.core.prims import XFormPrim
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.semantics import add_labels
from isaacsim.replicator.writers import PoseWriter, YCBVideoWriter
from isaacsim.storage.native import get_assets_root_path

# Since the simulation is mostly collision checking, a larger physics dt can be used to speed up the object movements
world = World(physics_dt=1.0 / 30.0)
world.reset()

from flying_distractors.collision_box import CollisionBox
from flying_distractors.dynamic_object import DynamicObject
from flying_distractors.dynamic_object_set import DynamicObjectSet
from flying_distractors.dynamic_shape_set import DynamicShapeSet
from flying_distractors.flying_distractors import FlyingDistractors
from isaacsim.core.utils.random import get_random_world_pose_in_view
from isaacsim.core.utils.transformations import get_world_pose_from_relative
from pose_tests.test_utils import clean_output_dir, run_pose_generation_test



# If auto-detection fails, set these:
RGB_DIR_OVERRIDE = None  # e.g. "output/rgb" or "output/rgb_annot"
PATTERN_OVERRIDE = None  # e.g. "rgb_%06d.png" or "%06d.png"
import omni.usd
from pxr import Usd, UsdGeom
import numpy as np

def compute_world_radius(mesh_prim_path):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(mesh_prim_path)
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    world_bound = bbox_cache.ComputeWorldBound(prim)
    r = world_bound.GetRange()
    size = r.GetSize()  # (x,y,z)
    # radius = half of diagonal
    return 0.5 * float(np.linalg.norm(np.array(size)))

def _ensure_ffmpeg_available():
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except Exception as e:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install ffmpeg and ensure it's available as `ffmpeg`."
        ) from e

def _find_rgb_frames_dir_and_pattern(output_dir):
    if RGB_DIR_OVERRIDE is not None and PATTERN_OVERRIDE is not None:
        return Path(RGB_DIR_OVERRIDE), PATTERN_OVERRIDE, 0, 6

    # Find candidate pngs
    pngs = list(output_dir.rglob("*.png"))
    if not pngs:
        raise RuntimeError(f"No PNG frames found under output_dir={output_dir}")

    # Heuristic: choose directory with the MOST pngs (often the rgb frames folder)
    dir_counts = {}
    for p in pngs:
        dir_counts[p.parent] = dir_counts.get(p.parent, 0) + 1
    rgb_dir = max(dir_counts.items(), key=lambda kv: kv[1])[0]

    # Infer pattern from most common prefix + numeric index
    frames = sorted(rgb_dir.glob("*.png"))
    # Look for something like: prefix + digits + .png
    rx = re.compile(r"^(?P<prefix>.*?)(?P<idx>\d+)\.png$", re.IGNORECASE)

    matches = []
    for f in frames[:200]:  # sample
        m = rx.match(f.name)
        if m:
            matches.append((m.group("prefix"), m.group("idx")))

    if not matches:
        # fallback to pure digits filenames like 000001.png
        rx2 = re.compile(r"^(?P<idx>\d+)\.png$", re.IGNORECASE)
        for f in frames[:200]:
            m = rx2.match(f.name)
            if m:
                matches.append(("", m.group("idx")))
        if not matches:
            raise RuntimeError(
                f"Could not infer filename pattern in {rgb_dir}. "
                f"Set RGB_DIR_OVERRIDE and PATTERN_OVERRIDE manually."
            )

    # Take the most common prefix and digits length
    prefixes = [p for p, _ in matches]
    prefix = max(set(prefixes), key=prefixes.count)
    idx_strs = [idx for p, idx in matches if p == prefix]
    digits = max(set(map(len, idx_strs)), key=list(map(len, idx_strs)).count)

    # Infer first index (some writers start at 0, some at 1)
    # Use the smallest index present.
    indices = []
    for f in frames:
        m = rx.match(f.name)
        if m and m.group("prefix") == prefix:
            indices.append(int(m.group("idx")))
        else:
            m2 = re.match(r"^(?P<idx>\d+)\.png$", f.name)
            if prefix == "" and m2:
                indices.append(int(m2.group("idx")))
    first_index = min(indices) if indices else 0

    pattern = f"{prefix}%0{digits}d.png"
    return rgb_dir, pattern, first_index, digits

def encode_clips_ffmpeg(output_dir, frames_per_clip, fps, expected_total_frames):
    _ensure_ffmpeg_available()

    rgb_dir, pattern, first_index, digits = _find_rgb_frames_dir_and_pattern(output_dir)
    print(f"[VIDEO] Detected RGB frames in: {rgb_dir}")
    print(f"[VIDEO] Detected pattern: {pattern} (first_index={first_index}, digits={digits})")

    frames = sorted(rgb_dir.glob("*.png"))
    if len(frames) < expected_total_frames:
        print(
            f"[VIDEO] Warning: found only {len(frames)} PNGs but expected {expected_total_frames}. "
            f"Will encode as many full clips as possible."
        )

    num_full_clips = min(len(frames), expected_total_frames) // frames_per_clip
    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    tmp_root = output_dir / "_tmp_video_encode"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    # Build a lookup from inferred index -> path if possible, else fallback to sorted order
    idx_rx = re.compile(r"^(?P<prefix>.*?)(?P<idx>\d+)\.png$", re.IGNORECASE)
    index_to_path = {}
    for f in frames:
        m = idx_rx.match(f.name)
        if m:
            index_to_path[int(m.group("idx"))] = f

    use_index_mapping = len(index_to_path) >= frames_per_clip

    for clip_idx in range(num_full_clips):
        clip_tmp = tmp_root / f"clip_{clip_idx:05d}"
        clip_tmp.mkdir(parents=True, exist_ok=True)

        # Determine which frame files belong to this clip
        if use_index_mapping:
            # Expected generated indices in this clip:
            start_idx = first_index + clip_idx * frames_per_clip
            clip_paths = []
            for i in range(frames_per_clip):
                p = index_to_path.get(start_idx + i)
                if p is None:
                    # fallback: use sorted slice if missing
                    clip_paths = frames[clip_idx * frames_per_clip : (clip_idx + 1) * frames_per_clip]
                    break
                clip_paths.append(p)
        else:
            clip_paths = frames[clip_idx * frames_per_clip : (clip_idx + 1) * frames_per_clip]

        # Symlink (or copy) into sequential naming for ffmpeg input
        for i, src in enumerate(clip_paths):
            dst = clip_tmp / f"{i:06d}.png"
            try:
                dst.symlink_to(src)
            except Exception:
                shutil.copy2(src, dst)

        out_mp4 = videos_dir / f"clip_{clip_idx:05d}.mp4"
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", str(clip_tmp / "%06d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)
        print(f"[VIDEO] Wrote: {out_mp4}")

    print(f"[VIDEO] Done. Encoded {num_full_clips} clips to: {videos_dir}")
    # Cleanup temp
    shutil.rmtree(tmp_root, ignore_errors=True)


class RandomScenario(torch.utils.data.IterableDataset):
    def __init__(
        self,
        num_mesh,
        num_dome,
        dome_interval,
        output_folder,
        use_s3=False,
        endpoint="",
        s3_region="us-east-1",
        writer="dope",
        bucket="",
        test=False,
        debug=False,
        
        #video mode default params
        fps=30,
        clip_seconds=5,
        num_clips=100,
        randomize_pose_per_frame=False,
        use_legacy_counts=False,
    ):
        self.test = test
        self.writer_format = writer.lower()
        self.debug = debug

        self.fps = int(fps)
        self.clip_seconds = clip_seconds
        self.frames_per_clip = int(self.fps * self.clip_seconds)
        print("\n\n\n\n\n\n", self.frames_per_clip, "\n\n\n\n\n\n")
        self.num_clips = int(num_clips)
        self.randomize_pose_per_frame = bool(randomize_pose_per_frame)
        self.use_legacy_counts = bool(use_legacy_counts)

        if writer == "ycbvideo":
            self.writer_helper = YCBVideoWriter
        elif writer == "dope" or writer == "centerpose":
            self.writer_helper = PoseWriter
        else:
            raise Exception("Invalid writer specified. Choose between [DOPE, CenterPose, YCBVideo].")

        self.result = True
        assets_root_path = get_assets_root_path()
        if assets_root_path is None:
            carb.log_error("Could not find Isaac Sim assets folder")
            self.result = False
            return
        else:
            print(f"[SDG] Using Isaac Sim assets from: {assets_root_path}")
        self.dome_texture_path = assets_root_path + config_data["DOME_TEXTURE_PATH"]
        self.distractor_asset_path = assets_root_path + config_data["DISTRACTOR_ASSET_PATH"]
        self.train_asset_path = assets_root_path + config_data["TRAIN_ASSET_PATH"]

        self.train_parts = []
        self.train_part_mesh_path_to_prim_path_map = {}
        self.mesh_distractors = FlyingDistractors()
        self.dome_distractors = FlyingDistractors()
        self.current_distractors = None

        self.num_mesh = max(0, num_mesh) if not self.test else 5
        self.num_dome = max(0, num_dome) if not self.test else 0
        legacy_train_size = self.num_mesh + self.num_dome

        video_train_size = (self.num_clips * self.frames_per_clip)

        if self.use_legacy_counts:
            self.train_size = legacy_train_size
        else:
            self.train_size = video_train_size

            self.num_mesh = self.train_size
            self.num_dome = 0

        self.dome_interval = dome_interval

        self._output_folder = output_folder if use_s3 else os.path.join(os.getcwd(), output_folder)
        self.use_s3 = use_s3
        self.endpoint = endpoint
        self.s3_region = s3_region
        self.bucket = bucket

        self._setup_world()

        self.cur_idx = 0
        self.exiting = False
        self.last_frame_reached = False

        # Clean up output folder ahead of test
        if not self.use_s3 and self.test:
            clean_output_dir(self._output_folder)

        # Disable capture on play and async rendering
        self._carb_settings = carb.settings.get_settings()
        self._carb_settings.set("/omni/replicator/captureOnPlay", False)
        self._carb_settings.set("/app/asyncRendering", False)
        self._carb_settings.set("/omni/replicator/asyncRendering", False)

        signal.signal(signal.SIGINT, self._handle_exit)
    def place_train_parts_no_overlap(self, max_tries=200, margin=1.10):
        camera_prim = world.stage.GetPrimAtPath(self.camera_path)
        rig_prim = world.stage.GetPrimAtPath(self.rig.prim_paths[0])

        placed = []  # list of (center_xyz, radius)

        for part in self.train_parts:
            # cache radius once
            if not hasattr(part, "_world_radius"):
                prim_path = get_dynamic_object_bounds_prim_path(part)
                part._world_radius = compute_world_radius(prim_path)

            ok = False
            for _ in range(max_tries):
                translation, orientation = get_random_world_pose_in_view(
                    camera_prim,
                    config_data["MIN_DISTANCE"],
                    config_data["MAX_DISTANCE"],
                    self.fov_x,
                    self.fov_y,
                    config_data["FRACTION_TO_SCREEN_EDGE"],
                    rig_prim,
                    np.array(config_data["MIN_ROTATION_RANGE"]),
                    np.array(config_data["MAX_ROTATION_RANGE"]),
                )

                # sphere-sphere separation check vs already-placed objects
                r_new = part._world_radius
                good = True
                for (c_old, r_old) in placed:
                    if np.linalg.norm(translation - c_old) < margin * (r_new + r_old):
                        good = False
                        break

                if good:
                    part.set_world_poses(np.array([translation]), np.array([orientation]))
                    placed.append((translation, r_new))
                    ok = True
                    break

            if not ok:
                # last resort: still place it (or you can skip this frame)
                part.set_world_poses(np.array([translation]), np.array([orientation]))
    def _handle_exit(self, *args, **kwargs):
        print("[SDG] Exiting dataset generation..")
        self.exiting = True
    def _setup_basic_light_rig(self):
        # Key light
        rep.create.light(
            light_type="Distant",
            intensity=1000,
            rotation=(35, -45, 0),
        )
        # Fill light
        rep.create.light(
            light_type="Distant",
            intensity=400,
            rotation=(15, 45, 0),
        )
        # Rim/back light
        rep.create.light(
            light_type="Distant",
            intensity=300,
            rotation=(75, 180, 0),
        )
    def _setup_world(self):
        """Populate scene with assets and prepare for synthetic data generation."""
        self._setup_camera()
        self._setup_basic_light_rig()
        rep.settings.set_render_rtx_realtime()

        # Allow flying distractors to float
        world.get_physics_context().set_gravity(0.0)

        collision_box = self._setup_collision_box()
        world.scene.add(collision_box)

        # self._setup_distractors(collision_box)
        self._setup_train_objects()
        self._setup_randomizers()

        # Update the app a few times to make sure the materials are fully loaded and world scene objects are registered
        for _ in range(5):
            kit.app.update()

        # Setup writer
        if self.writer_helper == PoseWriter:
            self.writer = rep.WriterRegistry.get("PoseWriter")
            self.writer.initialize(
                output_dir=self._output_folder,
                write_debug_images=self.debug,
                format=self.writer_format,
                skip_empty_frames=False,
                use_s3=self.use_s3,
                s3_bucket=self.bucket,
                s3_endpoint_url=self.endpoint,
                s3_region=self.s3_region,
            )
        else:
            self.writer_helper.register_pose_annotator(config_data=config_data)
            self.writer = self.writer_helper.setup_writer(
                config_data=config_data,
                writer_config={
                    "output_folder": self._output_folder,
                    "train_size": self.train_size,
                },
            )
        self.writer.attach([self.render_product])

        self.dome_distractors.set_visible(False)
        rep.orchestrator.preview()

    def _setup_camera(self):
        focal_length_mm = (config_data["F_X"] + config_data["F_Y"]) * config_data["pixel_size"] / 2
        horiztonal_aperture_mm = config_data["pixel_size"] * config_data["WIDTH"]

        print(
            f"[SDG] Creating camera with focal length: {round(focal_length_mm, 2)}mm, horizontal aperture: {round(horiztonal_aperture_mm, 2)}mm"
        )

        self.camera = rep.create.camera(
            position=(0, 0, 0),
            rotation=np.array(config_data["CAMERA_RIG_ROTATION"]),
            focal_length=focal_length_mm,
            horizontal_aperture=horiztonal_aperture_mm,
            clipping_range=(0.01, 10000),
        )

        self.render_product = rep.create.render_product(self.camera, (config_data["WIDTH"], config_data["HEIGHT"]))

        camera_rig_path = str(rep.utils.get_node_targets(self.camera.node, "inputs:primsIn")[0])
        self.camera_path = camera_rig_path + "/Camera"

        with rep.get.prims(prim_types=["Camera"]):
            rep.modify.pose(
                rotation=rep.distribution.uniform(
                    np.array(config_data["CAMERA_ROTATION"]), np.array(config_data["CAMERA_ROTATION"])
                )
            )

        self.rig = XFormPrim(camera_rig_path)
    
    def _setup_collision_box(self):
        self.fov_x = 2 * math.atan(config_data["WIDTH"] / (2 * config_data["F_X"]))
        self.fov_y = 2 * math.atan(config_data["HEIGHT"] / (2 * config_data["F_Y"]))
        theta_x = self.fov_x / 2.0
        theta_y = self.fov_y / 2.0

        collision_box_width = max(2 * config_data["MAX_DISTANCE"] * math.tan(theta_x), 1.3)
        collision_box_height = max(2 * config_data["MAX_DISTANCE"] * math.tan(theta_y), 1.3)
        collision_box_depth = max(config_data["MAX_DISTANCE"] - config_data["MIN_DISTANCE"], 0.1)

        collision_box_path = "/World/collision_box"
        collision_box_name = "collision_box"

        collision_box_translation_from_camera = np.array(
            [0, 0, (config_data["MIN_DISTANCE"] + config_data["MAX_DISTANCE"]) / 2.0]
        )
        collision_box_rotation_from_camera = np.array([0, 0, 0])
        collision_box_orientation_from_camera = euler_angles_to_quat(collision_box_rotation_from_camera, degrees=True)

        camera_prim = world.stage.GetPrimAtPath(self.camera_path)
        collision_box_center, collision_box_orientation = get_world_pose_from_relative(
            camera_prim, collision_box_translation_from_camera, collision_box_orientation_from_camera
        )

        return CollisionBox(
            collision_box_path,
            collision_box_name,
            position=collision_box_center,
            orientation=collision_box_orientation,
            width=collision_box_width,
            height=collision_box_height,
            depth=collision_box_depth,
        )

    # def _setup_distractors(self, collision_box):
    #     train_objects = [object["part_name"] for object in OBJECTS_TO_GENERATE]
    #     distractor_mesh_filenames = [
    #         file_name for file_name in config_data["MESH_FILENAMES"] if file_name not in train_objects
    #     ]

    #     usd_path_list = [
    #         f"{self.distractor_asset_path}{usd_filename_prefix}.usd"
    #         for usd_filename_prefix in distractor_mesh_filenames
    #     ]
    #     mesh_list = [f"_{usd_filename_prefix[1:]}" for usd_filename_prefix in distractor_mesh_filenames]

    #     if self.num_mesh > 0:
    #         mesh_shape_set = DynamicShapeSet(
    #             "/World/mesh_shape_set",
    #             "mesh_shape_set",
    #             "mesh_shape",
    #             "mesh_shape",
    #             config_data["NUM_MESH_SHAPES"],
    #             collision_box,
    #             scale=np.array(config_data["SHAPE_SCALE"]),
    #             mass=config_data["SHAPE_MASS"],
    #             fraction_glass=config_data["MESH_FRACTION_GLASS"],
    #         )
    #         self.mesh_distractors.add(mesh_shape_set)

    #         mesh_object_set = DynamicObjectSet(
    #             "/World/mesh_object_set",
    #             "mesh_object_set",
    #             usd_path_list,
    #             mesh_list,
    #             "mesh_object",
    #             "mesh_object",
    #             config_data["NUM_MESH_OBJECTS"],
    #             collision_box,
    #             scale=np.array(config_data["OBJECT_SCALE"]),
    #             mass=config_data["OBJECT_MASS"],
    #             fraction_glass=config_data["MESH_FRACTION_GLASS"],
    #         )
    #         self.mesh_distractors.add(mesh_object_set)
    #         self.current_distractors = self.mesh_distractors

    #     if self.num_dome > 0:
    #         dome_shape_set = DynamicShapeSet(
    #             "/World/dome_shape_set",
    #             "dome_shape_set",
    #             "dome_shape",
    #             "dome_shape",
    #             config_data["NUM_DOME_SHAPES"],
    #             collision_box,
    #             scale=np.array(config_data["SHAPE_SCALE"]),
    #             mass=config_data["SHAPE_MASS"],
    #             fraction_glass=config_data["DOME_FRACTION_GLASS"],
    #         )
    #         self.dome_distractors.add(dome_shape_set)

    #         dome_object_set = DynamicObjectSet(
    #             "/World/dome_object_set",
    #             "dome_object_set",
    #             usd_path_list,
    #             mesh_list,
    #             "dome_object",
    #             "dome_object",
    #             config_data["NUM_DOME_OBJECTS"],
    #             collision_box,
    #             scale=np.array(config_data["OBJECT_SCALE"]),
    #             mass=config_data["OBJECT_MASS"],
    #             fraction_glass=config_data["DOME_FRACTION_GLASS"],
    #         )
    #         self.dome_distractors.add(dome_object_set)
    def _setup_distractors(self, collision_box):
        self.current_distractors = None
        return

    def _setup_train_objects(self):
        train_part_idx = 0
        for object in OBJECTS_TO_GENERATE:
            for prim_idx in range(object["num"]):
                part_name = object["part_name"]
                ref_path = self.train_asset_path + part_name + ".usd"
                prim_type = object["prim_type"]

                if self.writer_helper == YCBVideoWriter and prim_type not in config_data["CLASS_NAME_TO_INDEX"]:
                    raise Exception(f"Train object {prim_type} is not in CLASS_NAME_TO_INDEX in config.yaml.")

                path = "/World/" + prim_type + f"_{prim_idx}"
                mesh_path = path + "/" + prim_type
                name = f"train_part_{train_part_idx}"

                self.train_part_mesh_path_to_prim_path_map[mesh_path] = path

                train_part = DynamicObject(
                    usd_path=ref_path,
                    prim_path=path,
                    mesh_path=mesh_path,
                    name=name,
                    position=np.array([0.0, 0.0, 0.0]),
                    scale=config_data["TRAIN_PART_SCALE"],
                    mass=1.0,
                )

                train_part.prims[0].GetAttribute("physics:rigidBodyEnabled").Set(True)
                self.train_parts.append(train_part)

                mesh_prim = world.stage.GetPrimAtPath(mesh_path)
                add_labels(mesh_prim, labels=[prim_type], instance_name="class")

                train_part_idx += 1

                if prim_idx == 0 and self.writer_helper == YCBVideoWriter:
                    coord_prim = world.stage.GetPrimAtPath(path)
                    self.writer_helper.save_mesh_vertices(mesh_prim, coord_prim, prim_type, self._output_folder)

    def _setup_randomizers(self):
        def randomize_sphere_lights():
            lights = rep.create.light(
                light_type="Sphere",
                color=rep.distribution.uniform((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
                intensity=rep.distribution.uniform(100000, 2000000),
                position=rep.distribution.uniform((-250, -250, -250), (250, 250, 100)),
                scale=rep.distribution.uniform(1, 20),
                count=config_data["NUM_LIGHTS"],
            )
            return lights.node

        def randomize_colors(prim_path_regex):
            prims = rep.get.prims(path_pattern=prim_path_regex)
            mats = rep.create.material_omnipbr(
                metallic=rep.distribution.uniform(0.0, 1.0),
                roughness=rep.distribution.uniform(0.0, 1.0),
                diffuse=rep.distribution.uniform((0, 0, 0), (1, 1, 1)),
                count=100,
            )
            with prims:
                rep.randomizer.materials(mats)
            return prims.node

        rep.randomizer.register(randomize_sphere_lights, override=True)
        rep.randomizer.register(randomize_colors, override=True)

        with rep.trigger.on_frame(interval = self.frames_per_clip):
            rep.randomizer.randomize_sphere_lights()
            rep.randomizer.randomize_colors("(?=.*shape)(?=.*nonglass).*")

    def _setup_dome_randomizers(self):
        def randomize_domelight(texture_paths):
            lights = rep.create.light(
                light_type="Dome",
                rotation=rep.distribution.uniform((0, 0, 0), (360, 360, 360)),
                texture=rep.distribution.choice(texture_paths),
            )
            return lights.node

        rep.randomizer.register(randomize_domelight, override=True)

        dome_texture_paths = [
            self.dome_texture_path + dome_texture + ".hdr" for dome_texture in config_data["DOME_TEXTURES"]
        ]

        with rep.trigger.on_frame(interval=self.dome_interval):
            rep.randomizer.randomize_domelight(dome_texture_paths)

    def randomize_movement_in_view(self, prim):
        if not self.test:
            camera_prim = world.stage.GetPrimAtPath(self.camera_path)
            rig_prim = world.stage.GetPrimAtPath(self.rig.prim_paths[0])
            translation, orientation = get_random_world_pose_in_view(
                camera_prim,
                config_data["MIN_DISTANCE"],
                config_data["MAX_DISTANCE"],
                self.fov_x,
                self.fov_y,
                config_data["FRACTION_TO_SCREEN_EDGE"],
                rig_prim,
                np.array(config_data["MIN_ROTATION_RANGE"]),
                np.array(config_data["MAX_ROTATION_RANGE"]),
            )
        else:
            translation, orientation = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0])

        prim.set_world_poses(np.array([translation]), np.array([orientation]))

    def __iter__(self):
        return self

    def __next__(self):
        # world.get_physics_context().set_gravity(tuple(np.random.uniform(-0.05, 0.05, size=3).tolist()))
        # world.get_physics_context().set_gravity(1.0,0.1,0.1)
        
        if self.cur_idx == self.num_mesh and self.num_dome > 0:
            print(f"[SDG] Starting DOME dataset generation of {self.num_dome} frames..")
            self.mesh_distractors.set_visible(False)
            # self.dome_distractors.set_visible(True)
            # self.current_distractors = self.dome_distractors
            self._setup_dome_randomizers()
            rep.orchestrator.preview()

        # Randomize distractors each frame
        
        # self.current_distractors.randomize_asset_glass_color()

        if self.randomize_pose_per_frame:
            # jittery but matches original behavior
            for train_part in self.train_parts:
                self.randomize_movement_in_view(train_part)
        else:
            # randomize pose ONCE per clip, keep it stable within clip (still moving distractors)
            if self.frames_per_clip > 0:
                frame_in_clip = self.cur_idx % self.frames_per_clip
            else:
                frame_in_clip = 0

            if frame_in_clip == 0:
                self.camera_velocity = np.random.uniform(0.08, 0.1, size=3) * np.random.choice([-1, 1], size=3)
                self.place_train_parts_no_overlap()
                # for train_part in self.train_parts:
                #     self.randomize_movement_in_view(train_part)

        if frame_in_clip == 0:
            pass
            # self.current_distractors.apply_force_to_assets(config_data["FORCE_RANGE"])
        

        vel1 = np.zeros((1,6))
        vel1[0,:3] = self.camera_velocity

        if frame_in_clip == 0:
            for indx in range(len(self.train_parts)):
                if config_data["RANDOMIZE_MOVEMENT"]:
                    vel1 = np.zeros((1,6))
                    vel1[0,:3] = np.random.uniform(-0.2, 0.2, size=3)
                self.train_parts[indx].set_velocities(vel1)

        for _ in range(50):
            world.step(render=False)

        # cam_pos, cam_rot = self.rig.get_world_poses()
        # cam_pos += self.camera_velocity
        # self.se.set_world_poses(np.array(cam_pos), np.array(cam_rot))

        print(f"[SDG] Frame: {self.cur_idx}/{self.train_size - 1}")
        rep.orchestrator.step(rt_subframes=4)
        self.cur_idx += 1

        if self.cur_idx >= self.train_size:
            print(f"[SDG] Dataset of size {self.train_size} has been reached, generation loop will be stopped..")
            print(f"[SDG] Data outputted to: {self._output_folder}")
            self.last_frame_reached = True


dataset = RandomScenario(
    num_mesh=args.num_mesh,
    num_dome=args.num_dome,
    dome_interval=args.dome_interval,
    output_folder=args.output_folder,
    use_s3=args.use_s3,
    bucket=args.bucket,
    s3_region=args.s3_region,
    endpoint=args.endpoint,
    writer=args.writer.lower(),
    test=args.test,
    debug=args.debug,
    fps=args.fps,
    clip_seconds=args.clip_seconds,
    num_clips=args.num_clips,
    randomize_pose_per_frame=args.randomize_pose_per_frame,
    use_legacy_counts=args.use_legacy_counts,
)

if dataset.result:
    print("[SDG] Loading materials. Will generate data soon...")
    start_time = datetime.datetime.now()
    print("[SDG] Start timestamp:", start_time.strftime("%m/%d/%Y, %H:%M:%S"))

    if dataset.train_size > 0:
        if not args.use_legacy_counts:
            print(
                f"[SDG] Video mode: {dataset.num_clips} clips x {dataset.clip_seconds}s @ {dataset.fps}fps "
                f"= {dataset.train_size} frames"
            )
        print(f"[SDG] Starting dataset generation of {dataset.train_size} frames..")

        if dataset.num_mesh > 0 and args.use_legacy_counts:
            print(f"[SDG] Starting MESH dataset generation of {dataset.num_mesh} frames..")

        for _ in dataset:
            if dataset.last_frame_reached:
                print(f"[SDG] Stopping generation loop at index {dataset.cur_idx}..")
                break
            if dataset.exiting:
                break
    else:
        print(f"[SDG] Dataset size is 0, nothing to write..")

    print("[SDG] End timestamp:", datetime.datetime.now().strftime("%m/%d/%Y, %H:%M:%S"))
    print("[SDG] Total time taken:", str(datetime.datetime.now() - start_time).split(".")[0])

    if not args.use_s3 and not args.use_legacy_counts and not args.test:
        out_dir = Path(dataset._output_folder)
        expected_total_frames = dataset.train_size
        print("Encoding MP4 clips with ffmpeg")
        encode_clips_ffmpeg(
            output_dir=out_dir,
            frames_per_clip=dataset.frames_per_clip,
            fps=dataset.fps,
            expected_total_frames=expected_total_frames,
        )

if args.test:
    run_pose_generation_test(
        writer=args.writer,
        output_folder=dataset._output_folder,
        test_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_tests"),
    )

kit.close()
