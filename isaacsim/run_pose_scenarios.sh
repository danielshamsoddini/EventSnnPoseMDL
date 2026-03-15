#!/bin/bash

set -e

# Create timestamped experiment folder
timestamp=$(date +"%Y%m%d_%H%M%S")
exp_dir="experiment_$timestamp"
mkdir -p "$exp_dir"

configs=(
    "base_dope"
    "2_object_dope"
    "round_base_dope"
    # "crowded_dope"
    # "round_object_dope"
    # "moving_objects_dope"
)

for i in "${!configs[@]}"
do
    config_name=${configs[$i]}

    echo "Running scenario index $i : $config_name"

    time ./python.sh standalone_examples/replicator/pose_generation/event_pose_generation.py \
        --config "$config_name" \
        --num_clips 5000\ # 10000 for full train + validate 5000 for the test zero shot
        --clip_seconds 0.2

    if [ -d "output" ]; then
        mv output "$exp_dir/${i}_${config_name}"
        echo "Moved output -> $exp_dir/${i}_${config_name}"
    else
        echo "Warning: output folder not found"
    fi

    echo "----------------------------------"
done

echo "This script output is stored in: $exp_dir"
