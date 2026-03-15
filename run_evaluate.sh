#!/bin/bash
GPU=${1:-0}
NO_VIS=${2:-""}   # pass "--no-vis" as second arg to skip saving an image for each example

EVAL_DIRS=()

for d in \
    "results/20260311_193837_0_base_dope" \
    "results/20260311_193853_1_2_object_dope" \
    "results/20260311_193910_2_round_base_dope"
do

    echo "Evaluating model $d using GPU $GPU \n"
    python evaluate.py "$d" "$GPU" $NO_VIS
    EVAL_DIRS+=("eval_results/$(basename "$d")")
done

echo "Generating comparison plots \n"
python plot_results.py "${EVAL_DIRS[@]}"
