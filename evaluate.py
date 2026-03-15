import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import training as ns
import models

#argmax is used for the ground truth heatmaps because they are generated using argmax
def extract_coords_argmax(heatmaps, original_H=512, original_W=512):
    B, C, H, W = heatmaps.shape
    flat = heatmaps.reshape(B, C, -1)
    idx = torch.argmax(flat, dim=-1)
    y = (idx // W).float() * (original_H / H)
    x = (idx %  W).float() * (original_W / W)
    return torch.stack([x, y], dim=-1)  # (B, C, 2)

#softmax is used for the predicted heatmaps because they are generated using a model, we want to use softmax to get the coordinates
#because it is more accurate than argmax
def extract_coords_softmax(heatmaps, original_H=512, original_W=512, temperature=50.0):
    B, C, H, W = heatmaps.shape
    device, dtype = heatmaps.device, heatmaps.dtype
    flat = heatmaps.reshape(B, C, -1)
    probs = F.softmax(flat * temperature, dim=-1)
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing='ij'
    )
    flat_x = grid_x.reshape(-1)
    flat_y = grid_y.reshape(-1)
    expected_x = torch.sum(probs * flat_x, dim=-1) * (original_W / float(W))
    expected_y = torch.sum(probs * flat_y, dim=-1) * (original_H / float(H))
    return torch.stack([expected_x, expected_y], dim=-1)  # (B, C, 2)


#Change these to whatever the test base directory is called and whatever scenario names are
#Bool value is for whether the dataset is one frame or not
EVAL_ROOT = "experiment_evaluate_dataset"
SCENARIOS = [
    ("0_base_dope",      False),
    ("1_2_object_dope",  False),
    ("2_round_base_dope", False),
]
#loads the evaluation dataset using the V2E Dataset class from the training file
def load_eval_dataset(scenario_name, one_frame=False):
    path = os.path.join(EVAL_ROOT, scenario_name)
    return ns.make_dataset(path, one_frame=one_frame, eval_dataset=True)

#loads the model using the DopeNetwork class from the training file
def load_model(pth_path, model_type, device):
    model = models.DopeNetwork(backbone=model_type)
    state = torch.load(pth_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    model.backbone.eval()
    return model

#visualize and save the ground truth and predicted points as an image
def visualize_and_save(x_sample, gt_xy, pred_xy, out_path, model_type):
    if model_type != "original":
        event_img = x_sample.sum(dim=0).sum(dim=0).numpy()
    else:
        event_img = x_sample[:2].mean(dim=0).numpy()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(event_img, cmap="gray")
    ax.scatter(gt_xy[:, 0],   gt_xy[:, 1],   c="lime", s=50,  marker="o", label="GT",   alpha=0.75, zorder=3)
    ax.scatter(pred_xy[:, 0], pred_xy[:, 1], c="red",  s=50,  marker="x", label="Pred", alpha=0.85, zorder=4)
    ax.set_title(f"{model_type} — GT (green) vs Pred (red)")
    ax.axis("off")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=80)
    plt.close(fig)

#evaluates the model passed into it on the dataset
def evaluate_model(model, dataset, model_type, vis_dir, device, batch_size=32, save_vis=True):
    os.makedirs(vis_dir, exist_ok=True)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
    )

    all_errors = []
    example_idx = 0

    with torch.no_grad():
        for x, gt_batch in loader:
            x = x.to(device, non_blocking=True)
            gt_batch = gt_batch.to(device, non_blocking=True)

            pred_list = model(x)
            pred_heatmap = pred_list[-1]

            if gt_batch.ndim == 3:
                gt_xy = gt_batch
                pred_xy = extract_coords_softmax(pred_heatmap)
            else:
                gt_heatmaps_scaled = gt_batch * 100.0
                gt_xy = extract_coords_softmax(gt_heatmaps_scaled)
                pred_xy = extract_coords_softmax(pred_heatmap)

            err = torch.norm(pred_xy - gt_xy, dim=-1)
            err_per_example = err.mean(dim=-1)
            all_errors.extend(err_per_example.cpu().tolist())

            if save_vis:
                B = x.shape[0]
                for b in range(B):
                    gt_np = gt_xy[b].cpu().numpy()
                    pred_np = pred_xy[b].cpu().numpy()
                    x_cpu = x[b].cpu()
                    out_path = os.path.join(vis_dir, f"example_{example_idx:05d}.png")
                    visualize_and_save(x_cpu, gt_np, pred_np, out_path, model_type)
                    example_idx += 1

    mean_err = float(np.mean(all_errors))
    return mean_err, all_errors

#finds all the models in the run directory
def find_models(run_dir):
    found = []
    for root, dirs, files in os.walk(run_dir):
        for f in files:
            if f.endswith("_model.pth"):
                model_type = f.replace("_model.pth", "")
                rel = os.path.relpath(root, run_dir)
                parts = rel.replace("\\", "/").split("/")
                scenario = None
                for p in parts:
                    for sc, _ in SCENARIOS:
                        if sc in p:
                            scenario = sc
                            break
                    if scenario:
                        break
                if scenario is None:
                    for sc, _ in SCENARIOS:
                        if sc in run_dir:
                            scenario = sc
                            break
                if scenario is None:
                    print(f"skipping {os.path.join(root, f)}, could not determine scenario")
                    continue
                found.append((scenario, model_type, os.path.join(root, f)))
    return found


def main():
    args = sys.argv[1:]
    if not args:
        print("Usage: python evaluate.py <results_run_dir> [gpu_id] [--no-vis]")
        sys.exit(1)

    save_vis = "--no-vis" not in args
    args = [a for a in args if a != "--no-vis"]

    run_dir = args[0]
    gpu_id  = int(args[1]) if len(args) > 1 else 0
    device  = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}  |  save_vis={save_vis}")

    out_root = os.path.join("eval_results", os.path.basename(run_dir.rstrip("/\\")))
    os.makedirs(out_root, exist_ok=True)

    print("loading evaluation datasets")
    eval_datasets = {}
    for scenario_name, _ in SCENARIOS:
        path = os.path.join(EVAL_ROOT, scenario_name)
        if not os.path.isdir(path):
            print(f"skipping {scenario_name}, eval dir not found: {path}")
            continue
        eval_datasets[scenario_name] = {
            "event": ns.make_dataset(path, one_frame=False, eval_dataset=True),
            "original": ns.make_dataset(path, one_frame=True, eval_dataset=True),
        }
        print(f"loaded {scenario_name} ({len(eval_datasets[scenario_name]['event'])} examples)")

    models_found = find_models(run_dir)
    if not models_found:
        print(f"no *_model.pth files found under {run_dir}")
        sys.exit(1)

    print(f"found {len(models_found)} models")
    for sc, mt, p in models_found:
        print(f"  scenario={sc}  type={mt}  path={p}")

    summary = {}
    for scenario_name, model_type, pth_path in sorted(models_found):
        if scenario_name not in eval_datasets:
            print(f"no eval data for scenario '{scenario_name}', skipping")
            continue

        ds_key = "original" if model_type == "original" else "event"
        dataset = eval_datasets[scenario_name][ds_key]

        print(f"evaluating scenario={scenario_name} model={model_type}")
        print(f"  weights: {pth_path}")
        print(f"  dataset: {ds_key} ({len(dataset)} examples)")

        model = load_model(pth_path, model_type, device)
        vis_dir = os.path.join(out_root, scenario_name, model_type)
        mean_err, all_errors = evaluate_model(
            model, dataset, model_type, vis_dir, device, save_vis=save_vis
        )
        del model
        torch.cuda.empty_cache()

        key = f"{scenario_name}/{model_type}"
        summary[key] = {
            "mean_pixel_error": mean_err,
            "median_pixel_error": float(np.median(all_errors)),
            "n_examples": len(all_errors),
            "all_errors": all_errors,
            "pth": pth_path,
        }
        print(f"  mean pixel error: {mean_err:.2f} px  ({len(all_errors)} examples)")

    summary_path = os.path.join(out_root, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)
        
    print("done evaluating")
    for key, v in sorted(summary.items()):
        print(f"{key}: {v['mean_pixel_error']:.2f}")


if __name__ == "__main__":
    main()