import os
import sys
import time
import json
import copy
import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import snntorch as snn
from snntorch import surrogate
from snntorch import utils
import models
from evaluate import extract_coords_argmax
from evaluate import extract_coords_softmax

#Credit to the DOPE paper for this function, I just modified it to work with my code
#This function creates a belief map for each point in the cuboid, which is just a 2D gaussian centered at each point
def CreateBeliefMap(size, pointsBelief, nbpoints, sigma=2, save=False):
    # Create the belief maps in the points
    beliefsImg = []
    for numb_point in range(nbpoints):
        array = np.zeros([size, size])
        out = np.zeros([size, size])

        for point in pointsBelief:
            p = [point[numb_point][1], point[numb_point][0]]
            w = int(sigma * 2)
            if p[0] - w >= 0 and p[0] + w < size and p[1] - w >= 0 and p[1] + w < size:
                for i in range(int(p[0]) - w, int(p[0]) + w + 1):
                    for j in range(int(p[1]) - w, int(p[1]) + w + 1):

                        # if there is already a point there.
                        array[i, j] = max(
                            np.exp(
                                -(
                                    ((i - p[0]) ** 2 + (j - p[1]) ** 2)
                                    / (2 * (sigma**2))
                                )
                            ),
                            array[i, j],
                        )

        beliefsImg.append(array.copy())

        if save:
            stack = np.stack([array, array, array], axis=0).transpose(2, 1, 0)
            imgBelief = Image.fromarray((stack * 255).astype("uint8"))
            imgBelief.save("debug/{}.png".format(numb_point))
    
    # print(beliefsImg[0].shape)
    # print(len(beliefsImg))
    return beliefsImg
    

#This is the dataset class I use to store the data for pytorch dataloaders
class V2EDataset(Dataset):
    def __init__(self, example_events, example_cuboids, T=4, H=512, W=512, out_H=512, out_W=512, dir=None, original=False, true_gt=False):
        self.example_events = example_events   # list: len=N, each is list length T of (2,H,W) np arrays
        self.example_cuboids = example_cuboids # list: len=N, each is list length T of (9,2) np arrays (or at least one)
        self.T = T
        self.H, self.W = H, W
        self.out_H, self.out_W = out_H, out_W
        self.dir = dir
        self.original = original
        self.true_gt = true_gt  # if True, return raw (9,2) cuboid coords, not heatmaps
    def __len__(self):
        return len(self.example_events)

    def __getitem__(self, idx):
        # events: list length T, each (2,H,W)
        ev_list = self.example_events[idx]

        #convert to a single image if original is true
        if self.original:
            x = torch.tensor(np.stack(ev_list, axis=0), dtype=torch.float32)
            x = x.sum(dim=0)
            x = torch.cat([x, torch.zeros_like(x[:1])], dim=0)
        else:
            # Convert to tensor [T,2,H,W]
            x = torch.tensor(np.stack(ev_list, axis=0), dtype=torch.float32)
        
        # cuboid: choose frame to predict object pose, I used the last frame
        belief_gt = self.example_cuboids[idx][-1]

        # ensure float32
        belief_gt = belief_gt.float()

        if self.true_gt:
            # Return raw pixel coords (9,2) in 512x512 space, no heatmap
            return x, belief_gt
        else:
            #make and return the beliefmaps
            belief_gt = CreateBeliefMap(64, [belief_gt.numpy() / 8.0], 9)
            belief_gt = torch.tensor(np.array(belief_gt), dtype=torch.float32)
            return x, belief_gt


#This function loads data from its directory, already processed by dataset_prep.py
#It then loads it into a V2EDataset object, which is then used to train the model
def make_dataset(directory, one_frame = False, eval_dataset = False):
  print("loading from", directory)
  #change these depending on make_dataset.sh or your code
  if eval_dataset:
    indxs = [[0,9000],[9000,18000],[18000,27000],[27000,30000]]
  else:
    indxs = [[0,9000],[9000,18000],
            [18000,27000],[27000,36000],[36000,45000],[45000,54000],[54000,60000]]

  example_events = []
  example_cuboids = []
  for a in indxs:
    mn,mx = a
    example_events.append(torch.load(f"{directory}/event_tensor_{mn}_{mx}.pt"))
    example_cuboids.append(torch.load(f"{directory}/cuboid_tensor_{mn}_{mx}.pt"))
  frames_per_example = 6
  print(example_events[0].shape)
  print(example_cuboids[0].shape)
  example_events = torch.cat(example_events, dim=0)
  example_cuboids = torch.cat(example_cuboids, dim=0)
  print(example_events.shape)
  print(example_cuboids.shape)
  #print the size of the data
#   print(example_events.nbytes)
#   print(example_cuboids.nbytes)
  return V2EDataset(example_events, example_cuboids, T=frames_per_example-2, H=512, W=512, out_H=512, out_W=512, dir=directory, original=one_frame, true_gt=eval_dataset)




#a helper class to implement early stopping
#stops training if the validation loss doesn't improve by min_delta for a certain number of epochs, patience
#and restores the best model
class EarlyStopping:
    def __init__(self, patience=32, min_delta=0.1):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.num_bad = 0
        self.best_state = None
        self.epochnum = 0

    def step(self, metric, model, epochnum):
        # returns True if should stop, False to keep going
        if metric <= self.best - self.min_delta:
            self.best = metric
            self.num_bad = 0
            self.best_state = copy.deepcopy(model.state_dict())
            self.epochnum = epochnum
            return False
        else:
            self.num_bad += 1
            return self.num_bad >= self.patience

    def restore_best(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


#The loss function I use, essentially just the mean squared error of all the heatmaps, intermediate supervision is used
#so we sum the loss over all the heatmaps from the second stages of DOPE, not just the final layer ones
def loss_fn(pred_heatmaps, gt_heatmaps):
    loss = 0.0
    for a in range(len(pred_heatmaps)):
        assert pred_heatmaps[a].shape == gt_heatmaps.shape
        loss += F.mse_loss(pred_heatmaps[a], gt_heatmaps)
    return loss


#The main training function
def make_and_train(big_ds, model_type="spiking", run_dir=None, gpu_id=0):
    #results directory for this run
    if run_dir is None:
        run_dir = os.path.join("results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    model_dir = os.path.join(run_dir, model_type)
    os.makedirs(model_dir, exist_ok=True)
    run_dir = model_dir
    print(f"Saving results to: {run_dir}")

    #split the data into training and validation sets
    n = len(big_ds)
    n_train = int(0.9 * n)
    n_test = n - n_train
    train_ds, test_ds = torch.utils.data.random_split(big_ds, [n_train, n_test])

    train_loader = DataLoader(
        train_ds,
        batch_size=64,
        shuffle=True,
        num_workers=32,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=64,
        shuffle=False,
        num_workers=32,
        pin_memory=True
    )
    #for servers with multiple GPUs, use this to select the GPU
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"

    #create and load the model to device
    model = models.DopeNetwork(backbone = model_type)
    model.to(device)
    print(model.backbone_type)

   
    # for name, param in model.named_parameters():
    #   if param.requires_grad:
    #       print(f"{name:60s} {tuple(param.shape)}")
    # exit()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {trainable_params:,}")
    backbone_trainable_params = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    print(f"Backbone trainable parameters: {backbone_trainable_params:,}")
    
    #optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
    num_epochs = 200
    train_loss_history = []
    test_loss_history = []
    early = EarlyStopping()

    H, W = 512, 512
    eps = 1e-6
    
    # main training+testing loop
    for epoch in range(num_epochs):
        time_start = time.time()

        # train loop
        model.train()
        model.backbone.train()

        total_train_loss = 0.0
        total_train_pxerr = 0.0
        total_train_avg_dist = 0.0
        total_test_avg_dist = 0.0

        for step, (x, gt_heatmaps) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            gt_heatmaps = gt_heatmaps.to(device, non_blocking=True) # (B, 9, H/total stride, W/ total stride)


            optimizer.zero_grad(set_to_none=True)

            pred_heatmaps = model(x)#[-1] 

            #We do this for larger gradients, scaling the gt heatmaps by 100
            gt_heatmaps = gt_heatmaps * 100.0

            loss = loss_fn(pred_heatmaps, gt_heatmaps)

            loss.backward()
            #clip the gradients to prevent exploding gradients, VERY IMPORTANT FOR SNNs!!!!!!!
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()


            total_train_loss += loss.item()


        # test loop
        model.eval()
        model.backbone.eval()

        total_test_loss = 0.0
        total_test_pxerr = 0.0
        n_test_batches = 0

        #testing/validation loop
        with torch.no_grad():
            for x, gt_heatmaps in test_loader:
                x = x.to(device, non_blocking=True)
                gt_heatmaps = gt_heatmaps.to(device, non_blocking=True) # (B, 9, H/total stride, W/ total stride)

                pred_heatmaps = model(x)#[-1]
                gt_heatmaps = gt_heatmaps * 100.0
                # print(pred_heatmaps, gt_heatmaps)
                
                # exit()
                loss = loss_fn(pred_heatmaps, gt_heatmaps)
                
                total_test_loss += loss.item()
                
                n_test_batches += 1
            a = scheduler.get_last_lr()
            scheduler.step(total_test_loss)
            if scheduler.get_last_lr() != a:
                print("LR Halved!!!")

        train_epoch = total_train_loss / max(1, len(train_loader))
        test_epoch  = total_test_loss  / max(1, len(test_loader))

        train_dst = total_train_avg_dist / max(1, len(train_loader))
        test_dst  = total_test_avg_dist  / max(1, len(test_loader))

        train_pxerr = total_train_pxerr / max(1, len(train_loader))
        test_pxerr  = total_test_pxerr  / max(1, n_test_batches)

        print(f"Epoch {epoch+1}/{num_epochs}: train loss={train_epoch:.6f}, test loss={test_epoch:.6f}")
        # print(f"  train avg dist={train_dst:.2f}, test avg dist={test_dst:.2f}")
        # print(f"  train px err={train_pxerr:.2f}, test px err={test_pxerr:.2f}")
        print("time per epoch:", time.time() - time_start, "estimated time left:", ((time.time() - time_start) * (num_epochs - epoch - 1))/60.0, "minutes")

        train_loss_history.append(train_epoch)
        test_loss_history.append(test_epoch)

        if early.step(test_epoch, model, epoch+1):
          print(f"Early stopping triggered, the best test loss was: {early.best:.6f}")
          break
        print("Best epoch:" ,early.epochnum)

    print("model eval")
    early.restore_best(model)
    t_iter = iter(test_loader)
    #tests model on 4 random examples from the test set
    for a in range(4):
        batch = next(t_iter)
        # print(batch)
        # exit()
        x = batch[0].to(device)
        gt_data = batch[1].to(device)

        model.eval()
        model.backbone.eval()
        with torch.no_grad():
            pred_heatmaps = model(x)

        
        #calculate loss of this example BEFORE converting to pixel coords
        gt_data = gt_data * 100.0
        example_loss = loss_fn(pred_heatmaps, gt_data)
        

        pred_heatmaps = pred_heatmaps[-1]
        pred_xy_px = extract_coords_argmax(pred_heatmaps)
        gt_xy_px = extract_coords_argmax(gt_data)
        new_pred_xy_px = extract_coords_softmax(pred_heatmaps)

        def visualize_event_frame(x0):  # x0: [T,2,H,W]
            return x0.sum(dim=0).sum(dim=0)  # [H,W]

        if model_type != "original":
            event_img = visualize_event_frame(x[0].detach().cpu())
        else:
            img = x[0].detach().cpu()[:2].mean(dim=0)
            event_img = img

        plt.figure(figsize=(6,6))
        plt.title("Events + GT (green) + Pred (red) + Pred Softmax (yellow)")
        plt.imshow(event_img, cmap="gray")

        print(f"Loss of this example: {example_loss}")

        gt0 = gt_xy_px[0].detach().cpu().numpy()
        pr0 = pred_xy_px[0].detach().cpu().numpy() 
        new_pr0 = new_pred_xy_px[0].detach().cpu().numpy()

        # Print shapes and distances to verify
        pred_center = gt0[-1, :]
        unaltered = gt0[:-1] - pred_center
        print("shapes", unaltered.shape)
        distances = np.linalg.norm(unaltered, axis=1)
        print("Distances:\n", distances)
        print("GT Coords:\n", gt0)
        print("Pred Coords:\n", pr0) # No need to multiply by 512; extract_coords already did it!

        plt.scatter(gt0[:,0], gt0[:,1], c="lime", s=40, marker="o", label="GT", alpha = 0.5)
        plt.scatter(pr0[:,0], pr0[:,1], c="red",  s=40, marker="x", label="Pred", alpha= 0.75)
        plt.scatter(new_pr0[:,0], new_pr0[:,1], c="yellow",  s=40, marker="x", label="Pred", alpha = 0.5)
        plt.legend()
        plt.axis("off")
        plt.tight_layout()

        out_name = os.path.join(run_dir, f"{model_type}_regression_points{a}.png")
        plt.savefig(out_name)
        # plt.show()

        #plot the raw heatmaps for debugging/visualization
        fig, axes = plt.subplots(3, 3, figsize=(8, 8))
        fig.suptitle("Raw Predicted Heatmaps (9 Channels)")
        for i, ax in enumerate(axes.flatten()):
            ax.imshow(pred_heatmaps[0, i].detach().cpu().numpy())
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, f"{model_type}_regression_heatmaps{a}.png"))
        # plt.show()
    
    #loss history plot
    plt.figure()
    plt.plot(train_loss_history, label="Train Loss", alpha=0.75)
    plt.plot(test_loss_history, label="Test Loss", linestyle="--", alpha=0.75)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Regression loss over epochs")
    plt.legend()
    plt.savefig(os.path.join(run_dir, f"{model_type}_training_loss.png"))

    # save the model
    torch.save(model.state_dict(), os.path.join(run_dir, f"{model_type}_model.pth"))

    # save the training history
    import json
    history_data = {
        "num_epochs": len(train_loss_history),
        "train_loss_history": train_loss_history,
        "test_loss_history": test_loss_history,
        "backbone": model.backbone_type,
        "run_dir": run_dir
    }
    with open(os.path.join(run_dir, f"{model_type}_training_history.json"), "w") as f:
        json.dump(history_data, f, indent=4)
    print(f"All results saved to: {run_dir}")


    return train_loss_history, test_loss_history, model


#runs training loop for all 3 model types on the same dataset
if __name__ == "__main__":
    #modify this if you wish to add more scenarios
    scenario_map = {
        "1": "0_base_dope",
        "2": "1_2_object_dope",
        "3": "2_round_base_dope"
    }
    #this just gets an index from the command line and maps it to a scenario name
    scenario_name = scenario_map[sys.argv[1]]
    #modify this if you wish to change the dataset base directory
    exp_type = f"experiment_train_3_scenarios/{scenario_name}"
    gpu_id = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    # One shared timestamped folder per run
    run_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("results", f"{run_timestamp}_{scenario_name}")

    base_dope_ds = make_dataset(exp_type)
    trn_lss, tst_lss, model = make_and_train(base_dope_ds, model_type="spiking", run_dir=run_dir, gpu_id=gpu_id)
    trn_lss, tst_lss, model = make_and_train(base_dope_ds, model_type="gru", run_dir=run_dir, gpu_id=gpu_id)
    #NEEDED for the original model, this tells the dataset to return an averaged frame
    base_dope_ds = make_dataset(exp_type, one_frame=True)
    trn_lss, tst_lss, model = make_and_train(base_dope_ds, model_type="original", run_dir=run_dir, gpu_id=gpu_id)


