This is a document that I wrote for anyone who might be interested in taking over this project. It covers what I did and what I would have done if I had more time.

First read these presentation slides to get a general overview of the project:

[Event_SNN_Pose_Presentation.pdf](Event_SNN_Pose_Presentation.pdf)

---

## Additional Context

### Background and Related Work

I could not find any other papers that attempted to use SNNs for pose estimation on event data, except for one paper that attempted to do so for satellites and lacked code or much insight for this project, but here it is ([arxiv.org/abs/2501.02916](https://arxiv.org/abs/2501.02916)).

However, something I only realized after was that the design of this project is somewhat similar to Spike-FlowNet ([link.springer.com/...](https://link.springer.com/chapter/10.1007/978-3-030-58526-6_22)), which uses a SNN-ANN hybrid model for optical flow estimation on event data. I highly recommend checking it out and seeing if there is anything that could be useful for this project.

---

### Methods

#### Isaac Sim

I used Isaac Sim to generate the training data for this project. It is a physics simulator that is designed to be used for training robots and other AI models. It is a powerful tool, but it is also very complex and unintuitive for those without robotics simulation experience. I would recommend checking out the documentation and numerous tutorials out there to get a better understanding of how to use it. In addition, one caveat is that it requires an NVIDIA GPU to even run, although it can be run in headless mode on a server. As such if you do not have access to one, I personally recommend using MuJoCo as an alternative simulator, despite its lesser visual fidelity.

#### V2E

V2E is a model designed to convert a stream of images or a video into an event data stream. It can be run on CPU or GPU, but is much faster on GPU. It is a fairly simple model, but it is very effective at converting images into event data. I used the parameters from their example code, being a standard noisy DVS camera, but I would recommend experimenting with them to see if you can get better results. However, SENPI might be a useful alternative for this project, depending on what direction you take it, due to its differentiability.

#### The DOPE Model and Heatmaps

I was unable to explain this in the presentation but the Deep Object Pose Estimation (DOPE) model is a model for predicting the 6D pose of an object from a RGB image. It is designed to only work on objects that it was trained on, but unlike my models is designed to recognize all objects it knows and output all their poses in a single image, if there are multiple objects. I unfortunately had to remove this capability due to time, complexity, and compute constraints. It does this by outputting heatmaps for the center of the object and the 8 corners of the rectangular prism representing the objects pose cuboid. The points can be extracted from these heatmaps by finding the maximum value in each heatmap and then using the coordinates of that maximum value as the point, or by taking the center of mass of the heatmap (Argmax vs Softmax, I used softmax). In addition, the DOPE model generally requires ~20000 training images to perform well per object, however I only gave it ~9000 training examples, with a validation of 1000 examples. I did this again because of resource constraints, but also because each event scenario did not have a differing background unlike the DOPE paper, which probably reduced the need for as many training examples.

#### SNN, Surrogate Gradients, and Learning Rate Scheduling

The architecture of the SNN backbone is as follows:

> 2 channel input → 3 conv layers with stride 2 and increasing # of features from 32 to 128 → 1 conv layer with stride 1 and 128 features → The DOPE network head

SNNs are known to be brittle and hard to train, so I tried to mitigate this by using surrogate gradients. The library I used, snnTorch, has built in support for surrogate gradients and made the process easy, but one thing to pay attention to is the slope of the surrogate gradient, which I found to be an important hyperparameter. If the slope is too low, the network will not learn meaningfully and if the slope is too high the network will get stuck with zero gradients and not learn. I found an alpha coefficient of 10 for the Arctan surrogate gradient to work well, but adjust this as needed. In addition to using surrogate gradients, I also used a learning rate scheduler to adjust the learning rate during training, since we are attempting to learn precise pose data, we need to be able to make small adjustments to the learning rate. I used the ReduceLROnPlateau scheduler, which reduces the learning rate when the validation loss stops improving, and set this to reduce on a plateau of 10 epochs, slightly less than a third of my Early Stopping threshold.

I also used early stopping to prevent overfitting, since I discovered that the models were well capable of overfitting. I set the early stopping threshold to 35 epochs and the min_delta to 0.1, meaning that if the validation loss did not improve by at least 0.1 in 35 epochs, the training would stop.

I chose to do convolutional layers fed into LIF neurons because it is a common architecture for SNNs for event data and vision tasks, being used on the N-MNIST (neuromorphic MNIST) dataset for classification with success.

If I had more compute resources, I might have used the second order snntorch.Synaptic neurons and/or even had the coefficients for these neurons be learnable parameters, which snnTorch allows.

#### Training Params

In addition to the early stopping and scheduler, my models were trained for 200 epochs, with a batch size of 64, and a learning rate of 1e-4. I do not believe that increasing the batch size will positively affect training speed, since the current batch size already uses the maximum compute capacity of an A100 GPU.

#### Loss

I used the MSE loss between the predicted heatmaps and the ground truth heatmaps scaled by 100 (for better gradients) as my loss function. In addition, I used intermediate supervision by calculating the loss with regards to earlier layers of the DOPE network head as well, which is something that was done in the original DOPE paper. I found this to be exceptionally helpful for training the SNN backbone and ensuring gradient flow, but I do not believe it would be as helpful for the ConvGRU or original DOPE backbones.

#### ConvGRU

I chose this because it is a recurrent neural network designed to work with images and videos, and I was curious to see how it would perform on event data. I felt that it would be a more fair comparison to the SNN backbone than the original DOPE VGG19 backbone, due to its ability to process temporal data.

I did not wish to modify its architecture nor give it an unfair advantage over the SNN backbone, which is why I used it as an activation function essentially. If I was willing to modify its architecture, I might have tried to implement a ConvGRU that had the same stride as the SNN or original DOPE VGG19 backbone.

#### Scenarios:
I chose these three scenarios to represent a range of challenges for the models. The first scenario is a simple single object, a power drill chosen because its shape is fairly unique from almost all angles, meaning that a model should be able to identify an orientation off of lower resolution spatial features alone. The second scenario is this power drill with another object in frame, a rectangular prism, chosen to test the model's ability to focus on the correct object and ignore the distractor. The third scenario is a single object, but it is a mostly symmetrical cylinder, a soup can, chosen because its symmetry makes it difficult to distinguish orientation from lower resolution spatial features alone. In the end, I was unable to get the models to perform well on the third scenario, likely due to the difficulty of the task and I also theorize that the V2E emulator parameters I used might have included too much noise or been unable to pass through the finer features needed to distinguish the orientation of the cylinder.

---

### Results

I chose the metrics Mean and Median pixel error to evaluate the models because they are intuitive and easy to interpret. They are also useful because one thing I noticed during my experiments was that the SNN model was very good in most cases, but in certain outliers, such as when an object would be obscured by another or would go over the edge of the frame, the SNN model would perform very poorly. The Mean pixel error would be skewed by these outliers, while the Median pixel error would not be as affected, giving a better sense of the model's typical performance.

There is a useful metric from the original DOPE paper, Average Distance of Model Points (ADD), which is the average euclidean distance between the points of the 3D object transformed by the ground truth pose and the points of the 3D object transformed by the predicted pose (what you would calculate by using the 9 points and solvePnP). I did not use this metric in my final results due to a lack of time and difficulty in implementing it (there is code in the original DOPE repository that implements it, but it is not as simple as just plugging in the predicted and ground truth poses), but I do believe it is a useful metric to evaluate the models on.

---

## Suggested Next Steps (What I would do if I had more time)

### Getting the ADD Metric Working

I would be interested in seeing if I could get the ADD metric working, as it would be a useful metric to evaluate the models on, and it would provide more information than just the pixel error metrics as to how accurately the pose itself was captured.

### Higher Resolution Model, More Examples + Scenarios

I would be interested in seeing if a higher resolution model would perform better on the third scenario, the soup can. Would a SNN model without the x8 downsampling in the backbone perform better? Or is the backbone limited by the number of conv features or even the V2E emulator parameters?

Would also be interested in seeing if more non-backbone parts could be replaced with SNN architecture, ie. what parts need to be regular CNN if any?
- You could start by replacing a single layer of the DOPE head with LIF neurons and seeing if that affects performance.

### RGB Frame Camera Combined with Event Camera Data

Could an RGB frame camera be combined with event cam data for more precise + symmetric color examples success?

My Isaacsim code does generate the RGB frames, despite me converting them to event data for the models. It would not be too difficult to modify the code to pass both to the models, but I am unsure how to combine them in a meaningful way.

- What would the architecture for this even be?
  - I have seen a paper [link](https://ieeexplore.ieee.org/abstract/document/9546775) that uses a transformer architecture model to combine RGB and event data for object detection, but I am unsure how to apply that to pose estimation. That might be something worth exploring.

---

Good luck with the project! Please credit me if you do end up using any of my code or ideas.