# Explanation

## Why use optical flow?

As the vehicle moves forward, road markings and nearby objects shift in the image. Farnebäck optical flow describes that motion as horizontal and vertical displacement between two frames. The same vehicle speed can produce different displacements depending on scene depth, camera angle and motion from other vehicles. The models learn to estimate speed from patterns across the flow map, supervised by speed readings recorded in the vehicle.

The pipeline aligns frames to a common geometry and uses a fixed road crop by default. This concentrates the input on the road and nearby scenery, at the cost of discarding context above and below the crop. Converting to greyscale lets the flow calculation work from intensity changes. The Farnebäck window controls how much of the surrounding image contributes to each estimate. A wider window can smooth noisy motion but also blur boundaries between objects moving differently.

The recorded CAN speeds and camera frames have separate timestamps. The dataset interpolates speed at each frame time and averages the two endpoint speeds to label the interval covered by the flow map. Pairs with missing speed coverage or unusually large frame gaps are excluded. Sequence models train on complete windows of consecutive valid pairs so their temporal context stays within a continuous stretch of footage.

Computing flow on demand avoids storing a dataset of derived motion maps and lets each experiment apply its own crop and window settings. The loader decodes the frames and recalculates flow on the CPU each epoch, even when model training uses a GPU.

## What does temporal context add?

All three neural models encode each flow map with a CNN. The **CNN** predicts a speed from one map at a time. It tests how much speed information is available from a single pair. The **CNN-GRU** updates a hidden state as new maps arrive. In the demo it carries that state across pairs, so earlier motion can influence the current prediction through a fixed-size state.

The **CNN-Transformer** uses causal attention over up to 40 encoded maps. Causal masking lets training process the positions of a window together while keeping future positions out of each prediction. In the demo, the Transformer encodes each new map once and runs attention over the recent features. The GRU processes pairs in sequence and updates its state once per pair.

## Why split by route?

Nearby clips from the same recording often share scenery, lighting and driving conditions. Assigning the entire route to one split keeps those clips together. About 20% of route IDs are reserved for final testing. The other routes are assigned to five folds with an emphasis on balancing the number of scoreable pairs per vehicle. The resulting scores describe performance on held-out recordings within comma2k19. Different recordings can still cover the same roads.

Within each fold, the mean-speed baseline uses only training labels. It provides a constant prediction against which to judge whether the models benefit from seeing motion. Neural models train for 30 epochs, with the checkpoint selected by the lowest validation MSE. All four models are scored on the same valid pairs from complete 40-pair validation windows, so the CNN and baseline get the same comparison set as the temporal models.

Ablations and sweeps change one setting at a time and reuse the recorded folds, holding route assignment fixed. The augmentation ablation uses only reference fold 3, so its measured effect comes from one split. Final testing refits the selected configurations on all training routes and reports raw prediction errors on the held-out routes, overall and by vehicle. MAE gives the average size of the error in m/s. MSE weights larger misses more heavily. [Experiment commands](../README.md#reproduce-the-experiments)

## What does signed Grad-CAM show?

The analysis replays two held-out CNN-GRU predictions, one with low error and one with substantial underestimation. It weights the final CNN feature maps by their gradients with respect to predicted speed, holding the earlier GRU state fixed. Positive and negative values highlight regions associated with higher and lower estimates, respectively. Each map describes the model's local sensitivity for that particular pair and history.

## Why use two inference runtimes?

The local app loads the pretrained checkpoints directly with PyTorch. The Vercel deployment runs ONNX exports of those checkpoints to keep PyTorch out of the function bundle. Both use the same dashboard and sample uploaded footage on a 20 fps grid. The demo uses pretrained model checkpoints. The held-out experiment refits its models on comma2k19. [Demo checkpoints](REFERENCE.md#demo-checkpoints)

The local server keeps predictions in memory. On Vercel, private Blob storage holds the uploaded video and Postgres holds the run status and the prediction records, since review can arrive at a different function invocation. Each review request reads the original frame pair and recomputes its flow while displaying the saved speed. This keeps the frame, flow and prediction aligned without storing a flow map for every pair.
