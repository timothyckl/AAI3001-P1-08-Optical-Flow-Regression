# Explanation

## Why use optical flow?

As the vehicle moves forward, road markings and nearby objects shift in the image. Farnebäck optical flow describes that motion as horizontal and vertical displacement between two frames. The same vehicle speed can produce different displacements depending on scene depth, camera angle and motion from other vehicles. The models learn to estimate speed from patterns across the flow map, supervised by speed readings recorded in the vehicle.

The pipeline aligns frames to a common geometry and uses a fixed road crop by default. This concentrates the input on the road and nearby scenery, at the cost of discarding context above and below the crop. Converting to greyscale lets the flow calculation work from intensity changes. The Farnebäck window controls how much of the surrounding image contributes to each estimate. A wider window can smooth noisy motion but also blur boundaries between objects moving differently.

The recorded CAN speeds and camera frames have separate timestamps. The dataset interpolates speed at each frame time and averages the two endpoint speeds to label the interval covered by the flow map. Pairs with missing speed coverage or unusually large frame gaps are excluded. Sequence models train on complete windows of consecutive valid pairs so their temporal context stays within a continuous stretch of footage.

Computing flow on demand avoids storing a dataset of derived motion maps and lets each experiment apply its own crop and window settings. The loader decodes the frames and recalculates flow on the CPU each epoch, even when model training uses a GPU.

## What does temporal context add?

All three neural models encode each flow map with a CNN. The **CNN** predicts a speed from one map at a time. It tests how much speed information is available from a single pair. The **CNN-GRU** updates a hidden state as new maps arrive. In the demo it carries that state across pairs, so earlier motion can influence the current prediction through a fixed-size state.

The **CNN-Transformer** uses causal attention over up to 40 encoded maps. Causal masking lets training process the positions of a window together while keeping future positions out of each prediction. In the demo, the Transformer encodes each new map once and runs attention over the recent features. The GRU processes pairs in sequence and updates its state once per pair.

