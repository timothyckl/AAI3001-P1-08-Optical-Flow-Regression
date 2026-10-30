# Explanation

## Why use optical flow?

As the vehicle moves forward, road markings and nearby objects shift in the image. Farnebäck optical flow describes that motion as horizontal and vertical displacement between two frames. The same vehicle speed can produce different displacements depending on scene depth, camera angle and motion from other vehicles. The models learn to estimate speed from patterns across the flow map, supervised by speed readings recorded in the vehicle.

The pipeline aligns frames to a common geometry and uses a fixed road crop by default. This concentrates the input on the road and nearby scenery, at the cost of discarding context above and below the crop. Converting to greyscale lets the flow calculation work from intensity changes. The Farnebäck window controls how much of the surrounding image contributes to each estimate. A wider window can smooth noisy motion but also blur boundaries between objects moving differently.

The recorded CAN speeds and camera frames have separate timestamps. The dataset interpolates speed at each frame time and averages the two endpoint speeds to label the interval covered by the flow map. Pairs with missing speed coverage or unusually large frame gaps are excluded. Sequence models train on complete windows of consecutive valid pairs so their temporal context stays within a continuous stretch of footage.
