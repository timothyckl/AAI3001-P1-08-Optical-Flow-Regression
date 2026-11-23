# Reference

## Requirements

| Component | Requirements |
| --- | --- |
| Experiments | Python 3.13 and [Python dependencies](../requirements.txt) |
| Dataset download | Bash, `curl`, `unzip` and `sha256sum` or `shasum`. The ten chunks total about 95 GB before extraction. |
| Local app | Experiment dependencies, [app dependencies](../app/requirements.txt), Node.js 22.12 or newer and demo checkpoints |
| Vercel package | Python 3.13, Node.js 22.12 or newer and the sibling repository's `Deployment/ONNX/` exports |

## Dataset layout

The default path is `data/comma2k19/Chunk_*/<route>/<segment>/video.hevc`. Each segment also needs `global_pose/frame_times` and `processed_log/CAN/speed/{t,value}`. The `--data-dir` option accepts the parent data directory or the comma2k19 root.

## Demo checkpoints

| Destination | Checkpoint source path |
