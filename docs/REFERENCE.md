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
| --- | --- |
| `weights/cnn.pt` | `runs/cnn-flow-window-size-9/fixed-test/final.pt` |
| `weights/gru.pt` | `runs/gru-hidden-256/fixed-test/final.pt` |
| `weights/transformer.pt` | `runs/transformer/fixed-test/final.pt` |

## Experiment CLI

All four modules accept `--data-dir` and `--output-dir`. Comparison and testing default to `data/`. Ablations and Grad-CAM default to the data path in the run they consume. Comparison, ablations and testing accept a non-negative `--workers` count (default `0`) and select CUDA, MPS or CPU in that order. OpenCV flow and signed Grad-CAM run on CPU.

| Module | Other flags | Default output under `experiments/` | Key files |
| --- | --- | --- | --- |
| `modelcomparison` | `--seed 0` | `model-comparison-results/` | `folds.json`, fold metrics and validation histories, best checkpoints, `summary.json` |
| `ablations` | Required `--comparison-dir`, `--ablation`, `--value`. Optional `--model` accepts `cnn`, `gru` or `transformer` where applicable. | `ablation-results/<setting>-<value>/` | Fold manifest, metrics, checkpoints, `summary.json` with differences from the reference |
| `testing` | | `testing-results/` | `settings.json`, refit checkpoints, raw prediction CSVs, overall and per-vehicle `metrics.json` |
| `gradcam` | `--test-dir experiments/testing-results` | `gradcam-results/` | Two signed maps (PNG and NPY), `metadata.json` |

### Ablation and sweep values

Both use `--ablation` to select a setting. Boolean values use `0` for off and `1` for on.

| Type | Setting | Values | Models |
| --- | --- | --- | --- |
| Ablation | `crop` | `0` | All neural models |
| Ablation | `spatial_pool` | `1` | CNN |
| Ablation | `augmentation` | `0` | All neural models, on reference fold 3 only |
| Ablation | `positional_embedding` | `0` | CNN-Transformer |
| Sweep | `flow_window` | `9`, `21` | All neural models |
| Sweep | `feature_dim` | `64`, `256` | CNN |
| Sweep | `hidden` | `64`, `256` | CNN-GRU |
| Sweep | `heads` | `2`, `8` | CNN-Transformer |
| Sweep | `learning_rate` | `3e-4`, `3e-3` | CNN, CNN-GRU |
| Sweep | `weight_decay` | `0`, `1e-3` | CNN, CNN-GRU |

## App inputs and limits

- **Video.** Fixed-rate, decodable footage at 20 fps or higher, long enough to form a frame pair at 20 fps. Maximum 500 MiB.
- **Labels.** TXT up to 20 MiB with one finite, non-negative speed in m/s per line, without a header. Accepts one reading per source frame or one midpoint reading per second, including the last partial second. Per-second labels are interpolated to frame times.
- **Local.** One CPU inference job at a time. Idle uploads are reclaimed from temporary storage as new videos arrive.
- **Vercel.** Private uploads expire after one day. Inference has a 280-second processing budget within the 300-second function limit. Processed pairs remain available for review after the budget is reached.

## Local HTTP API

[OpenAPI docs](http://127.0.0.1:7861/docs) are available while the local server runs.

| Method and path | Behaviour |
| --- | --- |
| `POST /api/videos?name=drive.mp4` | Accepts raw video and returns its ID, metadata and preview. |
| `PUT /api/videos/{id}/labels` | Accepts raw TXT labels and returns available labelled prediction points. |
| `POST /api/videos/{id}/run?model=gru` | Accepts `cnn`, `gru` or `transformer`. Streams predictions and previews as NDJSON, ending with `complete`, `stopped` or `error`. |
| `POST /api/videos/{id}/stop` | Stops inference and lets the stream return pending results. |
| `GET /api/videos/{id}/review/{index}` | Returns the cropped frame and flow for a zero-based prediction index after inference ends. |
| `GET /api/flow-legend` | Returns the optical-flow legend as a PNG. |
