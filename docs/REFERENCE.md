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

