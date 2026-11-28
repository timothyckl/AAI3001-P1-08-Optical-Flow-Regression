# Optical Flow Regression

Estimates vehicle speed from forward-facing dashcam footage using on-demand optical flow. The browser demo runs three neural models, and the experiment runners compare them with a mean-speed baseline on comma2k19.

[Open the live demo](https://dashcam-speed-demo.vercel.app/)

## Project Structure

```text
├── app/          # Demo dashboard, inference API, and deployment files
├── data/         # Local comma2k19 data (not tracked) and curated Reddit test data
├── docs/         # Tutorial, reference, and project explanation
├── experiments/  # Model comparison, ablations, testing, and Grad-CAM
├── models/       # Baseline and neural speed regressors
├── runs/         # TensorBoard event logs
├── slides/       # Project presentation
└── weights/      # Trained model checkpoints
```

## Getting Started

Run commands from the repository root.

### Set up Python

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Run the app locally

[Set up Python](#set-up-python) and place the [demo checkpoints](docs/REFERENCE.md#demo-checkpoints) in `weights/`.

```sh
python -m pip install -r app/requirements.txt
npm --prefix app ci
npm --prefix app run build
python -m uvicorn app.server:app --host 127.0.0.1 --port 7861
```

Open the [local dashboard](http://127.0.0.1:7861/). For frontend development, run `npm --prefix app run dev` in a second terminal while the API is running.

### Compare a prediction with recorded speed

For the demo, our team collected and curated [20 dashcam clips](data/reddit/videos/) from [r/drivingsg](https://www.reddit.com/r/drivingsg/) with [matching speed labels](data/reddit/labels/).

Upload a video and its [TXT labels](docs/REFERENCE.md#app-inputs-and-limits), run a model and enable **Show true speed**. Use **Review time** to inspect absolute error at a selected frame in m/s and km/h. Changing models keeps the labels. Uploading another video clears them.

Use **Stop** to keep the results processed so far. The review buttons jump to the first or last available pair, or move by ten seconds.

### Reproduce the experiments

1. [Set up Python](#set-up-python) and prepare comma2k19. To use an existing copy, see the [dataset layout](docs/REFERENCE.md#dataset-layout).

   ```sh
   bash setup.sh
   ```

2. Run five-fold model comparison. Its output directory supplies the reference folds and scores for the next step.

   ```sh
   python -m experiments.modelcomparison --seed 0
   ```

3. Run an ablation or sweep value. Substitute any setting and value from the [full list](docs/REFERENCE.md#ablation-and-sweep-values). These commands test positional embeddings off and sweep two and eight attention heads.

   ```sh
   python -m experiments.ablations --comparison-dir experiments/model-comparison-results \
       --ablation positional_embedding --value 0

   for heads in 2 8; do
       python -m experiments.ablations --comparison-dir experiments/model-comparison-results \
           --ablation heads --value "$heads"
   done
   ```

4. Refit the selected configurations in [`experiments/testing.py`](experiments/testing.py), score the held-out routes and then generate signed Grad-CAM figures from the saved CNN-GRU predictions.

   ```sh
   python -m experiments.testing
   python -m experiments.gradcam
   ```

## Documentation

- [Tutorial](docs/TUTORIAL.md) · Estimate speed from your first clip.
- [Reference](docs/REFERENCE.md) · Look up requirements, inputs, CLI options, outputs and API routes.
- [Explanation](docs/EXPLANATION.md) · Understand the models, evaluation and deployment design.
