# SiClink Mouse Visual Reconstruction: DDPM Baseline

We built this reference baseline for participants in the [SiClink Mouse Visual Reconstruction BCI Competition](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge) on Kaggle. Given spikes recorded from a mouse's visual cortex, the model predicts a 64 × 64 grayscale image of the Chinese character or glyph shown to the mouse.

This baseline uses the same spike-conditioned denoising diffusion probabilistic model (DDPM) architecture for all four tasks. **For Task 4 (Dictionary-Free Glyph Reconstruction), the baseline trains separate weights for each mouse using Session 6.** The DDPM is a starting point, not a required architecture.

[Kaggle data](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/data) · [Run the demo](example/README.md#demo) · [Reuse Tasks 1–3](example/README.md#task-4-only) · [Scoring](SCORING.md)

![Inference diagram showing spike events converted to 50 ms counts and encoded to condition 64 reverse diffusion steps from Gaussian noise to a reconstructed Chinese character.](assets/ddpm-inference.png)

*Inference schematic. The spike and noise inputs are illustrative. The character tile shows a saved prediction from the released baseline.*

## Official Dataset

On the [Kaggle Data page](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/data), choose **Download All → Download as zip**. Extract the archive so that `siclink_competition_files/` sits alongside this README. The repository contains code only; the download supplies the full dataset, demo and submission converter.

```text
siclink_competition_files/
├── siclink_chinese_character_decoding_dataset/   # Full data: catalog.json, train/, test/
├── kaggle_submission_adapter/                    # convert_to_kaggle.py and sample_submission.csv
├── participant_package_en/data/                 # Demo only
└── participant_package_zh/data/                 # Same demo
```

The full dataset has **115,416 training samples** and **30,800 test samples**. The repository's `data/` folders are placeholders. You can still use `--data data` if you put the full dataset there, including `catalog.json`, `train/<mouse>/session6.npz` and `test/task4/`.

See the [Hugging Face dataset card](https://huggingface.co/datasets/SiClink/mouse-visual-cortex-spiking-responses-to-chinese-characters) for background. Use the four-task Kaggle release for the commands below.

## 1. Train and run the baseline

Run all commands from the **repository root** in a fresh Python environment. The scripts use CUDA when available and otherwise run on CPU. Install the dependencies once:

```bash
python -m pip install -r example/requirements.txt
```

For a quick check, [run the eight-image demo](example/README.md#demo). If you have an earlier Kaggle submission, you can [predict only Task 4 and merge it](example/README.md#task-4-only) instead of retraining Tasks 1–3.

### Predict all four tasks

Use fresh output paths. Stop if any command fails.

```bash
python -m example.train --data siclink_competition_files/siclink_chinese_character_decoding_dataset --output runs_full --epochs 10
python -m example.predict --data siclink_competition_files/siclink_chinese_character_decoding_dataset --checkpoints runs_full --output submission
python siclink_competition_files/kaggle_submission_adapter/convert_to_kaggle.py submission.zip kaggle_submission.zip
python siclink_competition_files/kaggle_submission_adapter/convert_to_kaggle.py --check kaggle_submission.zip
```

Training saves checkpoints in `runs_full/`. Prediction writes one PNG per sample under `submission/task1/` through `submission/task4/` and creates the intermediate `submission.zip`. **Upload only the validated `kaggle_submission.zip`** using **Submit Prediction → File Upload**. It contains one `submission.csv` with the header `sample_id,prediction` and 30,800 rows. Each prediction is a Base64-encoded 64 × 64, 8-bit grayscale PNG (white strokes on black).

**Match by `sample_id`, not position.** In the full competition dataset, the Task 4 loader reads `mice2` first; the template starts with `mice1`. The baseline names PNGs by ID. If you build your own pipeline, a format check cannot detect two predictions assigned to the wrong IDs.

## 2. Turn spike events into model inputs

Each spike event has a unit index and a time relative to stimulus onset. [`load_blocks()`](src/dataloader.py) groups the records by mouse and recording session. Each block also marks which trials belong to each sample.

1. Split each 250 ms trial into five 50 ms bins.
2. Count every spike for each unit in each bin.
3. Average the count grids across the trials belonging to the same sample. A single-trial sample keeps its original counts.
4. Flatten the unit-by-bin grid into a vector with `n_units × 5` features. Use these features in both training and inference.

Inspect the count grid and target image for the first training sample in one block.

```python
from src.dataloader import load_blocks, load_images
from src.spike_counts import count_spikes

root = "siclink_competition_files/siclink_chinese_character_decoding_dataset"
block = load_blocks(root, split="train")[0]
counts = count_spikes(block, bin_ms=50)
spike_grid = counts[0].reshape(block.n_units, 5)
glyph = load_images(root)[block.targets[0]]

print(spike_grid.shape, glyph.shape)  # (n_units, 5), (64, 64)
```

The DDPM uses the event counts returned by [`count_spikes()`](src/spike_counts.py). For viewing individual trials, [`load_dataset()`](src/dataloader.py) also provides binary spike occupancy in 1 ms bins by default.

## 3. Train the conditional denoiser

[`example/train.py`](example/train.py) pairs each training count vector with its 64×64 target glyph. It holds out about 10% of distinct target images for validation, keeping all trials of each image in the same split. The script rescales target pixels from `[0, 255]` to `[-1, 1]`.

The reported validation loss measures denoising, not the [leaderboard OCF score](SCORING.md). Tasks 1–3 contribute up to 100 points together and Task 4 contributes up to 50, for a maximum of 150.

For each example, the training loop samples a diffusion timestep and adds Gaussian noise to the target using a cosine schedule. In [`example/model.py`](example/model.py), the spike encoder applies `log1p` to the counts and maps them to an embedding. The denoiser uses that embedding together with the timestep embedding to predict the DDPM velocity for the noisy image. Training drops the spike condition with probability 0.1 so the same denoiser can also make unconditional predictions. The script saves the final exponential moving average (EMA) weights.

## 4. Reconstruct an image from noise

[`example/predict.py`](example/predict.py) computes the same spike features for each test sample, then loads a checkpoint by task.

| Task | Checkpoint under `runs_full/` |
| --- | --- |
| Tasks 1 and 3, within-session | `<mouse>/<session>.pt`, matching the test session (1–4) |
| Task 2, cross-day | `<mouse>/across_sessions.pt`, trained on sessions 1–4 and tested on session 5 |
| Task 4, unseen glyphs | `<mouse>/session6.pt`, trained and tested within session 6 |

Session 6 was spike-sorted independently. The same unit index need not refer to the same neuron as in sessions 1–5. The baseline never pools session 6 with the earlier sessions or reuses their checkpoints for Task 4.

1. Start each sample with a 64×64 image of Gaussian noise.
2. Keep the spike count vector fixed throughout all 64 reverse steps. At each step, the sampler combines the denoiser’s conditional and unconditional velocity predictions using classifier-free guidance with a scale of 1.5. `DDPMScheduler.step()` uses the guided prediction to update the image.
3. Map the final image to `[0, 1]` and save a grayscale PNG named after its sample ID. Repeated trials feed one condition vector and produce one image per sample.

See the [competition tasks](BACKGROUND_AND_TASKS.md), [local OCF scoring guide](SCORING.md), and [original DDPM paper](https://arxiv.org/abs/2006.11239) for more detail.

## License

The [SiClink code license](LICENSE) lets you run and modify the baseline locally for non-commercial research and publish your findings without entering the competition. Commercial use or redistribution of the code, including modified copies, requires separate permission from SiClink.

The code license does not cover the data. For recordings and stimulus images obtained from Hugging Face, see the [dataset terms](https://huggingface.co/datasets/SiClink/mouse-visual-cortex-spiking-responses-to-chinese-characters/blob/main/LICENSE). For the participant package and data distributed on Kaggle, code sharing between entrants, and competition submissions, see the [official competition rules](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/rules).
