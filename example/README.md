# Conditional DDPM: four-task examples

Follow the [dataset setup instructions](../README.md#official-dataset). Run the commands from the **repository root**, not from `example/` or a Kaggle starter directory. Install the dependencies once:

```bash
python -m pip install -r example/requirements.txt
```

Use fresh output paths. The example supports CUDA and CPU. To force CPU, add `--device cpu` to the training and prediction commands.

## Demo

Use the small dataset from the Kaggle download to check loading, training, prediction and PNG packaging:

```bash
python -m example.read_data --data siclink_competition_files/participant_package_en/data
python -m example.train --data siclink_competition_files/participant_package_en/data --output runs_demo --epochs 1
python -m example.predict --data siclink_competition_files/participant_package_en/data --checkpoints runs_demo --output submission_demo
```

Expect two 64×64 grayscale PNGs per task, eight in total, in `submission_demo/` and `submission_demo.zip`. The demo trains the Task 2 checkpoint on session 1 only and the Task 4 checkpoints on session 6. **Do not submit or reuse demo predictions.** Demo IDs are renumbered and may refer to different samples in the full dataset.

## Full dataset

To start from scratch, [predict all four tasks](../README.md#predict-all-four-tasks). To reuse a previous submission, follow the steps below instead.

## Task 4 only

Place your previous Kaggle submission ZIP (not the PNG archive) in the repository root as `prev_kaggle_submission.zip`. Stop if a command fails.

```bash
python siclink_competition_files/kaggle_submission_adapter/convert_to_kaggle.py --check prev_kaggle_submission.zip --allow-legacy-30200
python -m example.train --data siclink_competition_files/siclink_chinese_character_decoding_dataset --output runs_task4 --task task4 --epochs 10
python -m example.predict --data siclink_competition_files/siclink_chinese_character_decoding_dataset --checkpoints runs_task4 --output submission_task4 --task task4
python siclink_competition_files/kaggle_submission_adapter/convert_to_kaggle.py --merge-prev prev_kaggle_submission.zip --task4 submission_task4/task4/ kaggle_submission_merged.zip
python siclink_competition_files/kaggle_submission_adapter/convert_to_kaggle.py --check kaggle_submission_merged.zip
```

Training fits one session 6 checkpoint per mouse. Prediction writes **600 PNGs** to `submission_task4/task4/` without creating a ZIP. Keep their `<sample_id>.png` names: the full loader and submission template list the mice in opposite orders.

The converter copies Tasks 1–3 unchanged and adds 600 predictions to a 30,200-row file or replaces all 600 Task 4 predictions in a 30,800-row file. It leaves the original ZIP untouched. Use `--allow-legacy-30200` **only when checking the previous file**. Upload only the validated **`kaggle_submission_merged.zip`** with 30,800 rows.

## Inspect training groups

In the data loader, `task` filters **test** blocks only. The training script selects session 6 for `--task task4`. To make the same selection in your own code:

```python
from src.dataloader import load_blocks

root = "siclink_competition_files/siclink_chinese_character_decoding_dataset"
train4 = {
    block.mouse: block
    for block in load_blocks(root, split="train")
    if block.session == "session6"
}
assert len(train4["mice1"]) == len(train4["mice2"]) == 13_740
assert (train4["mice1"].n_units, train4["mice2"].n_units) == (125, 68)
```

For comparison, run the cross-day task for one mouse. This example pools sessions 1–4, not session 6. It produces PNGs for Task 2 only, not a competition submission.

```bash
python -m example.train --data siclink_competition_files/siclink_chinese_character_decoding_dataset --output runs_full/task2_mice1 \
  --task task2 --groups mice1/across_sessions
python -m example.predict --data siclink_competition_files/siclink_chinese_character_decoding_dataset --checkpoints runs_full/task2_mice1 \
  --output submission/task2_mice1 --task task2 --mouse mice1
```
