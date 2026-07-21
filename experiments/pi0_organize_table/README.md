# pi0 organize_table Experiment

This directory is a thin experiment wrapper for:

- policy: `pi0`
- task: `organize_table`
- embodiment/env config: `arx_x5`
- training data: only `data/RoboDojo/organize_table/arx_x5/data` from `RoboDojo-Benchmark/RoboDojo`
- evaluation: RoboDojo `organize_table` success rate

It is meant to be prepared locally and run on an AutoDL GPU instance.

For the full AutoDL command runbook, read `AUTODL_COMMANDS.md`.
For the Paratera/并行科技 container runbook, read `PARATERA_COMMANDS.md`.

## AutoDL Layout

Recommended paths on AutoDL:

```bash
cd /root/autodl-tmp
git clone --recursive <your RoboDojo repo url> RoboDojo
cd /root/autodl-tmp/RoboDojo
```

Use the local data disk for high-IO data and outputs:

```bash
export AUTODL_TMP=/root/autodl-tmp
export ROBODOJO_EXP_ROOT=/root/autodl-tmp/robodojo_pi0_organize_table
```

Keep important checkpoints and result summaries copied to `/root/autodl-fs` when available.

## Run Order

1. Check repository and machine state:

```bash
bash experiments/pi0_organize_table/scripts/preflight.sh
```

2. Download only the `organize_table/arx_x5/data` training episodes:

```bash
bash experiments/pi0_organize_table/scripts/download_organize_table_data.sh
```

3. Install RoboDojo and policy dependencies according to the upstream docs.

For RoboDojo:

```bash
bash scripts/install.sh
bash scripts/init_assets.sh huggingface
```

For XPolicyLab/pi0, make sure `XPolicyLab/policy/Pi_0` exists and its train/eval dependencies are installed.

4. Run a tiny training smoke test before spending real GPU time:

```bash
MAX_STEPS=100 bash experiments/pi0_organize_table/scripts/train_pi0.sh
```

5. Run the full single-task fine-tune:

```bash
bash experiments/pi0_organize_table/scripts/train_pi0.sh
```

6. Evaluate success rate:

```bash
EVAL_NUM=50 bash experiments/pi0_organize_table/scripts/eval_pi0.sh
bash experiments/pi0_organize_table/scripts/summarize_success.sh
```

## Important Variables

Edit `config.env` before running on AutoDL if your paths or checkpoint names differ.

The most likely variables to change are:

- `POLICY_DIR`
- `POLICY_ENV`
- `PI0_BASE_CKPT`
- `PI0_FINETUNED_CKPT`
- `TRAIN_ENTRY`

`train_pi0.sh` intentionally refuses to guess a training command if XPolicyLab does not expose a recognizable pi0 training entry. Fill `TRAIN_ENTRY` in `config.env` once you confirm the pi0 training command from XPolicyLab.
