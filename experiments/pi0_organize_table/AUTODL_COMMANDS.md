# AutoDL Commands for pi0 organize_table

This is the command runbook for an AutoDL GPU instance.

Goal:

- fine-tune `Pi_0`
- use only `RoboDojo/organize_table/arx_x5/data`
- evaluate `organize_table`
- report success rate

References:

- RoboDojo Install & Download: https://robodojo-benchmark.com/doc/usage/install-and-download/
- RoboDojo XPolicyLab: https://robodojo-benchmark.com/doc/usage/xpolicylab/
- organize_table episodes: https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data/RoboDojo/organize_table/arx_x5/data

## 0. AutoDL Instance Choice

Use Ubuntu 22.04 with an NVIDIA GPU. Start with one `RTX 4090 24GB` for smoke tests. Move to `A100 40GB/80GB` if pi0 fine-tuning runs out of memory.

Prefer paths below:

- code: `/root/autodl-tmp/RoboDojo`
- training data: `/root/autodl-tmp/robodojo_pi0_organize_table/data`
- logs/checkpoints: `/root/autodl-tmp/robodojo_pi0_organize_table/outputs`
- important backups: `/root/autodl-fs`

AutoDL container instances usually cannot run Docker inside the instance. Use native install unless you rent a bare-metal server.

## 1. Open Terminal and Check GPU

```bash
nvidia-smi
df -h
free -h
```

## 2. Basic System Tools

```bash
apt update
apt install -y git git-lfs wget curl vim tmux htop ffmpeg unzip
git lfs install
```

If `apt` is blocked by permissions in your image, choose an AutoDL image that already has common dev tools, or use the JupyterLab terminal as root.

## 3. Put the Repo on the Data Disk

Use your own fork URL if you have pushed this experiment directory to GitHub.

```bash
cd /root/autodl-tmp
git clone --recursive https://github.com/RoboDojo-Benchmark/RoboDojo.git RoboDojo
cd /root/autodl-tmp/RoboDojo
```

If the repo already exists:

```bash
cd /root/autodl-tmp/RoboDojo
git pull
git submodule update --init --recursive
```

If `XPolicyLab/` is empty:

```bash
git submodule update --init --recursive XPolicyLab
```

## 4. Set Experiment Variables

```bash
cd /root/autodl-tmp/RoboDojo
export AUTODL_TMP=/root/autodl-tmp
export ROBODOJO_ROOT=/root/autodl-tmp/RoboDojo
export ROBODOJO_EXP_ROOT=/root/autodl-tmp/robodojo_pi0_organize_table
source experiments/pi0_organize_table/config.env
```

Check the resolved config:

```bash
echo "${ROBODOJO_ROOT}"
echo "${ROBODOJO_EXP_ROOT}"
echo "${ORGANIZE_TABLE_DATA_DIR}"
echo "${POLICY_DIR}"
```

## 5. Preflight Check

```bash
bash experiments/pi0_organize_table/scripts/preflight.sh
```

Warnings about missing pi0 are expected until `XPolicyLab/policy/Pi_0` is installed or initialized.

## 6. Install RoboDojo Native Environment

RoboDojo docs recommend Ubuntu 22.04, NVIDIA GPU, 32GB+ RAM, 16GB+ VRAM, and native install for Isaac Sim 5.1 / Isaac Lab.

```bash
cd /root/autodl-tmp/RoboDojo
bash scripts/install.sh -i
conda activate RoboDojo
```

If the install fails midway, resume from a named step:

```bash
bash scripts/install.sh --from system
bash scripts/install.sh --from conda
bash scripts/install.sh --from base_deps
bash scripts/install.sh --from submodules
bash scripts/install.sh --from isaacsim
bash scripts/install.sh --from isaaclab
bash scripts/install.sh --from curobo
```

Install Vulkan tools if needed:

```bash
apt install -y libvulkan1 mesa-vulkan-drivers vulkan-tools
vulkaninfo | head
```

## 7. Download RoboDojo Assets

Assets are needed for simulator evaluation.

```bash
cd /root/autodl-tmp/RoboDojo
conda activate RoboDojo
bash scripts/init_assets.sh
python utils/update_embodiment_config_path.py
```

Run this again if you move the repo or re-download assets.

## 8. Download Only organize_table Episodes

This does not download the full 523GB HDF5 dataset. It sparse-checkouts only:

`data/RoboDojo/organize_table/arx_x5/data`

```bash
cd /root/autodl-tmp/RoboDojo
source experiments/pi0_organize_table/config.env
bash experiments/pi0_organize_table/scripts/download_organize_table_data.sh
```

Verify:

```bash
ls -lah "${ORGANIZE_TABLE_DATA_DIR}"
find "${ORGANIZE_TABLE_DATA_DIR}" -maxdepth 2 -type f | head
```

## 9. Install XPolicyLab and Pi_0

XPolicyLab separates model-side dependencies from simulator-side dependencies. The policy runtime can be its own conda/uv environment, while RoboDojo runs in the `RoboDojo` conda environment.

```bash
cd /root/autodl-tmp/RoboDojo/XPolicyLab
pip install -e .
```

Now inspect the pi0 policy README. This file is the source of truth for pi0 install, checkpoint layout, data processing, and training.

```bash
cd /root/autodl-tmp/RoboDojo/XPolicyLab
ls policy
ls policy/Pi_0
sed -n '1,220p' policy/Pi_0/README.md
```

If `policy/Pi_0` does not exist, update XPolicyLab:

```bash
cd /root/autodl-tmp/RoboDojo
git submodule update --init --recursive XPolicyLab
cd XPolicyLab
git pull
ls policy/Pi_0
```

Then install the pi0 runtime:

```bash
cd /root/autodl-tmp/RoboDojo/XPolicyLab/policy/Pi_0
bash install.sh
```

If the pi0 README asks for a conda env name, make it match `POLICY_ENV` in `experiments/pi0_organize_table/config.env`. The default in this experiment is:

```bash
export POLICY_ENV=pi0
```

## 10. Download Pi_0 Checkpoint

If you need the RoboDojo-hosted Pi_0 checkpoint:

```bash
cd /root/autodl-tmp/RoboDojo
conda activate RoboDojo
bash scripts/RoboDojo/download_ckpt.sh huggingface Pi_0
```

If Hugging Face is slow from AutoDL, try ModelScope:

```bash
bash scripts/RoboDojo/download_ckpt.sh modelscope Pi_0
```

Expected checkpoint location:

```bash
ls -lah XPolicyLab/policy/Pi_0/checkpoints
```

## 11. Optional Data Processing for Pi_0

Some XPolicyLab policies expose `process_data.sh`; some consume the RoboDojo data directly. Follow `policy/Pi_0/README.md`.

Template:

```bash
cd /root/autodl-tmp/RoboDojo/XPolicyLab/policy/Pi_0
source /root/autodl-tmp/RoboDojo/experiments/pi0_organize_table/config.env

bash process_data.sh \
  RoboDojo \
  "${PI0_BASE_CKPT}" \
  arx_x5 \
  ee
```

If `process_data.sh` needs an explicit data path, use:

```bash
echo "${ORGANIZE_TABLE_DATA_DIR}"
```

## 12. Set the Pi_0 Training Entry

This experiment wrapper can call either:

- `policy/Pi_0/train.sh`, if it exists and matches the standard XPolicyLab shape
- `TRAIN_ENTRY`, if pi0 has a custom command

First inspect:

```bash
cd /root/autodl-tmp/RoboDojo/XPolicyLab/policy/Pi_0
ls
sed -n '1,220p' README.md
sed -n '1,220p' train.sh
```

If `train.sh` exists, you can skip this section.

If pi0 uses a custom Python command, edit:

```bash
vim /root/autodl-tmp/RoboDojo/experiments/pi0_organize_table/config.env
```

Set `TRAIN_ENTRY`, for example:

```bash
export TRAIN_ENTRY="python -u train.py --dataset_dir ${ORGANIZE_TABLE_DATA_DIR} --task organize_table --output_dir ${OUTPUT_ROOT} --base_ckpt ${PI0_BASE_CKPT} --run_name ${PI0_FINETUNED_CKPT}"
```

The exact command must come from `policy/Pi_0/README.md`.

## 13. Tiny Training Smoke Test

Do this before full fine-tuning.

```bash
cd /root/autodl-tmp/RoboDojo
source experiments/pi0_organize_table/config.env
MAX_STEPS=100 bash experiments/pi0_organize_table/scripts/train_pi0.sh
```

Check logs:

```bash
ls -lah "${LOG_ROOT}"
tail -n 80 "$(ls -t "${LOG_ROOT}"/train_*.log | head -1)"
```

## 14. Full Single-Task Fine-Tune

```bash
cd /root/autodl-tmp/RoboDojo
source experiments/pi0_organize_table/config.env
tmux new -s pi0_train
bash experiments/pi0_organize_table/scripts/train_pi0.sh
```

Detach from tmux with `Ctrl-b`, then `d`.

Reattach:

```bash
tmux attach -t pi0_train
```

## 15. Debug-Mode Eval Before Isaac Sim

XPolicyLab supports `EVAL_ENV_TYPE=debug` for checking imports, server startup, observation/action shape, and websocket wiring without launching Isaac Sim.

```bash
cd /root/autodl-tmp/RoboDojo/XPolicyLab/policy/Pi_0
source /root/autodl-tmp/RoboDojo/experiments/pi0_organize_table/config.env
export EVAL_ENV_TYPE=debug

bash eval.sh \
  RoboDojo \
  organize_table \
  "${CKPT_NAME}" \
  arx_x5 \
  ee \
  0 \
  0 \
  0 \
  "${POLICY_ENV}" \
  RoboDojo
```

Unset debug mode before simulator evaluation:

```bash
unset EVAL_ENV_TYPE
```

## 16. Simulator Evaluation and Success Rate

Run 50 episodes on `organize_table`:

```bash
cd /root/autodl-tmp/RoboDojo
source experiments/pi0_organize_table/config.env
EVAL_NUM=50 bash experiments/pi0_organize_table/scripts/eval_pi0.sh
```

Summarize:

```bash
bash experiments/pi0_organize_table/scripts/summarize_success.sh
```

Raw result files are under:

```bash
find eval_result/RoboDojo/organize_table -name _result.json | sort
```

The summary file is:

```bash
cat eval_result/RoboDojo/_summary.md
```

## 17. Backup Important Outputs

```bash
mkdir -p /root/autodl-fs/pi0_organize_table_backup
rsync -avh "${OUTPUT_ROOT}/" /root/autodl-fs/pi0_organize_table_backup/outputs/
rsync -avh "${LOG_ROOT}/" /root/autodl-fs/pi0_organize_table_backup/logs/
rsync -avh eval_result/RoboDojo/ /root/autodl-fs/pi0_organize_table_backup/eval_result_RoboDojo/
```

## 18. Save Money

When a long command finishes, shut down automatically:

```bash
bash experiments/pi0_organize_table/scripts/train_pi0.sh && /usr/bin/shutdown
```

For evaluation:

```bash
EVAL_NUM=50 bash experiments/pi0_organize_table/scripts/eval_pi0.sh && /usr/bin/shutdown
```

Only do this after you are sure logs and outputs are written to persistent paths.

## 19. Common Fixes

If `XPolicyLab/policy/Pi_0` is missing:

```bash
cd /root/autodl-tmp/RoboDojo
git submodule update --init --recursive XPolicyLab
```

If `git lfs pull` is slow or fails:

```bash
git lfs env
git lfs pull --include="data/RoboDojo/organize_table/arx_x5/data/**" --exclude=""
```

If RoboDojo cannot find assets:

```bash
cd /root/autodl-tmp/RoboDojo
python utils/update_embodiment_config_path.py
bash experiments/pi0_organize_table/scripts/preflight.sh
```

If eval cannot connect to the policy server, check whether the server is listening:

```bash
ss -ltnp | grep 9999 || true
```

For same-machine eval, websocket host should normally be `localhost` or `127.0.0.1`.

