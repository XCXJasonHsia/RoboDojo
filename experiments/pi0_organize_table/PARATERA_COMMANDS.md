# Paratera AI Container Commands for pi0 organize_table

This is the Paratera/并行科技 version of the experiment runbook.

Goal:

- rent one GPU container from https://ai.paratera.com/#/container/instance/add
- fine-tune `Pi_0`
- use only `RoboDojo/organize_table/arx_x5/data`
- evaluate `organize_table`
- report success rate

Notes:

- The Paratera create-instance page is a logged-in web app, so exact UI labels may differ.
- Treat RoboDojo as the simulator/evaluation side.
- Treat XPolicyLab as the policy/model/training/server side.
- For the exact pi0 training command, always prefer `XPolicyLab/policy/Pi_0/README.md`.

References:

- RoboDojo Install & Download: https://robodojo-benchmark.com/doc/usage/install-and-download/
- RoboDojo XPolicyLab: https://robodojo-benchmark.com/doc/usage/xpolicylab/
- organize_table episodes: https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data/RoboDojo/organize_table/arx_x5/data

## 0. Create the Container Instance

On the Paratera page, create a GPU container with these choices where available:

- OS/image: Ubuntu 22.04 or a PyTorch CUDA development image
- CUDA: CUDA 12.x preferred
- GPU for first run: `RTX 4090 24GB` or equivalent
- GPU if OOM: `A100 40GB/80GB`, `A800`, `H800`, or equivalent
- CPU/RAM: at least 16 CPU cores and 64GB RAM if available
- Disk: at least 300GB for first pi0 smoke/full single-task fine-tune
- Network: public network / SSH enabled
- Runtime: container terminal or SSH access

If the platform lets you choose a persistent workspace/data volume, enable it. Put datasets, outputs, and checkpoints there, not only on an ephemeral system disk.

After the instance starts, open its terminal or connect by SSH.

## 1. Check GPU and Storage

```bash
nvidia-smi
df -h
free -h
pwd
```

Find the largest writable disk. Common possibilities are `/workspace`, `/data`, `/mnt`, `/root`, or a platform-specific mounted volume.

Set the experiment root. Prefer the persistent or largest data volume.

```bash
export PARA_WORK=/workspace
mkdir -p "${PARA_WORK}"
cd "${PARA_WORK}"
```

If `/workspace` does not exist or is small, replace it:

```bash
export PARA_WORK=/data
mkdir -p "${PARA_WORK}"
cd "${PARA_WORK}"
```

## 2. Install Basic Tools

```bash
apt update
apt install -y git git-lfs wget curl vim tmux htop ffmpeg unzip rsync
git lfs install
```

If `apt` is unavailable, switch to a root-enabled image or install missing tools from the platform package manager.

## 3. Clone RoboDojo

Use your own fork URL if this experiment directory is already pushed there.

```bash
cd "${PARA_WORK}"
git clone --recursive https://github.com/RoboDojo-Benchmark/RoboDojo.git RoboDojo
cd "${PARA_WORK}/RoboDojo"
```

If you uploaded this repo manually or it already exists:

```bash
cd "${PARA_WORK}/RoboDojo"
git pull
git submodule update --init --recursive
```

Make sure XPolicyLab is initialized:

```bash
git submodule update --init --recursive XPolicyLab
ls -lah XPolicyLab
```

## 4. Configure This Experiment

```bash
cd "${PARA_WORK}/RoboDojo"
export ROBODOJO_ROOT="${PARA_WORK}/RoboDojo"
export AUTODL_TMP="${PARA_WORK}"
export ROBODOJO_EXP_ROOT="${PARA_WORK}/robodojo_pi0_organize_table"
source experiments/pi0_organize_table/config.env
```

This experiment reuses `AUTODL_TMP` as a generic data-root variable. On Paratera it can safely point to `${PARA_WORK}`.

Check:

```bash
echo "${ROBODOJO_ROOT}"
echo "${ROBODOJO_EXP_ROOT}"
echo "${ORGANIZE_TABLE_DATA_DIR}"
echo "${POLICY_DIR}"
```

## 5. Preflight

```bash
bash experiments/pi0_organize_table/scripts/preflight.sh
```

Expected early warnings:

- `XPolicyLab/policy/Pi_0` may be missing before XPolicyLab is fully updated.
- `git-lfs` may be missing before step 2 is completed.

## 6. Install RoboDojo

RoboDojo uses Isaac Sim / Isaac Lab for simulator evaluation, so this part must run on the GPU server.

```bash
cd "${PARA_WORK}/RoboDojo"
bash scripts/install.sh -i
conda activate RoboDojo
```

If installation stops halfway, resume from a named step:

```bash
bash scripts/install.sh --from system
bash scripts/install.sh --from conda
bash scripts/install.sh --from base_deps
bash scripts/install.sh --from submodules
bash scripts/install.sh --from isaacsim
bash scripts/install.sh --from isaaclab
bash scripts/install.sh --from curobo
```

Check basic install:

```bash
conda activate RoboDojo
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 7. Download RoboDojo Assets

Assets are needed for closed-loop simulator evaluation.

```bash
cd "${PARA_WORK}/RoboDojo"
conda activate RoboDojo
bash scripts/init_assets.sh
python utils/update_embodiment_config_path.py
```

## 8. Download Only organize_table Training Episodes

This sparse-downloads only:

`data/RoboDojo/organize_table/arx_x5/data`

```bash
cd "${PARA_WORK}/RoboDojo"
source experiments/pi0_organize_table/config.env
bash experiments/pi0_organize_table/scripts/download_organize_table_data.sh
```

Verify:

```bash
ls -lah "${ORGANIZE_TABLE_DATA_DIR}"
find "${ORGANIZE_TABLE_DATA_DIR}" -maxdepth 2 -type f | head
```

## 9. Install XPolicyLab and Pi_0

XPolicyLab owns policy dependencies, data processing, checkpoints, policy servers, adapters, and the observation/action contract.

```bash
cd "${PARA_WORK}/RoboDojo/XPolicyLab"
pip install -e .
```

Inspect pi0:

```bash
cd "${PARA_WORK}/RoboDojo/XPolicyLab"
ls policy
ls policy/Pi_0
sed -n '1,240p' policy/Pi_0/README.md
```

Install pi0-specific dependencies according to `policy/Pi_0/README.md`.

Common shape:

```bash
cd "${PARA_WORK}/RoboDojo/XPolicyLab/policy/Pi_0"
bash install.sh
```

If the pi0 policy uses a dedicated conda env, make the name match `POLICY_ENV`:

```bash
export POLICY_ENV=pi0
```

Update `experiments/pi0_organize_table/config.env` if the real env name differs.

## 10. Download Pi_0 Checkpoint

```bash
cd "${PARA_WORK}/RoboDojo"
conda activate RoboDojo
bash scripts/RoboDojo/download_ckpt.sh huggingface Pi_0
```

If Hugging Face is slow:

```bash
bash scripts/RoboDojo/download_ckpt.sh modelscope Pi_0
```

Check:

```bash
find XPolicyLab/policy/Pi_0 -maxdepth 3 -type d -iname "*ckpt*" -o -iname "*checkpoint*"
```

## 11. Configure Pi_0 Training Command

First inspect the real pi0 training entry:

```bash
cd "${PARA_WORK}/RoboDojo/XPolicyLab/policy/Pi_0"
ls
sed -n '1,240p' README.md
test -f train.sh && sed -n '1,220p' train.sh
```

If `train.sh` exists and matches XPolicyLab's standard policy wrapper, no change is needed.

If pi0 uses a custom command, edit this file:

```bash
vim "${PARA_WORK}/RoboDojo/experiments/pi0_organize_table/config.env"
```

Set `TRAIN_ENTRY` using the command from `policy/Pi_0/README.md`.

Template:

```bash
export TRAIN_ENTRY="python -u train.py --dataset_dir ${ORGANIZE_TABLE_DATA_DIR} --task organize_table --output_dir ${OUTPUT_ROOT} --base_ckpt ${PI0_BASE_CKPT} --run_name ${PI0_FINETUNED_CKPT}"
```

Do not trust the template blindly. Replace it with the exact Pi_0 command from XPolicyLab.

## 12. Tiny Training Smoke Test

```bash
cd "${PARA_WORK}/RoboDojo"
source experiments/pi0_organize_table/config.env
MAX_STEPS=100 bash experiments/pi0_organize_table/scripts/train_pi0.sh
```

Inspect the latest log:

```bash
tail -n 100 "$(ls -t "${LOG_ROOT}"/train_*.log | head -1)"
```

Smoke test passes if:

- data loader reads organize_table episodes
- pi0 forward/backward does not crash
- GPU memory is stable
- a checkpoint or training state is written

## 13. Full Fine-Tuning

Use `tmux` so the run survives browser or SSH disconnects.

```bash
cd "${PARA_WORK}/RoboDojo"
source experiments/pi0_organize_table/config.env
tmux new -s pi0_train
bash experiments/pi0_organize_table/scripts/train_pi0.sh
```

Detach:

```text
Ctrl-b
d
```

Reattach:

```bash
tmux attach -t pi0_train
```

## 14. Debug Eval Without Isaac Sim

Before spending time launching the simulator, test policy server wiring.

```bash
cd "${PARA_WORK}/RoboDojo/XPolicyLab/policy/Pi_0"
source "${PARA_WORK}/RoboDojo/experiments/pi0_organize_table/config.env"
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

Then unset debug mode:

```bash
unset EVAL_ENV_TYPE
```

## 15. Simulator Evaluation

Run 50 episodes:

```bash
cd "${PARA_WORK}/RoboDojo"
source experiments/pi0_organize_table/config.env
EVAL_NUM=50 bash experiments/pi0_organize_table/scripts/eval_pi0.sh
```

Summarize success rate:

```bash
bash experiments/pi0_organize_table/scripts/summarize_success.sh
cat eval_result/RoboDojo/_summary.md
```

Raw result JSONs:

```bash
find eval_result/RoboDojo/organize_table -name _result.json | sort
```

## 16. Backup Results Before Releasing the Instance

Choose a persistent destination supported by Paratera. Examples:

```bash
mkdir -p "${PARA_WORK}/pi0_organize_table_backup"
rsync -avh "${OUTPUT_ROOT}/" "${PARA_WORK}/pi0_organize_table_backup/outputs/"
rsync -avh "${LOG_ROOT}/" "${PARA_WORK}/pi0_organize_table_backup/logs/"
rsync -avh eval_result/RoboDojo/ "${PARA_WORK}/pi0_organize_table_backup/eval_result_RoboDojo/"
```

If Paratera provides object storage, shared storage, or a file browser download tool, copy this backup directory there before deleting/releasing the container.

## 17. Stop or Release the Instance

After confirming backups:

```bash
du -sh "${ROBODOJO_EXP_ROOT}" eval_result || true
ls -lah "${PARA_WORK}/pi0_organize_table_backup"
```

Then stop the container from the Paratera console. Do not release/delete it until you know which disks are persistent.

## 18. Common Issues

If `nvidia-smi` fails:

```bash
echo "The container does not see the GPU. Recreate the instance with GPU enabled or use a CUDA image."
```

If Isaac Sim fails because of Vulkan:

```bash
apt install -y libvulkan1 mesa-vulkan-drivers vulkan-tools
vulkaninfo | head
```

If XPolicyLab is empty:

```bash
cd "${PARA_WORK}/RoboDojo"
git submodule update --init --recursive XPolicyLab
```

If data download fails midway:

```bash
cd "${ROBODOJO_EXP_ROOT}/hf_cache/RoboDojo_organize_table_repo"
git lfs pull --include="data/RoboDojo/organize_table/arx_x5/data/**" --exclude=""
```

If eval cannot connect to the policy server:

```bash
ss -ltnp
```

Same-machine eval should usually use `localhost` / `127.0.0.1`.

