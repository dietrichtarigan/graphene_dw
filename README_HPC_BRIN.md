# BRIN Mahameru HPC workflow for `graphene_dw`

This document defines a BRIN-safe workflow for the graphene-like tight-binding project.

Repository URL used in this workflow:

- `https://github.com/dietrichtarigan/graphene_dw.git`

## Non-negotiable rules

- Never run real simulations on the login node.
- Use the login node only for SSH, editing, module loading, environment preparation, file management, job submission, and queue inspection.
- Interactive testing must happen only after entering a compute node with `srun --partition=interactive --pty /bin/bash`.
- Production-style execution must use `sbatch`.
- All serious outputs must go to scratch, not the home directory.
- Jupyter is not part of this workflow.

## Default scratch layout

Use this scratch root:

`/mgpfs/home/dtarigan/_scratch/graphene_dw/`

Recommended subfolders:

- `env/` for the Python environment
- `logs/` for stdout/stderr logs
- `results/` for HDF5 outputs
- `figures/` for plots
- `tasks/` for pilot sweep tables
- `tmp/` for temporary files

## Phase A: login node only

Safe actions on the login node:

1. SSH login.
2. Load the module used for environment preparation.
3. Run the environment setup script.
4. Create scratch folders.
5. Generate the pilot task table.
6. Submit jobs with `sbatch`.
7. Inspect the queue with `squeue --me`.
8. Inspect job history with `sacct`.
9. Cancel a job with `scancel JOBID`.

Do **not** run heavy Python simulations on the login node.

### Quick GitHub-based preparation (login node only)

```bash
export BRIN_SCRATCH_ROOT=/mgpfs/home/dtarigan/_scratch/graphene_dw
mkdir -p "$BRIN_SCRATCH_ROOT"

# Clone once (or update later with git -C ... pull --ff-only)
git clone https://github.com/dietrichtarigan/graphene_dw.git "$BRIN_SCRATCH_ROOT/src/graphene_dw"
cd "$BRIN_SCRATCH_ROOT/src/graphene_dw"

# One-command login-node preparation: module load + env setup + pilot task table
bash scripts/login_prepare_brin.sh
```

This is safe on the login node because it only prepares code/environment/tasks and does not launch simulation compute.

## Phase B: interactive smoke test

1. From the login node, request a compute node:

```bash
srun --partition=interactive --pty /bin/bash
```

2. Inside the interactive compute node, run the smoke test script:

```bash
bash scripts/run_interactive_smoketest.sh
```

This runs only a very small validation case and writes outputs under scratch.

## Phase C: short batch validation

Submit the pilot validation job:

```bash
sbatch scripts/submit_validation_short.sh
```

This job should:
- load the module
- activate the scratch environment
- run a small validation case
- write outputs and logs into scratch
- exit cleanly with a nonzero code if the validation fails

## Phase D: pilot sweep with SLURM array

1. Generate the pilot task table:

```bash
python scripts/make_task_table.py --config configs/hpc_pilot_sweep.yaml
```

2. Submit the array job:

```bash
sbatch scripts/submit_pilot_array.sh
```

3. Monitor the queue:

```bash
squeue --me
sacct
```

4. Cancel if needed:

```bash
scancel JOBID
```

Each array task should correspond to one parameter point and write one HDF5 result file.

## Environment setup

The repository provides `scripts/setup_env_brin.sh` for login-node environment preparation. It loads the selected module, creates a scratch-local environment, and installs the Python package without root privileges.

Recommended module choice:

- `Anaconda/3-2023.09-0`

Optional alternate module:

- `bioinformatics/python/3.10.14`

If the alternate module does not satisfy the project’s Python requirement, use the Anaconda module.

## Typical workflow summary

### Login node

- edit files
- run environment setup
- generate task table
- submit batch jobs
- monitor jobs

Minimal login-node command sequence:

```bash
export BRIN_SCRATCH_ROOT=/mgpfs/home/dtarigan/_scratch/graphene_dw
git clone https://github.com/dietrichtarigan/graphene_dw.git "$BRIN_SCRATCH_ROOT/src/graphene_dw"
cd "$BRIN_SCRATCH_ROOT/src/graphene_dw"
bash scripts/login_prepare_brin.sh

# Submit pilot validation
sbatch scripts/submit_validation_short.sh

# Submit pilot array sweep
sbatch scripts/submit_pilot_array.sh

# Monitor
squeue --me
sacct
```

### Interactive compute node

- run `scripts/run_interactive_smoketest.sh`
- inspect quick validation output

### Batch compute node

- run `scripts/submit_validation_short.sh`
- run `scripts/submit_pilot_array.sh`
- inspect outputs in scratch

## Output locations

Use scratch by default for all serious runs:

- validation results: `/mgpfs/home/dtarigan/_scratch/graphene_dw/results/...`
- pilot sweep results: `/mgpfs/home/dtarigan/_scratch/graphene_dw/results/...`
- logs: `/mgpfs/home/dtarigan/_scratch/graphene_dw/logs/...`
- generated task table: `/mgpfs/home/dtarigan/_scratch/graphene_dw/tasks/...`

## Failure discipline

The scripts are designed to fail loudly when misused:

- heavy compute scripts refuse to run without a SLURM allocation when practical
- finished outputs are skipped
- temporary files are renamed atomically
- parameter metadata is stored in each output file

## Monitoring commands

- `squeue --me`
- `sacct`
- `scancel JOBID`

These are the primary commands to track and manage BRIN jobs.

## Command safety matrix

### Safe on login node

- `bash scripts/login_prepare_brin.sh`
- `bash scripts/setup_env_brin.sh`
- `python scripts/make_task_table.py --config configs/hpc_pilot_sweep.yaml`
- `sbatch scripts/submit_validation_short.sh`
- `sbatch scripts/submit_pilot_array.sh`
- `squeue --me`
- `sacct`
- `scancel JOBID`
- `python scripts/check_results.py --results-dir ... --task-table ...`

### Run only after `srun --partition=interactive --pty /bin/bash`

- `bash scripts/run_interactive_smoketest.sh`
- `python scripts/run_point.py ...`

### Run only through `sbatch`

- `scripts/submit_validation_short.sh`
- `scripts/submit_pilot_array.sh`
