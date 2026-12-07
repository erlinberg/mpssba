# MPSSBA (Matrix Product State Spectral Bias Analysis)

MPSSBA is a JAX/Quimb research pipeline for training Matrix Product States (MPS) and n-ary Tree Tensor Networks (TTN) on masked Walsh-Hadamard Transform (WHT) / Pauli-Z expectation objectives and analyzing their correlation learning dynamics.

## Repository Structure

```text
mpssba/
├── mpssba/
│   ├── physics.py            # Pauli-Z expectations and WHT loss for MPS and TTN
│   ├── masks.py              # Hamming weight, correlation length, and 2-body masks
│   ├── generators.py         # Target distributions and MPS/TTN initializers
│   ├── trainer.py            # Quimb TNOptimizer + JAX pure_callback JIT reuse
│   ├── batch_runner.py       # Multi-seed batch runs and checkpoint continuation
│   ├── post_processor.py     # WHT trajectories, covariance errors, and mass metrics
│   ├── metrics.py            # Hamming/correlation mass and path-length covariance errors
│   ├── config.py             # Dataclass configuration and run directory setup
│   ├── visualization/        # RunDataLoader and matplotlib/scienceplots figures
│   └── tui/                  # Textual TUI for interactive run and plot selection
├── scripts/
│   ├── run_pipeline.py       # Main training + post-processing entrypoint
│   ├── postprocess.py        # Recompute post-processed metrics for existing runs
│   └── plot.py               # CLI / TUI plotting entrypoint
├── configs/
│   └── config.example.json   # Example experiment configuration
└── tests/
    └── test_physics.py       # Unit tests for Pauli-Z WHT physics and masks
```

## Installation

Requires Python 3.10+. `mpssba` relies on [`qfso`](https://github.com/mattia-robbiano/qfso) (for target distribution generation and WHT utilities), so install it into your virtual environment before installing `mpssba`.

```bash
# CPU installation (default)
pip install -e .

# Optional: CUDA 13 JAX support
pip install -e ".[cuda]"
```

## Configuration

Experiments are configured via JSON (`configs/config.example.json`):

```json
{
    "model": {
        "n_qubits": 12,
        "bond_dim": 64
    },
    "training": {
        "masking": {
            "type": "corr_2body",
            "value": 12
        },
        "epochs": 200,
        "tolerance": 1e-17,
        "record_every": 1
    },
    "dist": {
        "method": "boltzmann",
        "seed": 34321,
        "kwargs": {
            "target_entropy": 0.45
        }
    },
    "init": {
        "method": "rnd_full",
        "kwargs": {}
    },
    "batch": {
        "runs": 10,
        "postfix": "_run{run_idx}",
        "run_continue": false,
        "previous_run_path": "results/runs/run1"
    }
}
```

- `training.masking.type`: `hamming`, `correlation`, `corr_2body`, `corr_2body_lower`, or `corr_2body_exact`.
- `dist.method`: `boltzmann` or `uniform`.
- `init.method`: `rnd_full`, `rnd_fact`, `uniform`, `from_pickle` (uses `kwargs.file_path`), or `nttn_rnd_full` (uses `kwargs.structure`).
- `batch.postfix`: Suffix template formatted with `{run_idx}` across batch seeds.

## Usage

```bash
# 1. Run training + post-processing (writes to results/runs/<timestamp>_<signature>/)
python scripts/run_pipeline.py --config configs/config.example.json

# 2. Recompute post-processed metrics without retraining
python scripts/postprocess.py --all

# 3. Plot via CLI or launch the interactive TUI (omit --runs)
python scripts/plot.py --runs results/runs/<run_dir>
python scripts/plot.py
```

## Testing

```bash
python -m unittest tests/test_physics.py -v
```
