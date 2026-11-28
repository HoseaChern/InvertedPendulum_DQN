# InvertedPendulum_DQN

[中文](README.md) | English

Repository: <https://github.com/HoseaChern/InvertedPendulum_DQN>

A from-scratch DQN implementation on `gymnasium`'s `CartPole-v1`, with reproducible training, evaluation, analysis and report material. The code is organised around formulas: each algorithm module maps to the Bellman optimality equation, TD target, Huber loss, replay, or target network.

## Status

The implementation, tests, training and evaluation entry points are complete; the E0-E8 experiment matrix has finished. The E0 baseline reaches a 100-episode test mean of 500 on all five seeds. E1 (Double DQN disabled) also solves the task, but has a larger `max_q - mean_q` gap and higher Huber loss. E5 (target sync 100) converges fastest at 40k-60k steps. E2 (`gamma=0.95`) reaches about 499 with `best.pt` but fails completely with `last.pt`. E3 (`lr=1e-4`) succeeds on only 2/3 seeds. A tuned PD baseline also reaches 500, which confirms that full-state feedback is easy on CartPole. The stage animation is at `docs/figures/cartpole_stages.gif` and `.mp4`; the LaTeX report is at `docs/report/report.pdf`.

Confirmed environment facts:

| Item | Value | Evidence |
|---|---|---|
| Environment | `CartPole-v1`, at most 500 steps | `gymnasium 1.4.0` |
| Observation | `float32`, shape `(4,)` | `tests/test_env_api.py` |
| Action | `Discrete(2)` | same |
| Reward | `+1` per step, including the terminal step | Gymnasium docs and source |
| Layout | flat layout with `dqn/` at repository root | `pyproject.toml` |

## Conventions

- Python 3.12, dependencies locked by `uv`, global `hardlink` mode to reuse the cache.
- Runtime dependencies are only `gymnasium`, `numpy`, `pyyaml` and `torch`; plotting, testing and linting live in the dev group.
- No `stable-baselines3` and no `pygame`; the algorithm core remains traceable to formulas line by line.
- `dqn/` is decoupled from the environment; CartPole is attached only through an environment adapter, leaving an interface for the future two-wheel balancing car.
- Training output goes to `out/`; archived results go to `experiments/logs/`.

## Layout

```text
InvertedPendulum_DQN/
├── pyproject.toml      uv project and tool configuration
├── uv.lock             locked dependencies
├── dqn/                algorithm core and command-line entries
│   ├── core/           Q-network, replay, target and optimisation
│   ├── envs/           environment contract and CartPole adapter
│   ├── training/       training loop and rollout
│   └── evaluation/     evaluation, reporting, plotting, animation
├── baselines/          PD classical-control baseline
├── tuning/             FishBot gain-tuning interface, non-mainline
├── configs/            YAML training configurations
├── tests/              formula-level and environment contract tests
├── docs/               design, reproduction, experiments, report and figures
├── experiments/
│   ├── logs/           read-only archive
│   └── run/            mutable output, not tracked
└── out/                checkpoints and training logs, not tracked
```

## Environment note

The shell on this machine injects ROS 2's `PYTHONPATH`; its pytest plugin fails when importing `yaml`. Run tests with:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
```

The variable only affects pytest plugin autoloading; it does not change project dependencies.

## Documentation

Start at `docs/index.md`: theory in `docs/design.md`, commands in `docs/reproduction.md`, measurements in `docs/experiments.md`, the two-wheel interface and tuning plan in `docs/fishbot-extension.md`. The LaTeX report is `docs/report/report.tex`; the compiled PDF is `docs/report/report.pdf`.

## License

Apache License 2.0. See `LICENSE`.
