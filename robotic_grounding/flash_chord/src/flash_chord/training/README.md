# Training package

PPO and FlashSAC are peer learners built on the same Warp/JAX environment boundary.

| Path | Responsibility |
| --- | --- |
| `environment.py` | Algorithm-neutral vector environment and transition types |
| `checkpoint.py` | Safetensors PyTree serialization and restoration |
| `checkpoint_metadata.py` | Saved config and exact policy, object-joint, and critic input descriptions |
| `ppo/` | PPO network, rollout, update, learner, runner, and evaluation |
| `flash_sac/` | FlashSAC network, replay, exploration, update, learner, runner, and evaluation |
| `ppo_xpu/`, `flash_sac_xpu/` | Torch ports of the PPO and FlashSAC stacks for Intel XPU (see below) |

Both learners index logs and checkpoints by cumulative control-step environment transitions. Physics substeps do
not advance this counter.

FlashSAC writes independent files:

| File | Contents |
| --- | --- |
| `policy_<steps>.safetensors` | Actor state and required current metadata for evaluation |
| `state_<steps>.safetensors` | Complete learner state for resume |
| `replay_<steps>.safetensors` | Optional replay snapshot |

A state-only resume starts with empty replay unless a matching replay snapshot is explicitly configured. Policy
files are evaluation artifacts and are not resumable training state.

All new checkpoints contain the complete saved configuration and explicit runtime input descriptions. Missing or
incompatible descriptions are rejected, and older configuration layouts are not migrated.

## Torch XPU ports

`ppo_xpu/` and `flash_sac_xpu/` are torch ports whose tests mirror the JAX suites under `tests/training/ppo/` and
`tests/training/flash_sac/`. Each mirror test runs on `cpu` and `xpu`, and skips `xpu` only when XPU is unavailable.
Accepted deviations from the JAX code:

- RNG: `jax.random` key splitting is replaced by a CPU `torch.Generator` (and the global torch RNG for network init).
  Sampled values do not match JAX bit for bit.
- Control flow: `jax.jit` and `lax.scan` become plain Python; `lax.cond` becomes per-leaf `torch.where`.
- Normalization: state is updated in place and returned as the same object. Buffers are named `running_mean` and
  `running_variance`.
- Networks: `distrax` becomes `torch.distributions`; network initialization is lazy (the first forward pass creates
  the layers).
- Serialization: checkpoints use `torch.save(..., weights_only=True)` instead of safetensors, since safetensors is not
  installed in the torch environment. The PPO learner file is `learner.pt`, and the runner writes `model_N.pt`.
- Tests: `importorskip` guards for JAX and safetensors are removed; the PPO evaluation test gained device
  parametrization.
- Device: the PPO runner takes its device from the environment (`vec_env.device`), so the `cuda:0` config default is
  not resolved there. The FlashSAC runner maps `cuda:0` to `xpu:0`.

Run the focused tests with:

```bash
pytest tests/training tests/test_configuration.py -q
```

Known failing tests in the torch suites (kept visible, not skipped):

- `flash_sac_xpu/test_flash_sac_network.py`: fp16 cases (`test_eval_forward_matches_jax` and
  `test_training_forward_matches_jax_and_updates_statistics` with `actor_upstream_f16` and `critic_f16`), on cpu and xpu.
  fp16 is out of scope for now.
- `flash_sac_xpu/test_flash_sac_replay.py`: `test_mixer_memory_accounting_and_allocation_shapes_are_exact` and
  `test_float16_observation_storage_fits_ten_million_dexmate_transitions_and_samples_float32` need `replay_memory`, which
  exists only in JAX. `test_capacity_dominant_observation_leaves_allocate_before_smaller_payloads` fails because the
  allocation order differs.
- `flash_sac_xpu/test_flash_sac_update.py`: `test_categorical_target_matches_torch_and_is_gradient_stopped[cpu-False]`
  and `[cpu-True]`, a float32 sum-to-one check off by 2.4e-7 against `atol=1e-7`. Tolerance unchanged, pending a decision.
- `flash_sac_xpu/test_flash_sac_learner.py`: `test_nonfinite_critic_skips_only_adam_but_keeps_attempt_side_effects[xpu]`.
  XPU replay sampling draws different indices than CPU, so the non-finite row is not sampled.

Skipped:

- `flash_sac_xpu/test_flash_sac_reward_normalization.py`: checkpoint round-trip, because `safetensors` is not installed in
  the torch environment.

End-to-end status: not yet verified. The motion data under `src/flash_chord/assets/human_motion_data/` is missing, and
`scripts/train_flash_sac.py` and `scripts/train_rl.py` import JAX and have no torch path.

## Acknowledgements

### FlashSAC

Our JAX implementation is ported from [Holiday Robotics' FlashSAC](https://github.com/Holiday-Robot/FlashSAC),
by [Kim et al. (2026)](https://arxiv.org/abs/2604.04539). See the [upstream license notice](flash_sac/NOTICE).

```bibtex
@article{kim2026flashsac,
  title={{FlashSAC}: Fast and Stable Off-Policy Reinforcement Learning for High-Dimensional Robot Control},
  author={Kim, Donghu and Lee, Youngdo and Park, Minho and Kim, Kinam and
          Nahendra, I Made Aswin and Seno, Takuma and Min, Sehee and Palenicek, Daniel and
          Vogt, Florian and Kragic, Danica and Peters, Jan and Choo, Jaegul and Lee, Hojoon},
  journal={arXiv preprint arXiv:2604.04539},
  year={2026},
  url={https://arxiv.org/abs/2604.04539}
}
```

### PPO

Our PPO implementation follows [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347).

```bibtex
@article{schulman2017proximal,
  title={Proximal Policy Optimization Algorithms},
  author={Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
  journal={arXiv preprint arXiv:1707.06347},
  year={2017},
  url={https://arxiv.org/abs/1707.06347}
}
```
