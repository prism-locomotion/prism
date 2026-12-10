# PRISM

Code for the paper **"PRISM: A gait-preserving Fourier motion prior for quadrupedal locomotion on complex terrain"**.

Project page: https://prism-locomotion.github.io

PRISM (phase-relation-invariant, shape-modulated) lets a Unitree Go2 keep the walk, the pace and the trot of real dogs
on slopes, stairs, blocks and rough ground. The phase relations between the limbs and the stride frequency form the
*gait identity* and are held fixed. The terrain policy adapts only the *motion shape*, that is, the amplitudes and
offsets of a Fourier latent command, and adds a bounded joint residual.

## Release status

The code is released in stages. Everything that defines the method and the experiments of the paper is public: the
networks, the observations, the rewards, the configurations with all weights and ranges, and the evaluation protocol.
The simulation runtime and the training scripts are **coming soon**.

| Part | Where | Status |
| --- | --- | --- |
| Per-part phase map | `prism/phase_map/`, `scripts/check_phase_map.py` | Released |
| Gait templates and gait metrics | `prism/gait/`, `scripts/label_gaits.py`, `scripts/check_gait_metrics.py` | Released |
| Fourier latent dynamics and command generator | `prism/fld/`, `prism/envs/skill/latent.py`, `prism/gait/command_generator.py`, `scripts/check_latent_command.py` | Released |
| Skill policy: observations, imitation rewards, configuration | `prism/envs/skill/` | Released |
| Terrain policy: gait identity and motion shape, gait rewards, configuration | `prism/envs/terrain/`, `prism/phase_map/online.py` | Released |
| Student controller: proprioceptive observations and network | `prism/envs/skill/skill_student_env.py`, `prism/envs/terrain/terrain_retrained_env.py`, `prism/rl/student.py` | Released |
| Base configuration (control, domain randomisation, noise), terrain generation, actor-critic network | `prism/envs/base/legged_robot_config.py`, `prism/envs/base/terrain.py`, `prism/rl/actor_critic.py` | Released |
| Evaluation protocol and gait metrics of rollouts | `scripts/eval_gait.py`, `scripts/collect_rollouts.py`, `scripts/gait_metrics.py` | Released |
| Simulation runtime of the Go2 environment, PPO, task registry | `prism/envs/base/legged_robot.py`, `prism/rl/ppo.py`, ... | Coming soon |
| Training and distillation scripts | `scripts/train.py`, `scripts/distill_*.py`, `scripts/train_fld.py`, ... | Coming soon |
| Retargeting of the dog motion capture | `prism/retarget/`, `scripts/retarget_dataset.py` | Coming soon |

The trained weights and the retargeted motion data are not released. The motion capture comes from two public datasets
(see [Datasets](#datasets)).

All released modules can be read on their own. The configurations, the networks, the per-part phase map, the gait
metrics and the latent command import without a simulator. The environments and the evaluation scripts need Isaac Gym
and the simulation runtime, which comes with the full release.

The released parts follow Sec. 4 and Sec. 5 of the paper.

- **Per-part phase map.** One Fourier phase, amplitude and offset per limb and for the torso with a shared stride
  frequency, and the phase relations between the limbs. It gives the gait templates and the phase-relation reward.
- **Gait templates and gait metrics.** Strides, touchdown phases, duty factors and stride-frequency laws of the dog data
  (`scripts/label_gaits.py`). Gait match, TF<sub>phase</sub>, JointSuccess, cost of transport and limb-motion
  similarity of a controller.
- **Fourier latent command.** The Fourier Latent Dynamics model (`prism/fld/fld.py`), the conversion between its
  phase, frequency, amplitude and offset and the policy observation (`LatentCodec`), and the command generator that
  maps a gait, a velocity command and the stride clock to the latent command.
- **Skill policy.** `prism/envs/skill/skill_env.py` tracks the retargeted dog motion on flat ground, conditioned on the
  latent command, with the imitation rewards and the reference state initialisation.
- **Terrain policy.** `prism/envs/terrain/terrain_env.py` shows how the gait identity is kept and the motion shape is
  adapted. The stride clock runs at the stride frequency of the dog data, the phases and frequencies of the latent
  command reach the skill policy unchanged, and the action of the terrain policy is a bounded modulation of the
  amplitudes and offsets plus a joint residual within ±0.5 rad. The same file holds the two gait rewards, the
  contact-template reward and the phase-relation reward computed online from the robot's own motion
  (`prism/phase_map/online.py`).
- **Student controller.** The student skill policy observes 0.4 s of proprioception and the latent command. The
  student terrain policy (`prism/rl/student.py`) encodes 1 s of proprioception with a 1D convolutional network and
  uses no height scan and no privileged quantity.
- **Evaluation.** `scripts/eval_gait.py` runs the terrain grid with fixed commands per gait, speed, terrain type and
  difficulty level, the yaw-rate tests and the stair corridor. `scripts/collect_rollouts.py` records the motion of the
  robot and `scripts/gait_metrics.py` computes the gait metrics of the paper from the recorded foot contacts.

To print the reward weights of a policy:

```python
from prism.envs.base.base_config import class_to_dict
from prism.envs.terrain.terrain_config import TerrainCfg
print(class_to_dict(TerrainCfg.rewards.scales))
```

## Datasets

PRISM learns from two public dog motion-capture datasets. Please download them from their sources and follow their
terms of use.

| Dataset | Source | Files used |
| --- | --- | --- |
| Dog motion capture of Zhang et al., "Mode-adaptive neural networks for quadruped motion control", SIGGRAPH 2018 | [AI4Animation, SIGGRAPH 2018](https://github.com/sebastianstarke/AI4Animation/tree/master/AI4Animation/SIGGRAPH_2018), raw data: [MotionCapture.zip](https://starke-consult.de/AI4Animation/SIGGRAPH_2018/MotionCapture.zip) | `MotionCapture.zip` (BVH) |
| Dog motion capture of Han et al., "Lifelike agility and play in quadrupedal robots using reinforcement learning and generative pre-trained models", Nature Machine Intelligence 2024 | [Tencent-RoboticsX/lifelike-agility-and-play](https://github.com/Tencent-RoboticsX/lifelike-agility-and-play) | `data/raw_mocap_data/*.bvh` |

The retargeting to the Go2 comes with the full release and expects the files in this layout:

```
data/MotionCapture.zip
data/lifelike-agility-and-play/data/raw_mocap_data/*.bvh
```
## Installation

The released code needs Python 3.8 or newer with NumPy and PyTorch. The checks need no GPU and no simulator. The environments were run with PyTorch 1.13.0 (CUDA 11.7) and Isaac Gym Preview 4 on Ubuntu 20.04.

```bash
git clone https://github.com/prism-locomotion/prism.git && cd prism
pip install -e .
```

Three checks run on synthetic signals and need no data:

```bash
python scripts/check_phase_map.py
python scripts/check_gait_metrics.py
python scripts/check_latent_command.py
```

The first one fits synthetic leg signals and prints the accuracy of the shared frequency and of the phases, and the
invariance of the relative phases to a time shift of the window. The second one generates the foot contacts of a walk,
a pace and a trot and scores each of them against the three gait templates. The third one reads back the frequency,
amplitude and offset of synthetic latent curves and checks that the shape modulation of the terrain policy leaves the
phases and frequencies of the latent command unchanged.

## Per-part phase map

The motion of each leg and of the torso is reduced to one curve by a fixed linear projection. A window of about one
second of the five curves is then described by one stride frequency that all parts share and by the phase, the
amplitude and the offset of every part. All phases refer to the end of the window, so that the map can be evaluated
online without future samples.

```python
import torch
from prism.phase_map import (PartSignalBuilder, HarmonicExtractor, build_part_signals, pairwise_phase_features,
                             template_from_windows, aligned_relative_phase)

dt, H = 0.02, 51                                    # 50 Hz, windows of 1.02 s
# joint positions and velocities (T, 12) in the order FL, FR, RL, RR with hip, thigh, calf for every leg,
# base linear and angular velocity (T, 3), gravity direction in the support frame (T, 2), base height above the ground (T,)
signals = build_part_signals(dof_pos, dof_vel, lin_vel, ang_vel, gravity_xy, rel_height, dt)
ends = torch.arange(H - 1, dof_pos.shape[0])        # every window ends at one of these frames

builder = PartSignalBuilder(leg_inputs="foot_pos").fit(signals, ends, H)   # projections, fitted once on reference motion
curves = builder.project(signals)                   # (T, 5), one curve per leg and one for the torso
par = HarmonicExtractor(H=H, dt=dt).extract(builder.windows(curves, ends, H))

f0 = par["f0"]                                      # shared stride frequency of every window in Hz
phase = par["phase"][:, :4, 0]                      # fundamental phase of FL, FR, RL, RR in cycles
relations = pairwise_phase_features(phase)          # inter-limb phase relations, invariant to a time shift of the window

template = template_from_windows(phase)             # phase relations of a gait from the windows of this gait
error = aligned_relative_phase(phase, template[None].expand_as(phase))["err"]   # deviation of every leg from the template
```

`par` also holds the amplitudes `amp`, the offsets `offset` and the relative residual of the fit `rel_residual` for
every part. `builder.state_dict()` stores the fitted projections, so that the same map can be applied to other motion,
for example to the motion of a controller in simulation.

## Gait metrics

The gait metrics are computed from the foot contacts and the measured motion of the robot and not from the per-part
phase map. A stride runs from one touchdown of the front-left foot to the next one. Its touchdown phases are the times
at which the three other feet touch down, as fractions of the stride.

```python
import numpy as np
from prism.gait.metrics import stride_metrics, tf_phase, trial_success, joint_success
from prism.gait.templates import dog_template, stride_frequency

# contact (T, 4) foot contacts of FL, FR, RL, RR, base_vel (T, 3) and yaw_rate (T,) of the base, sampled every dt seconds
states = np.zeros((len(contact), 13))
states[:, 7:10], states[:, 12] = base_vel, yaw_rate

m = stride_metrics(contact, states, dt, dog_template("pace"), "pace", stride_frequency("pace", 0.7))
m["gait_match"]                    # fraction of strides whose touchdown phases all lie within 0.125 cycles of the template
tf = tf_phase(m["strides"])        # fraction of stride time with a mean touchdown-phase deviation of at most 0.08 cycles
ok = trial_success(fell, distance, commanded_distance)   # no fall and at least 70 % of the commanded distance
joint_success(ok, tf)              # successful and TF_phase of at least 0.8
```

| Metric | Definition | Function |
| --- | --- | --- |
| Success | The robot does not fall and covers at least 70 % of the commanded distance. | `trial_success` |
| Gait match | Fraction of strides whose touchdown phases all lie within 0.125 cycles of the gait template. | `stride_metrics` |
| TF<sub>phase</sub> | Fraction of the stride time with a mean touchdown-phase deviation of at most 0.08 cycles. | `tf_phase` |
| JointSuccess | The trial is successful and has a TF<sub>phase</sub> of at least 0.8. | `joint_success` |
| Phase and duty error | Deviation of the touchdown phases and of the duty factors from the gait template. | `stride_metrics` |
| Cost of transport | Sum of the absolute joint powers divided by weight times distance. | `cost_of_transport` |
| Limb-motion similarity | Motion of each leg over one of its cycles against a reference cycle, as the error of the foot path and the correlation of the joint trajectories. | `prism/gait/profiles.py` |

`prism/gait/templates.py` holds the gait templates of the dog data as they are reported in the paper. To build
templates from other contact data, use `extract_strides` and `build_templates` in `prism/gait/labeling.py`.

## Citation

```bibtex
@misc{xu2026prism,
  title        = {PRISM: A gait-preserving Fourier motion prior for quadrupedal locomotion on complex terrain},
  author       = {Xu, Haozhe and Sang, Hongrui and Feng, Wenhao and Dong, Chenhui and Zhao, Yifei and Wang, Zhipeng and He, Bin},
  year         = {2026},
  howpublished = {\url{https://prism-locomotion.github.io}}
}
```

## Licence and acknowledgements

The code is released under the BSD 3-Clause licence (`LICENSE`).

The base configuration, the terrain generation and the actor-critic network follow [legged_gym](https://github.com/leggedrobotics/legged_gym) and [rsl_rl](https://github.com/leggedrobotics/rsl_rl) (BSD 3-Clause, ETH Zurich and NVIDIA). Their licence texts are in `licenses/`. `prism/fld/` is a re-implementation of Fourier Latent Dynamics (Li et al., ICLR 2024,
[mit-biomimetics/fld](https://github.com/mit-biomimetics/fld)). The leg dimensions of the Go2 follow the robot description of
[unitree_ros](https://github.com/unitreerobotics/unitree_ros). The gait templates were measured on the dog motion
capture of Zhang et al. (SIGGRAPH 2018) and of Han et al. (2024), see [Datasets](#datasets).
