---
library_name: unitree-rl
pipeline_tag: robotics
license: apache-2.0
tags:
- unitree
- unitree-g1-29dof
- mjlab
- reinforcement-learning
- onnx
- mimic
---

# unitree-g1-29dof-jumpingjacks

Unitree **g1** policy for the `Unitree-G1-JumpingJacks` task, trained with
[mjlab](https://github.com/mujocolab/mjlab) through [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)
(PPO, RSL-RL).

The policy tracks the reference motion in `params/motion.npz`; the controller replays it, so both files must stay together.

## Files

- `exported/policy.onnx`: the policy, run at 50 Hz. Its ONNX `metadata_props` carry the
  joint names, PD gains, default pose and observation layout.
- `params/deploy.yaml`: the configuration Unitree's C++ controller loads next to the policy (generated from the ONNX metadata and `params/env.yaml` by `push_to_hub.py`).
- `params/env.yaml`, `params/agent.yaml`: the full training environment and PPO settings.
- `config.json`: the robot folder, training framework, task and source revision.

## Inputs and outputs

- **Input** `obs`: 154 floats, in this order:
  1. `motion_command`: 58 values
  2. `motion_anchor_ori_b`: 6 values
  3. `base_ang_vel`: 3 values
  4. `joint_pos_rel`: 29 values
  5. `joint_vel_rel`: 29 values
  6. `last_action`: 29 values
- **Output** `actions`: 29 joint position actions. Each target is
  `offset + scale * action`, with `offset` and `scale` per joint in `params/deploy.yaml`.

## Deploy

Test in simulation ([unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)) before the real robot.

```bash
git clone https://github.com/unitreerobotics/unitree_rl_mjlab
cd unitree_rl_mjlab/deploy/robots/g1
hf download kramp/unitree-g1-29dof-jumpingjacks --local-dir config/policy/mimic/unitree-g1-29dof-jumpingjacks
# add a Mimic state with policy_dir: config/policy/mimic/unitree-g1-29dof-jumpingjacks/ and motion_file to config/config.yaml
mkdir -p build && cd build && cmake .. && make   # requires unitree_sdk2
./g1_ctrl --network=lo   # start unitree_mujoco first; on the robot: --network <ethernet interface>
```
