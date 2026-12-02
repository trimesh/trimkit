# Where the UR10 example's geometry comes from

`ur10.json`, `ur10.glb` and `ur10.webp` (written by `docs/record_ur10.py`) hold meshes derived from two
robot descriptions, fetched by `robot_descriptions`:

- The UR10e arm: the collision meshes and kinematics of
  [UniversalRobots/Universal_Robots_ROS2_Description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description)
  at 22f055da2fa7e2158254426107d1f257fd56aebb, under the BSD-3-Clause license in `LICENSE-ur_description`
  beside this file.
- The Robotiq 2F-85 gripper: the collision meshes of
  [a-price/robotiq_arg85_description](https://github.com/a-price/robotiq_arg85_description) at
  a65190bdbb0666609fe7e8c3bb17341e09e81625, which ships no license file. Its `package.xml` declares
  `<license>BSD</license>`.

The cubby and the block are boxes of our own.
