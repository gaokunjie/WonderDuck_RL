| 索引 | 名称 | 单位 | 原始范围/观测值 | 归一化方式 | 数据来源 |
|---:|---|---|---|---|---|
| 0 | `base_ang_vel_x` | rad/s | 无硬界; baseline观测范围 [-0.500, 0.406] | policy running obs_normalizer (均值/标准差, 随ONNX baked) | robot.data.root_link_ang_vel_b / IMU体坐标角速度 |
| 1 | `base_ang_vel_y` | rad/s | 无硬界; baseline观测范围 [-1.137, 0.665] | policy running obs_normalizer (均值/标准差, 随ONNX baked) | robot.data.root_link_ang_vel_b / IMU体坐标角速度 |
| 2 | `base_ang_vel_z` | rad/s | 无硬界; baseline观测范围 [-0.081, 0.090] | policy running obs_normalizer (均值/标准差, 随ONNX baked) | robot.data.root_link_ang_vel_b / IMU体坐标角速度 |
| 3 | `projected_gravity_x` | unitless | [-1, 1]（单位向量分量；数学界） | policy running obs_normalizer | robot.data.projected_gravity_b / IMU重力方向 |
| 4 | `projected_gravity_y` | unitless | [-1, 1]（单位向量分量；数学界） | policy running obs_normalizer | robot.data.projected_gravity_b / IMU重力方向 |
| 5 | `projected_gravity_z` | unitless | [-1, 1]（单位向量分量；数学界） | policy running obs_normalizer | robot.data.projected_gravity_b / IMU重力方向 |
| 6 | `joint_pos_rel_left_hip_yaw` | rad | physical-HOME [-0.4430, 0.5343]; baseline观测 [-0.1039, 0.0014] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 7 | `joint_pos_rel_left_hip_roll` | rad | physical-HOME [-0.6245, 0.5274]; baseline观测 [-0.0044, 0.4269] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 8 | `joint_pos_rel_left_hip_pitch` | rad | physical-HOME [-1.5333, 1.1371]; baseline观测 [0.0048, 0.2884] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 9 | `joint_pos_rel_left_knee` | rad | physical-HOME [-1.2217, 1.2915]; baseline观测 [0.0046, 0.5387] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 10 | `joint_pos_rel_left_ankle` | rad | physical-HOME [-1.8352, 0.8352]; baseline观测 [-0.0603, 0.2366] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 11 | `joint_pos_rel_neck_pitch` | rad | physical-HOME [-2.6800, 0.5488]; baseline观测 [-0.0597, 0.0392] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 12 | `joint_pos_rel_head_pitch` | rad | physical-HOME [-1.9205, 1.0989]; baseline观测 [-0.2400, 0.0102] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 13 | `joint_pos_rel_head_yaw` | rad | physical-HOME [-2.0944, 2.0944]; baseline观测 [-0.0000, 0.3972] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 14 | `joint_pos_rel_head_roll` | rad | physical-HOME [-0.2967, 0.2967]; baseline观测 [0.0000, 0.2321] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 15 | `joint_pos_rel_right_hip_yaw` | rad | physical-HOME [-0.5343, 0.3383]; baseline观测 [-0.0026, 0.1413] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 16 | `joint_pos_rel_right_hip_roll` | rad | physical-HOME [-0.5274, 0.6245]; baseline观测 [-0.0068, 0.4395] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 17 | `joint_pos_rel_right_hip_pitch` | rad | physical-HOME [-1.1371, 1.5333]; baseline观测 [-0.1452, 0.0670] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 18 | `joint_pos_rel_right_knee` | rad | physical-HOME [-1.2915, 1.2217]; baseline观测 [-0.3007, 0.0874] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 19 | `joint_pos_rel_right_ankle` | rad | physical-HOME [-0.8352, 1.8352]; baseline观测 [-0.1505, 0.0590] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 20 | `joint_vel_left_hip_yaw` | rad/s | 无硬界; baseline观测 [-0.136, 0.129] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 21 | `joint_vel_left_hip_roll` | rad/s | 无硬界; baseline观测 [-0.468, 0.530] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 22 | `joint_vel_left_hip_pitch` | rad/s | 无硬界; baseline观测 [-0.820, 2.707] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 23 | `joint_vel_left_knee` | rad/s | 无硬界; baseline观测 [-0.493, 0.589] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 24 | `joint_vel_left_ankle` | rad/s | 无硬界; baseline观测 [-2.061, 0.738] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 25 | `joint_vel_neck_pitch` | rad/s | 无硬界; baseline观测 [-2.117, 1.420] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 26 | `joint_vel_head_pitch` | rad/s | 无硬界; baseline观测 [-1.714, 0.857] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 27 | `joint_vel_head_yaw` | rad/s | 无硬界; baseline观测 [-0.382, 0.497] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 28 | `joint_vel_head_roll` | rad/s | 无硬界; baseline观测 [-0.229, 0.290] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 29 | `joint_vel_right_hip_yaw` | rad/s | 无硬界; baseline观测 [-0.157, 0.200] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 30 | `joint_vel_right_hip_roll` | rad/s | 无硬界; baseline观测 [-0.430, 0.486] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 31 | `joint_vel_right_hip_pitch` | rad/s | 无硬界; baseline观测 [-2.709, 0.795] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 32 | `joint_vel_right_knee` | rad/s | 无硬界; baseline观测 [-0.630, 0.628] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 33 | `joint_vel_right_ankle` | rad/s | 无硬界; baseline观测 [-0.491, 2.033] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 34 | `last_residual_left_hip_yaw` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 35 | `last_residual_left_hip_roll` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 36 | `last_residual_left_hip_pitch` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 37 | `last_residual_left_knee` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 38 | `last_residual_left_ankle` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 39 | `last_residual_neck_pitch` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 40 | `last_residual_head_pitch` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 41 | `last_residual_head_yaw` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 42 | `last_residual_head_roll` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 43 | `last_residual_right_hip_yaw` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 44 | `last_residual_right_hip_roll` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 45 | `last_residual_right_hip_pitch` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 46 | `last_residual_right_knee` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 47 | `last_residual_right_ankle` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 48 | `phase_init` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 49 | `phase_A_transfer` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 50 | `phase_A_hold` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 51 | `phase_B_transfer` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 52 | `phase_B_hold` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 53 | `phase_B_return` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 54 | `phase_A_hold2` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 55 | `phase_A_return` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 56 | `phase_center` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 57 | `sA` | progress | [0, 1] | policy running obs_normalizer | 冻结schedule sA |
| 58 | `sB` | progress | [0, 1] | policy running obs_normalizer | 冻结schedule sB |