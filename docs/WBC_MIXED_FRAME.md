# TCP frames in Flat and WBC

[中文](WBC_MIXED_FRAME_CN.md) · [Analysis](../PROJECT_ANALYSIS_CN.md)

| Component | WF Flat | WF WBC |
|---|---|---|
| X/Y | Relative to the arm base | Relative to the arm base |
| Z | Relative to the arm base | World height minus the environment-origin Z |
| Quaternion | Relative to the arm base, wxyz | Relative to the arm base, wxyz |

The mixed position combines local X/Y with world height. It is not a single rigid-frame vector: converting it requires the arm-base rotation and world position, including tilt. The analysis derives this conversion.

Target generation, TCP feedback, normalization and deployment must agree. Checkpoint restore checks the saved `world_height` convention and action mapping before resuming.

The inherited platform WBC command generator can derive orientation components from target direction. WF uses its own `TcpPoseCommand` and FK workspace targets; those inherited orientation rules do not describe every WF task.
