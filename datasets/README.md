# Datasets

## Synthetic benchmark (used for all results in this repo)
`python3 scripts/generate_dataset.py` writes `datasets/synthetic/<scenario>_<condition>.pkl` (~0.8 GB, not committed).
It is fully deterministic (seeded), so the results can be reproduced exactly.

## Real data (next step)
To evaluate on KITTI tracking or nuScenes, replace the simulator with a loader that yields, per frame:
`T_world_base` (from oxts / ego_pose), the LiDAR scan in the LiDAR frame, 2D detections from the real
`camera_detector_node` (or recorded YOLO outputs), and GT in `base_link`. Then call `cltrack.pipeline.run_sequence`.
The KITTI calibration files give `Tr_velo_to_cam`, `R0_rect` and `P2`, which map onto `T_cam_lidar` and `K`.
Typical candidates: KITTI tracking (proof of concept), then nuScenes for a larger evaluation.
