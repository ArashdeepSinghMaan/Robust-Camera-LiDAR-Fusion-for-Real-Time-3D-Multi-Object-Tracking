# Calibration

* **Intrinsics** `K` come from `sensor_msgs/CameraInfo` (calibrate with `camera_calibration` or a checkerboard plus OpenCV).
* **Extrinsics** are published as static TF `base_link -> lidar_link` and `base_link -> camera_optical_frame`.
  The fusion node composes `T_cam_lidar = T_cam_base · T_base_lidar` from TF, so no matrix is hard-coded.
* Transform: `P_c = R P_l + t`; projection `u = f_x X_c/Z_c + c_x`, `v = f_y Y_c/Z_c + c_y`.
* Recommended target-based method: a checkerboard or ArUco board with plane/edge correspondences (e.g. `direct_visual_lidar_calibration`).
  Check the result by overlaying projected points on the image (`results/plots/camera_projection.png` shows the same overlay
  on the synthetic rig).

## Sensitivity (measured, synthetic benchmark)

See `results/metrics/calibration_sweep.csv` and `results/plots/calibration_sweep.png`. An extrinsic rotation error
is injected into the fusion node only (the simulator keeps the true rig), with a random axis and fixed seed.
How much each error degrades MOTA/HOTA is reported in the README's results section.
