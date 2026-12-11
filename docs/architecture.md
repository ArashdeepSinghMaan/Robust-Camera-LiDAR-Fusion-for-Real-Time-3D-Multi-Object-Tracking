# Architecture

The algorithms live in a ROS-independent Python package, `perception_core/cltrack`. The ROS 2 nodes in
`ros2_ws/src` are thin wrappers around it, so the same code runs in the offline benchmark and on the robot.

| Module | File | ROS 2 node | Topic in -> out |
|---|---|---|---|
| YOLO detection | (Ultralytics / TensorRT) | `camera_detector_node` | `/camera/image_raw` -> `/camera/detections` (vision_msgs/Detection2DArray) |
| LiDAR pipeline | `cltrack/lidar.py` | `lidar_processor_node` | `/lidar/points` -> `/lidar/objects` |
| Projection + association + fusion | `cltrack/fusion.py`, `geometry.py`, `camera.py` | `fusion_node` | detections + objects + `/tf` -> `/fused/objects` |
| KF tracking + lifecycle + ego motion | `cltrack/tracker.py` | `tracker_node` | `/fused/objects` + `odom<-base_link` TF -> `/tracked_objects` |
| RViz markers | – | `visualization_node` | `/tracked_objects` -> `/tracked_objects/markers` |
| Dynamic obstacles | – | `dynamic_map_node` | `/tracked_objects` -> `/dynamic_obstacles` (OccupancyGrid), `/dynamic_obstacles_cloud` |
| Metrics | `cltrack/metrics.py` | – | offline |
| Simulator | `cltrack/sim.py` | – | offline benchmark generator |

## Data flow per frame

1. **LiDAR:** points go to `base_link` (TF), then ROI crop, RANSAC ground plane (constrained to ±12° tilt, least-squares refined),
   points above the max object height are dropped, then 0.12 m voxel grid, radius-outlier removal, and Euclidean clustering
   (z compressed ×0.45 so sparse beam rows on far objects connect). Each cluster gets a minimum-area box, is extended to the
   ground, gets a size-based class prior, and a confidence based on point count.
2. **Fusion:** cluster points are projected with `p = K[R|t]P`. A camera box × cluster cost
   `C = 0.35(1−IoU) + 0.25·depth + 0.15·class + 0.25(1−fraction inside)` is computed, gated on ≥3 points inside, IoU>0.05 and
   relative depth difference <0.6, then solved with the Hungarian algorithm (accepted if C<0.6).
   Matched pairs become *fused* detections: LiDAR position and camera class, with confidence `0.4·Cc + 0.3·Cl + 0.3·Ca`.
   Unmatched camera boxes become monocular ground-plane detections and unmatched clusters become geometry-only detections.
   Both are flagged `can_initiate=false`, so they can keep an existing track alive but cannot create one.
3. **Tracking:** detections go to `odom` (ego-motion compensation). Then a constant-velocity KF predict step, two-stage
   Hungarian association (confirmed/lost tracks first) on Mahalanobis distance with Euclidean and χ² gates plus a class
   penalty, then KF update (Joseph form). Lifecycle: TENTATIVE → (3 supported hits) CONFIRMED → (miss) LOST →
   (5 misses) DELETED. Outputs go back to `base_link` and carry over-ground velocity.

## Degraded modes

| Situation | Fusion node | Tracker |
|---|---|---|
| Camera + LiDAR | fused detections | full 3D tracking |
| Camera stale > 0.3 s | geometry-only detections (size class) may initiate | 3D tracking |
| LiDAR stale > 0.3 s | monocular detections with anisotropic covariance | 3D tracking with large depth uncertainty |
| Both stale | nothing | prediction-only coasting (watchdog), then deletion |
