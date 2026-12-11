# Sensor fusion

Late (object-level) fusion: camera 2D boxes are combined with LiDAR 3D clusters.

* **Projection gate**: at least 3 cluster points must project inside the box, and the box must have IoU > 0.05 with the
  2–98 percentile hull of the projected points.
* **Depth term**: |Z_mono − Z_lidar| / max(Z_mono, 5 m), where Z_mono is from the ground-plane back-projection
  of the box bottom. This rejects background clusters seen through the box.
* **Class term**: camera class vs the LiDAR size prior (0 compatible / 0.5 unknown / 1 incompatible).
* **Merged clusters** (less than 75 % of the cluster inside the box, e.g. a pedestrian next to a parked car): only frustum points are used.
* **Partially seen vehicles** (observed length < 3.5 m): the centre is shifted away from the sensor by half the missing length.
* **Confidence**: `C = 0.4 C_cam + 0.3 C_lidar + 0.3 (1 − cost)`.

Failure cases this handles (see the README):
a camera false positive with no LiDAR geometry is rejected as a track seed; a LiDAR clutter cluster (bush, bollard)
with no camera box cannot start a track inside the camera FOV.
