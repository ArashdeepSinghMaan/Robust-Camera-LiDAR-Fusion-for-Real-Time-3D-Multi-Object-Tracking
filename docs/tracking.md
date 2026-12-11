# Tracking

State `x = [x y z vx vy vz]ᵀ`, constant-velocity model, `F` as in the README, `Q` from white-noise acceleration
(σa = 2.0 m/s², with the vertical axis damped; 0.5 m/s² was too tight for vehicles following curves once tracking is done in the odom frame, see `process_noise_sweep.csv`), plus a small position random walk.

Measurement noise is per detection: fused 0.25 m and LiDAR-only 0.35 m isotropic. Monocular detections are anisotropic,
with σ_range = 0.08·r + 0.5 m along the viewing ray and σ_lateral = 0.02·r + 0.3 m across it. That lets a camera-only update
correct bearing without dragging range.

Association: cost = √(Mahalanobis²) + 2.0 if the class differs (except LiDAR-only measurements) + 0.5 for tentative tracks.
Gates are 3 m Euclidean and χ²₃(0.999) = 16.27. Confirmed and lost tracks are matched before tentative ones.

Lifecycle defaults follow the plan and were checked with the sweep in `results/metrics/tracker_sweep.csv`
`min_hits=3, max_age=5, output_coast=2` (the sweep finds min_hits=2, max_age=10 marginally better, HOTA 0.585 vs 0.573). Supporting-only hits (`can_initiate=false`) count toward neither confirmation
nor survival. A tentative track dies after 2 of them in a row, and a confirmed track after 15. This stops a clutter
object that is occasionally misdetected by the camera from becoming a long-lived track through LiDAR-only support.

**Ego motion:** measurements are expressed in `odom` using `T_odom_base(t)` from TF at the message stamp
(robot_localization fusing IMU, wheel and LiDAR odometry). The tracker estimates world-frame motion and re-expresses
outputs in `base_link`. Without this, the filter estimates *relative* velocity: a parked car appears to move at
−v_ego, and turning or braking breaks the constant-velocity assumption.
