# Camera-LiDAR fused detection (base_link frame)
uint8 SOURCE_FUSED=0
uint8 SOURCE_LIDAR=1
uint8 SOURCE_CAMERA=2

string class_name
geometry_msgs/Point position
float64[9] position_covariance        # row-major 3x3
geometry_msgs/Vector3 dimensions
float32 yaw
uint8 source
bool can_initiate                     # false: may update existing tracks but never create one
float32 confidence                    # fused: w_c*C_c + w_l*C_l + w_a*C_a
float32 camera_confidence
float32 lidar_confidence
float32 association_confidence
float32[4] bbox                       # x_min, y_min, x_max, y_max (pixels), if camera-supported
