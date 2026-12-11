# 3D object candidate from LiDAR clustering (base_link frame)
int32 id
geometry_msgs/Point center
geometry_msgs/Point centroid
geometry_msgs/Vector3 dimensions      # length, width, height (m)
float32 yaw
uint32 point_count
float32 confidence
string geo_class                      # size-based prior: car / pedestrian / cyclist / unknown
sensor_msgs/PointCloud2 points        # cluster points (optional, used by fusion for frustum projection)
