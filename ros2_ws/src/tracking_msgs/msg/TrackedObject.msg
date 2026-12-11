uint8 TENTATIVE=0
uint8 CONFIRMED=1
uint8 LOST=2

int32 id
string class_name

geometry_msgs/Point position          # header.frame_id of the array (base_link)
geometry_msgs/Vector3 velocity        # over-ground velocity expressed in base_link (m/s)
geometry_msgs/Vector3 dimensions

float32 confidence

uint32 age                            # frames since creation
uint32 misses                         # consecutive frames without a measurement
uint8 state

builtin_interfaces/Time timestamp
