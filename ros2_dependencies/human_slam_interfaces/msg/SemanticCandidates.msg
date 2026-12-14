std_msgs/Header header

uint64 query_frame_id
uint64 query_reference_keyframe_id

uint64[] candidate_keyframe_ids
uint64[] candidate_map_ids
geometry_msgs/Pose[] candidate_poses
float32[] semantic_scores

bool accepted
bool ambiguous
float32 best_score
