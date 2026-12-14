#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <cstddef>
#include <mutex>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <deque>
#include <condition_variable>
#include <thread>
#include <vector>
#include <map>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/image_encodings.hpp"
#include "std_msgs/msg/string.hpp"
#include "human_slam_interfaces/msg/orb_slam_frame.hpp"
#include "human_slam_interfaces/msg/semantic_candidates.hpp"

#include "cv_bridge/cv_bridge.h"

#include <opencv2/core/core.hpp>

#include "System.h"
#include "ImuTypes.h"
#include "EventLogger.h"

class ZedStereoNode : public rclcpp::Node
{
public:
    ZedStereoNode()
    : Node("orbslam3_zed_stereo_node")
    {
        declare_parameter<std::string>(
            "voc_file",
            "/home/teleopbike/ORB_SLAM3/Vocabulary/ORBvoc.txt"
        );

        declare_parameter<std::string>(
            "settings_file",
            "/home/teleopbike/ORB_SLAM3/Examples/Stereo/ZED2i.yaml"
        );

        declare_parameter<std::string>(
            "left_topic",
            "/zed/zed_node/left/color/rect/image"
        );

        declare_parameter<std::string>(
            "right_topic",
            "/zed/zed_node/right/color/rect/image"
        );
        declare_parameter<std::string>("imu_topic", "/zed/zed_node/imu/data_raw");
        declare_parameter<bool>("use_imu", false);
        declare_parameter<int>("stereo_queue_capacity", 4096);
        declare_parameter<double>("imu_catchup_tolerance_s", 0.0005);

        declare_parameter<double>(
            "max_time_diff",
            0.05
        );
        declare_parameter<std::string>(
            "semantic_frame_topic",
            "/orbslam3/semantic_frame"
        );
        declare_parameter<std::string>(
            "semantic_candidates_topic",
            "/human_slam/semantic_candidates"
        );
        declare_parameter<std::string>(
            "status_topic",
            "/orbslam3/status"
        );
        declare_parameter<int>("lost_publish_interval", 5);
        declare_parameter<bool>("semantic_assistance_enabled", true);
        declare_parameter<std::string>("trajectory_output", "");
        declare_parameter<std::string>("latency_output", "");
        declare_parameter<std::string>("tracked_features_output", "");
        declare_parameter<std::string>("imu_diagnostics_output", "");
        declare_parameter<std::string>("event_output", "");
        declare_parameter<std::string>("keyframe_output", "");

        std::string voc_file = get_parameter("voc_file").as_string();
        std::string settings_file = get_parameter("settings_file").as_string();
        std::string left_topic = get_parameter("left_topic").as_string();
        std::string right_topic = get_parameter("right_topic").as_string();
        std::string imu_topic = get_parameter("imu_topic").as_string();
        use_imu_ = get_parameter("use_imu").as_bool();
        stereo_queue_capacity_ = static_cast<std::size_t>(std::max(
            1, static_cast<int>(get_parameter("stereo_queue_capacity").as_int())));
        imu_catchup_tolerance_s_ = std::max(
            0.0, get_parameter("imu_catchup_tolerance_s").as_double());
        std::string semantic_frame_topic =
            get_parameter("semantic_frame_topic").as_string();
        std::string semantic_candidates_topic =
            get_parameter("semantic_candidates_topic").as_string();
        std::string status_topic =
            get_parameter("status_topic").as_string();
        max_time_diff_ = get_parameter("max_time_diff").as_double();
        lost_publish_interval_ = std::max(
            1,
            static_cast<int>(
                get_parameter("lost_publish_interval").as_int()
            )
        );
        semantic_assistance_enabled_ =
            get_parameter("semantic_assistance_enabled").as_bool();
        trajectory_output_ = get_parameter("trajectory_output").as_string();
        latency_output_ = get_parameter("latency_output").as_string();
        tracked_features_output_ =
            get_parameter("tracked_features_output").as_string();
        imu_diagnostics_output_ =
            get_parameter("imu_diagnostics_output").as_string();
        event_output_ = get_parameter("event_output").as_string();
        keyframe_output_ = get_parameter("keyframe_output").as_string();
        ensureParentDirectory(event_output_);
        ensureParentDirectory(keyframe_output_);
        if(!event_output_.empty())
            ORB_SLAM3::EventLogger::Instance().Open(event_output_);
        if(!keyframe_output_.empty())
            ORB_SLAM3::EventLogger::Instance().OpenKeyframes(keyframe_output_);
        initialiseLatencyLog();
        initialiseTrackedFeaturesLog();
        initialiseImuDiagnosticsLog();

        RCLCPP_INFO(get_logger(), "Vocabulary: %s", voc_file.c_str());
        RCLCPP_INFO(get_logger(), "Settings: %s", settings_file.c_str());
        RCLCPP_INFO(get_logger(), "Left topic: %s", left_topic.c_str());
        RCLCPP_INFO(get_logger(), "Right topic: %s", right_topic.c_str());
        RCLCPP_INFO(get_logger(), "Max left/right timestamp difference: %.3f s", max_time_diff_);

        slam_ = std::make_shared<ORB_SLAM3::System>(
            voc_file,
            settings_file,
            use_imu_ ? ORB_SLAM3::System::IMU_STEREO
                     : ORB_SLAM3::System::STEREO,
            false   // false = run without Pangolin viewer
        );
        slam_->SetSemanticCandidatesOnly(semantic_assistance_enabled_);

        auto qos = rclcpp::SensorDataQoS().keep_last(30);
        left_callback_group_ = create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive);
        right_callback_group_ = create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions left_options;
        left_options.callback_group = left_callback_group_;
        rclcpp::SubscriptionOptions right_options;
        right_options.callback_group = right_callback_group_;

        left_sub_ = create_subscription<sensor_msgs::msg::Image>(
            left_topic,
            qos,
            std::bind(&ZedStereoNode::leftCallback, this, std::placeholders::_1),
            left_options
        );

        right_sub_ = create_subscription<sensor_msgs::msg::Image>(
            right_topic,
            qos,
            std::bind(&ZedStereoNode::rightCallback, this, std::placeholders::_1),
            right_options
        );
        if(use_imu_)
        {
            imu_callback_group_ = create_callback_group(
                rclcpp::CallbackGroupType::Reentrant);
            rclcpp::SubscriptionOptions imu_options;
            imu_options.callback_group = imu_callback_group_;
            imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
                imu_topic,
                rclcpp::SensorDataQoS().keep_last(4000),
                std::bind(&ZedStereoNode::imuCallback, this, std::placeholders::_1),
                imu_options);
            RCLCPP_INFO(get_logger(), "Stereo-inertial mode; IMU topic: %s", imu_topic.c_str());
        }

        semantic_frame_pub_ =
            create_publisher<human_slam_interfaces::msg::OrbSlamFrame>(
                semantic_frame_topic,
                rclcpp::SensorDataQoS().keep_last(1)
            );

        semantic_candidates_sub_ =
            create_subscription<human_slam_interfaces::msg::SemanticCandidates>(
                semantic_candidates_topic,
                10,
                std::bind(
                    &ZedStereoNode::semanticCandidatesCallback,
                    this,
                    std::placeholders::_1
                )
            );

        stereo_worker_ = std::thread(&ZedStereoNode::stereoWorkerLoop, this);

        status_pub_ = create_publisher<std_msgs::msg::String>(status_topic, 10);

        RCLCPP_INFO(
            get_logger(),
            "ORB-SLAM3 active — semantic assistance %s",
            semantic_assistance_enabled_ ? "enabled" : "disabled"
        );
    }

    ~ZedStereoNode()
    {
        {
            std::lock_guard<std::mutex> lock(stereo_queue_mutex_);
            stop_stereo_worker_ = true;
        }
        stereo_queue_cv_.notify_all();
        stereo_queue_space_cv_.notify_all();
        if(stereo_worker_.joinable())
            stereo_worker_.join();
        if (slam_) {
            slam_->Shutdown();
            saveTrajectory();
        }
        ORB_SLAM3::EventLogger::Instance().Close();
    }

private:
    struct StereoPair
    {
        cv::Mat left;
        cv::Mat right;
        sensor_msgs::msg::Image::ConstSharedPtr left_message;
        double timestamp = 0.0;
        double timestamp_difference = 0.0;
    };

    void imuCallback(const sensor_msgs::msg::Imu::ConstSharedPtr msg)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        imu_buffer_.push_back(msg);
    }

    double stampToSec(const builtin_interfaces::msg::Time &stamp)
    {
        return static_cast<double>(stamp.sec) +
               static_cast<double>(stamp.nanosec) * 1e-9;
    }

    std::int64_t stampToNanoseconds(const builtin_interfaces::msg::Time &stamp)
    {
        return static_cast<std::int64_t>(stamp.sec) * 1000000000LL +
               static_cast<std::int64_t>(stamp.nanosec);
    }

    void leftCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg)
    {
        try {
            cv_bridge::CvImagePtr left_cv =
                cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::MONO8);

            const std::int64_t stamp_ns = stampToNanoseconds(msg->header.stamp);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                left_images_by_stamp_[stamp_ns] = left_cv->image.clone();
                left_messages_by_stamp_[stamp_ns] = msg;
                while(left_images_by_stamp_.size() > 200)
                {
                    const auto oldest = left_images_by_stamp_.begin()->first;
                    left_images_by_stamp_.erase(oldest);
                    left_messages_by_stamp_.erase(oldest);
                }

                left_count_++;

                if (left_count_ % 30 == 0) {
                    RCLCPP_INFO(
                        get_logger(),
                        "Received %zu left frames",
                        left_count_
                    );
                }
            }

            // ROS may deliver either member of a synchronized stereo pair
            // first. Pair from both callbacks instead of assuming that the
            // matching left image is already present in the right callback.
            tryQueueExactStereoPair(stamp_ns);
        }
        catch (const cv_bridge::Exception &e) {
            RCLCPP_ERROR(get_logger(), "Left cv_bridge exception: %s", e.what());
        }
    }

    void rightCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg)
    {
        try {
            cv_bridge::CvImagePtr right_cv =
                cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::MONO8);

            const std::int64_t right_stamp_ns =
                stampToNanoseconds(msg->header.stamp);

            {
                std::lock_guard<std::mutex> lock(mutex_);
                right_images_by_stamp_[right_stamp_ns] = right_cv->image.clone();
                right_messages_by_stamp_[right_stamp_ns] = msg;
                right_count_++;

                if (right_count_ % 30 == 0) {
                    RCLCPP_INFO(
                        get_logger(),
                        "Received %zu right frames",
                        right_count_
                    );
                }
                while(right_images_by_stamp_.size() > 200)
                {
                    const auto oldest = right_images_by_stamp_.begin()->first;
                    right_images_by_stamp_.erase(oldest);
                    right_messages_by_stamp_.erase(oldest);
                }
            }

            tryQueueExactStereoPair(right_stamp_ns);
        }
        catch (const cv_bridge::Exception &e) {
            RCLCPP_ERROR(get_logger(), "Right cv_bridge exception: %s", e.what());
        }
        catch (const std::exception &e) {
            RCLCPP_ERROR(get_logger(), "Exception in right callback: %s", e.what());
        }
    }

    void tryQueueExactStereoPair(const std::int64_t stamp_ns)
    {
        cv::Mat left_image;
        cv::Mat right_image;
        sensor_msgs::msg::Image::ConstSharedPtr left_msg;
        sensor_msgs::msg::Image::ConstSharedPtr right_msg;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto left_image_it = left_images_by_stamp_.find(stamp_ns);
            const auto left_message_it = left_messages_by_stamp_.find(stamp_ns);
            const auto right_image_it = right_images_by_stamp_.find(stamp_ns);
            const auto right_message_it = right_messages_by_stamp_.find(stamp_ns);
            if(left_image_it == left_images_by_stamp_.end() ||
               left_message_it == left_messages_by_stamp_.end() ||
               right_image_it == right_images_by_stamp_.end() ||
               right_message_it == right_messages_by_stamp_.end())
                return;

            left_image = std::move(left_image_it->second);
            right_image = std::move(right_image_it->second);
            left_msg = left_message_it->second;
            right_msg = right_message_it->second;
            left_images_by_stamp_.erase(left_image_it);
            left_messages_by_stamp_.erase(left_message_it);
            right_images_by_stamp_.erase(right_image_it);
            right_messages_by_stamp_.erase(right_message_it);
        }

        const double right_time = stampToSec(right_msg->header.stamp);
        const double left_time = stampToSec(left_msg->header.stamp);
        const double dt = std::abs(right_time - left_time);
        if(dt > max_time_diff_)
        {
            RCLCPP_WARN(
                get_logger(),
                "Skipping stereo pair: timestamp difference %.4f s is too large",
                dt);
            return;
        }

        {
            std::unique_lock<std::mutex> lock(stereo_queue_mutex_);
            stereo_queue_space_cv_.wait(lock, [this]() {
                return stop_stereo_worker_ ||
                       stereo_queue_.size() < stereo_queue_capacity_;
            });
            if(stop_stereo_worker_)
                return;
            stereo_queue_.push_back(StereoPair{
                std::move(left_image), std::move(right_image), left_msg,
                right_time, dt});
            peak_stereo_queue_depth_ = std::max(
                peak_stereo_queue_depth_, stereo_queue_.size());
        }
        stereo_queue_cv_.notify_one();
    }

    void stereoWorkerLoop()
    {
        while(true)
        {
            StereoPair pair;
            {
                std::unique_lock<std::mutex> lock(stereo_queue_mutex_);
                stereo_queue_cv_.wait(lock, [this]() {
                    return stop_stereo_worker_ || !stereo_queue_.empty();
                });
                if(stereo_queue_.empty() && stop_stereo_worker_)
                    break;
                pair = std::move(stereo_queue_.front());
                stereo_queue_.pop_front();
            }
            stereo_queue_space_cv_.notify_one();
            try {
                processStereoPair(pair);
            }
            catch(const std::exception &e) {
                RCLCPP_ERROR(get_logger(), "Exception in stereo worker: %s", e.what());
            }
        }
        RCLCPP_INFO(
            get_logger(),
            "Stereo worker drained; processed=%zu peak_queue_depth=%zu",
            stereo_count_, peak_stereo_queue_depth_);
    }

    void processStereoPair(const StereoPair &pair)
    {
            const cv::Mat &left_image = pair.left;
            const cv::Mat &right_image = pair.right;
            const auto &left_msg = pair.left_message;
            const double right_time = pair.timestamp;
            stereo_count_++;
            if(stereo_count_ % 30 == 0) {
                RCLCPP_INFO(
                    get_logger(),
                    "Processed %zu stereo pairs, dt = %.4f s, queue=%zu",
                    stereo_count_, pair.timestamp_difference,
                    stereoQueueDepth());
            }
            const auto tracking_started = std::chrono::steady_clock::now();
            std::vector<ORB_SLAM3::IMU::Point> imu_measurements;
            std::size_t imu_buffer_before = 0;
            std::size_t imu_buffer_after = 0;
            double newest_imu_time = -1.0;
            double first_consumed_time = -1.0;
            double last_consumed_time = -1.0;
            if(use_imu_)
            {
                std::lock_guard<std::mutex> lock(mutex_);
                imu_buffer_before = imu_buffer_.size();
                if(!imu_buffer_.empty())
                    newest_imu_time = stampToSec(imu_buffer_.back()->header.stamp);
                while(!imu_buffer_.empty() &&
                      stampToSec(imu_buffer_.front()->header.stamp) <= right_time)
                {
                    const auto &sample = *imu_buffer_.front();
                    const double sample_time = stampToSec(sample.header.stamp);
                    if(first_consumed_time < 0.0)
                        first_consumed_time = sample_time;
                    last_consumed_time = sample_time;
                    imu_measurements.emplace_back(
                        sample.linear_acceleration.x,
                        sample.linear_acceleration.y,
                        sample.linear_acceleration.z,
                        sample.angular_velocity.x,
                        sample.angular_velocity.y,
                        sample.angular_velocity.z,
                        stampToSec(sample.header.stamp));
                    imu_buffer_.pop_front();
                }
                imu_buffer_after = imu_buffer_.size();
            }
            if(use_imu_)
                writeImuDiagnostics(
                    left_msg->header.frame_id, right_time, imu_buffer_before,
                    imu_buffer_after, imu_measurements.size(), newest_imu_time,
                    first_consumed_time, last_consumed_time);
            const Sophus::SE3f Tcw = use_imu_
                ? slam_->TrackStereo(
                    left_image, right_image, right_time, imu_measurements,
                    left_msg->header.frame_id)
                : slam_->TrackStereo(
                    left_image, right_image, right_time, {},
                    left_msg->header.frame_id);
            const auto tracking_finished = std::chrono::steady_clock::now();
            const auto snapshot = slam_->GetSemanticTrackingSnapshot();
            writeTrackedFeatures(
                snapshot.frameId,
                left_msg->header.frame_id,
                slam_->GetTrackedKeyPointsUn(),
                slam_->GetTrackedMapPoints());
            writeLatency(
                "track",
                snapshot.frameId,
                elapsedMs(tracking_started, tracking_finished),
                -1.0,
                -1.0,
                snapshot);
            if(snapshot.trackingState == 2 || snapshot.trackingState == 3)
                has_tracked_pose_ = true;
            logTrackingTransition(snapshot);
            logMapTransition(snapshot);

            const bool is_new_keyframe =
                snapshot.hasReferenceKeyFrame &&
                (!have_published_keyframe_ ||
                 snapshot.referenceKeyFrameId != last_published_keyframe_id_);

            const bool tracking_is_weak = snapshot.trackingState >= 3;
            const bool publish_lost_frame =
                tracking_is_weak &&
                (lost_frame_count_++ % lost_publish_interval_ == 0);

            if(semantic_assistance_enabled_ &&
               (is_new_keyframe || publish_lost_frame))
            {
                publishSemanticFrame(
                    left_msg,
                    Tcw,
                    snapshot,
                    is_new_keyframe
                );
            }

            if(is_new_keyframe)
            {
                have_published_keyframe_ = true;
                last_published_keyframe_id_ =
                    snapshot.referenceKeyFrameId;
            }

            if(!tracking_is_weak)
                lost_frame_count_ = 0;
    }

    std::size_t stereoQueueDepth()
    {
        std::lock_guard<std::mutex> lock(stereo_queue_mutex_);
        return stereo_queue_.size();
    }

    void publishSemanticFrame(
        const sensor_msgs::msg::Image::ConstSharedPtr &image_msg,
        const Sophus::SE3f &Tcw,
        const ORB_SLAM3::System::SemanticTrackingSnapshot &snapshot,
        bool is_keyframe)
    {
        if(!image_msg)
            return;

        human_slam_interfaces::msg::OrbSlamFrame message;
        message.header = image_msg->header;
        message.frame_id = snapshot.frameId;
        message.reference_keyframe_id = snapshot.referenceKeyFrameId;
        message.map_id = snapshot.mapId;
        message.has_reference_keyframe = snapshot.hasReferenceKeyFrame;
        message.is_keyframe = is_keyframe;
        message.tracking_state =
            static_cast<std::uint8_t>(snapshot.trackingState);
        message.tracking_inliers = snapshot.trackingInliers;
        message.image = *image_msg;

        message.pose_valid =
            snapshot.trackingState == 2 || snapshot.trackingState == 3;
        if(message.pose_valid)
        {
            const Sophus::SE3f Twc = Tcw.inverse();
            const Eigen::Quaternionf quaternion = Twc.unit_quaternion();
            const Eigen::Vector3f translation = Twc.translation();

            message.camera_pose.position.x = translation.x();
            message.camera_pose.position.y = translation.y();
            message.camera_pose.position.z = translation.z();
            message.camera_pose.orientation.x = quaternion.x();
            message.camera_pose.orientation.y = quaternion.y();
            message.camera_pose.orientation.z = quaternion.z();
            message.camera_pose.orientation.w = quaternion.w();
        }

        semantic_frame_pub_->publish(message);
        semantic_publish_times_[snapshot.frameId] =
            std::chrono::steady_clock::now();
    }

    void semanticCandidatesCallback(
        const human_slam_interfaces::msg::SemanticCandidates::ConstSharedPtr msg)
    {
        if(!semantic_assistance_enabled_)
            return;

        const auto response_time = std::chrono::steady_clock::now();
        auto response_snapshot = last_snapshot_;
        response_snapshot.frameId = msg->query_frame_id;
        double response_latency_ms = -1.0;
        const auto published = semantic_publish_times_.find(msg->query_frame_id);
        if(published != semantic_publish_times_.end())
        {
            response_latency_ms = elapsedMs(published->second, response_time);
            semantic_publish_times_.erase(published);
        }
        writeLatency(
            "SEMANTIC_RESPONSE",
            msg->query_frame_id,
            -1.0,
            response_latency_ms,
            -1.0,
            response_snapshot);
        publishStatus("SEMANTIC_RESPONSE", response_snapshot);

        if(msg->candidate_keyframe_ids.size() != msg->semantic_scores.size() ||
           msg->candidate_map_ids.size() != msg->candidate_keyframe_ids.size() ||
           msg->candidate_poses.size() != msg->candidate_keyframe_ids.size())
        {
            RCLCPP_WARN(
                get_logger(),
                "Rejected malformed semantic candidate response for frame %lu",
                msg->query_frame_id
            );
            return;
        }

        if(msg->accepted && !msg->candidate_keyframe_ids.empty())
        {
            std::vector<long unsigned int> map_ids(
                msg->candidate_map_ids.begin(),
                msg->candidate_map_ids.end());
            std::vector<long unsigned int> keyframe_ids(
                msg->candidate_keyframe_ids.begin(),
                msg->candidate_keyframe_ids.end());
            std::vector<float> scores(
                msg->semantic_scores.begin(),
                msg->semantic_scores.end());
            slam_->SubmitSemanticCandidates(
                msg->query_frame_id,
                msg->query_reference_keyframe_id,
                map_ids,
                keyframe_ids,
                scores);
            RCLCPP_INFO(
                get_logger(),
                "HumanSLAM place proposal queued: frame=%lu map=%lu keyframe=%lu score=%.3f",
                msg->query_frame_id,
                msg->candidate_map_ids.front(),
                msg->candidate_keyframe_ids.front(),
                msg->semantic_scores.front()
            );
            publishStatus("SEMANTIC_CANDIDATE_QUEUED", response_snapshot);
        }
        else
        {
            if(msg->candidate_keyframe_ids.empty())
                RCLCPP_DEBUG(
                    get_logger(),
                    "HumanSLAM periodic retrieval skipped for frame %lu",
                    msg->query_frame_id);
            else
                RCLCPP_WARN(
                    get_logger(),
                    "HumanSLAM found no confident candidate for frame %lu",
                    msg->query_frame_id);
            publishStatus("SEMANTIC_NO_CANDIDATE", response_snapshot);
        }
    }

    static const char *trackingStateName(int tracking_state)
    {
        switch(tracking_state)
        {
            case -1: return "SYSTEM_NOT_READY";
            case 0: return "NO_IMAGES_YET";
            case 1: return "NOT_INITIALIZED";
            case 2: return "OK";
            case 3: return "RECENTLY_LOST";
            case 4: return "LOST";
            case 5: return "OK_KLT";
            default: return "UNKNOWN";
        }
    }

    void publishStatus(
        const std::string &event,
        const ORB_SLAM3::System::SemanticTrackingSnapshot &snapshot)
    {
        if(!status_pub_)
            return;
        std_msgs::msg::String message;
        std::ostringstream text;
        text << "event=" << event
             << ",frame_id=" << snapshot.frameId
             << ",tracking_state=" << snapshot.trackingState
             << ",tracking_state_name="
             << trackingStateName(snapshot.trackingState)
             << ",map_id=" << snapshot.mapId
             << ",reference_keyframe_id=" << snapshot.referenceKeyFrameId
             << ",tracking_inliers=" << snapshot.trackingInliers
             << ",semantic_assistance_enabled="
             << (semantic_assistance_enabled_ ? 1 : 0);
        message.data = text.str();
        status_pub_->publish(message);
    }

    void logTrackingTransition(
        const ORB_SLAM3::System::SemanticTrackingSnapshot &snapshot)
    {
        const int tracking_state = snapshot.trackingState;
        last_snapshot_ = snapshot;
        if(tracking_state == last_tracking_state_)
            return;

        const auto now = std::chrono::steady_clock::now();
        std::string event = "TRACKING_";
        event += trackingStateName(tracking_state);
        writeLatency(event.c_str(), snapshot.frameId, -1.0, -1.0, -1.0, snapshot);
        publishStatus(event, snapshot);
        if(tracking_state == 2)
        {
            RCLCPP_INFO(get_logger(), "Tracking OK");
            if(lost_since_.time_since_epoch().count() != 0)
            {
                const double recovery_ms = elapsedMs(lost_since_, now);
                writeLatency(
                    "TRACKING_RECOVERED",
                    snapshot.frameId,
                    -1.0,
                    -1.0,
                    recovery_ms,
                    snapshot);
                publishStatus("TRACKING_RECOVERED", snapshot);
                RCLCPP_INFO(
                    get_logger(),
                    "Tracking recovered after %.3f ms",
                    recovery_ms);
                lost_since_ = {};
            }
        }
        else if(tracking_state == 3)
        {
            if(lost_since_.time_since_epoch().count() == 0)
                lost_since_ = now;
            RCLCPP_WARN(
                get_logger(),
                "Tracking recently lost — attempting short-term recovery");
        }
        else if(tracking_state == 4)
        {
            if(lost_since_.time_since_epoch().count() == 0)
                lost_since_ = now;
            RCLCPP_ERROR(
                get_logger(),
                "Tracking lost%s",
                semantic_assistance_enabled_
                    ? " — requesting semantic recovery"
                    : " — ORB-SLAM3 baseline recovery"
            );
        }
        else
            RCLCPP_INFO(
                get_logger(),
                "Tracking state changed: %d",
                tracking_state
            );

        last_tracking_state_ = tracking_state;
    }

    void logMapTransition(
        const ORB_SLAM3::System::SemanticTrackingSnapshot &snapshot)
    {
        if(!snapshot.hasReferenceKeyFrame)
            return;

        const bool first_observation = observed_map_ids_.empty();
        const bool newly_observed =
            observed_map_ids_.insert(snapshot.mapId).second;
        const bool map_changed =
            !have_active_map_ || snapshot.mapId != last_active_map_id_;

        if(!map_changed)
            return;

        const char *event = first_observation
            ? "MAP_ACTIVE"
            : (newly_observed ? "NEW_MAP_OBSERVED" : "MAP_SWITCHED");
        writeLatency(event, snapshot.frameId, -1.0, -1.0, -1.0, snapshot);
        publishStatus(event, snapshot);
        RCLCPP_INFO(
            get_logger(),
            "%s: map=%lu reference_keyframe=%lu",
            event,
            snapshot.mapId,
            snapshot.referenceKeyFrameId);

        have_active_map_ = true;
        last_active_map_id_ = snapshot.mapId;
    }

    static double elapsedMs(
        const std::chrono::steady_clock::time_point &start,
        const std::chrono::steady_clock::time_point &end)
    {
        return std::chrono::duration<double, std::milli>(end - start).count();
    }

    static void ensureParentDirectory(const std::string &filename)
    {
        if(filename.empty())
            return;
        const std::filesystem::path parent =
            std::filesystem::path(filename).parent_path();
        if(!parent.empty())
            std::filesystem::create_directories(parent);
    }

    void initialiseLatencyLog()
    {
        if(latency_output_.empty())
            return;
        std::ofstream output(latency_output_, std::ios::trunc);
        output << "event,wall_time_ns,frame_id,track_stereo_ms,"
                  "response_latency_ms,recovery_latency_ms,tracking_state,"
                  "tracking_state_name,map_id,reference_keyframe_id,"
                  "tracking_inliers,has_reference_keyframe\n";
    }

    static long long datasetFrameId(const std::string &frame_id)
    {
        const std::string marker = "|dataset_frame=";
        const auto position = frame_id.rfind(marker);
        if(position == std::string::npos)
            return -1;
        try {
            return std::stoll(frame_id.substr(position + marker.size()));
        }
        catch(const std::exception &) {
            return -1;
        }
    }

    void initialiseTrackedFeaturesLog()
    {
        if(tracked_features_output_.empty())
            return;
        std::ofstream output(tracked_features_output_, std::ios::trunc);
        output << "frame_id,dataset_frame_id,keypoint_index,x,y,octave,response\n";
    }

    void initialiseImuDiagnosticsLog()
    {
        if(imu_diagnostics_output_.empty())
            return;
        std::ofstream output(imu_diagnostics_output_, std::ios::trunc);
        output << "dataset_frame_id,camera_time,imu_samples_consumed,"
                  "buffer_before,buffer_after,newest_imu_time,"
                  "camera_minus_newest_imu_s,first_consumed_imu_time,"
                  "last_consumed_imu_time,imu_caught_up\n";
    }

    void writeImuDiagnostics(
        const std::string &source_frame_id,
        double camera_time,
        std::size_t buffer_before,
        std::size_t buffer_after,
        std::size_t consumed,
        double newest_imu_time,
        double first_consumed_time,
        double last_consumed_time)
    {
        if(imu_diagnostics_output_.empty())
            return;
        std::ofstream output(imu_diagnostics_output_, std::ios::app);
        if(!output)
            return;
        const bool caught_up =
            newest_imu_time + imu_catchup_tolerance_s_ >= camera_time;
        output << datasetFrameId(source_frame_id) << ','
               << std::fixed << std::setprecision(9) << camera_time << ','
               << consumed << ',' << buffer_before << ',' << buffer_after << ',';
        if(newest_imu_time >= 0.0) output << newest_imu_time;
        output << ',';
        if(newest_imu_time >= 0.0) output << camera_time - newest_imu_time;
        output << ',';
        if(first_consumed_time >= 0.0) output << first_consumed_time;
        output << ',';
        if(last_consumed_time >= 0.0) output << last_consumed_time;
        output << ',' << (caught_up ? 1 : 0) << '\n';
    }

    void writeTrackedFeatures(
        long unsigned int frame_id,
        const std::string &source_frame_id,
        const std::vector<cv::KeyPoint> &keypoints,
        const std::vector<ORB_SLAM3::MapPoint*> &map_points)
    {
        if(tracked_features_output_.empty())
            return;
        std::ofstream output(tracked_features_output_, std::ios::app);
        if(!output)
            return;
        const long long dataset_id = datasetFrameId(source_frame_id);
        const std::size_t count = std::min(keypoints.size(), map_points.size());
        output << std::fixed << std::setprecision(3);
        for(std::size_t index = 0; index < count; ++index)
        {
            // Only non-null MapPoints contribute tracked 2D observations to
            // localisation; unassociated extracted corners are omitted.
            if(map_points[index] == nullptr)
                continue;
            const auto &keypoint = keypoints[index];
            output << frame_id << ',' << dataset_id << ',' << index << ','
                   << keypoint.pt.x << ',' << keypoint.pt.y << ','
                   << keypoint.octave << ',' << keypoint.response << '\n';
        }
    }

    void writeLatency(
        const char *event,
        long unsigned int frame_id,
        double track_ms,
        double response_ms,
        double recovery_ms,
        const ORB_SLAM3::System::SemanticTrackingSnapshot &snapshot)
    {
        if(latency_output_.empty())
            return;
        const auto wall_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
        std::ofstream output(latency_output_, std::ios::app);
        if(!output)
            return;
        if(output.tellp() == 0)
            output << "event,wall_time_ns,frame_id,track_stereo_ms,"
                      "response_latency_ms,recovery_latency_ms,tracking_state,"
                      "tracking_state_name,map_id,reference_keyframe_id,"
                      "tracking_inliers,has_reference_keyframe\n";
        output << event << ',' << wall_ns << ',' << frame_id << ',';
        if(track_ms >= 0.0) output << std::fixed << std::setprecision(3) << track_ms;
        output << ',';
        if(response_ms >= 0.0) output << std::fixed << std::setprecision(3) << response_ms;
        output << ',';
        if(recovery_ms >= 0.0) output << std::fixed << std::setprecision(3) << recovery_ms;
        output << ',' << snapshot.trackingState
               << ',' << trackingStateName(snapshot.trackingState)
               << ',' << snapshot.mapId
               << ',' << snapshot.referenceKeyFrameId
               << ',' << snapshot.trackingInliers
               << ',' << (snapshot.hasReferenceKeyFrame ? 1 : 0)
               << '\n';
    }

    void saveTrajectory()
    {
        if(trajectory_output_.empty())
            return;

        try {
            if(!has_tracked_pose_) {
                std::ofstream empty_trajectory(trajectory_output_);
                empty_trajectory.close();
                RCLCPP_WARN(
                    get_logger(),
                    "No valid tracked pose; wrote an empty KITTI trajectory to %s",
                    trajectory_output_.c_str()
                );
                return;
            }
            slam_->SaveTrajectoryKITTI(trajectory_output_);
            RCLCPP_INFO(
                get_logger(),
                "KITTI trajectory saved to %s",
                trajectory_output_.c_str()
            );
        }
        catch(const std::exception &e) {
            RCLCPP_ERROR(
                get_logger(),
                "Failed to save KITTI trajectory: %s",
                e.what()
            );
        }
    }

    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr left_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr right_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::CallbackGroup::SharedPtr left_callback_group_;
    rclcpp::CallbackGroup::SharedPtr right_callback_group_;
    rclcpp::CallbackGroup::SharedPtr imu_callback_group_;
    rclcpp::Publisher<
        human_slam_interfaces::msg::OrbSlamFrame>::SharedPtr semantic_frame_pub_;
    rclcpp::Subscription<
        human_slam_interfaces::msg::SemanticCandidates>::SharedPtr
        semantic_candidates_sub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;

    std::shared_ptr<ORB_SLAM3::System> slam_;

    std::mutex mutex_;
    std::map<std::int64_t, cv::Mat> left_images_by_stamp_;
    std::map<
        std::int64_t,
        sensor_msgs::msg::Image::ConstSharedPtr> left_messages_by_stamp_;
    std::map<std::int64_t, cv::Mat> right_images_by_stamp_;
    std::map<
        std::int64_t,
        sensor_msgs::msg::Image::ConstSharedPtr> right_messages_by_stamp_;
    bool use_imu_ = false;
    std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buffer_;
    std::mutex stereo_queue_mutex_;
    std::condition_variable stereo_queue_cv_;
    std::condition_variable stereo_queue_space_cv_;
    std::deque<StereoPair> stereo_queue_;
    std::thread stereo_worker_;
    std::size_t stereo_queue_capacity_ = 4096;
    std::size_t peak_stereo_queue_depth_ = 0;
    bool stop_stereo_worker_ = false;

    double max_time_diff_ = 0.05;
    double imu_catchup_tolerance_s_ = 0.0005;

    std::size_t left_count_ = 0;
    std::size_t right_count_ = 0;
    std::size_t stereo_count_ = 0;
    std::size_t lost_frame_count_ = 0;
    int lost_publish_interval_ = 5;
    bool have_published_keyframe_ = false;
    long unsigned int last_published_keyframe_id_ = 0;
    bool semantic_assistance_enabled_ = true;
    std::string trajectory_output_;
    std::string latency_output_;
    std::string tracked_features_output_;
    std::string imu_diagnostics_output_;
    std::string event_output_;
    std::string keyframe_output_;
    std::unordered_map<
        long unsigned int,
        std::chrono::steady_clock::time_point> semantic_publish_times_;
    std::chrono::steady_clock::time_point lost_since_;
    int last_tracking_state_ = -1;
    ORB_SLAM3::System::SemanticTrackingSnapshot last_snapshot_;
    bool has_tracked_pose_ = false;
    bool have_active_map_ = false;
    long unsigned int last_active_map_id_ = 0;
    std::unordered_set<long unsigned int> observed_map_ids_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    auto node = std::make_shared<ZedStereoNode>();

    rclcpp::executors::MultiThreadedExecutor executor(
        rclcpp::ExecutorOptions(), 2);
    executor.add_node(node);
    executor.spin();

    rclcpp::shutdown();

    return 0;
}
