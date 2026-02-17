// MIT License
//
// Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
// Stachniss.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <Eigen/Core>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <sophus/se3.hpp>
#include <utility>
#include <vector>

// KISS-ICP-ROS
#include "OdometryServer.hpp"
#include "Utils.hpp"

// KISS-ICP
#include "kiss_icp/pipeline/KissICP.hpp"

// ROS 2 headers
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/qos.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/empty.hpp>
#include <tf2_ros/static_transform_broadcaster.hpp>
#include <tf2_ros/transform_broadcaster.hpp>

namespace {
Sophus::SE3d LookupTransform(const std::string &target_frame,
                             const std::string &source_frame,
                             const std::unique_ptr<tf2_ros::Buffer> &tf2_buffer) {
    std::string err_msg;
    if (tf2_buffer->canTransform(target_frame, source_frame, tf2::TimePointZero, &err_msg)) {
        try {
            auto tf = tf2_buffer->lookupTransform(target_frame, source_frame, tf2::TimePointZero);
            return tf2::transformToSophus(tf);
        } catch (tf2::TransformException &ex) {
            RCLCPP_WARN(rclcpp::get_logger("LookupTransform"), "%s", ex.what());
        }
    }
    RCLCPP_WARN(rclcpp::get_logger("LookupTransform"), "Failed to find tf. Reason=%s",
                err_msg.c_str());
    // default construction is the identity
    return Sophus::SE3d();
}
}  // namespace

namespace kiss_icp_ros {

using utils::EigenToPointCloud2;
using utils::GetTimestamps;
using utils::PointCloud2ToEigen;

OdometryServer::OdometryServer(const rclcpp::NodeOptions &options)
    : rclcpp::Node("kiss_icp_node", options) {
    kiss_icp::pipeline::KISSConfig config;
    initializeParameters(config);

    // Construct the main KISS-ICP odometry node
    kiss_icp_ = std::make_unique<kiss_icp::pipeline::KissICP>(config);

    if (!initial_map_directory_.empty()) {
        auto map_points = LoadMapFromPLY(initial_map_directory_);
        if (!map_points.empty()) {
            kiss_icp_->VoxelMap().AddPoints(map_points);
            RCLCPP_INFO(this->get_logger(), "Loaded %zu points from PLY map", map_points.size());
        } else {
            RCLCPP_ERROR(this->get_logger(), "Failed to load map from: %s", initial_map_directory_.c_str());
        }
    } else {
        RCLCPP_INFO(this->get_logger(), "No initial map provided, starting with empty map");
    }

    // Initialize subscribers
    pointcloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        "pointcloud_topic", 10,
        std::bind(&OdometryServer::RegisterFrame, this, std::placeholders::_1));

    // Register shutdown callback to export trajectory on SIGTERM
    auto context = rclcpp::contexts::get_global_default_context();

    auto timer = this->create_wall_timer(
        std::chrono::milliseconds(0),
        [this]() {
            auto context = rclcpp::contexts::get_global_default_context();
            std::weak_ptr<OdometryServer> weak_this =
                std::static_pointer_cast<OdometryServer>(this->shared_from_this());
            context->add_on_shutdown_callback(
                [weak_this]() {
                    if (auto node = weak_this.lock()) {
                        RCLCPP_INFO(node->get_logger(),
                            "Received shutdown signal, exporting trajectory...");
                        node->ExportTrajectory();
                        RCLCPP_INFO(node->get_logger(), "Trajectory export completed");
                    }
                });
        });
    // Cancel the timer immediately after it fires once
    timer->cancel();
    // Initialize publishers
    rclcpp::QoS qos((rclcpp::SystemDefaultsQoS().keep_last(1).durability_volatile()));
    odom_publisher_ = create_publisher<nav_msgs::msg::Odometry>("kiss/odometry", qos);
    if (publish_debug_clouds_) {
        frame_publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>("kiss/frame", qos);
        kpoints_publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>("kiss/keypoints", qos);
        map_publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>("kiss/local_map", qos);
    }

    // Initialize the transform broadcaster
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    tf2_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    tf2_buffer_->setUsingDedicatedThread(true);
    tf2_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf2_buffer_);
    // Initialize service servers
    reset_service_ = create_service<std_srvs::srv::Empty>(
        "kiss/reset", std::bind(&OdometryServer::ResetService, this, std::placeholders::_1,
                                std::placeholders::_2));

    RCLCPP_INFO(this->get_logger(), "KISS-ICP ROS 2 odometry node initialized");
}

void OdometryServer::initializeParameters(kiss_icp::pipeline::KISSConfig &config) {
    RCLCPP_INFO(this->get_logger(), "Initializing parameters");

    base_frame_ = declare_parameter<std::string>("base_frame", base_frame_);
    RCLCPP_INFO(this->get_logger(), "\tBase frame: %s", base_frame_.c_str());
    lidar_odom_frame_ = declare_parameter<std::string>("lidar_odom_frame", lidar_odom_frame_);
    RCLCPP_INFO(this->get_logger(), "\tLiDAR odometry frame: %s", lidar_odom_frame_.c_str());
    publish_odom_tf_ = declare_parameter<bool>("publish_odom_tf", publish_odom_tf_);
    RCLCPP_INFO(this->get_logger(), "\tPublish odometry transform: %d", publish_odom_tf_);
    invert_odom_tf_ = declare_parameter<bool>("invert_odom_tf", invert_odom_tf_);
    RCLCPP_INFO(this->get_logger(), "\tInvert odometry transform: %d", invert_odom_tf_);
    publish_debug_clouds_ = declare_parameter<bool>("publish_debug_clouds", publish_debug_clouds_);
    RCLCPP_INFO(this->get_logger(), "\tPublish debug clouds: %d", publish_debug_clouds_);
    position_covariance_ = declare_parameter<double>("position_covariance", 0.1);
    RCLCPP_INFO(this->get_logger(), "\tPosition covariance: %.2f", position_covariance_);
    orientation_covariance_ = declare_parameter<double>("orientation_covariance", 0.1);
    RCLCPP_INFO(this->get_logger(), "\tOrientation covariance: %.2f", orientation_covariance_);

    config.max_range = declare_parameter<double>("data.max_range", config.max_range);
    RCLCPP_INFO(this->get_logger(), "\tMax range: %.2f", config.max_range);
    config.min_range = declare_parameter<double>("data.min_range", config.min_range);
    RCLCPP_INFO(this->get_logger(), "\tMin range: %.2f", config.min_range);
    config.deskew = declare_parameter<bool>("data.deskew", config.deskew);
    RCLCPP_INFO(this->get_logger(), "\tDeskew: %d", config.deskew);
    config.voxel_size = declare_parameter<double>("mapping.voxel_size", config.max_range / 100.0);
    RCLCPP_INFO(this->get_logger(), "\tVoxel size: %.2f", config.voxel_size);
    config.max_points_per_voxel =
        declare_parameter<int>("mapping.max_points_per_voxel", config.max_points_per_voxel);
    RCLCPP_INFO(this->get_logger(), "\tMax points per voxel: %d", config.max_points_per_voxel);
    config.initial_threshold =
        declare_parameter<double>("adaptive_threshold.initial_threshold", config.initial_threshold);
    RCLCPP_INFO(this->get_logger(), "\tInitial threshold: %.2f", config.initial_threshold);
    config.min_motion_th =
        declare_parameter<double>("adaptive_threshold.min_motion_th", config.min_motion_th);
    RCLCPP_INFO(this->get_logger(), "\tMin motion threshold: %.2f", config.min_motion_th);
    config.max_num_iterations =
        declare_parameter<int>("registration.max_num_iterations", config.max_num_iterations);
    RCLCPP_INFO(this->get_logger(), "\tMax number of iterations: %d", config.max_num_iterations);
    config.convergence_criterion = declare_parameter<double>("registration.convergence_criterion",
                                                             config.convergence_criterion);
    RCLCPP_INFO(this->get_logger(), "\tConvergence criterion: %.2f", config.convergence_criterion);
    config.max_num_threads =
        declare_parameter<int>("registration.max_num_threads", config.max_num_threads);
    RCLCPP_INFO(this->get_logger(), "\tMax number of threads: %d", config.max_num_threads);
    if (config.max_range < config.min_range) {
        RCLCPP_WARN(get_logger(),
                    "[WARNING] max_range is smaller than min_range, setting min_range to 0.0");
        config.min_range = 0.0;
    }

    // Localization mode parameters
    initial_map_directory_ = declare_parameter<std::string>("initial_map_directory", "");
    RCLCPP_INFO(this->get_logger(), "\tInitial map directory: %s", initial_map_directory_.c_str());

    final_trajectory_file_name_ =
        declare_parameter<std::string>("final_trajectory_file_name", "trajectory_kiss_icp.tum");
    RCLCPP_INFO(this->get_logger(), "\tFinal trajectory file name: %s", final_trajectory_file_name_.c_str());
}

void OdometryServer::RegisterFrame(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg) {
    const auto cloud_frame_id = msg->header.frame_id;
    const auto points = PointCloud2ToEigen(msg);
    const auto timestamps = GetTimestamps(msg);

    // Register frame, main entry point to KISS-ICP pipeline
    // Measure processing time
    const auto start_time = std::chrono::high_resolution_clock::now();
    const auto &[frame, keypoints] = kiss_icp_->RegisterFrame(points, timestamps);
    const auto end_time = std::chrono::high_resolution_clock::now();
    const auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
    RCLCPP_DEBUG(this->get_logger(), "\tProcess point cloud in: %.4f seconds", duration / 1e6);

    // Extract the last KISS-ICP pose, ego-centric to the LiDAR
    const Sophus::SE3d kiss_pose = kiss_icp_->pose();

    // Store pose and timestamp for trajectory export
    trajectory_poses_.push_back(kiss_pose);
    trajectory_timestamps_.push_back(rclcpp::Time(msg->header.stamp).seconds());

    // Spit the current estimated pose to ROS msgs handling the desired target frame
    PublishOdometry(kiss_pose, msg->header);
    // Publishing these clouds is a bit costly, so do it only if we are debugging
    if (publish_debug_clouds_) {
        PublishClouds(frame, keypoints, msg->header);
    }
}

void OdometryServer::PublishOdometry(const Sophus::SE3d &kiss_pose,
                                     const std_msgs::msg::Header &header) {
    // If necessary, transform the ego-centric pose to the specified base_link/base_footprint frame
    const auto cloud_frame_id = header.frame_id;
    const auto egocentric_estimation = (base_frame_.empty() || base_frame_ == cloud_frame_id);
    const auto moving_frame = egocentric_estimation ? cloud_frame_id : base_frame_;
    const auto pose = [&]() -> Sophus::SE3d {
        if (egocentric_estimation) return kiss_pose;
        const Sophus::SE3d cloud2base = LookupTransform(base_frame_, cloud_frame_id, tf2_buffer_);
        return cloud2base * kiss_pose * cloud2base.inverse();
    }();

    // Broadcast the tf ---
    if (publish_odom_tf_) {
        geometry_msgs::msg::TransformStamped transform_msg;
        transform_msg.header.stamp = header.stamp;
        if (invert_odom_tf_) {
            transform_msg.header.frame_id = moving_frame;
            transform_msg.child_frame_id = lidar_odom_frame_;
            transform_msg.transform = tf2::sophusToTransform(pose.inverse());
        } else {
            transform_msg.header.frame_id = lidar_odom_frame_;
            transform_msg.child_frame_id = moving_frame;
            transform_msg.transform = tf2::sophusToTransform(pose);
        }
        tf_broadcaster_->sendTransform(transform_msg);
    }

    // publish odometry msg
    nav_msgs::msg::Odometry odom_msg;
    odom_msg.header.stamp = header.stamp;
    odom_msg.header.frame_id = lidar_odom_frame_;
    odom_msg.child_frame_id = moving_frame;
    odom_msg.pose.pose = tf2::sophusToPose(pose);
    odom_msg.pose.covariance.fill(0.0);
    odom_msg.pose.covariance[0] = position_covariance_;
    odom_msg.pose.covariance[7] = position_covariance_;
    odom_msg.pose.covariance[14] = position_covariance_;
    odom_msg.pose.covariance[21] = orientation_covariance_;
    odom_msg.pose.covariance[28] = orientation_covariance_;
    odom_msg.pose.covariance[35] = orientation_covariance_;
    odom_publisher_->publish(std::move(odom_msg));
}

void OdometryServer::PublishClouds(const std::vector<Eigen::Vector3d> &frame,
                                   const std::vector<Eigen::Vector3d> &keypoints,
                                   const std_msgs::msg::Header &header) {
    const auto kiss_map = kiss_icp_->LocalMap();

    frame_publisher_->publish(std::move(EigenToPointCloud2(frame, header)));
    kpoints_publisher_->publish(std::move(EigenToPointCloud2(keypoints, header)));
    auto local_map_header = header;
    local_map_header.frame_id = lidar_odom_frame_;
    map_publisher_->publish(std::move(EigenToPointCloud2(kiss_map, local_map_header)));
}
void OdometryServer::ResetService(
    [[maybe_unused]] const std::shared_ptr<std_srvs::srv::Empty::Request> request,
    [[maybe_unused]] std::shared_ptr<std_srvs::srv::Empty::Response> response) {
    RCLCPP_INFO(this->get_logger(), "Resetting KISS-ICP map and odometry");

    // Reset the KISS-ICP pipeline
    kiss_icp_->Reset();

    // Clear trajectory
    trajectory_poses_.clear();
    trajectory_timestamps_.clear();

    // Reload map if in localization mode
    if (!initial_map_directory_.empty()) {
        auto map_points = LoadMapFromPLY(initial_map_directory_);
        if (!map_points.empty()) {
            kiss_icp_->VoxelMap().AddPoints(map_points);
            RCLCPP_INFO(this->get_logger(), "Reloaded %zu points from PLY map", map_points.size());
        }
    }

    RCLCPP_INFO(this->get_logger(), "KISS-ICP reset completed successfully");
}

void OdometryServer::ExportTrajectory() {
    RCLCPP_INFO(this->get_logger(), "Exporting trajectory to TUM format");


    std::ofstream file(final_trajectory_file_name_);
    if (!file.is_open()) {
        RCLCPP_ERROR(this->get_logger(), "Cannot open trajectory file: %s", final_trajectory_file_name_.c_str());
        return;
    }

    for (size_t i = 0; i < trajectory_poses_.size(); ++i) {
        const auto &pose = trajectory_poses_[i];
        const double timestamp = trajectory_timestamps_[i];

        // Extract translation
        const Eigen::Vector3d translation = pose.translation();
        const double tx = translation.x();
        const double ty = translation.y();
        const double tz = translation.z();

        // Extract rotation as quaternion (w, x, y, z)
        const Eigen::Quaterniond quat = pose.unit_quaternion();
        const double qw = quat.w();
        const double qx = quat.x();
        const double qy = quat.y();
        const double qz = quat.z();

        // Write in TUM format: timestamp tx ty tz qx qy qz qw
        file << std::fixed << std::setprecision(4)
             << timestamp << " "
             << tx << " " << ty << " " << tz << " "
             << qx << " " << qy << " " << qz << " " << qw << "\n";
    }

    file.close();
    RCLCPP_INFO(this->get_logger(), "Exported %zu poses to %s", trajectory_poses_.size(), final_trajectory_file_name_.c_str());
}

std::vector<Eigen::Vector3d> OdometryServer::LoadMapFromPLY(const std::string &map_directory) {
    std::vector<Eigen::Vector3d> all_points;
    
    // Construct path to PLY files
    std::string plys_dir = map_directory + "/local_maps/plys";
    
    // Check if directory exists
    if (!std::filesystem::exists(plys_dir)) {
        RCLCPP_ERROR(this->get_logger(), "PLY directory does not exist: %s", plys_dir.c_str());
        return all_points;
    }
    
    if (!std::filesystem::is_directory(plys_dir)) {
        RCLCPP_ERROR(this->get_logger(), "Path is not a directory: %s", plys_dir.c_str());
        return all_points;
    }
    
    // Collect and sort PLY files
    std::vector<std::filesystem::path> ply_files;
    for (const auto& entry : std::filesystem::directory_iterator(plys_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".ply") {
            ply_files.push_back(entry.path());
        }
    }
    
    if (ply_files.empty()) {
        RCLCPP_ERROR(this->get_logger(), "No PLY files found in: %s", plys_dir.c_str());
        return all_points;
    }
    
    std::sort(ply_files.begin(), ply_files.end());
    RCLCPP_INFO(this->get_logger(), "Found %zu PLY files to load", ply_files.size());
    
    // Load each PLY file
    for (const auto& ply_path : ply_files) {
        std::ifstream file(ply_path, std::ios::binary);
        if (!file.is_open()) {
            RCLCPP_WARN(this->get_logger(), "Cannot open PLY file: %s", ply_path.c_str());
            continue;
        }
        
        // Parse ASCII header
        std::string line;
        size_t vertex_count = 0;
        bool has_normals = false;
        bool header_ended = false;
        
        while (std::getline(file, line)) {
            if (line.find("element vertex") != std::string::npos) {
                sscanf(line.c_str(), "element vertex %zu", &vertex_count);
            } else if (line.find("property float nx") != std::string::npos) {
                has_normals = true;
            } else if (line.find("end_header") != std::string::npos) {
                header_ended = true;
                break;
            }
        }
        
        if (!header_ended || vertex_count == 0) {
            RCLCPP_WARN(this->get_logger(), "Invalid PLY header in: %s", ply_path.c_str());
            file.close();
            continue;
        }
        
        // Read binary vertex data
        size_t points_before = all_points.size();
        for (size_t i = 0; i < vertex_count; ++i) {
            float x, y, z;
            file.read(reinterpret_cast<char*>(&x), sizeof(float));
            file.read(reinterpret_cast<char*>(&y), sizeof(float));
            file.read(reinterpret_cast<char*>(&z), sizeof(float));
            
            // Skip normals if present
            if (has_normals) {
                float nx, ny, nz;
                file.read(reinterpret_cast<char*>(&nx), sizeof(float));
                file.read(reinterpret_cast<char*>(&ny), sizeof(float));
                file.read(reinterpret_cast<char*>(&nz), sizeof(float));
            }
            
            all_points.emplace_back(static_cast<double>(x), 
                                   static_cast<double>(y), 
                                   static_cast<double>(z));
        }
        
        file.close();
        RCLCPP_INFO(this->get_logger(), "Loaded %s: %zu points", 
                    ply_path.filename().c_str(), vertex_count);
    }
    
    RCLCPP_INFO(this->get_logger(), "Total points loaded from PLY files: %zu", all_points.size());
    return all_points;
}
}  // namespace kiss_icp_ros

#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(kiss_icp_ros::OdometryServer)
