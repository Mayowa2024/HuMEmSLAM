cmake_minimum_required(VERSION 3.8)
project(orbslam3_zed_stereo)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(message_filters REQUIRED)
find_package(human_slam_interfaces REQUIRED)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)

set(ORB_SLAM3_ROOT "$ENV{ORB_SLAM3_ROOT}" CACHE PATH "Built modified ORB-SLAM3 checkout")
if(NOT EXISTS "${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so")
  message(FATAL_ERROR "Set ORB_SLAM3_ROOT to the built modified ORB-SLAM3 checkout")
endif()

find_library(PANGOLIN_LIB pangolin PATHS /usr/local/lib REQUIRED)

add_executable(zed_stereo_node src/zed_stereo_node.cpp)
set_target_properties(zed_stereo_node PROPERTIES
  INSTALL_RPATH "${ORB_SLAM3_ROOT}/lib;${ORB_SLAM3_ROOT}/Thirdparty/DBoW2/lib;${ORB_SLAM3_ROOT}/Thirdparty/g2o/lib"
)

target_include_directories(zed_stereo_node PRIVATE
  ${ORB_SLAM3_ROOT}
  ${ORB_SLAM3_ROOT}/include
  ${ORB_SLAM3_ROOT}/include/CameraModels
  ${ORB_SLAM3_ROOT}/Thirdparty
  ${ORB_SLAM3_ROOT}/Thirdparty/DBoW2
  ${ORB_SLAM3_ROOT}/Thirdparty/g2o
  ${ORB_SLAM3_ROOT}/Thirdparty/Sophus
  /usr/local/include
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)

target_link_libraries(zed_stereo_node
  ${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so
  ${ORB_SLAM3_ROOT}/Thirdparty/DBoW2/lib/libDBoW2.so
  ${ORB_SLAM3_ROOT}/Thirdparty/g2o/lib/libg2o.so
  ${PANGOLIN_LIB}
  OpenGL::GL
  GLEW::GLEW
  ${OpenCV_LIBS}
  boost_serialization
  crypto
)

ament_target_dependencies(zed_stereo_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
  image_transport
  message_filters
  human_slam_interfaces
)

install(TARGETS
  zed_stereo_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
