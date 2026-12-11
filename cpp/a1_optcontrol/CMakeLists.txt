cmake_minimum_required(VERSION 3.16)
project(a1_optcontrol LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Header-only ROS-free C++17 kinematics, RNEA inverse dynamics, and SE(3) S-curve planner.
add_library(a1_optcontrol_core INTERFACE)
target_include_directories(a1_optcontrol_core INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/runtime/native"
)
target_link_libraries(a1_optcontrol_core INTERFACE Eigen3::Eigen)
