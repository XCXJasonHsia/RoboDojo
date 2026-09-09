// Generated from first_test_left.json; rerun tools/generate_lbot_ros2_cpp.py to update.
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lbot_arm_interfaces/srv/move_j.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/u_int8_multi_array.hpp"

using MoveJ = lbot_arm_interfaces::srv::MoveJ;
using HandMsg = std_msgs::msg::UInt8MultiArray;

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("first_test_left_flow_runner");
  auto left_arm = node->create_client<MoveJ>("left_arm/move_joint");
  auto left_hand = node->create_publisher<HandMsg>("left_hand/set_l6_joint", 10);
  if (!left_arm->wait_for_service(std::chrono::seconds(10))) { RCLCPP_ERROR(node->get_logger(), "left arm service unavailable"); return 1; }
  rclcpp::sleep_for(std::chrono::milliseconds(500));

  rclcpp::Client<MoveJ>::SharedPtr right_arm;
  rclcpp::Publisher<HandMsg>::SharedPtr right_hand;
  auto move_joint = [&](const std::string &side, const std::vector<float> &joints,
                        float speed, float accel, bool block) {
    auto request = std::make_shared<MoveJ::Request>();
    request->joints = joints;  // LBot-exported controller-zero offsets, unchanged.
    request->speed = speed;
    request->acce = accel;
    request->block = block;
    auto client = side == "left" ? left_arm : right_arm;
    auto future = client->async_send_request(request);
    auto status = rclcpp::spin_until_future_complete(node, future);
    if (status != rclcpp::FutureReturnCode::SUCCESS || !future.get()->success) {
      RCLCPP_ERROR(node->get_logger(), "%s MOVEJ failed", side.c_str());
      return false;
    }
    return true;
  };
  auto publish_hand = [&](const std::string &side, const std::vector<uint8_t> &values) {
    HandMsg message;
    message.data = values;  // Raw L6 values, unchanged (0..255).
    (side == "left" ? left_hand : right_hand)->publish(message);
  };

  // node_15: 上场
  if (!move_joint("left", {0.011, 0.063, 0.101, -1.442, 0.0, -0.077, 0.049}, 1.0, 1.0, true)) return 1;
  // node_16: 上场
  if (!move_joint("left", {-0.012, 0.058, 1.713, -1.44, 0.0, 0.005, 0.13}, 1.0, 1.0, true)) return 1;
  // node_30: 第一次抓取准备
  if (!move_joint("left", {-0.115, 0.247, 1.273, -1.086, -0.759, 0.922, 0.531}, 1.0, 1.0, true)) return 1;
  // node_14: 下降
  if (!move_joint("left", {-0.263, 0.304, 0.972, -0.562, -0.474, 0.253, 0.471}, 1.0, 1.0, true)) return 1;
  // node_68
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0)));
  // node_29
  publish_hand("left", {255, 255, 0, 255, 255, 255});
  // node_69
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(2.0)));
  // node_28
  publish_hand("left", {0, 233, 0, 255, 255, 255});
  // node_51
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0)));
  // node_61
  if (!move_joint("left", {-0.028, 0.233, 0.874, -1.333, -0.387, 0.381, 0.051}, 1.0, 1.0, true)) return 1;
  // node_70
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(0.5)));
  // node_31
  if (!move_joint("left", {-0.292, -0.063, 2.045, -0.938, 0.193, -0.494, 0.568}, 1.0, 1.0, true)) return 1;
  // node_75
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(0.5)));
  // node_32
  publish_hand("left", {255, 255, 255, 255, 255, 255});
  // node_87
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(2.0)));
  // node_64: 第一次抓取准备
  if (!move_joint("left", {-0.115, 0.247, 1.273, -1.086, -0.759, 0.922, 0.531}, 1.0, 1.0, true)) return 1;
  // node_34: 需要调低
  if (!move_joint("left", {-0.211, 0.42, 1.221, -0.625, -0.462, 0.387, 0.17}, 1.0, 1.0, true)) return 1;
  // node_71
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0)));
  // node_36
  publish_hand("left", {255, 255, 0, 255, 255, 255});
  // node_72
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0)));
  // node_37
  publish_hand("left", {0, 233, 0, 255, 255, 255});
  // node_73
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0)));
  // node_66
  if (!move_joint("left", {-0.245, 0.021, 1.211, -1.1, -0.07, -0.408, 0.21}, 1.0, 1.0, true)) return 1;
  // node_74
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(0.5)));
  // node_56
  if (!move_joint("left", {-0.095, 0.013, 2.287, -1.119, 0.007, -0.292, 0.66}, 1.0, 1.0, true)) return 1;
  // node_76
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(0.5)));
  // node_39
  publish_hand("left", {255, 255, 255, 255, 255, 255});
  // node_88
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(2.0)));
  // node_65: 第一次抓取准备
  if (!move_joint("left", {-0.115, 0.247, 1.273, -1.086, -0.759, 0.922, 0.531}, 1.0, 1.0, true)) return 1;
  // node_85
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0)));
  // node_58
  if (!move_joint("left", {-0.083, 0.316, 0.729, -0.603, -0.146, -0.156, 0.384}, 1.0, 1.0, true)) return 1;
  // node_77
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0)));
  // node_59
  publish_hand("left", {255, 255, 0, 255, 255, 255});
  // node_78
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0)));
  // node_60
  publish_hand("left", {0, 233, 0, 255, 255, 255});
  // node_79
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0)));
  // node_67
  if (!move_joint("left", {-0.245, 0.021, 1.211, -1.1, -0.07, -0.408, 0.21}, 1.0, 1.0, true)) return 1;
  // node_80
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(0.5)));
  // node_57
  if (!move_joint("left", {0.007, 0.077, 2.496, -1.286, 0.018, -0.288, 0.725}, 1.0, 1.0, true)) return 1;
  // node_81
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(0.5)));
  // node_48
  publish_hand("left", {255, 255, 255, 255, 255, 255});
  // node_82
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(0.5)));
  // node_40
  if (!move_joint("left", {0.024, -0.036, 1.761, -1.437, 0.005, -0.848, -0.035}, 1.0, 1.0, true)) return 1;
  // node_83
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(0.5)));
  // node_41
  if (!move_joint("left", {0.005, 0.047, 0.15, -1.498, 0.125, 0.071, -0.075}, 1.0, 1.0, true)) return 1;
  // node_86
  rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0)));
  // node_49
  if (!move_joint("left", {0.015, -0.018, 0.077, 0.015, 0.0, -0.003, -0.126}, 1.0, 1.0, true)) return 1;
  rclcpp::shutdown();
  return 0;
}
