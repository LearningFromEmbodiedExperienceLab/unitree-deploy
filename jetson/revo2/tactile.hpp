#pragma once

#include "stark-sdk.h"
#include <unitree/idl/ros2/String_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <chrono>
#include <cmath>
#include <locale>
#include <memory>
#include <sstream>
#include <string>

// Revo2 Touch (capacitive) only. One group per digit, thumb to pinky.
// The SDK reports centinewtons and degrees. An unknown shear direction
// with nonzero shear invalidates the force, but not the proximity.
inline std::string fingertip_json(const CTouchFingerData& sample) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << '[';
    for (int i = 0; i < 5; ++i) {
        if (i) out << ',';
        const auto& f = sample.items[i];
        out << R"({"status":)" << f.status << R"(,"proximity":)";
        if (f.status & 0xff) {
            out << "null";
        } else {
            out << '[' << f.self_proximity1 << ',' << f.self_proximity2 << ','
                << f.mutual_proximity << ']';
        }
        out << R"(,"force3d":)";
        if ((f.status & 0xff) || f.normal_force1 == 0xffff ||
            f.tangential_force1 == 0xffff ||
            (f.tangential_force1 && f.tangential_direction1 > 360)) {
            out << "null}";
            continue;
        }
        const double a = f.tangential_direction1 * (3.141592653589793 / 180.0);
        const double t = f.tangential_force1 * 0.01;
        out << '[' << t * std::cos(a) << ',' << t * std::sin(a) << ','
            << f.normal_force1 * 0.01 << "]}";
    }
    out << ']';
    return out.str();
}

class TactilePublisher {
    using Clock = std::chrono::steady_clock;
    using Message = std_msgs::msg::dds_::String_;
    unitree::robot::ChannelPublisher<Message> publisher;
    Clock::time_point next;
public:
    TactilePublisher(DeviceHandler* handle, uint8_t id, const std::string& side)
        : publisher("rt/brainco/" + side + "/touch") {
        publisher.InitChannel();
        stark_enable_touch_sensor(handle, id, 0x1f);
        next = Clock::now() + std::chrono::seconds(1);
    }

    // Called only from the existing serial owner, after the motor update.
    void poll(DeviceHandler* handle, uint8_t id) {
        const auto now = Clock::now();
        if (now < next) return;
        next = now + std::chrono::milliseconds(50);
        std::unique_ptr<CTouchFingerData, decltype(&free_touch_finger_data)> sample(
            stark_get_touch_status(handle, id), free_touch_finger_data);
        if (!sample) return;
        Message msg;
        msg.data(fingertip_json(*sample));
        publisher.Write(msg);
    }
};
