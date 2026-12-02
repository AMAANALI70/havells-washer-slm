#pragma once

#include <string>

namespace washer {

enum class Action { Start, Resume, Stop, Pause, Cancel, SelectProgram, SetSettings };
enum class CycleState { Stopped, Running, Paused };
enum class Status { Accepted, Held, Rejected };

struct Command {
  Action action{Action::Start};
  bool has_program{false};
  std::string program;
  bool has_temperature_c{false};
  int temperature_c{0};
  bool has_spin_rpm{false};
  int spin_rpm{0};
};

struct ControllerState {
  CycleState cycle{CycleState::Stopped};
  bool has_program{false};
  std::string program;
  bool has_temperature_c{false};
  int temperature_c{0};
  bool has_spin_rpm{false};
  int spin_rpm{0};
};

struct Decision {
  Status status;
  bool motor_enable{false};
  bool heater_enable{false};
  std::string reason;

  Decision(Status s, bool motor, bool heater, std::string why)
      : status(s), motor_enable(motor), heater_enable(heater), reason(why) {}
};

// Pure board-side decision logic. It does not control hardware and never
// accepts PC-provided actuator permissions.
Decision evaluate(const Command& command, const ControllerState& state);

}  // namespace washer
