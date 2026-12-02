#include "washer_command_core.hpp"

#include <array>
#include <algorithm>
#include <utility>

namespace washer {
namespace {

bool in(const int value, const std::initializer_list<int> allowed) {
  return std::find(allowed.begin(), allowed.end(), value) != allowed.end();
}

bool program_allowed(const std::string& program) {
  static constexpr std::array<const char*, 15> allowed{
      "COTTON", "DELICATE", "DRAIN", "DRUM_CLEAN", "DRY", "GENTLE",
      "HEAVY", "JEANS", "MIXED", "NORMAL", "QUICK", "RINSE", "SPIN",
      "SYNTHETIC", "WOOL"};
  return std::find_if(allowed.begin(), allowed.end(), [&](const char* item) {
           return program == item;
         }) != allowed.end();
}

Decision reject(std::string reason) {
  return {Status::Rejected, false, false, std::move(reason)};
}

Decision hold(std::string reason) {
  return {Status::Held, false, false, std::move(reason)};
}

}  // namespace

Decision evaluate(const Command& command, const ControllerState& state) {
  switch (command.action) {
    case Action::Stop:
      return {Status::Accepted, false, false, "stop accepted; outputs remain de-energized"};
    case Action::Pause:
      if (state.cycle != CycleState::Running) return reject("cannot pause unless running");
      return {Status::Accepted, false, false, "pause accepted; outputs de-energized"};
    case Action::Cancel:
      return {Status::Accepted, false, false, "cancel accepted; outputs de-energized"};
    case Action::SelectProgram:
      if (!command.has_program || !program_allowed(command.program)) return reject("missing or unsupported program");
      if (state.cycle == CycleState::Running) return reject("cannot change settings while running");
      return {Status::Accepted, false, false, "program selection accepted; outputs de-energized"};
    case Action::SetSettings: {
      if (!command.has_program && !command.has_temperature_c && !command.has_spin_rpm) return hold("no settings supplied");
      if (state.cycle == CycleState::Running) return reject("cannot change settings while running");
      if (command.has_program && !program_allowed(command.program)) return reject("unsupported program");
      if (command.has_temperature_c && !in(command.temperature_c, {20, 30, 40, 60})) return reject("unsupported temperature");
      if (command.has_spin_rpm && !in(command.spin_rpm, {400, 600, 800, 1000, 1200})) return reject("unsupported spin speed");
      return {Status::Accepted, false, false, "settings accepted; outputs de-energized"};
    }
    case Action::Start:
    case Action::Resume: {
      if (state.cycle == CycleState::Running) return reject("cycle already running");
      if (command.action == Action::Resume && state.cycle != CycleState::Paused) return reject("resume requires paused cycle");
      const bool has_program = command.has_program || state.has_program;
      const bool has_temperature = command.has_temperature_c || state.has_temperature_c;
      const bool has_spin = command.has_spin_rpm || state.has_spin_rpm;
      if (!has_program || !has_temperature || !has_spin) return hold("program, temperature and spin are required");
      const std::string& program = command.has_program ? command.program : state.program;
      const int temperature = command.has_temperature_c ? command.temperature_c : state.temperature_c;
      const int spin = command.has_spin_rpm ? command.spin_rpm : state.spin_rpm;
      if (!program_allowed(program)) return reject("unsupported program");
      if (!in(temperature, {20, 30, 40, 60})) return reject("unsupported temperature");
      if (!in(spin, {400, 600, 800, 1000, 1200})) return reject("unsupported spin speed");
      // Local board decision; PC can submit values but cannot authorize outputs.
      return {Status::Accepted, true, temperature > 20,
              temperature > 20 ? "start accepted; heater permitted by local policy" : "cold start accepted; heater denied"};
    }
  }
  return reject("unknown action");
}

}  // namespace washer
