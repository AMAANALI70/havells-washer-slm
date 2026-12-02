#include "washer_command_core.hpp"

#include <cassert>
#include <iostream>

using namespace washer;

int main() {
  ControllerState configured;
  configured.has_program = configured.has_temperature_c = configured.has_spin_rpm = true;
  configured.program = "COTTON";
  configured.temperature_c = 40;
  configured.spin_rpm = 1000;
  Command command;
  command.action = Action::Start;
  auto d = evaluate(command, configured);
  assert(d.status == Status::Accepted && d.motor_enable && d.heater_enable);

  command.has_temperature_c = command.has_spin_rpm = true;
  command.temperature_c = 20;
  command.spin_rpm = 800;
  d = evaluate(command, configured);
  assert(d.status == Status::Accepted && d.motor_enable && !d.heater_enable);

  command = Command();
  command.action = Action::Start;
  d = evaluate(command, ControllerState());
  assert(d.status == Status::Held && !d.motor_enable && !d.heater_enable);

  command.has_program = command.has_temperature_c = command.has_spin_rpm = true;
  command.program = "COTTON";
  command.temperature_c = 40;
  command.spin_rpm = 1600;
  d = evaluate(command, configured);
  assert(d.status == Status::Rejected && !d.motor_enable && !d.heater_enable);

  ControllerState running = configured;
  running.cycle = CycleState::Running;
  command = Command();
  command.action = Action::Start;
  d = evaluate(command, running);
  assert(d.status == Status::Rejected && !d.motor_enable && !d.heater_enable);

  command.action = Action::Pause;
  d = evaluate(command, running);
  assert(d.status == Status::Accepted && !d.motor_enable && !d.heater_enable);

  ControllerState paused = configured;
  paused.cycle = CycleState::Paused;
  command.action = Action::Resume;
  d = evaluate(command, paused);
  assert(d.status == Status::Accepted && d.motor_enable && d.heater_enable);

  command = Command();
  command.action = Action::SelectProgram;
  command.has_program = true;
  command.program = "NOT_A_PROGRAM";
  d = evaluate(command, ControllerState());
  assert(d.status == Status::Rejected && !d.motor_enable && !d.heater_enable);

  std::cout << "8 embedded command-core assertions passed (host-native only)\n";
}
