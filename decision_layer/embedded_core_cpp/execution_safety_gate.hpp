#pragma once

#include "output_decoder.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace washer { namespace execution_safety {

enum class Status { kAccepted, kHeldForClarification, kRejected };
enum class Action { kExecuteCycle, kStopCycle, kPauseCycle, kCancelCycle,
                    kSetParameter, kRequestClarification, kHoldMultistep,
                    kRejectUnsupported, kRejectOutOfBounds };
enum class CycleState { kUnknown, kStopped, kRunning, kPaused };
enum class Error { kNone, kInvalidInput, kInputTooLong, kTooManyUnresolved, kUnresolvedTooLong };
static const std::size_t kMaxInputBytes = 4096;
static const std::size_t kMaxUnresolvedConstraints = 32;
static const std::size_t kMaxUnresolvedBytes = 256;

// Fields are bit positions in output_decoder::Result::scalar. The two
// multilabel heads are represented separately in Decision::option_mask.
struct Decision {
  Error error;
  Status status;
  Action action;
  bool can_actuate_motor;
  bool can_heat_water;
  const output_decoder::Result* predictions;  // borrowed; retain input while serializing
  std::uint32_t dispatched_scalar_mask;
  std::uint32_t suppressed_scalar_mask;
  std::uint8_t option_mask;
  std::uint8_t disabled_option_mask;
  std::uint8_t constraint_mask;
  std::string dispatched_intent;
  std::vector<std::string> reasons;
  std::vector<std::string> unresolved_constraints;
  std::vector<std::string> detected_programs;
  bool suppress_all_predictions;
  bool suppressed_unresolved_constraints;
  bool has_suppressed_temperature_value;
  int suppressed_temperature_value;
  bool has_suppressed_spin_value;
  int suppressed_spin_value;
  bool valid;

  Decision();
};

// Reusable caller-owned scratch. One context must be owned per concurrent
// request; cleaned_text is reused and never escapes evaluate().
struct Workspace {
  std::string cleaned_text;
  std::size_t text_capacity;
  Workspace();
  bool setTextCapacity(std::size_t bytes);
};

// Resolver output is read by reference. Actuator permissions are always
// derived inside this gate; there are deliberately no authorization inputs.
struct Input {
  const std::string* text;
  const output_decoder::Result* predictions;
  const char* const* unresolved_constraints;
  std::size_t unresolved_count;
  bool temperature_rule_applied;
  CycleState cycle_state;  // kUnknown preserves canonical stateless Python behavior
  Input();
};

Decision evaluate(const Input& input);
Decision evaluate(const Input& input, Workspace& workspace);
const char* statusName(Status status);
const char* actionName(Action action);
const char* errorName(Error error);

} }  // namespace washer::execution_safety
