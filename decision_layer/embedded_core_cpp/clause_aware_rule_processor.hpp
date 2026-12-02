#pragma once

#include "output_decoder.hpp"
#include <cstddef>
#include <string>

namespace washer { namespace clause_rules {

static const std::size_t kMaxProgramMatches = 64;
static const std::size_t kMaxTemperatureMentions = 32;
static const std::size_t kTraceTextCapacity = 96;

enum class Error { kNone, kInvalidPredictions, kInsufficientWorkspace, kDiagnosticTooLong, kTooManyProgramMatches, kTooManyTemperatureMentions };
enum class TemperatureAction { kNone, kApplied, kDisabled };

struct TemperatureTrace {
  bool negation_detected;
  bool applied;
  TemperatureAction action;
  std::size_t prohibition_count;
  char prohibitions[kMaxTemperatureMentions][kTraceTextCapacity];
  output_decoder::ScalarValue effective_temperature;
  output_decoder::ScalarValue effective_constraint;
  char reason[kTraceTextCapacity * 2];
};
struct ProgramTrace {
  bool matched;
  bool applied;
  char matched_text[kTraceTextCapacity];
  char pattern[kTraceTextCapacity];
  char target_label[32];
  char effect[kTraceTextCapacity];
};
struct RuleTrace {
  bool matched;
  bool applied;
  ProgramTrace program_rule;
  TemperatureTrace temperature_rule;
};
struct Result {
  Error error;
  output_decoder::Result adjusted_predictions;
  RuleTrace trace;
  bool valid() const { return error == Error::kNone; }
};
struct ProgramCandidate { std::size_t start; std::size_t length; const char* label; const char* pattern; };
struct Prohibition { bool numeric; int number; const char* target; const char* constraint; std::size_t start; std::size_t end; };
struct Positive { std::size_t start; bool numeric; int number; const char* label; };

// Caller-owned reusable match storage. Limits may be lowered for deterministic
// capacity checks, but may not exceed the compiled array capacities.
struct Workspace {
  ProgramCandidate program_candidates[kMaxProgramMatches];
  Prohibition prohibitions[kMaxTemperatureMentions];
  Positive positives[kMaxTemperatureMentions];
  std::size_t program_capacity;
  std::size_t temperature_capacity;
  Workspace();
  void setCapacities(std::size_t program_matches, std::size_t temperature_mentions);
};

// Applies exactly the Python/Studio pre-resolver program and temperature stage.
// Option selections are copied unchanged; the canonical rule stage has no
// lexical enable/disable-option rewrite.
void apply(const std::string& original_text, const output_decoder::Result& raw_predictions,
           Workspace& workspace, Result& result);
const char* errorName(Error error);
const char* actionName(TemperatureAction action);

} }
