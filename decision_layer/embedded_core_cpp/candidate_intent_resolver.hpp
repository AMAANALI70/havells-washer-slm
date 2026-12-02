#pragma once

#include "clause_aware_rule_processor.hpp"
#include <cstddef>
#include <string>

namespace washer { namespace candidate_resolver {

static const std::size_t kMaxUnresolved = 32;
static const std::size_t kMaxGroundedOptions = 7;
static const std::size_t kMaxProgramMentions = 64;
static const std::size_t kMaxTemperatureMentions = 64;
static const std::size_t kTextCapacity = 128;

enum class Error { kNone, kInvalidInput, kInsufficientWorkspace, kDiagnosticTooLong, kTooManyPrograms, kTooManyTemperatureMentions, kTooManyUnresolved };
struct Value { output_decoder::ValueType type; int number; char text[32]; bool is_null; };
struct Mention { Value value; std::size_t position; char text[kTextCapacity]; char constraint[40]; bool has_constraint; };
struct TemperatureRecoveryTrace {
  std::size_t prohibition_count;
  Mention prohibitions[kMaxTemperatureMentions];
  std::size_t positive_count;
  Mention positive_candidates[kMaxTemperatureMentions];
  bool is_contradictory;
  Value effective_temperature;
  Value effective_constraint;
  char reason[160];
};
struct CandidateTrace {
  Value original_raw_intent;
  Value post_rule_intent;
  Value resolved_intent;
  bool intent_modified;
  char reason[256];
  bool has_unnegated_cycle_start;
  bool has_cycle_start_match;
  char cycle_start_match[kTextCapacity];
  bool grounded_options[kMaxGroundedOptions];
  bool grounded_disabled_options[kMaxGroundedOptions];
  bool has_resolved_program;
  char resolved_program[32];
  std::size_t unresolved_count;
  TemperatureRecoveryTrace temperature_recovery;
};
struct ProgramHit { std::size_t pos; const char* name; };
struct Span { std::size_t start; std::size_t end; };

// Caller-owned, reusable scratch and diagnostic storage. The two mention
// arrays in trace are also used directly while resolving; no second mention
// arrays are placed on the call stack.
struct Workspace {
  CandidateTrace trace;
  ProgramHit program_hits[kMaxProgramMentions];
  const char* unique_programs[kMaxProgramMentions];
  Span conjoined_spans[kMaxTemperatureMentions];
  Value distinct_temperatures[kMaxTemperatureMentions];
  std::size_t program_capacity;
  std::size_t temperature_capacity;

  Workspace();
  void setCapacities(std::size_t program_mentions, std::size_t temperature_mentions);
};

struct Result {
  Error error;
  output_decoder::Result* resolved_predictions;  // aliases clause-adjusted storage; valid until that storage is reused
  std::size_t unresolved_count;
  char unresolved[kMaxUnresolved][96];
  const CandidateTrace* trace;  // valid until the associated Workspace is reused or destroyed
  bool valid() const { return error == Error::kNone; }
};

// Resolves a raw decoder result using the clause-adjusted predictions and the
// clause stage's program-match bit. Optional pre-existing unresolved strings
// are carried forward exactly as the Python resolver does.
void resolve(const std::string& original_text,
             const output_decoder::Result& raw_predictions,
             clause_rules::Result& clause_adjusted,
             Workspace& workspace,
             Result& result,
             const char* const* initial_unresolved = 0,
             std::size_t initial_unresolved_count = 0);

const char* errorName(Error error);

} }
