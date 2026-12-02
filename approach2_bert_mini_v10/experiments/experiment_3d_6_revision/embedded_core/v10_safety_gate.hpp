#pragma once

// Schema-10 safety gate and deterministic rules: C++11 port of experiment_v10_1_bert_mini/v10_gate.py
// (V10SafetyGate) and v10_rules.py (V10Rules), with golden-file parity (tests/test_v10_safety_gate_parity.py).
//
// The model proposes, the gate decides: it never adds a setting the model did not produce; it only accepts,
// suppresses, holds or rejects. Decision order (first match wins), identical to the Python docstring:
//   0 contract validation  1 REJECT  2 STOP / CANCEL priority  2b model confidence (optional)
//   3 RESUME grounding  4 stop phrase / question / negated start / stop word  5 device state  6 device profile + explicit out-of-range rpm / degrees  7 deferred / reversed stages
//   8 programme conflict + either/or alternatives  9 lexical temperature conflict
//  10 grounding (negated values, numbers, programme, soak / dry stages, heater mode)  11 restriction holds
//  12 select-only / modification wording  13 dispatch by intent  14 defence in depth
//
// Memory model: init() compiles every pattern once (heap, at boot). evaluate() / apply() then run without heap
// allocation in the matcher; only the decision's reason / unresolved strings are std::string (as in the v5 gate).
// No exceptions, no RTTI, no recursion while matching (see v10_regex.hpp).

#include "v10_command.hpp"
#include "v10_regex.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace washer { namespace v10 {

enum class V10Status { kAccepted, kHeldForClarification, kRejected };
enum class V10Action { kExecuteCycle, kHoldCycle, kCancelCycle, kNoOpAlreadyRunning, kSetParameter, kQuery,
                       kForwardRequest, kRequestClarification, kHoldMultistep, kRejectUnsupported,
                       kRejectOutOfBounds };
enum class V10Dispatch { kEmpty, kIntentOnly, kFull };   // {}, {"intent": ...}, the full 40-field command
const char* v10StatusName(V10Status s);
const char* v10ActionName(V10Action a);

struct V10Suppressed { std::uint8_t field; V10Value value; };

struct V10Decision {
  V10Status status;
  V10Action action;
  bool can_actuate_motor;
  bool can_heat_water;
  V10Dispatch dispatch;
  V10Command dispatched;                 // kIntentOnly: only field[kFIntent] is meaningful
  std::uint8_t suppressed_count;
  V10Suppressed suppressed[kV10FieldCount];  // insertion order (a re-suppressed field keeps its slot)
  std::vector<std::string> unresolved;
  std::vector<std::string> reasons;

  V10Decision();
  void suppress(int field, const V10Value& value);
};

// Machine capability profile (DEFAULT_PROFILE plus per-machine overrides).
struct V10Profile {
  V10Span<V10AllowedValue> temperatures;
  V10Span<V10AllowedValue> spin_speeds;
  int max_minutes[5];                    // wash, soak, dry, spin, delay; < 0 = no limit entry
  const std::uint16_t* programmes;       // symbol ids; nullptr or empty = every catalogue programme (as Python)
  std::size_t programme_count;
  const std::uint16_t* options;          // symbol ids; nullptr or empty = every catalogue function
  std::size_t option_count;
  bool allow_device_default_start;
  bool accept_restriction_caps;          // run NOT_HOT / NOT_HIGH-only starts as caps instead of holding them
  // Stage 2b thresholds (Python None = off): hold a motor intent when P(REJECT) >= max_reject_prob_for_motor or
  // P(intent) < min_intent_confidence.
  bool has_max_reject_prob_for_motor;
  double max_reject_prob_for_motor;
  bool has_min_intent_confidence;
  double min_intent_confidence;
  static V10Profile defaults();
};

// evaluate(..., confidence): the model's probabilities; a missing entry is Python's absent key / None.
struct V10Confidence {
  bool has_p_intent;
  double p_intent;                       // probability of the predicted intent
  bool has_p_reject;
  double p_reject;                       // probability of REJECT
};

struct V10ProgSet {
  std::uint64_t w[(kV10ProgrammeCount + 63) / 64];
  void clear() { for (std::size_t i = 0; i < sizeof(w) / sizeof(w[0]); ++i) w[i] = 0; }
  void set(std::size_t i) { w[i / 64] |= std::uint64_t(1) << (i % 64); }
  bool test(std::size_t i) const { return (w[i / 64] >> (i % 64)) & 1u; }
  std::size_t count() const;
};

// Per-request scratch (one per concurrent caller). reserve() once; evaluate() refuses (fail-safe HELD) a text
// longer than max_text_bytes instead of allocating.
class V10Workspace {
 public:
  static const std::size_t kDefaultMaxTextBytes = 2048;
  bool reserve(std::size_t max_text_bytes, std::size_t program_size);
  std::size_t maxTextBytes() const { return max_text_; }

 private:
  friend class V10SafetyGate;
  friend class V10Rules;
  struct Span3 { int begin, end, programme; };
  RegexMatcher matcher;
  std::vector<std::uint32_t> text, nums_text, lowered;
  std::vector<Span3> spans;
  std::vector<std::int64_t> nums;
  std::size_t max_text_ = 0;
};

class V10SafetyGate {
 public:
  V10SafetyGate();
  // Compiles all patterns for `profile` (programme / option arrays are copied). False = unusable gate:
  // evaluate() then holds every request.
  bool init(const V10Profile& profile);
  bool ready() const { return ready_; }
  std::size_t largestProgram() const { return pool_.largestProgram(); }
  std::size_t patternMemoryBytes() const { return pool_.memoryBytes(); }

  // V10SafetyGate.evaluate(text, cmd, device_state, confidence). device_state: nullptr (unknown) or e.g. "IDLE",
  // "RUNNING", "PAUSED" (ASCII, case-insensitive). confidence: nullptr = Python None (stage 2b skipped).
  void evaluate(const char* text, std::size_t length, const V10Command& cmd, const char* device_state,
                const V10Confidence* confidence, V10Workspace& ws, V10Decision* out) const;
  void evaluate(const char* text, std::size_t length, const V10Command& cmd, const char* device_state,
                V10Workspace& ws, V10Decision* out) const {
    evaluate(text, length, cmd, device_state, 0, ws, out);
  }

  // V10SafetyGate._named_programmes over a decoded text (used by rule R2).
  void namedProgrammes(const std::uint32_t* text, int n, V10Workspace& ws, V10ProgSet* out) const;

 private:
  bool search(const Regex& re, const std::uint32_t* t, int n, int start, V10Workspace& ws, RegexMatch* m) const;
  bool found(int re, const std::uint32_t* t, int n, V10Workspace& ws) const;
  bool mentionsProgramme(const std::uint32_t* t, int n, int programme, V10Workspace& ws) const;
  void alternativeProgrammes(const std::uint32_t* t, int n, V10Workspace& ws, V10ProgSet* out) const;
  bool unnegated(int re, const std::uint32_t* t, int n, V10Workspace& ws) const;
  void numbersIn(const std::uint32_t* t, int n, V10Workspace& ws) const;
  int onlyNegated(int field, const V10Value& v, const std::uint32_t* t, int n, V10Workspace& ws) const;

  RegexPool pool_;
  Regex re_[kV10GatePatternCount];
  Regex prog_[kV10ProgrammeCount];
  Regex prog_ctx_[kV10ProgrammeCount];
  Regex alias_[kV10AliasCount];
  std::vector<Regex> number_words_;
  std::vector<Regex> value_re_;          // kV10Tables.value_patterns (ok == false: no pattern)
  V10ProgSet programme_is_option_, programme_has_underscore_, profile_programmes_;
  std::uint64_t profile_options_;        // bit per kV10Tables.options index
  V10AllowedValue temperatures_[16];
  std::size_t temperature_count_;
  V10AllowedValue spin_speeds_[24];
  std::size_t spin_speed_count_;
  int max_minutes_[5];
  bool allow_device_default_start_;
  bool accept_restriction_caps_;
  bool has_max_reject_prob_;
  double max_reject_prob_;
  bool has_min_intent_confidence_;
  double min_intent_confidence_;
  bool ready_;
};

// V10Rules(allowed_values, enable, gate).apply(text, cmd)
struct V10RulesConfig {
  V10Span<int> allowed[kV10FieldCount];  // integer values the model can output, per field (empty = none)
  const std::uint16_t* allowed_programmes; // program_concept values (symbol ids)
  std::size_t allowed_programme_count;
  bool enable_r1;
  bool enable_r2;
  V10RulesConfig();
};

struct V10RuleTrace { const char* rule; std::uint8_t field; V10Value old_value; V10Value new_value; };

class V10Rules {
 public:
  V10Rules();
  bool init(const V10RulesConfig& config, const V10SafetyGate* gate);  // gate may be nullptr (R2 off)
  std::size_t largestProgram() const { return pool_.largestProgram(); }
  // Returns the repaired command in *out and the applied changes in *trace (at most kV10FieldCount entries).
  void apply(const char* text, std::size_t length, const V10Command& cmd, V10Workspace& ws, V10Command* out,
             V10RuleTrace* trace, std::size_t* trace_count) const;

 private:
  struct Pattern { std::uint8_t field; int scale; Regex re; };
  RegexPool pool_;
  Regex self_correction_;
  std::vector<Pattern> patterns_;
  V10RulesConfig config_;
  const V10SafetyGate* gate_;
  bool ready_;
};

} }  // namespace washer::v10
