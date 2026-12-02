#include "v10_tables.hpp"

#include <cstring>

namespace washer { namespace v10 {
namespace {
#include "v10_gate_tables.inc"

// constexpr helpers keep kV10Tables constant-initialised (no static constructor)
template <typename T, std::size_t N> constexpr V10Span<T> span(const T (&a)[N]) { return V10Span<T>{a, N}; }
// generated symbol arrays hold one placeholder element when empty, so the count is passed separately
constexpr V10SymbolList list(const std::uint16_t* a, std::size_t n) { return V10SymbolList{a, n}; }
}  // namespace

const V10Tables kV10Tables = {
  kV10SymbolNames, sizeof(kV10SymbolNames) / sizeof(kV10SymbolNames[0]),
  list(kV10Programmes, kV10ProgrammesCount),
  list(kV10Options, kV10OptionsCount),
  list(kV10Intents, kV10IntentsCount),
  list(kV10MotorIntents, kV10MotorIntentsCount),
  list(kV10ParamIntents, kV10ParamIntentsCount),
  list(kV10QueryIntents, kV10QueryIntentsCount),
  list(kV10ForwardIntents, kV10ForwardIntentsCount),
  list(kV10HeatingProgrammes, kV10HeatingProgrammesCount),
  list(kV10InferableProgrammes, kV10InferableProgrammesCount),
  span(kV10AllowedValues),
  span(kV10AllowedFields),
  kV10SourceFields, sizeof(kV10SourceFields) / sizeof(kV10SourceFields[0]),
  span(kV10DefaultTemperatures),
  span(kV10DefaultSpinSpeeds),
  kV10DefaultMaxMinutes,
  kV10DefaultAllowDeviceDefaultStart,
  kV10DefaultAcceptRestrictionCaps,
  span(kV10GatePatterns),
  span(kV10NumberWords),
  span(kV10ProgrammePatterns),
  span(kV10AliasPatterns),
  span(kV10ValuePatterns),
  kV10RulesSelfCorrection,
  span(kV10RulesStagePatterns),
  span(kV10RulesDelayPatterns),
  span(kV10RulesNumberWords),
  span(kV10UnicodeWordRanges),
  span(kV10UnicodeSpaceRanges),
  span(kV10UnicodeDecimalZeros),
};

static_assert(sizeof(kV10Programmes) / sizeof(kV10Programmes[0]) == kV10ProgrammeCount, "programme table size");
static_assert(sizeof(kV10Options) / sizeof(kV10Options[0]) == kV10OptionCount, "option table size");
static_assert(sizeof(kV10GatePatterns) / sizeof(kV10GatePatterns[0]) == kV10GatePatternCount, "pattern table size");
static_assert(sizeof(kV10AliasPatterns) / sizeof(kV10AliasPatterns[0]) == kV10AliasCount, "alias table size");
static_assert(sizeof(kV10ProgrammePatterns) / sizeof(kV10ProgrammePatterns[0]) == kV10ProgrammeCount,
              "programme pattern table size");

int v10FindSymbol(const char* text, std::size_t length) {
  // symbol names are sorted (generator), so binary search
  std::size_t lo = 0, hi = kV10Tables.symbol_count;
  while (lo < hi) {
    const std::size_t mid = (lo + hi) / 2;
    const char* name = kV10Tables.symbol_names[mid];
    const std::size_t n = std::strlen(name);
    int c = std::memcmp(name, text, n < length ? n : length);
    if (c == 0) c = n < length ? -1 : (n > length ? 1 : 0);
    if (c == 0) return static_cast<int>(mid);
    if (c < 0) lo = mid + 1; else hi = mid;
  }
  return -1;
}

int v10ProgrammeIndex(int sym) {
  for (std::size_t i = 0; i < kV10Tables.programmes.count; ++i)
    if (kV10Tables.programmes.items[i] == sym) return static_cast<int>(i);
  return -1;
}

int v10OptionIndex(int sym) {
  for (std::size_t i = 0; i < kV10Tables.options.count; ++i)
    if (kV10Tables.options.items[i] == sym) return static_cast<int>(i);
  return -1;
}

} }  // namespace washer::v10
