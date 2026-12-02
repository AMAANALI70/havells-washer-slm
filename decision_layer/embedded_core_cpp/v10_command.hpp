#pragma once

// Schema-10 command (40 fields, or {"reject": true}) with the contract check (command_contract_v10.validate_output)
// and v10_schema.normalise_command. Plain data, no heap: ~0.6 KB per command on the ESP32-S3.

#include "v10_tables.hpp"
#include <cstddef>
#include <cstdint>
#include <string>

namespace washer { namespace v10 {

// Field order = the contract's DEFAULTS order (checked by the generator).
enum V10Field {
  kFIntent, kFProgramConcept, kFProgramSource, kFLoadType, kFLoadTypeSource, kFSoilLevel, kFSoilLevelSource,
  kFStainType, kFStainTypeSource, kFTemperature, kFTemperatureSource, kFTemperatureConstraint, kFSpinSpeed,
  kFSpinSpeedSource, kFSpinSpeedConstraint, kFWaterLevel, kFWaterLevelSource, kFWaterLevelConstraint,
  kFWashDuration, kFWashDurationSource, kFSoak, kFSoakSource, kFSoakDuration, kFRinseCount, kFDry, kFDrySource,
  kFDryDuration, kFOptions, kFDisabledOptions, kFConstraints, kFSpinDuration, kFSpinDurationSource,
  kFDelayDuration, kFDelayDurationSource, kFDryMode, kFDryModeSource, kFHeaterMode, kFHeaterModeSource,
  kFCustomWashMode, kFCustomWashModeSource, kV10FieldCount
};
const char* v10FieldName(int field);
int v10FindField(const char* name, std::size_t length);  // -1 if unknown

static const std::uint16_t kV10UnknownSymbol = 0xFFFF;  // a string outside the contract vocabulary
static const std::uint16_t kV10InvalidItem = 0xFFFE;    // a list item that is not a string
static const std::size_t kV10MaxListItems = 24;

// One JSON scalar. Strings are contract symbols; any other string is kept as a borrowed pointer (`raw`) so the
// contract check can report it -- such a command is never valid, so `raw` only ever reaches the reasons /
// intent-only dispatch of an invalid command. The caller keeps that text alive while it uses the decision.
struct V10Value {
  std::uint8_t kind;     // V10ValueKind
  bool boolean;
  std::uint16_t sym;     // kind == kV10String
  std::int32_t number;   // kind == kV10Int
  const char* raw;       // kind == kV10String && sym == kV10UnknownSymbol

  static V10Value null() { V10Value v = {kV10Null, false, 0, 0, 0}; return v; }
  static V10Value boolean_(bool b) { V10Value v = {kV10Bool, b, 0, 0, 0}; return v; }
  static V10Value integer(std::int32_t n) { V10Value v = {kV10Int, false, 0, n, 0}; return v; }
  static V10Value symbol(std::uint16_t s) { V10Value v = {kV10String, false, s, 0, 0}; return v; }
  static V10Value unknownString(const char* text) { V10Value v = {kV10String, false, kV10UnknownSymbol, 0, text}; return v; }

  bool isNull() const { return kind == kV10Null; }
  bool isTrue() const { return kind == kV10Bool && boolean; }          // Python `is True`
  bool isInt() const { return kind == kV10Int; }                      // int, not bool
  bool is(std::uint16_t s) const { return kind == kV10String && sym == s; }
  bool equals(const V10Value& o) const;                               // Python ==
  bool equalsInt(std::int64_t n) const;                               // Python == against an int
};
std::string v10Repr(const V10Value& v);  // Python repr(): None, True, 40, 'COTTON'
std::string v10Str(const V10Value& v);   // Python str():  None, True, 40, COTTON
std::string v10IntText(std::int64_t n);

struct V10List {
  std::uint8_t count;
  bool overflow;                         // more than kV10MaxListItems items: contract-invalid
  std::uint16_t items[kV10MaxListItems];
  bool contains(std::uint16_t s) const;
};

enum V10ConstraintKey { kV10CleaningPriority = 1, kV10FabricCarePriority = 2, kV10TimePriority = 4 };
struct V10Constraints {
  std::uint8_t mask;  // keys present with value "HIGH"
  bool invalid;       // an unknown key or a value other than "HIGH"
};

struct V10Command {
  bool reject;                            // the command is exactly {"reject": true}
  V10Value field[kV10FieldCount];         // scalar fields; kFOptions / kFDisabledOptions / kFConstraints unused
  V10List options;
  V10List disabled_options;
  V10Constraints constraints;

  void setDefaults();                     // contract DEFAULTS with intent = None
  bool isDefault(int f) const;            // field equals its DEFAULTS value
  std::uint16_t intentSym() const { return field[kFIntent].kind == kV10String ? field[kFIntent].sym : kV10UnknownSymbol; }
};

// command_contract_v10.validate_output. On failure `error` receives the contract's ValueError message.
bool v10Validate(const V10Command& cmd, std::string* error);
// v10_schema.normalise_command (no-op on a reject command).
void v10Normalise(V10Command* cmd);

} }  // namespace washer::v10
