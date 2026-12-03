#pragma once

// Device defaults: C++11 port of experiment_v10_1_bert_mini/v10_defaults.py (apply_device_defaults), with
// golden-file parity (tests/test_v10_device_defaults_parity.py).
//
// Runs after the safety gate. The gate never adds a setting; this step builds the command the washer controller
// runs, filling only the settings the user did not mention:
//   * only for an ACCEPTED EXECUTE_CYCLE of START_CYCLE / START_NEW_CYCLE with motor permission;
//   * no programme -> default_programme (the gate profile needs allow_device_default_start for such a start);
//   * per-programme values from the table (generated from device_defaults_v10.json); unlisted wash programmes use
//     the fallback; no_defaults programmes get none;
//   * a set field is never changed; a field with a user restriction is never defaulted;
//   * a default never heats: a warm default becomes COLD unless the gate authorised heating;
//   * a default outside the machine profile is skipped.
// Defaulted fields get the source "DEFAULT". No heap allocation except the appended reason strings.

#include "v10_safety_gate.hpp"
#include <cstddef>
#include <cstdint>

namespace washer { namespace v10 {

enum V10DefaultField { kV10DefTemperature, kV10DefSpinSpeed, kV10DefWaterLevel, kV10DefWashDuration,
                       kV10DefRinseCount, kV10DefaultFieldCount };

struct V10DefaultEntry {
  std::uint16_t programme;                       // symbol id (kV10NoSymbol for the fallback entry)
  std::uint8_t present;                          // bit per V10DefaultField
  V10AllowedValue value[kV10DefaultFieldCount];
};

struct V10DeviceDefaultsTable {
  std::uint16_t default_programme;
  V10DefaultEntry fallback;
  V10Span<V10DefaultEntry> programmes;
  V10Span<std::uint16_t> no_defaults;
};

extern const V10DeviceDefaultsTable kV10DeviceDefaults;  // generated: v10_defaults_table.inc

struct V10DeviceCommand {
  bool present;                                  // false = no cycle starts (Python device_command None)
  V10Command command;
  std::uint8_t defaulted_count;
  std::uint8_t defaulted[kV10DefaultFieldCount + 1];  // field ids, in Python insertion order
};

// apply_device_defaults(decision, defaults, profile): fills *out and appends the reason strings to decision->reasons.
void v10ApplyDeviceDefaults(V10Decision* decision, const V10Profile& profile, const V10DeviceDefaultsTable& table,
                            V10DeviceCommand* out);

} }  // namespace washer::v10
