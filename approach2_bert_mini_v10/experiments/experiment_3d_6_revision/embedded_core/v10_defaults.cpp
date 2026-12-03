#include "v10_defaults.hpp"

#include <string>

namespace washer { namespace v10 {

#include "v10_defaults_table.inc"

namespace {

const std::uint8_t kDefaultFieldId[kV10DefaultFieldCount] = {kFTemperature, kFSpinSpeed, kFWaterLevel, kFWashDuration,
                                                             kFRinseCount};
const int kNoField = -1;
const int kConstraintFieldOf[kV10DefaultFieldCount] = {kFTemperatureConstraint, kFSpinSpeedConstraint,
                                                       kFWaterLevelConstraint, kNoField, kNoField};
const int kSourceFieldOf[kV10DefaultFieldCount] = {kFTemperatureSource, kFSpinSpeedSource, kFWaterLevelSource,
                                                   kFWashDurationSource, kNoField};
const char kDefaultSource[] = "DEFAULT";

V10Value valueOf(const V10AllowedValue& a) {
  if (a.kind == kV10Int) return V10Value::integer(a.number);
  if (a.kind == kV10String) return V10Value::symbol(a.sym);
  if (a.kind == kV10Bool) return V10Value::boolean_(a.number != 0);
  return V10Value::null();
}

bool sameAllowed(const V10AllowedValue& a, const V10AllowedValue& b) {
  if (a.kind != b.kind) return false;
  return a.kind == kV10String ? a.sym == b.sym : a.number == b.number;
}

bool inSpan(const V10Span<V10AllowedValue>& span, const V10AllowedValue& v) {
  for (std::size_t i = 0; i < span.count; ++i) if (sameAllowed(span.items[i], v)) return true;
  return false;
}

bool inProfile(int def, const V10AllowedValue& v, const V10Profile& p) {
  if (def == kV10DefTemperature) return inSpan(p.temperatures, v);
  if (def == kV10DefSpinSpeed) return inSpan(p.spin_speeds, v);
  if (def == kV10DefWashDuration) return p.max_minutes[0] < 0 || v.number <= p.max_minutes[0];
  return true;
}

bool needsNoHeat(const V10AllowedValue& v) {
  return (v.kind == kV10String && v.sym == kV10Sym_COLD) || (v.kind == kV10Int && v.number == 20);
}

bool programmeAllowed(const V10Profile& p, std::uint16_t prog) {
  if (!p.programmes || p.programme_count == 0) return true;     // None / empty = every programme
  for (std::size_t i = 0; i < p.programme_count; ++i) if (p.programmes[i] == prog) return true;
  return false;
}

}  // namespace

void v10ApplyDeviceDefaults(V10Decision* d, const V10Profile& profile, const V10DeviceDefaultsTable& table,
                            V10DeviceCommand* out) {
  out->present = false;
  out->defaulted_count = 0;
  out->command.setDefaults();
  const V10Value& intent = d->dispatched.field[kFIntent];
  if (!(d->status == V10Status::kAccepted && d->action == V10Action::kExecuteCycle && d->can_actuate_motor &&
        d->dispatch == V10Dispatch::kFull && (intent.is(kV10Sym_START_CYCLE) || intent.is(kV10Sym_START_NEW_CYCLE))))
    return;
  out->present = true;
  out->command = d->dispatched;
  V10Command& dev = out->command;
  std::string filled;
  int prog = -1;
  if (dev.field[kFProgramConcept].isNull()) {
    if (programmeAllowed(profile, table.default_programme)) {
      prog = table.default_programme;
      dev.field[kFProgramConcept] = V10Value::symbol(table.default_programme);
      dev.field[kFProgramSource] = V10Value::unknownString(kDefaultSource);
      out->defaulted[out->defaulted_count++] = kFProgramConcept;
      filled += std::string("program_concept=") + v10SymbolName(table.default_programme);
    }
  } else if (dev.field[kFProgramConcept].kind == kV10String) {
    prog = dev.field[kFProgramConcept].sym;
  }
  const V10DefaultEntry* entry = 0;
  if (prog >= 0) {
    bool excluded = false;
    for (std::size_t i = 0; i < table.no_defaults.count; ++i) if (table.no_defaults.items[i] == prog) excluded = true;
    if (!excluded) {
      entry = &table.fallback;
      for (std::size_t i = 0; i < table.programmes.count; ++i)
        if (table.programmes.items[i].programme == prog) { entry = &table.programmes.items[i]; break; }
    }
  }
  bool kept_cold = false;
  for (int k = 0; entry && k < kV10DefaultFieldCount; ++k) {
    const int f = kDefaultFieldId[k];
    if (!(entry->present & (1u << k)) || !dev.field[f].isNull()) continue;
    if (kConstraintFieldOf[k] != kNoField && !dev.field[kConstraintFieldOf[k]].isNull()) continue;
    V10AllowedValue v = entry->value[k];
    bool cold = false;
    if (k == kV10DefTemperature && !needsNoHeat(v) && !d->can_heat_water) {
      v.kind = kV10String;
      v.sym = kV10Sym_COLD;
      v.number = 0;
      cold = true;
    }
    if (!inProfile(k, v, profile)) continue;
    kept_cold = kept_cold || cold;
    dev.field[f] = valueOf(v);
    if (kSourceFieldOf[k] != kNoField) dev.field[kSourceFieldOf[k]] = V10Value::unknownString(kDefaultSource);
    out->defaulted[out->defaulted_count++] = static_cast<std::uint8_t>(f);
    if (!filled.empty()) filled += ", ";
    filled += std::string(v10FieldName(f)) + "=" + v10Str(dev.field[f]);
  }
  if (!filled.empty()) d->reasons.push_back("Device defaults filled: " + filled + ".");
  if (kept_cold) d->reasons.push_back("Programme default would heat; kept COLD because no heat was requested.");
}

} }  // namespace washer::v10
