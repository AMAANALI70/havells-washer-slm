#include "v10_command.hpp"

#include <cstdio>
#include <cstring>

namespace washer { namespace v10 {

namespace {
const char* const kFieldNames[kV10FieldCount] = {
  "intent", "program_concept", "program_source", "load_type", "load_type_source", "soil_level",
  "soil_level_source", "stain_type", "stain_type_source", "temperature", "temperature_source",
  "temperature_constraint", "spin_speed", "spin_speed_source", "spin_speed_constraint", "water_level",
  "water_level_source", "water_level_constraint", "wash_duration", "wash_duration_source", "soak",
  "soak_source", "soak_duration", "rinse_count", "dry", "dry_source", "dry_duration", "options",
  "disabled_options", "constraints", "spin_duration", "spin_duration_source", "delay_duration",
  "delay_duration_source", "dry_mode", "dry_mode_source", "heater_mode", "heater_mode_source",
  "custom_wash_mode", "custom_wash_mode_source"};

bool isSourceField(int f) {
  const std::size_t n = std::strlen(kFieldNames[f]);
  return n > 7 && std::strcmp(kFieldNames[f] + n - 7, "_source") == 0;
}

bool listValid(const V10List& l) {
  if (l.overflow) return false;
  for (std::uint8_t i = 0; i < l.count; ++i) {
    if (v10OptionIndex(l.items[i]) < 0) return false;  // non-string, unknown string, or not a catalogue function
    for (std::uint8_t j = 0; j < i; ++j) if (l.items[j] == l.items[i]) return false;
  }
  return true;
}

bool matchesAllowed(const V10Value& v, const V10AllowedValue& a) {
  if (v.kind != a.kind) return false;  // `type(x) is type(allowed)`
  switch (a.kind) {
    case kV10Null: return true;
    case kV10Bool: return v.boolean == (a.number != 0);
    case kV10Int: return v.number == a.number;
    default: return v.sym == a.sym;
  }
}

}  // namespace

std::string v10IntText(std::int64_t n) {  // no printf("%lld"): older newlib / MinGW runtimes lack it
  char buf[24];
  int i = sizeof(buf) - 1;
  buf[i] = 0;
  std::uint64_t u = n < 0 ? 0 - static_cast<std::uint64_t>(n) : static_cast<std::uint64_t>(n);
  do { buf[--i] = static_cast<char>('0' + u % 10); u /= 10; } while (u);
  if (n < 0) buf[--i] = '-';
  return std::string(buf + i);
}

const char* v10FieldName(int field) { return field >= 0 && field < kV10FieldCount ? kFieldNames[field] : ""; }

int v10FindField(const char* name, std::size_t length) {
  for (int f = 0; f < kV10FieldCount; ++f)
    if (std::strlen(kFieldNames[f]) == length && std::memcmp(kFieldNames[f], name, length) == 0) return f;
  return -1;
}

bool V10Value::equals(const V10Value& o) const {
  // Python ==: bool and int compare by value (True == 1); strings by content; None only equals None.
  const bool num_a = kind == kV10Bool || kind == kV10Int, num_b = o.kind == kV10Bool || o.kind == kV10Int;
  if (num_a || num_b) {
    if (!(num_a && num_b)) return false;
    const std::int64_t a = kind == kV10Bool ? (boolean ? 1 : 0) : number;
    const std::int64_t b = o.kind == kV10Bool ? (o.boolean ? 1 : 0) : o.number;
    return a == b;
  }
  if (kind != o.kind) return false;
  if (kind == kV10Null) return true;
  if (sym != kV10UnknownSymbol || o.sym != kV10UnknownSymbol) return sym == o.sym;
  return raw && o.raw && std::strcmp(raw, o.raw) == 0;
}

bool V10Value::equalsInt(std::int64_t n) const {
  if (kind == kV10Int) return number == n;
  if (kind == kV10Bool) return (boolean ? 1 : 0) == n;
  return false;
}

std::string v10Str(const V10Value& v) {
  switch (v.kind) {
    case kV10Null: return "None";
    case kV10Bool: return v.boolean ? "True" : "False";
    case kV10Int: return v10IntText(v.number);
    default: return v.sym == kV10UnknownSymbol ? std::string(v.raw ? v.raw : "") : std::string(v10SymbolName(v.sym));
  }
}

std::string v10Repr(const V10Value& v) {
  if (v.kind != kV10String) return v10Str(v);
  const std::string s = v10Str(v);
  // Python picks single quotes unless the text contains ' and no "
  const char q = (s.find('\'') != std::string::npos && s.find('"') == std::string::npos) ? '"' : '\'';
  std::string out(1, q);
  for (std::size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == '\\') out += "\\\\";
    else if (c == static_cast<unsigned char>(q)) { out += '\\'; out += q; }
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20 || c == 0x7F) { char b[8]; std::snprintf(b, sizeof(b), "\\x%02x", c); out += b; }
    else out += static_cast<char>(c);
  }
  out += q;
  return out;
}

bool V10List::contains(std::uint16_t s) const {
  for (std::uint8_t i = 0; i < count; ++i) if (items[i] == s) return true;
  return false;
}

void V10Command::setDefaults() {
  reject = false;
  for (int f = 0; f < kV10FieldCount; ++f)
    field[f] = isSourceField(f) ? V10Value::symbol(kV10Sym_UNSPECIFIED) : V10Value::null();
  options.count = disabled_options.count = 0;
  options.overflow = disabled_options.overflow = false;
  constraints.mask = 0;
  constraints.invalid = false;
}

bool V10Command::isDefault(int f) const {
  if (f == kFOptions) return options.count == 0 && !options.overflow;
  if (f == kFDisabledOptions) return disabled_options.count == 0 && !disabled_options.overflow;
  if (f == kFConstraints) return constraints.mask == 0 && !constraints.invalid;
  return isSourceField(f) ? field[f].is(kV10Sym_UNSPECIFIED) : field[f].isNull();
}

bool v10Validate(const V10Command& c, std::string* error) {
  if (c.reject) return true;
  const V10Value& intent = c.field[kFIntent];
  if (intent.kind != kV10String || !v10InList(kV10Tables.intents, intent.sym)) {
    *error = "Unsupported schema-10 intent";
    return false;
  }
  // v8.validate_command (START_NEW_CYCLE is validated as START_CYCLE; both are allowed intents here)
  for (std::size_t i = 0; i < kV10Tables.allowed_fields.count; ++i) {
    const V10AllowedField& af = kV10Tables.allowed_fields.items[i];
    const V10Value& v = c.field[af.field];
    bool ok = false;
    for (std::uint16_t k = 0; k < af.count && !ok; ++k) ok = matchesAllowed(v, kV10Tables.allowed_values.items[af.first + k]);
    if (!ok) {
      *error = std::string("Invalid ") + kFieldNames[af.field] + ": " + v10Repr(v);
      return false;
    }
  }
  for (std::size_t i = 0; i < kV10Tables.source_field_count; ++i) {
    const int f = kV10Tables.source_fields[i][0], s = kV10Tables.source_fields[i][1];
    const V10Value& src = c.field[s];
    if (!(src.is(kV10Sym_USER) || src.is(kV10Sym_INFERRED) || src.is(kV10Sym_UNSPECIFIED))) {
      *error = std::string("Invalid ") + kFieldNames[s];
      return false;
    }
    if (c.field[f].isNull() != src.is(kV10Sym_UNSPECIFIED)) {
      *error = std::string("Inconsistent ") + kFieldNames[f] + "/" + kFieldNames[s];
      return false;
    }
  }
  static const int kDurations[] = {kFWashDuration, kFSoakDuration, kFDryDuration, kFSpinDuration, kFDelayDuration};
  for (std::size_t i = 0; i < sizeof(kDurations) / sizeof(kDurations[0]); ++i) {
    const V10Value& v = c.field[kDurations[i]];
    if (!v.isNull() && (!v.isInt() || !(0 < v.number && v.number <= 1440))) {
      *error = std::string("Invalid ") + kFieldNames[kDurations[i]] +
               "; minutes must be 1..1440 under this representation";
      return false;
    }
  }
  if (!c.field[kFSoakDuration].isNull() && !c.field[kFSoak].isTrue()) { *error = "soak duration without enabled soak"; return false; }
  if (!c.field[kFDryDuration].isNull() && !c.field[kFDry].isTrue()) { *error = "dry duration without enabled dry"; return false; }
  if (!c.field[kFDryMode].isNull() && !c.field[kFDry].isTrue()) { *error = "Dry mode requires an explicit drying request"; return false; }
  if (!listValid(c.options)) { *error = "Invalid options"; return false; }
  if (!listValid(c.disabled_options)) { *error = "Invalid disabled_options"; return false; }
  for (std::uint8_t i = 0; i < c.options.count; ++i)
    if (c.disabled_options.contains(c.options.items[i])) { *error = "Same function enabled and disabled"; return false; }
  if (c.constraints.invalid) { *error = "Invalid constraints"; return false; }
  if (!c.field[kFTemperature].isNull() && !c.field[kFTemperatureConstraint].isNull()) {
    *error = "temperature has a value and a negative constraint";
    return false;
  }
  if (!c.field[kFSpinSpeed].isNull() && !c.field[kFSpinSpeedConstraint].isNull()) {
    *error = "spin_speed has a value and a negative constraint";
    return false;
  }
  const std::uint16_t it = intent.sym;
  bool extra = false;
  for (int f = 1; f < kV10FieldCount; ++f) extra = extra || !c.isDefault(f);
  if (it == kV10Sym_REQUEST_RELOAD && extra) { *error = "Power/reload goals cannot carry extra wash operations"; return false; }
  if (it == kV10Sym_SET_DELAY && c.field[kFDelayDuration].isNull()) { *error = "SET_DELAY requires a duration"; return false; }
  if (it == kV10Sym_SET_SPIN_DURATION && c.field[kFSpinDuration].isNull()) { *error = "SET_SPIN_DURATION requires a duration"; return false; }
  if (it == kV10Sym_SET_HEATER_MODE && c.field[kFHeaterMode].isNull()) { *error = "SET_HEATER_MODE requires its mode"; return false; }
  if (it == kV10Sym_SET_CUSTOM_WASH_MODE && c.field[kFCustomWashMode].isNull()) { *error = "SET_CUSTOM_WASH_MODE requires its mode"; return false; }
  // v10: pure cycle controls
  if ((it == kV10Sym_STOP || it == kV10Sym_RESUME || it == kV10Sym_CANCEL) && extra) {
    *error = "A pure cycle control cannot carry extra wash settings";
    return false;
  }
  return true;
}

void v10Normalise(V10Command* c) {
  if (c->reject) return;
  for (std::size_t i = 0; i < kV10Tables.source_field_count; ++i) {
    const int f = kV10Tables.source_fields[i][0], s = kV10Tables.source_fields[i][1];
    if (c->field[f].isNull()) c->field[s] = V10Value::symbol(kV10Sym_UNSPECIFIED);
    else if (c->field[s].isNull() || c->field[s].is(kV10Sym_UNSPECIFIED)) c->field[s] = V10Value::symbol(kV10Sym_USER);
  }
  static const int kStages[2][3] = {{kFSoak, kFSoakDuration, kFSoakSource}, {kFDry, kFDryDuration, kFDrySource}};
  for (int k = 0; k < 2; ++k) {
    if (!c->field[kStages[k][1]].isNull() && !c->field[kStages[k][0]].isTrue()) {
      c->field[kStages[k][0]] = V10Value::boolean_(true);
      V10Value& src = c->field[kStages[k][2]];
      if (src.isNull() || src.is(kV10Sym_UNSPECIFIED)) src = V10Value::symbol(kV10Sym_USER);
    }
  }
  const V10Value intent = c->field[kFIntent];
  if (intent.is(kV10Sym_STOP) || intent.is(kV10Sym_RESUME) || intent.is(kV10Sym_CANCEL)) {
    c->setDefaults();
    c->field[kFIntent] = intent;
  }
  V10List kept = c->disabled_options;
  kept.count = 0;
  for (std::uint8_t i = 0; i < c->disabled_options.count; ++i)
    if (!c->options.contains(c->disabled_options.items[i])) kept.items[kept.count++] = c->disabled_options.items[i];
  c->disabled_options.count = kept.count;
  for (std::uint8_t i = 0; i < kept.count; ++i) c->disabled_options.items[i] = kept.items[i];
}

} }  // namespace washer::v10
