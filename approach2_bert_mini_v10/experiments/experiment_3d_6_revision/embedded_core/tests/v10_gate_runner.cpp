// Schema-10 gate / rules / normalise parity runner (driven by test_v10_safety_gate_parity.py).
//
// One request per line, '|'-separated; strings are hex-encoded UTF-8:
//   G|text|state|profile|conf|<command>  V10SafetyGate::evaluate
//   R|text|enable|allowed|<command>    V10Rules::apply
//   N|<command>                        v10Normalise
//   D|text|state|profile|conf|<command>  evaluate, then v10ApplyDeviceDefaults (decision JSON plus device_command
//                                        and defaulted_fields)
// <command> is "R" ({"reject": true}) or the 40 fields in contract order, each "~" (None), "b:0|1", "n:<int>",
// "s:<hex>", "l:<hex>,<hex>" (list; "x" = non-string item) or "d:<hexkey>=<value>;..." (constraints).
// state is "~" or hex. profile is "-" or "T=v/v;S=v/v;M=a/b/c/d/e;P=hex/hex;O=hex/hex;D=0|1;C=0|1;R=<f>;I=<f>".
// conf is "~" (None) or "<p_intent>/<p_reject>", each "~" (absent) or <f>; <f> = 16 hex digits of the IEEE-754
// double (big-endian bits), so no decimal parsing is involved.
// allowed is "field=1/2/3;...;program_concept=hex/hex". Prints one JSON object per line.
#include "../v10_defaults.hpp"
#include "../v10_safety_gate.hpp"

#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <string>
#include <vector>

using namespace washer::v10;

namespace {
int hexDigit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return 0;
}
std::string unhex(const std::string& s) {
  std::string o;
  for (std::size_t i = 0; i + 1 < s.size(); i += 2) o.push_back(static_cast<char>(hexDigit(s[i]) * 16 + hexDigit(s[i + 1])));
  return o;
}
std::vector<std::string> split(const std::string& s, char d) {
  std::vector<std::string> v;
  std::size_t a = 0;
  for (std::size_t i = 0; i <= s.size(); ++i) if (i == s.size() || s[i] == d) { v.push_back(s.substr(a, i - a)); a = i + 1; }
  return v;
}

std::deque<std::string> g_arena;  // unknown strings referenced by V10Value::raw

V10Value stringValue(const std::string& text) {
  const int sym = v10FindSymbol(text.data(), text.size());
  if (sym >= 0) return V10Value::symbol(static_cast<std::uint16_t>(sym));
  g_arena.push_back(text);
  return V10Value::unknownString(g_arena.back().c_str());
}

V10Value parseScalar(const std::string& e) {
  if (e.size() < 2 || e[1] != ':') return V10Value::null();
  const std::string body = e.substr(2);
  if (e[0] == 'b') return V10Value::boolean_(body == "1");
  if (e[0] == 'n') return V10Value::integer(static_cast<std::int32_t>(std::atol(body.c_str())));
  if (e[0] == 's') return stringValue(unhex(body));
  return V10Value::null();
}

void parseList(const std::string& e, V10List* l) {
  l->count = 0;
  l->overflow = false;
  if (e.size() < 2 || e[0] != 'l') { l->overflow = true; return; }  // not a list: contract-invalid
  if (e.size() == 2) return;
  const std::vector<std::string> items = split(e.substr(2), ',');
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (l->count == kV10MaxListItems) { l->overflow = true; return; }
    if (items[i] == "x") { l->items[l->count++] = kV10InvalidItem; continue; }
    const std::string s = unhex(items[i]);
    const int sym = v10FindSymbol(s.data(), s.size());
    l->items[l->count++] = sym >= 0 ? static_cast<std::uint16_t>(sym) : kV10UnknownSymbol;
  }
}

void parseConstraints(const std::string& e, V10Constraints* c) {
  c->mask = 0;
  c->invalid = false;
  if (e.size() < 2 || e[0] != 'd') { c->invalid = true; return; }
  if (e.size() == 2) return;
  const std::vector<std::string> items = split(e.substr(2), ';');
  for (std::size_t i = 0; i < items.size(); ++i) {
    const std::size_t eq = items[i].find('=');
    const std::string key = unhex(items[i].substr(0, eq));
    const V10Value v = parseScalar(items[i].substr(eq + 1));
    const std::uint8_t bit = key == "cleaning_priority" ? kV10CleaningPriority : key == "fabric_care_priority"
                           ? kV10FabricCarePriority : key == "time_priority" ? kV10TimePriority : 0;
    if (!bit || !v.is(kV10Sym_HIGH)) c->invalid = true; else c->mask |= bit;
  }
}

bool parseCommand(const std::vector<std::string>& f, std::size_t at, V10Command* c) {
  c->setDefaults();
  if (f.size() == at + 1 && f[at] == "R") { c->reject = true; return true; }
  if (f.size() != at + kV10FieldCount) return false;
  for (int i = 0; i < kV10FieldCount; ++i) {
    const std::string& e = f[at + i];
    if (i == kFOptions) parseList(e, &c->options);
    else if (i == kFDisabledOptions) parseList(e, &c->disabled_options);
    else if (i == kFConstraints) parseConstraints(e, &c->constraints);
    else c->field[i] = e == "~" ? V10Value::null() : parseScalar(e);
  }
  return true;
}

// ------------------------------------------------------------------------------------------ JSON out
void jsonString(const std::string& s) {
  std::cout << '"';
  for (std::size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == '"') std::cout << "\\\"";
    else if (c == '\\') std::cout << "\\\\";
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); std::cout << b; }
    else std::cout << static_cast<char>(c);
  }
  std::cout << '"';
}
void jsonValue(const V10Value& v) {
  switch (v.kind) {
    case kV10Null: std::cout << "null"; break;
    case kV10Bool: std::cout << (v.boolean ? "true" : "false"); break;
    case kV10Int: std::cout << v.number; break;
    default: jsonString(v10Str(v));
  }
}
void jsonList(const V10List& l) {
  std::cout << '[';
  for (std::uint8_t i = 0; i < l.count; ++i) { if (i) std::cout << ','; jsonString(v10SymbolName(l.items[i])); }
  std::cout << ']';
}
void jsonCommand(const V10Command& c) {
  if (c.reject) { std::cout << "{\"reject\":true}"; return; }
  std::cout << '{';
  for (int f = 0; f < kV10FieldCount; ++f) {
    if (f) std::cout << ',';
    jsonString(v10FieldName(f));
    std::cout << ':';
    if (f == kFOptions) jsonList(c.options);
    else if (f == kFDisabledOptions) jsonList(c.disabled_options);
    else if (f == kFConstraints) {
      static const char* const names[3] = {"cleaning_priority", "fabric_care_priority", "time_priority"};
      std::cout << '{';
      bool first = true;
      for (int k = 0; k < 3; ++k) if (c.constraints.mask & (1u << k)) {
        if (!first) std::cout << ',';
        jsonString(names[k]);
        std::cout << ":\"HIGH\"";
        first = false;
      }
      std::cout << '}';
    } else jsonValue(c.field[f]);
  }
  std::cout << '}';
}
void jsonStrings(const std::vector<std::string>& v) {
  std::cout << '[';
  for (std::size_t i = 0; i < v.size(); ++i) { if (i) std::cout << ','; jsonString(v[i]); }
  std::cout << ']';
}

// ------------------------------------------------------------------------------------------ profile / rules config
struct ProfileStore {
  std::vector<V10AllowedValue> temps, spins;
  std::vector<std::uint16_t> progs, opts;
};

V10AllowedValue allowedOf(const std::string& e) {
  const V10Value v = parseScalar(e);
  V10AllowedValue a = {v.kind, v.sym, v.number};
  if (v.kind == kV10Bool) a.number = v.boolean ? 1 : 0;
  return a;
}

double doubleOf(const std::string& h) {
  std::uint64_t bits = 0;
  for (std::size_t i = 0; i < h.size(); ++i) bits = (bits << 4) | static_cast<std::uint64_t>(hexDigit(h[i]));
  double d;
  std::memcpy(&d, &bits, sizeof d);
  return d;
}

std::vector<std::uint16_t> symbolsOf(const std::string& s) {
  std::vector<std::uint16_t> out;
  if (s.empty()) return out;
  const std::vector<std::string> items = split(s, '/');
  for (std::size_t i = 0; i < items.size(); ++i) {
    const std::string name = unhex(items[i]);
    const int sym = v10FindSymbol(name.data(), name.size());
    out.push_back(sym >= 0 ? static_cast<std::uint16_t>(sym) : kV10UnknownSymbol);
  }
  return out;
}

V10Profile parseProfile(const std::string& spec, ProfileStore* store) {
  V10Profile p = V10Profile::defaults();
  if (spec == "-") return p;
  const std::vector<std::string> parts = split(spec, ';');
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const char key = parts[i][0];
    const std::string val = parts[i].substr(2);
    if (key == 'T' || key == 'S') {
      std::vector<V10AllowedValue>& dst = key == 'T' ? store->temps : store->spins;
      const std::vector<std::string> items = split(val, '/');
      for (std::size_t k = 0; k < items.size(); ++k) if (!items[k].empty()) dst.push_back(allowedOf(items[k]));
      V10Span<V10AllowedValue> s = {dst.empty() ? 0 : &dst[0], dst.size()};
      if (key == 'T') p.temperatures = s; else p.spin_speeds = s;
    } else if (key == 'M') {
      const std::vector<std::string> items = split(val, '/');
      for (int k = 0; k < 5; ++k) p.max_minutes[k] = items[k] == "-" ? -1 : std::atoi(items[k].c_str());
    } else if (key == 'P') {
      store->progs = symbolsOf(val);
      p.programmes = store->progs.empty() ? &kV10Tables.programmes.items[0] : &store->progs[0];
      p.programme_count = store->progs.size();
    } else if (key == 'O') {
      store->opts = symbolsOf(val);
      p.options = store->opts.empty() ? &kV10Tables.options.items[0] : &store->opts[0];
      p.option_count = store->opts.size();
    } else if (key == 'D') {
      p.allow_device_default_start = val == "1";
    } else if (key == 'C') {
      p.accept_restriction_caps = val == "1";
    } else if (key == 'R') {
      p.has_max_reject_prob_for_motor = true;
      p.max_reject_prob_for_motor = doubleOf(val);
    } else if (key == 'I') {
      p.has_min_intent_confidence = true;
      p.min_intent_confidence = doubleOf(val);
    }
  }
  return p;
}
}  // namespace

int main() {
  V10SafetyGate default_gate;
  if (!default_gate.init(V10Profile::defaults())) { std::cerr << "gate init failed\n"; return 3; }
  V10Workspace ws;
  ws.reserve(V10Workspace::kDefaultMaxTextBytes, default_gate.largestProgram() + 64);
  std::string line;
  while (std::getline(std::cin, line)) {
    g_arena.clear();
    const std::vector<std::string> f = split(line, '|');
    V10Command cmd;
    if (f[0] == "G" || f[0] == "D") {
      if (f.size() < 6 || !parseCommand(f, 5, &cmd)) return 2;
      V10Confidence conf = {false, 0.0, false, 0.0};
      if (f[4] != "~") {
        const std::vector<std::string> pc = split(f[4], '/');
        if (pc.size() != 2) return 2;
        if (pc[0] != "~") { conf.has_p_intent = true; conf.p_intent = doubleOf(pc[0]); }
        if (pc[1] != "~") { conf.has_p_reject = true; conf.p_reject = doubleOf(pc[1]); }
      }
      const std::string text = unhex(f[1]);
      const std::string state = f[2] == "~" ? std::string() : unhex(f[2]);
      ProfileStore store;
      V10SafetyGate custom;
      const V10SafetyGate* gate = &default_gate;
      V10Profile prof = V10Profile::defaults();
      if (f[3] != "-") {
        prof = parseProfile(f[3], &store);
        if (!custom.init(prof)) { std::cerr << "profile gate init failed\n"; return 3; }
        gate = &custom;
      }
      V10Decision d;
      gate->evaluate(text.data(), text.size(), cmd, f[2] == "~" ? 0 : state.c_str(), f[4] == "~" ? 0 : &conf, ws, &d);
      V10DeviceCommand dev;
      if (f[0] == "D") v10ApplyDeviceDefaults(&d, prof, kV10DeviceDefaults, &dev);
      std::cout << "{\"status\":";
      jsonString(v10StatusName(d.status));
      std::cout << ",\"action\":";
      jsonString(v10ActionName(d.action));
      std::cout << ",\"can_actuate_motor\":" << (d.can_actuate_motor ? "true" : "false")
                << ",\"can_heat_water\":" << (d.can_heat_water ? "true" : "false") << ",\"dispatched_command\":";
      if (d.dispatch == V10Dispatch::kEmpty) std::cout << "{}";
      else if (d.dispatch == V10Dispatch::kIntentOnly) { std::cout << "{\"intent\":"; jsonValue(d.dispatched.field[kFIntent]); std::cout << '}'; }
      else jsonCommand(d.dispatched);
      std::cout << ",\"suppressed_fields\":{";
      for (std::uint8_t i = 0; i < d.suppressed_count; ++i) {
        if (i) std::cout << ',';
        jsonString(v10FieldName(d.suppressed[i].field));
        std::cout << ':';
        jsonValue(d.suppressed[i].value);
      }
      std::cout << "},\"unresolved\":";
      jsonStrings(d.unresolved);
      std::cout << ",\"reasons\":";
      jsonStrings(d.reasons);
      if (f[0] == "D") {
        std::cout << ",\"device_command\":";
        if (dev.present) jsonCommand(dev.command); else std::cout << "null";
        std::cout << ",\"defaulted_fields\":{";
        for (std::uint8_t i = 0; i < dev.defaulted_count; ++i) {
          if (i) std::cout << ',';
          jsonString(v10FieldName(dev.defaulted[i]));
          std::cout << ':';
          jsonValue(dev.command.field[dev.defaulted[i]]);
        }
        std::cout << '}';
      }
      std::cout << "}\n";
    } else if (f[0] == "R") {
      if (f.size() < 5 || !parseCommand(f, 4, &cmd)) return 2;
      const std::string text = unhex(f[1]);
      V10RulesConfig cfg;
      cfg.enable_r1 = f[2].find("R1") != std::string::npos;
      cfg.enable_r2 = f[2].find("R2") != std::string::npos;
      std::vector<std::vector<int> > ints(kV10FieldCount);
      std::vector<std::uint16_t> progs;
      const std::vector<std::string> parts = split(f[3], ';');
      for (std::size_t i = 0; i < parts.size(); ++i) {
        const std::size_t eq = parts[i].find('=');
        if (eq == std::string::npos) continue;
        const std::string name = parts[i].substr(0, eq), val = parts[i].substr(eq + 1);
        if (name == "program_concept") { progs = symbolsOf(val); continue; }
        const int field = v10FindField(name.data(), name.size());
        if (field < 0 || val.empty()) continue;
        const std::vector<std::string> items = split(val, '/');
        for (std::size_t k = 0; k < items.size(); ++k) ints[field].push_back(std::atoi(items[k].c_str()));
        cfg.allowed[field].items = &ints[field][0];
        cfg.allowed[field].count = ints[field].size();
      }
      cfg.allowed_programmes = progs.empty() ? 0 : &progs[0];
      cfg.allowed_programme_count = progs.size();
      V10Rules rules;
      if (!rules.init(cfg, &default_gate)) { std::cerr << "rules init failed\n"; return 3; }
      ws.reserve(V10Workspace::kDefaultMaxTextBytes, rules.largestProgram() + default_gate.largestProgram());
      V10Command out;
      V10RuleTrace trace[kV10FieldCount];
      std::size_t count = 0;
      rules.apply(text.data(), text.size(), cmd, ws, &out, trace, &count);
      std::cout << "{\"command\":";
      jsonCommand(out);
      std::cout << ",\"trace\":[";
      for (std::size_t i = 0; i < count; ++i) {
        if (i) std::cout << ',';
        std::cout << '[';
        jsonString(trace[i].rule);
        std::cout << ',';
        jsonString(v10FieldName(trace[i].field));
        std::cout << ',';
        jsonValue(trace[i].old_value);
        std::cout << ',';
        jsonValue(trace[i].new_value);
        std::cout << ']';
      }
      std::cout << "]}\n";
    } else if (f[0] == "N") {
      if (!parseCommand(f, 1, &cmd)) return 2;
      v10Normalise(&cmd);
      std::cout << "{\"command\":";
      jsonCommand(cmd);
      std::cout << "}\n";
    } else {
      return 2;
    }
  }
  return 0;
}
