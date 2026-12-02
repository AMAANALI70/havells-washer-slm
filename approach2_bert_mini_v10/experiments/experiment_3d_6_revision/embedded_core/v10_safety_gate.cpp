#include "v10_safety_gate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace washer { namespace v10 {

static_assert(kV10OptionCount <= 64, "profile option mask is 64 bits");

namespace {
const char* const kStatusNames[] = {"ACCEPTED", "HELD_FOR_CLARIFICATION", "REJECTED"};
const char* const kActionNames[] = {"EXECUTE_CYCLE", "HOLD_CYCLE", "CANCEL_CYCLE", "NO_OP_ALREADY_RUNNING",
                                    "SET_PARAMETER", "QUERY", "FORWARD_REQUEST", "REQUEST_CLARIFICATION",
                                    "HOLD_MULTISTEP", "REJECT_UNSUPPORTED", "REJECT_OUT_OF_BOUNDS"};
const std::int64_t kHugeNumber = INT64_MIN;  // a digit run Python would hold as a big int: equals no setting

std::string utf8(const std::uint32_t* t, int a, int b) {
  std::string s;
  for (int i = a; i < b; ++i) v10AppendUtf8(t[i], &s);
  return s;
}


// Python int() of a "-?<decimal digits>" run (any script); kHugeNumber past 18 digits.
std::int64_t parseInt(const std::uint32_t* t, int a, int b) {
  bool neg = false;
  if (a < b && t[a] == '-') { neg = true; ++a; }
  std::int64_t v = 0;
  for (int i = a; i < b; ++i) {
    const int d = v10DecimalValue(t[i], false);
    if (d < 0) return kHugeNumber;
    if (v > 99999999999999999LL) return kHugeNumber;
    v = v * 10 + d;
  }
  return neg ? -v : v;
}

V10Value toValue(const V10AllowedValue& a) {
  switch (a.kind) {
    case kV10Bool: return V10Value::boolean_(a.number != 0);
    case kV10Int: return V10Value::integer(a.number);
    case kV10String: return V10Value::symbol(a.sym);
    default: return V10Value::null();
  }
}

bool inValues(const V10AllowedValue* vals, std::size_t n, const V10Value& v) {
  for (std::size_t i = 0; i < n; ++i) if (toValue(vals[i]).equals(v)) return true;
  return false;
}

bool inInts(const V10AllowedValue* vals, std::size_t n, std::int64_t x) {
  for (std::size_t i = 0; i < n; ++i) if (vals[i].kind == kV10Int && vals[i].number == x) return true;
  return false;
}

std::string sortedNames(const V10ProgSet& s, const char* sep, bool quoted) {
  std::vector<const char*> names;
  for (std::size_t i = 0; i < kV10ProgrammeCount; ++i)
    if (s.test(i)) names.push_back(v10SymbolName(kV10Tables.programmes.items[i]));
  std::sort(names.begin(), names.end(), [](const char* a, const char* b) { return std::strcmp(a, b) < 0; });
  std::string out;
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i) out += sep;
    if (quoted) out += "'";
    out += names[i];
    if (quoted) out += "'";
  }
  return out;
}

void asciiLower(std::string* s) { for (std::size_t i = 0; i < s->size(); ++i) if ((*s)[i] >= 'A' && (*s)[i] <= 'Z') (*s)[i] += 32; }
void asciiUpper(std::string* s) { for (std::size_t i = 0; i < s->size(); ++i) if ((*s)[i] >= 'a' && (*s)[i] <= 'z') (*s)[i] -= 32; }

bool isMotor(std::uint16_t s) { return v10InList(kV10Tables.motor_intents, s); }

// Python f"{x:.2f}": exact binary value rounded half-to-even, "-" kept for negative values that round to zero,
// "inf" / "-inf" / "nan". Exact for |x| < 2^53 (every probability); larger values fall back to snprintf.
std::string fixed2(double x) {
  if (x != x) return "nan";
  const bool neg = std::signbit(x);
  const double ax = neg ? -x : x;
  if (ax == HUGE_VAL) return neg ? "-inf" : "inf";
  if (ax >= 9007199254740992.0) {
    char buf[400];
    std::snprintf(buf, sizeof(buf), "%.2f", x);
    return buf;
  }
  int e = 0;
  const double fr = std::frexp(ax, &e);                       // ax = fr * 2^e, fr in [0.5, 1) (or 0)
  const std::uint64_t mant = static_cast<std::uint64_t>(std::ldexp(fr, 53));
  const int k = 53 - e;                                       // ax = mant * 2^-k, k >= 0 since ax < 2^53
  const std::uint64_t num = mant * 100u;                      // < 2^60
  std::uint64_t q = 0;
  if (k == 0) {
    q = num;
  } else if (k < 64) {
    q = num >> k;
    const std::uint64_t rem = num & ((std::uint64_t(1) << k) - 1), half = std::uint64_t(1) << (k - 1);
    if (rem > half || (rem == half && (q & 1u))) ++q;
  }                                                           // k >= 64: num < 2^60 < half, rounds to 0
  const unsigned cents = static_cast<unsigned>(q % 100u);
  std::string out = neg ? "-" : "";
  out += v10IntText(static_cast<std::int64_t>(q / 100u));
  out += '.';
  out += static_cast<char>('0' + cents / 10);
  out += static_cast<char>('0' + cents % 10);
  return out;
}

// decision builders (mirror V10SafetyGate._decision)
void decide(V10Decision* d, V10Status st, V10Action ac, const V10Command& cmd, const std::string& reason) {
  d->status = st;
  d->action = ac;
  d->can_actuate_motor = d->can_heat_water = false;
  d->dispatch = V10Dispatch::kIntentOnly;
  d->dispatched.setDefaults();
  d->dispatched.field[kFIntent] = cmd.field[kFIntent];
  d->suppressed_count = 0;
  d->reasons.clear();
  d->reasons.push_back(reason);
}
void decideFull(V10Decision* d, V10Status st, V10Action ac, const V10Command& out) {
  d->status = st;
  d->action = ac;
  d->can_actuate_motor = d->can_heat_water = false;
  d->dispatch = V10Dispatch::kFull;
  d->dispatched = out;
}
}  // namespace

const char* v10StatusName(V10Status s) { return kStatusNames[static_cast<int>(s)]; }
const char* v10ActionName(V10Action a) { return kActionNames[static_cast<int>(a)]; }

V10Decision::V10Decision()
    : status(V10Status::kHeldForClarification), action(V10Action::kRequestClarification), can_actuate_motor(false),
      can_heat_water(false), dispatch(V10Dispatch::kEmpty), suppressed_count(0) {
  dispatched.setDefaults();
}

void V10Decision::suppress(int field, const V10Value& value) {
  for (std::uint8_t i = 0; i < suppressed_count; ++i)
    if (suppressed[i].field == field) { suppressed[i].value = value; return; }
  if (suppressed_count < kV10FieldCount) {
    suppressed[suppressed_count].field = static_cast<std::uint8_t>(field);
    suppressed[suppressed_count].value = value;
    ++suppressed_count;
  }
}

V10Profile V10Profile::defaults() {
  V10Profile p;
  p.temperatures = kV10Tables.default_temperatures;
  p.spin_speeds = kV10Tables.default_spin_speeds;
  for (int i = 0; i < 5; ++i) p.max_minutes[i] = kV10Tables.default_max_minutes[i];
  p.programmes = 0;
  p.programme_count = 0;
  p.options = 0;
  p.option_count = 0;
  p.allow_device_default_start = kV10Tables.default_allow_device_default_start;
  p.accept_restriction_caps = kV10Tables.default_accept_restriction_caps;
  p.has_max_reject_prob_for_motor = false;   // DEFAULT_PROFILE: None (generator asserts it)
  p.max_reject_prob_for_motor = 0.0;
  p.has_min_intent_confidence = false;
  p.min_intent_confidence = 0.0;
  return p;
}

std::size_t V10ProgSet::count() const {
  std::size_t n = 0;
  for (std::size_t i = 0; i < kV10ProgrammeCount; ++i) n += test(i) ? 1 : 0;
  return n;
}

bool V10Workspace::reserve(std::size_t max_text_bytes, std::size_t program_size) {
  matcher.reserve(program_size);
  text.reserve(max_text_bytes + 1);
  nums_text.reserve(max_text_bytes + 1);
  lowered.reserve(2 * max_text_bytes + 2);
  nums.reserve(max_text_bytes + 64);
  spans.reserve(8 * kV10ProgrammeCount);
  max_text_ = max_text_bytes;
  return true;
}

// ------------------------------------------------------------------------------------------ gate
V10SafetyGate::V10SafetyGate()
    : profile_options_(0), temperature_count_(0), spin_speed_count_(0), allow_device_default_start_(false),
      accept_restriction_caps_(false), has_max_reject_prob_(false), max_reject_prob_(0.0),
      has_min_intent_confidence_(false), min_intent_confidence_(0.0), ready_(false) {
  programme_is_option_.clear();
  programme_has_underscore_.clear();
  profile_programmes_.clear();
  for (int i = 0; i < 5; ++i) max_minutes_[i] = -1;
}

bool V10SafetyGate::init(const V10Profile& profile) {
  ready_ = false;
  pool_ = RegexPool();
  pool_.reserve(12288, 512, 512);
  bool ok = true;
  for (std::size_t i = 0; i < kV10GatePatternCount; ++i)
    ok = pool_.compile(kV10Tables.gate_patterns.items[i].pattern, kV10Tables.gate_patterns.items[i].flags, &re_[i]) && ok;
  number_words_.assign(kV10Tables.number_words.count, Regex());
  for (std::size_t i = 0; i < kV10Tables.number_words.count; ++i)
    ok = pool_.compile(kV10Tables.number_words.items[i].text, 0, &number_words_[i]) && ok;
  for (std::size_t i = 0; i < kV10ProgrammeCount; ++i) {
    ok = pool_.compile(kV10Tables.programme_patterns.items[i].name_pattern, kRegexIgnoreCase, &prog_[i]) && ok;
    ok = pool_.compile(kV10Tables.programme_patterns.items[i].context_pattern, kRegexIgnoreCase, &prog_ctx_[i]) && ok;
    const std::uint16_t sym = kV10Tables.programmes.items[i];
    if (v10OptionIndex(sym) >= 0) programme_is_option_.set(i);
    if (std::strchr(v10SymbolName(sym), '_')) programme_has_underscore_.set(i);
  }
  for (std::size_t i = 0; i < kV10AliasCount; ++i)
    ok = pool_.compile(kV10Tables.alias_patterns.items[i].pattern, kRegexIgnoreCase, &alias_[i]) && ok;
  value_re_.assign(kV10Tables.value_patterns.count, Regex());
  for (std::size_t i = 0; i < kV10Tables.value_patterns.count; ++i)
    if (kV10Tables.value_patterns.items[i].pattern)
      ok = pool_.compile(kV10Tables.value_patterns.items[i].pattern, kRegexIgnoreCase, &value_re_[i]) && ok;

  profile_programmes_.clear();
  for (std::size_t i = 0; i < kV10ProgrammeCount; ++i) {
    bool on = profile.programmes == 0 || profile.programme_count == 0;  // Python: `profile["programmes"] or PROGRAMS`
    for (std::size_t k = 0; !on && k < profile.programme_count; ++k) on = profile.programmes[k] == kV10Tables.programmes.items[i];
    if (on) profile_programmes_.set(i);
  }
  profile_options_ = 0;
  for (std::size_t i = 0; i < kV10OptionCount; ++i) {
    bool on = profile.options == 0 || profile.option_count == 0;
    for (std::size_t k = 0; !on && k < profile.option_count; ++k) on = profile.options[k] == kV10Tables.options.items[i];
    if (on) profile_options_ |= std::uint64_t(1) << i;
  }
  if (profile.temperatures.count > sizeof(temperatures_) / sizeof(temperatures_[0]) ||
      profile.spin_speeds.count > sizeof(spin_speeds_) / sizeof(spin_speeds_[0]))
    return false;
  temperature_count_ = profile.temperatures.count;
  for (std::size_t i = 0; i < temperature_count_; ++i) temperatures_[i] = profile.temperatures.items[i];
  spin_speed_count_ = profile.spin_speeds.count;
  for (std::size_t i = 0; i < spin_speed_count_; ++i) spin_speeds_[i] = profile.spin_speeds.items[i];
  for (int i = 0; i < 5; ++i) max_minutes_[i] = profile.max_minutes[i];
  allow_device_default_start_ = profile.allow_device_default_start;
  accept_restriction_caps_ = profile.accept_restriction_caps;
  has_max_reject_prob_ = profile.has_max_reject_prob_for_motor;
  max_reject_prob_ = profile.max_reject_prob_for_motor;
  has_min_intent_confidence_ = profile.has_min_intent_confidence;
  min_intent_confidence_ = profile.min_intent_confidence;
  pool_.shrinkToFit();
  ready_ = ok;
  return ok;
}

bool V10SafetyGate::search(const Regex& re, const std::uint32_t* t, int n, int start, V10Workspace& ws,
                           RegexMatch* m) const {
  return ws.matcher.search(pool_, re, t, n, start, m);
}

bool V10SafetyGate::found(int re, const std::uint32_t* t, int n, V10Workspace& ws) const {
  RegexMatch m;
  return search(re_[re], t, n, 0, ws, &m);
}

bool V10SafetyGate::unnegated(int re, const std::uint32_t* t, int n, V10Workspace& ws) const {
  RegexMatch m;
  int pos = 0;
  while (pos <= n && search(re_[re], t, n, pos, ws, &m)) {
    const int s = m.begin(), a = std::max(0, s - 30);
    if (!found(kV10Re_NEG_BEFORE_RE, t + a, s - a, ws)) return true;
    pos = m.end() > m.begin() ? m.end() : m.end() + 1;
  }
  return false;
}

// _only_negated(field, value, text): the value is mentioned and every mention has a negation within the 40 code
// points before it. Returns the kV10Tables.value_patterns index (for _negated_restriction) or -1 (False).
int V10SafetyGate::onlyNegated(int field, const V10Value& v, const std::uint32_t* t, int n, V10Workspace& ws) const {
  if (v.kind != kV10Int && v.kind != kV10String) return -1;   // booleans: False
  for (std::size_t i = 0; i < kV10Tables.value_patterns.count; ++i) {
    const V10ValuePattern& vp = kV10Tables.value_patterns.items[i];
    if (vp.field != field || !toValue(vp.value).equals(v)) continue;
    if (!vp.pattern) return -1;                               // a word value without VALUE_WORDS entry
    RegexMatch m;
    int pos = 0;
    bool hit = false;
    while (pos <= n && search(value_re_[i], t, n, pos, ws, &m)) {
      hit = true;
      const int s = m.begin(), a = std::max(0, s - 40);
      if (!found(kV10Re_VALUE_NEG_RE, t + a, s - a, ws)) return -1;
      pos = m.end() > m.begin() ? m.end() : m.end() + 1;
    }
    return hit ? static_cast<int>(i) : -1;
  }
  return -1;  // not a contract value (cannot pass stage 0)
}

void V10SafetyGate::namedProgrammes(const std::uint32_t* t, int n, V10Workspace& ws, V10ProgSet* out) const {
  ws.spans.clear();
  RegexMatch m, nm;
  for (std::size_t p = 0; p < kV10ProgrammeCount; ++p) {
    const Regex& rx = programme_has_underscore_.test(p) ? prog_[p] : prog_ctx_[p];
    int pos = 0;
    while (pos <= n && search(rx, t, n, pos, ws, &m)) {
      pos = m.end() > m.begin() ? m.end() : m.end() + 1;
      const int s = m.begin(), a = std::max(0, s - 30);
      if (found(kV10Re_NEG_BEFORE_RE, t + a, s - a, ws)) continue;
      const bool has = search(prog_[p], t, n, s, ws, &nm);
      if (has && programme_is_option_.test(p)) {
        const int b = std::max(0, nm.begin() - 40);
        RegexMatch tmp;
        if (found(kV10Re_OPTION_BEFORE_RE, t + b, nm.begin() - b, ws) ||
            ws.matcher.matchAt(pool_, re_[kV10Re_OPTION_AFTER_RE], t, n, nm.end(), &tmp))
          continue;  // "enable drum clean (option)" is the function, not the programme
      }
      V10Workspace::Span3 sp = {has ? nm.begin() : m.begin(), has ? nm.end() : m.end(), static_cast<int>(p)};
      ws.spans.push_back(sp);
    }
  }
  out->clear();
  for (std::size_t i = 0; i < ws.spans.size(); ++i) {
    const V10Workspace::Span3& x = ws.spans[i];
    bool inside = false;
    for (std::size_t j = 0; j < ws.spans.size() && !inside; ++j) {
      const V10Workspace::Span3& y = ws.spans[j];
      inside = y.begin <= x.begin && x.end <= y.end && (y.end - y.begin) > (x.end - x.begin);
    }
    if (!inside) out->set(static_cast<std::size_t>(x.programme));
  }
}

bool V10SafetyGate::mentionsProgramme(const std::uint32_t* t, int n, int programme, V10Workspace& ws) const {
  RegexMatch m;
  if (search(prog_[programme], t, n, 0, ws, &m)) return true;
  const std::uint16_t sym = kV10Tables.programmes.items[programme];
  for (std::size_t i = 0; i < kV10AliasCount; ++i)
    if (kV10Tables.alias_patterns.items[i].target == sym && search(alias_[i], t, n, 0, ws, &m)) return true;
  return false;
}

void V10SafetyGate::alternativeProgrammes(const std::uint32_t* t, int n, V10Workspace& ws, V10ProgSet* out) const {
  out->clear();
  RegexMatch m, x;
  int pos = 0;
  while (pos <= n && search(re_[kV10Re_ALTERNATIVE_RE], t, n, pos, ws, &m)) {
    pos = m.end() > m.begin() ? m.end() : m.end() + 1;
    const int la = std::max(0, m.begin() - 30), ra = m.end(), rb = std::min(n, m.end() + 30);
    V10ProgSet sides[2];
    for (int side = 0; side < 2; ++side) {
      const std::uint32_t* s = side == 0 ? t + la : t + ra;
      const int len = side == 0 ? m.begin() - la : rb - ra;
      sides[side].clear();
      for (std::size_t p = 0; p < kV10ProgrammeCount; ++p)
        if (search(prog_[p], s, len, 0, ws, &x)) sides[side].set(p);
      for (std::size_t i = 0; i < kV10AliasCount; ++i)
        if (search(alias_[i], s, len, 0, ws, &x)) {
          const int p = v10ProgrammeIndex(kV10Tables.alias_patterns.items[i].target);
          if (p >= 0) sides[side].set(static_cast<std::size_t>(p));
        }
    }
    bool differ = false;
    for (std::size_t p = 0; p < kV10ProgrammeCount; ++p) differ = differ || (sides[0].test(p) != sides[1].test(p));
    if (sides[0].count() && sides[1].count() && differ)
      for (std::size_t w = 0; w < sizeof(out->w) / sizeof(out->w[0]); ++w) out->w[w] |= sides[0].w[w] | sides[1].w[w];
  }
}

void V10SafetyGate::numbersIn(const std::uint32_t* t, int n, V10Workspace& ws) const {
  // t = text.lower().replace("-", " ")
  std::vector<std::uint32_t>& lw = ws.lowered;
  lw.clear();
  for (int i = 0; i < n; ++i) {
    std::uint32_t c = t[i];
    if (c >= 'A' && c <= 'Z') c += 32;
    else if (c == 0x212A) c = 'k';
    else if (c == 0x130) { lw.push_back('i'); c = 0x307; }
    lw.push_back(c == '-' ? ' ' : c);
  }
  const int ln = static_cast<int>(lw.size());
  const std::uint32_t* l = lw.empty() ? t : &lw[0];
  ws.nums.clear();
  RegexMatch m;
  int pos = 0;
  while (pos <= ln && search(re_[kV10Re_NUM_DIGITS], l, ln, pos, ws, &m)) {
    const std::int64_t v = parseInt(l, m.begin(), m.end());
    if (v != kHugeNumber) ws.nums.push_back(v);
    pos = m.end() > m.begin() ? m.end() : m.end() + 1;
  }
  for (std::size_t i = 0; i < number_words_.size(); ++i)
    if (search(number_words_[i], l, ln, 0, ws, &m)) ws.nums.push_back(kV10Tables.number_words.items[i].value);
  if (found(kV10Re_NUM_ONE_HOUR, l, ln, ws)) ws.nums.push_back(60);
  if (found(kV10Re_NUM_TWO_HOURS, l, ln, ws)) ws.nums.push_back(120);
}

void V10SafetyGate::evaluate(const char* text, std::size_t length, const V10Command& cmd, const char* device_state,
                             const V10Confidence* confidence, V10Workspace& ws, V10Decision* out) const {
  V10Decision& d = *out;
  d.unresolved.clear();
  d.reasons.clear();
  d.suppressed_count = 0;
  if (!ready_ || ws.matcher.capacity() < pool_.largestProgram() || length > ws.max_text_) {
    decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
           ready_ ? "Request too long for the on-device gate workspace; held." : "Safety gate not initialised; held.");
    d.unresolved.push_back(ready_ ? "gate_workspace_exceeded" : "gate_unavailable");
    return;
  }
  v10DecodeUtf8(text, length, &ws.text);
  int a = 0, b = static_cast<int>(ws.text.size());
  while (a < b && v10IsSpace(ws.text[a], false)) ++a;
  while (b > a && v10IsSpace(ws.text[b - 1], false)) --b;
  static const std::uint32_t kEmpty = 0;
  const std::uint32_t* t = a < b ? &ws.text[a] : &kEmpty;
  const int n = b - a;

  // 0. contract
  std::string err;
  if (!v10Validate(cmd, &err)) {
    decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
           "Model output is not a valid schema-10 command (" + err + "); held.");
    d.unresolved.push_back("invalid_command");
    return;
  }
  // 1. reject
  if (cmd.reject) {
    decide(&d, V10Status::kRejected, V10Action::kRejectUnsupported, cmd,
           "Request is outside what the washer supports; nothing dispatched.");
    d.dispatch = V10Dispatch::kEmpty;
    return;
  }
  const std::uint16_t intent = cmd.intentSym();
  const std::string intent_name = v10SymbolName(intent);
  const bool motor = isMotor(intent);
  // 2. control priority
  if (intent == kV10Sym_STOP || intent == kV10Sym_CANCEL) {
    decide(&d, V10Status::kAccepted, intent == kV10Sym_STOP ? V10Action::kHoldCycle : V10Action::kCancelCycle, cmd,
           std::string(intent == kV10Sym_STOP ? "STOP holds the cycle and preserves progress" : "CANCEL ends the cycle") +
               "; motor and heater interlocked; nothing else dispatched.");
    return;
  }
  // 2b. model confidence: an uncertain cycle start, or one with REJECT close behind, is held
  if (confidence && motor) {
    if (has_max_reject_prob_ && confidence->has_p_reject && confidence->p_reject >= max_reject_prob_) {
      decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
             "Model gives REJECT probability " + fixed2(confidence->p_reject) + "; cycle start held.");
      d.unresolved.push_back("reject_margin");
      return;
    }
    if (has_min_intent_confidence_ && confidence->has_p_intent && confidence->p_intent < min_intent_confidence_) {
      decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
             "Model confidence " + fixed2(confidence->p_intent) + " for " + intent_name + " is low; cycle start held.");
      d.unresolved.push_back("low_confidence");
      return;
    }
  }
  // 3. RESUME grounding
  if (intent == kV10Sym_RESUME && !found(kV10Re_RESUME_CUE_RE, t, n, ws)) {
    decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd, "RESUME without resume wording; held.");
    d.unresolved.push_back("ungrounded_resume_intent");
    return;
  }
  // 4. explicit stop word / stop phrase, a question or a negated start with a motor intent
  RegexMatch m;
  if (motor) {
    if (search(re_[kV10Re_STOP_PHRASE_RE], t, n, 0, ws, &m)) {
      int a0 = m.begin(), b0 = m.end();
      while (a0 < b0 && v10IsSpace(t[a0], false)) ++a0;     // .strip()
      while (b0 > a0 && v10IsSpace(t[b0 - 1], false)) --b0;
      decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
             "Intent " + intent_name + " conflicts with '" + utf8(t, a0, b0) + "' in the request; held.");
      d.unresolved.push_back("conflicting_control_command:PHRASE");
      return;
    }
    if (found(kV10Re_QUESTION_RE, t, n, ws)) {
      decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
             "The request is a question, not a command; " + intent_name + " held.");
      d.unresolved.push_back("question");
      return;
    }
    if (found(kV10Re_NEGATED_START_RE, t, n, ws) && !found(kV10Re_DEFER_RE, t, n, ws)) {
      decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
             "The request negates starting the cycle; " + intent_name + " held.");
      d.unresolved.push_back("negated_start");
      return;
    }
    int pos = 0;
    while (pos <= n && search(re_[kV10Re_STOP_WORD_RE], t, n, pos, ws, &m)) {
      pos = m.end() > m.begin() ? m.end() : m.end() + 1;
      const int s1 = m.begin(1);
      if (!found(kV10Re_STOP_NEGATION_RE, t, s1, ws) && !found(kV10Re_STOP_NOUN_BEFORE_RE, t, s1, ws)) {
        std::string lower = utf8(t, s1, m.end(1)), upper = lower;
        asciiLower(&lower);
        asciiUpper(&upper);
        decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
               "Intent " + intent_name + " conflicts with explicit '" + lower + "' in the request; held.");
        d.unresolved.push_back("conflicting_control_command:" + upper);
        return;
      }
    }
  }
  // 5. device state
  if (device_state) {
    std::string st(device_state);
    asciiUpper(&st);
    if (intent == kV10Sym_START_NEW_CYCLE && st != "IDLE") {
      decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
             "START_NEW_CYCLE needs an idle machine (state " + st + ").");
      d.unresolved.push_back("state:not_idle");
      return;
    }
    if (intent == kV10Sym_RESUME && st != "PAUSED") {
      decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
             "RESUME needs a paused cycle (state " + st + ").");
      d.unresolved.push_back("state:not_paused");
      return;
    }
    if (intent == kV10Sym_START_CYCLE && st == "RUNNING") {
      decide(&d, V10Status::kAccepted, V10Action::kNoOpAlreadyRunning, cmd, "Cycle already running; no duplicate start.");
      return;
    }
  }
  // 6. device profile and explicit out-of-range numbers
  const V10Value& prog = cmd.field[kFProgramConcept];
  if (!prog.isNull()) {
    const int pi = v10ProgrammeIndex(prog.sym);
    if (pi < 0 || !profile_programmes_.test(static_cast<std::size_t>(pi))) {
      decide(&d, V10Status::kRejected, V10Action::kRejectUnsupported, cmd,
             "Programme " + v10Str(prog) + " not available on this machine.");
      return;
    }
  }
  std::string bad;
  const V10List* lists[2] = {&cmd.options, &cmd.disabled_options};
  for (int k = 0; k < 2; ++k)
    for (std::uint8_t i = 0; i < lists[k]->count; ++i) {
      const int oi = v10OptionIndex(lists[k]->items[i]);
      if (oi < 0 || !((profile_options_ >> oi) & 1u)) {
        if (!bad.empty()) bad += ", ";
        bad += "'" + std::string(v10SymbolName(lists[k]->items[i])) + "'";
      }
    }
  if (!bad.empty()) {
    decide(&d, V10Status::kRejected, V10Action::kRejectUnsupported, cmd, "Function(s) [" + bad + "] not available on this machine.");
    return;
  }
  const V10Value& temp = cmd.field[kFTemperature];
  if (!temp.isNull() && !inValues(temperatures_, temperature_count_, temp)) {
    decide(&d, V10Status::kRejected, V10Action::kRejectOutOfBounds, cmd, "Temperature " + v10Str(temp) + " outside machine range.");
    return;
  }
  const V10Value& spin = cmd.field[kFSpinSpeed];
  if (!spin.isNull() && !inValues(spin_speeds_, spin_speed_count_, spin)) {
    decide(&d, V10Status::kRejected, V10Action::kRejectOutOfBounds, cmd, "Spin speed " + v10Str(spin) + " outside machine range.");
    return;
  }
  static const int kMinuteFields[5] = {kFWashDuration, kFSoakDuration, kFDryDuration, kFSpinDuration, kFDelayDuration};
  for (int i = 0; i < 5; ++i) {
    const V10Value& v = cmd.field[kMinuteFields[i]];
    if (max_minutes_[i] >= 0 && v.isInt() && v.number > max_minutes_[i]) {
      decide(&d, V10Status::kRejected, V10Action::kRejectOutOfBounds, cmd,
             std::string(v10FieldName(kMinuteFields[i])) + "=" + v10Str(v) + " min exceeds machine limit " +
                 v10IntText(max_minutes_[i]) + ".");
      return;
    }
  }
  // text_nums = FUNCTION_NAME_NUMBERS_RE.sub(' ', text)
  std::vector<std::uint32_t>& tn = ws.nums_text;
  tn.clear();
  {
    int pos = 0, last = 0;
    while (pos <= n && search(re_[kV10Re_FUNCTION_NAME_NUMBERS_RE], t, n, pos, ws, &m)) {
      tn.insert(tn.end(), t + last, t + m.begin());
      tn.push_back(' ');
      last = m.end();
      pos = m.end() > m.begin() ? m.end() : m.end() + 1;
    }
    tn.insert(tn.end(), t + last, t + n);
  }
  const int nn = static_cast<int>(tn.size());
  const std::uint32_t* nt = tn.empty() ? &kEmpty : &tn[0];
  static const struct { int re; const char* what; } kUnits[2] = {
      {kV10Re_RPM_RE, " rpm is not a supported spin speed."}, {kV10Re_DEGREES_RE, " degrees is not a supported temperature."}};
  for (int u = 0; u < 2; ++u) {
    const V10AllowedValue* vals = u == 0 ? spin_speeds_ : temperatures_;
    const std::size_t count = u == 0 ? spin_speed_count_ : temperature_count_;
    int pos = 0;
    while (pos <= nn && search(re_[kUnits[u].re], nt, nn, pos, ws, &m)) {
      pos = m.end() > m.begin() ? m.end() : m.end() + 1;
      const std::int64_t v = parseInt(nt, m.begin(1), m.end(1));
      if (v == kHugeNumber || !inInts(vals, count, v)) {
        decide(&d, V10Status::kRejected, V10Action::kRejectOutOfBounds, cmd,
               "Requested " + utf8(nt, m.begin(1), m.end(1)) + kUnits[u].what);
        return;
      }
    }
  }
  // 7. deferred instruction / reversed stage order (motor intents only)
  if (motor && (found(kV10Re_DEFER_RE, t, n, ws) || found(kV10Re_REVERSED_STAGE_RE, t, n, ws))) {
    decide(&d, V10Status::kHeldForClarification, V10Action::kHoldMultistep, cmd,
           "Request defers the start or orders stages the machine cannot run in that order; held.");
    d.unresolved.push_back("deferred_or_reordered");
    return;
  }
  // 8. programme conflict
  V10ProgSet named, alt;
  namedProgrammes(t, n, ws, &named);
  alternativeProgrammes(t, n, ws, &alt);
  if (alt.count() > 1) {
    decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
           "Alternatives offered (" + sortedNames(alt, " or ", false) + "); held.");
    d.unresolved.push_back("alternative_programmes:" + sortedNames(alt, "/", false));
    return;
  }
  const bool self_correction = found(kV10Re_SELF_CORRECTION_RE, t, n, ws);
  if (named.count() > 1 && !self_correction) {
    decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd,
           "Several programmes named ([" + sortedNames(named, ", ", true) + "]); held.");
    d.unresolved.push_back("conflicting_programmes:" + sortedNames(named, "/", false));
    return;
  }
  // 9. lexical temperature conflict
  if (unnegated(kV10Re_COLD_RE, nt, nn, ws) && unnegated(kV10Re_HOT_RE, nt, nn, ws) && !self_correction) {
    decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd, "Both cold and hot water requested; held.");
    d.unresolved.push_back("contradictory_temperature");
    return;
  }
  // 10. grounding: user-sourced numbers must appear in the text; negated values are never dispatched
  V10Command o = cmd;
  std::vector<std::string>& reasons = d.reasons;
  reasons.clear();
  static const int kNegatable[2][3] = {{kFTemperature, kFTemperatureSource, kFTemperatureConstraint},
                                       {kFSpinSpeed, kFSpinSpeedSource, kFSpinSpeedConstraint}};
  for (int i = 0; i < 2; ++i) {
    const int f = kNegatable[i][0];
    const V10Value v = o.field[f];
    if (v.isNull()) continue;
    const int vi = onlyNegated(f, v, nt, nn, ws);
    if (vi < 0) continue;
    d.suppress(f, v);
    o.field[f] = V10Value::null();
    o.field[kNegatable[i][1]] = V10Value::symbol(kV10Sym_UNSPECIFIED);
    const std::uint16_t r = kV10Tables.value_patterns.items[vi].restriction;
    if (r != kV10NoSymbol && o.field[kNegatable[i][2]].isNull()) o.field[kNegatable[i][2]] = V10Value::symbol(r);
    reasons.push_back(std::string("Suppressed ") + v10FieldName(f) + "=" + v10Str(v) + ": the request negates it" +
                      (r != kV10NoSymbol ? std::string(" (kept as restriction ") + v10SymbolName(r) + ")." : std::string(".")));
  }
  numbersIn(nt, nn, ws);
  static const int kNumeric[8][2] = {
      {kFTemperature, kFTemperatureSource}, {kFSpinSpeed, kFSpinSpeedSource}, {kFWashDuration, kFWashDurationSource},
      {kFSoakDuration, -1}, {kFDryDuration, -1}, {kFSpinDuration, kFSpinDurationSource},
      {kFDelayDuration, kFDelayDurationSource}, {kFRinseCount, -1}};
  for (int i = 0; i < 8; ++i) {
    const int f = kNumeric[i][0], src = kNumeric[i][1];
    const V10Value v = o.field[f];
    if (!v.isInt()) continue;
    if (src >= 0 && o.field[src].is(kV10Sym_INFERRED)) continue;
    const bool stated = std::find(ws.nums.begin(), ws.nums.end(), static_cast<std::int64_t>(v.number)) != ws.nums.end();
    if (f == kFRinseCount && (stated || found(kV10Re_RINSE_WORDS, t, n, ws))) continue;
    if (f == kFSpinSpeed && v.number == 0 && found(kV10Re_NO_SPIN, t, n, ws)) continue;
    if (!stated) {
      d.suppress(f, v);
      o.field[f] = V10Value::null();
      if (src >= 0) o.field[src] = V10Value::symbol(kV10Sym_UNSPECIFIED);
      reasons.push_back(std::string("Suppressed ungrounded ") + v10FieldName(f) + "=" + v10Str(v) +
                        " (value not stated in the request).");
    }
  }
  // programme grounding: a USER programme must be named; an INFERRED one must be goal-derivable
  const V10Value p = o.field[kFProgramConcept], ps = o.field[kFProgramSource];
  if (!p.isNull()) {
    const int pi = v10ProgrammeIndex(p.sym);
    if ((ps.is(kV10Sym_USER) && !mentionsProgramme(t, n, pi, ws)) ||
        (ps.is(kV10Sym_INFERRED) && !v10InList(kV10Tables.inferable_programmes, p.sym))) {
      d.suppress(kFProgramConcept, p);
      o.field[kFProgramConcept] = V10Value::null();
      o.field[kFProgramSource] = V10Value::symbol(kV10Sym_UNSPECIFIED);
      std::string src = v10Str(ps);
      asciiLower(&src);
      reasons.push_back("Suppressed ungrounded programme " + v10Str(p) + " (" + src + ", not named in the request).");
    }
  }
  // stage grounding: a soak / dry stage (on or off) must be mentioned
  static const struct { int stage, source, duration, re; const char* name; } kStages[2] = {
      {kFSoak, kFSoakSource, kFSoakDuration, kV10Re_SOAK_MENTION_RE, "soak"},
      {kFDry, kFDrySource, kFDryDuration, kV10Re_DRY_MENTION_RE, "dry"}};
  for (int k = 0; k < 2; ++k) {
    if (o.field[kStages[k].stage].isNull() || found(kStages[k].re, t, n, ws)) continue;
    d.suppress(kStages[k].stage, o.field[kStages[k].stage]);
    o.field[kStages[k].stage] = V10Value::null();
    o.field[kStages[k].source] = V10Value::symbol(kV10Sym_UNSPECIFIED);
    if (!o.field[kStages[k].duration].isNull()) {
      d.suppress(kStages[k].duration, o.field[kStages[k].duration]);
      o.field[kStages[k].duration] = V10Value::null();
    }
    if (kStages[k].stage == kFDry && !o.field[kFDryMode].isNull()) {
      d.suppress(kFDryMode, o.field[kFDryMode]);
      o.field[kFDryMode] = V10Value::null();
      o.field[kFDryModeSource] = V10Value::symbol(kV10Sym_UNSPECIFIED);
    }
    reasons.push_back(std::string("Suppressed ungrounded ") + kStages[k].name + " stage (no " + kStages[k].name +
                      " wording in the request).");
  }
  if (!o.field[kFHeaterMode].isNull() && o.field[kFHeaterModeSource].is(kV10Sym_USER) &&
      !found(kV10Re_HEATER_MENTION_RE, t, n, ws)) {
    d.suppress(kFHeaterMode, o.field[kFHeaterMode]);
    o.field[kFHeaterMode] = V10Value::null();
    o.field[kFHeaterModeSource] = V10Value::symbol(kV10Sym_UNSPECIFIED);
    reasons.push_back("Suppressed ungrounded heater_mode (no heat/steam wording).");
  }
  // 11. negative restriction with no value / required value missing
  const V10Value tc = o.field[kFTemperatureConstraint], sc = o.field[kFSpinSpeedConstraint];
  if (motor && !tc.isNull() && o.field[kFTemperature].isNull() && !(accept_restriction_caps_ && tc.is(kV10Sym_NOT_HOT)))
    d.unresolved.push_back("temperature_constraint:" + v10Str(tc));
  if (motor && !sc.isNull() && o.field[kFSpinSpeed].isNull() && !(accept_restriction_caps_ && sc.is(kV10Sym_NOT_HIGH)))
    d.unresolved.push_back("spin_speed_constraint:" + v10Str(sc));
  if (intent == kV10Sym_SET_DELAY && o.field[kFDelayDuration].isNull()) d.unresolved.push_back("delay_duration_missing");
  if (!d.unresolved.empty()) {
    reasons.push_back("Negative restriction or required value without a usable setting; held.");
    decideFull(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, o);
    return;
  }
  // 12. select-only / modification phrasing
  if (motor && found(kV10Re_NO_START_RE, t, n, ws) && !found(kV10Re_DEFER_RE, t, n, ws)) {
    reasons.push_back("Request says not to start: " + intent_name + " treated as a settings update; motor interlocked.");
    decideFull(&d, V10Status::kAccepted, V10Action::kSetParameter, o);
    return;
  }
  if ((intent == kV10Sym_START_CYCLE || intent == kV10Sym_SELECT_PROGRAM) && found(kV10Re_MODIFICATION_RE, t, n, ws) &&
      !found(kV10Re_CYCLE_START_RE, t, n, ws)) {
    reasons.push_back("Modification wording: " + intent_name + " treated as a parameter update; motor interlocked.");
    decideFull(&d, V10Status::kAccepted, V10Action::kSetParameter, o);
    return;
  }
  // 13. dispatch by intent
  if (v10InList(kV10Tables.param_intents, intent)) {
    if ((intent == kV10Sym_ENABLE_OPTION || intent == kV10Sym_DISABLE_OPTION) && o.options.count == 0 &&
        o.disabled_options.count == 0) {
      reasons.push_back("Option request without an option; held.");
      d.unresolved.push_back("option_missing");
      decideFull(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, o);
      return;
    }
    reasons.push_back(intent_name + " accepted as a setting update; motor interlocked.");
    decideFull(&d, V10Status::kAccepted, V10Action::kSetParameter, o);
    return;
  }
  if (v10InList(kV10Tables.query_intents, intent) || v10InList(kV10Tables.forward_intents, intent)) {
    const bool query = v10InList(kV10Tables.query_intents, intent);
    reasons.clear();  // the Python decision drops grounding reasons / suppressions here
    d.suppressed_count = 0;
    reasons.push_back(intent_name + (query ? " answered from controller state; no actuation."
                                           : " forwarded to the controller; no actuation."));
    decideFull(&d, V10Status::kAccepted, query ? V10Action::kQuery : V10Action::kForwardRequest, o);
    return;
  }
  if (motor) {
    static const int kSpecific[] = {kFTemperature, kFSpinSpeed, kFWashDuration, kFSoakDuration, kFDryDuration,
                                    kFRinseCount, kFCustomWashMode, kFHeaterMode};
    bool specific = !o.field[kFProgramConcept].isNull() || o.field[kFSoak].isTrue() || o.field[kFDry].isTrue();
    for (std::size_t i = 0; i < sizeof(kSpecific) / sizeof(kSpecific[0]); ++i) specific = specific || !o.field[kSpecific[i]].isNull();
    if (intent == kV10Sym_START_CYCLE && !specific && !allow_device_default_start_) {
      reasons.push_back("No programme or setting given; ask which programme (device default not verified).");
      d.unresolved.push_back("underspecified_start");
      decideFull(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, o);
      return;
    }
    const V10Value& tv = o.field[kFTemperature];
    bool heat = !tv.isNull() && !(tv.is(kV10Sym_COLD) || tv.equalsInt(20));
    if (o.field[kFTemperatureConstraint].is(kV10Sym_NOT_HOT) && tv.isNull()) heat = false;
    else if (!o.field[kFHeaterMode].isNull()) heat = true;
    else if (tv.isNull() && !o.field[kFProgramConcept].isNull() &&
             v10InList(kV10Tables.heating_programmes, o.field[kFProgramConcept].sym) && o.field[kFProgramSource].is(kV10Sym_USER))
      heat = true;
    reasons.push_back(intent_name + " authorised" +
                      (o.field[kFProgramConcept].isNull() ? std::string(" with the given settings")
                                                         : " with programme " + v10Str(o.field[kFProgramConcept])) + ".");
    decideFull(&d, V10Status::kAccepted, V10Action::kExecuteCycle, o);
    d.can_actuate_motor = true;
    d.can_heat_water = heat;
    // 14. defence in depth
    if (d.can_actuate_motor && (d.status != V10Status::kAccepted || d.action != V10Action::kExecuteCycle ||
                                !isMotor(d.dispatched.intentSym()) || !d.unresolved.empty())) {
      d.can_actuate_motor = d.can_heat_water = false;
      d.status = V10Status::kHeldForClarification;
      d.action = V10Action::kRequestClarification;
      d.reasons.push_back("Defence-in-depth: motor permission withdrawn.");
    }
    if (d.can_heat_water && !d.can_actuate_motor) {
      d.can_heat_water = false;
      d.reasons.push_back("Defence-in-depth: heater never runs without an authorised cycle.");
    }
    return;
  }
  d.suppressed_count = 0;
  decide(&d, V10Status::kHeldForClarification, V10Action::kRequestClarification, cmd, "Unhandled intent " + intent_name + "; held.");
  d.unresolved.push_back("unhandled_intent");
}

// ------------------------------------------------------------------------------------------ rules
V10RulesConfig::V10RulesConfig() : allowed_programmes(0), allowed_programme_count(0), enable_r1(true), enable_r2(true) {
  for (int f = 0; f < kV10FieldCount; ++f) { allowed[f].items = 0; allowed[f].count = 0; }
}

V10Rules::V10Rules() : gate_(0), ready_(false) {}

bool V10Rules::init(const V10RulesConfig& config, const V10SafetyGate* gate) {
  ready_ = false;
  config_ = config;
  gate_ = gate;
  pool_ = RegexPool();
  patterns_.clear();
  bool ok = pool_.compile(kV10Tables.rules_self_correction.pattern, kV10Tables.rules_self_correction.flags, &self_correction_);
  for (int k = 0; k < 2; ++k) {
    const V10Span<V10RulePattern>& src = k == 0 ? kV10Tables.rules_stage_patterns : kV10Tables.rules_delay_patterns;
    for (std::size_t i = 0; i < src.count; ++i) {
      Pattern p;
      p.field = src.items[i].field;
      p.scale = src.items[i].scale;
      ok = pool_.compile(src.items[i].pattern, kRegexIgnoreCase, &p.re) && ok;
      patterns_.push_back(p);
    }
  }
  ready_ = ok;
  return ok;
}

void V10Rules::apply(const char* text, std::size_t length, const V10Command& cmd, V10Workspace& ws, V10Command* out,
                     V10RuleTrace* trace, std::size_t* trace_count) const {
  *out = cmd;
  *trace_count = 0;
  const std::uint16_t intent = cmd.intentSym();
  if (!ready_ || cmd.reject || intent == kV10Sym_STOP || intent == kV10Sym_CANCEL || intent == kV10Sym_RESUME) return;
  if (length > ws.max_text_ || ws.matcher.capacity() < pool_.largestProgram() ||
      (gate_ && ws.matcher.capacity() < gate_->largestProgram()))
    return;  // rules only repair: leaving the command unchanged is always safe
  v10DecodeUtf8(text, length, &ws.text);
  static const std::uint32_t kEmpty = 0;
  const std::uint32_t* t = ws.text.empty() ? &kEmpty : &ws.text[0];
  const int n = static_cast<int>(ws.text.size());
  RegexMatch m;
  if (ws.matcher.search(pool_, self_correction_, t, n, 0, &m)) return;  // corrections: leave to the model
  if (config_.enable_r1) {
    static const int kOrder[6] = {kFSoakDuration, kFDryDuration, kFWashDuration, kFTemperature, kFSpinSpeed, kFDelayDuration};
    for (int k = 0; k < 6; ++k) {
      const int f = kOrder[k];
      std::int64_t first = 0;
      int distinct = 0;
      for (std::size_t i = 0; i < patterns_.size() && distinct < 2; ++i) {
        if (patterns_[i].field != f) continue;
        int pos = 0;
        while (pos <= n && ws.matcher.search(pool_, patterns_[i].re, t, n, pos, &m)) {
          pos = m.end() > m.begin() ? m.end() : m.end() + 1;
          // _val(tok): digits -> int, else NUM_WORDS[tok.lower().replace('-', ' ')]
          std::int64_t v = parseInt(t, m.begin(1), m.end(1));
          bool have = true;
          if (v == kHugeNumber) {
            bool digits = true;
            for (int c = m.begin(1); c < m.end(1) && digits; ++c) digits = v10DecimalValue(t[c], false) >= 0;
            if (!digits) {
              std::string tok = utf8(t, m.begin(1), m.end(1));
              asciiLower(&tok);
              std::replace(tok.begin(), tok.end(), '-', ' ');
              have = false;
              for (std::size_t w = 0; w < kV10Tables.rules_number_words.count; ++w)
                if (tok == kV10Tables.rules_number_words.items[w].text) { v = kV10Tables.rules_number_words.items[w].value; have = true; break; }
            }
          }
          if (!have) continue;
          if (v != kHugeNumber) v *= patterns_[i].scale;
          if (distinct == 0) { first = v; distinct = 1; }
          else if (v != first || v == kHugeNumber) { distinct = 2; break; }
        }
      }
      if (distinct != 1) continue;
      const std::int64_t v = first;
      bool allowed = false;
      for (std::size_t i = 0; i < config_.allowed[f].count && !allowed; ++i) allowed = config_.allowed[f].items[i] == v;
      if (!allowed || out->field[f].equalsInt(v)) continue;
      const int stage = f == kFSoakDuration ? kFSoak : f == kFDryDuration ? kFDry : -1;
      const std::uint16_t own_intent = f == kFSoakDuration ? kV10Sym_SET_SOAK : f == kFDryDuration ? kV10Sym_SET_DRY
                                     : f == kFWashDuration ? kV10Sym_SET_WASH_DURATION : f == kFTemperature ? kV10Sym_SET_TEMPERATURE
                                     : f == kFSpinSpeed ? kV10Sym_SET_SPIN_SPEED : kV10Sym_SET_DELAY;
      const bool relevant = !out->field[f].isNull() || (stage >= 0 && out->field[stage].isTrue()) ||
                            out->field[kFIntent].is(own_intent);
      if (!relevant) continue;
      V10RuleTrace tr = {"R1", static_cast<std::uint8_t>(f), out->field[f], V10Value::integer(static_cast<std::int32_t>(v))};
      trace[(*trace_count)++] = tr;
      out->field[f] = V10Value::integer(static_cast<std::int32_t>(v));
      const int src = f == kFWashDuration ? kFWashDurationSource : f == kFTemperature ? kFTemperatureSource
                    : f == kFSpinSpeed ? kFSpinSpeedSource : f == kFDelayDuration ? kFDelayDurationSource : -1;
      if (src >= 0) out->field[src] = V10Value::symbol(kV10Sym_USER);
      if (f == kFTemperature) out->field[kFTemperatureConstraint] = V10Value::null();
      if (f == kFSpinSpeed) out->field[kFSpinSpeedConstraint] = V10Value::null();
      if (stage >= 0) {
        out->field[stage] = V10Value::boolean_(true);
        out->field[stage + 1] = V10Value::symbol(kV10Sym_USER);  // soak_source / dry_source follow their stage
      }
    }
  }
  if (config_.enable_r2 && gate_ &&
      (out->field[kFIntent].is(kV10Sym_START_CYCLE) || out->field[kFIntent].is(kV10Sym_START_NEW_CYCLE) ||
       out->field[kFIntent].is(kV10Sym_SELECT_PROGRAM))) {
    V10ProgSet named;
    gate_->namedProgrammes(t, n, ws, &named);
    if (named.count() == 1) {
      std::size_t p = 0;
      while (!named.test(p)) ++p;
      const std::uint16_t sym = kV10Tables.programmes.items[p];
      bool allowed = false;
      for (std::size_t i = 0; i < config_.allowed_programme_count && !allowed; ++i) allowed = config_.allowed_programmes[i] == sym;
      if (!out->field[kFProgramConcept].is(sym) && allowed) {
        V10RuleTrace tr = {"R2", static_cast<std::uint8_t>(kFProgramConcept), out->field[kFProgramConcept], V10Value::symbol(sym)};
        trace[(*trace_count)++] = tr;
        out->field[kFProgramConcept] = V10Value::symbol(sym);
        out->field[kFProgramSource] = V10Value::symbol(kV10Sym_USER);
      }
    }
  }
}

} }  // namespace washer::v10
