#include "v10_regex.hpp"

#include <cstring>

namespace washer { namespace v10 {

namespace {
enum Op : std::uint8_t {
  kOpChar, kOpAny, kOpClass, kOpSplit, kOpJmp, kOpSave, kOpBol, kOpEol, kOpWordB, kOpNotWordB,
  kOpNotBehind, kOpNotAhead, kOpBehind, kOpAhead, kOpMatch
};
enum Cat : std::uint8_t { kCatWord = 1, kCatNotWord = 2, kCatDigit = 4, kCatNotDigit = 8, kCatSpace = 16,
                          kCatNotSpace = 32 };

bool inRanges(const V10CodepointRange* r, std::size_t n, std::uint32_t c) {
  std::size_t lo = 0, hi = n;
  while (lo < hi) {
    const std::size_t mid = (lo + hi) / 2;
    if (c < r[mid].lo) hi = mid;
    else if (c > r[mid].hi) lo = mid + 1;
    else return true;
  }
  return false;
}
}  // namespace

// ------------------------------------------------------------------------------------------ character classes
bool v10IsWord(std::uint32_t c, bool ascii) {
  if (c < 0x80) return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
  return !ascii && inRanges(kV10Tables.unicode_word.items, kV10Tables.unicode_word.count, c);
}

bool v10IsSpace(std::uint32_t c, bool ascii) {
  if (ascii || c < 0x80) return c == ' ' || (c >= 9 && c <= 13) || (!ascii && c >= 0x1C && c <= 0x1F);
  return inRanges(kV10Tables.unicode_space.items, kV10Tables.unicode_space.count, c);
}

int v10DecimalValue(std::uint32_t c, bool ascii) {
  if (c < 0x80) return (c >= '0' && c <= '9') ? static_cast<int>(c - '0') : -1;
  if (ascii) return -1;
  const std::uint32_t* z = kV10Tables.unicode_decimal_zeros.items;
  std::size_t lo = 0, hi = kV10Tables.unicode_decimal_zeros.count;
  while (lo < hi) {  // last zero <= c
    const std::size_t mid = (lo + hi) / 2;
    if (z[mid] <= c) lo = mid + 1; else hi = mid;
  }
  if (lo == 0) return -1;
  const std::uint32_t d = c - z[lo - 1];
  return d < 10 ? static_cast<int>(d) : -1;
}

std::uint32_t v10FoldCase(std::uint32_t c, bool ascii) {
  if (c >= 'A' && c <= 'Z') return c + 32;
  if (ascii || c < 0x80) return c;
  switch (c) {  // non-ASCII letters Python's re.I equates with ASCII ones
    case 0x130: case 0x131: return 'i';
    case 0x17F: return 's';
    case 0x212A: return 'k';
    default: return c;
  }
}

void v10DecodeUtf8(const char* s, std::size_t n, std::vector<std::uint32_t>* out) {
  out->clear();
  const unsigned char* p = reinterpret_cast<const unsigned char*>(s);
  std::size_t i = 0;
  while (i < n) {
    const unsigned char b = p[i];
    std::uint32_t c = 0xFFFD;
    std::size_t len = 1;
    if (b < 0x80) {
      c = b;
    } else {
      std::size_t need = 0;
      std::uint32_t v = 0, min = 0;
      if ((b & 0xE0) == 0xC0) { need = 1; v = b & 0x1F; min = 0x80; }
      else if ((b & 0xF0) == 0xE0) { need = 2; v = b & 0x0F; min = 0x800; }
      else if ((b & 0xF8) == 0xF0) { need = 3; v = b & 0x07; min = 0x10000; }
      if (need) {
        bool ok = true;
        for (std::size_t k = 1; ok && k <= need; ++k) {
          if (i + k >= n || (p[i + k] & 0xC0) != 0x80) ok = false;
          else v = (v << 6) | (p[i + k] & 0x3F);
        }
        if (ok && v >= min && v <= 0x10FFFF && !(v >= 0xD800 && v <= 0xDFFF)) { c = v; len = need + 1; }
      }
    }
    out->push_back(c);
    i += len;
  }
}

void v10AppendUtf8(std::uint32_t c, std::string* out) {
  if (c < 0x80) {
    out->push_back(static_cast<char>(c));
  } else if (c < 0x800) {
    out->push_back(static_cast<char>(0xC0 | (c >> 6)));
    out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else if (c < 0x10000) {
    out->push_back(static_cast<char>(0xE0 | (c >> 12)));
    out->push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else {
    out->push_back(static_cast<char>(0xF0 | (c >> 18)));
    out->push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
  }
}

// ------------------------------------------------------------------------------------------ compiler
class RegexCompiler {
 public:
  RegexCompiler(RegexPool& pool, unsigned flags) : pool_(pool), flags_(flags), i_(0), groups_(0), error_(false) {}

  bool run(const char* pattern, Regex* out) {
    v10DecodeUtf8(pattern, std::strlen(pattern), &p_);
    const std::size_t class_mark = pool_.classes_.size(), range_mark = pool_.ranges_.size();
    const int root = parseAlt(0);
    if (error_ || root < 0 || i_ != p_.size()) return fail(class_mark, range_mark);
    prog_.clear();
    push(kOpSave, 0);
    if (!emit(root, 0)) return fail(class_mark, range_mark);
    push(kOpSave, 1);
    push(kOpMatch);
    out->first = static_cast<std::uint32_t>(pool_.insts_.size());
    out->size = static_cast<std::uint32_t>(prog_.size());
    out->flags = static_cast<std::uint8_t>(flags_);
    out->groups = static_cast<std::uint8_t>(groups_);
    out->ok = true;
    pool_.insts_.insert(pool_.insts_.end(), prog_.begin(), prog_.end());
    if (prog_.size() > pool_.largest_) pool_.largest_ = prog_.size();
    return true;
  }

 private:
  enum NodeType { kNChar, kNAny, kNClass, kNCat, kNAlt, kNRepeat, kNGroup, kNAssert, kNLook };
  struct Node { std::uint8_t type; bool greedy; int group; std::uint32_t value; std::uint32_t cls; int min, max;
                int child; int next; };

  bool fail(std::size_t class_mark, std::size_t range_mark) {
    pool_.classes_.resize(class_mark);
    pool_.ranges_.resize(range_mark);
    return false;
  }
  bool ic() const { return (flags_ & kRegexIgnoreCase) != 0; }
  bool at(std::uint32_t c) const { return i_ < p_.size() && p_[i_] == c; }
  int node(std::uint8_t type) {
    Node n = {type, true, 0, 0, 0, 0, 0, -1, -1};
    nodes_.push_back(n);
    return static_cast<int>(nodes_.size() - 1);
  }
  int error() { error_ = true; return -1; }

  int parseAlt(int depth) {
    if (depth > kRegexMaxNesting) return error();
    const int first = parseCat(depth);
    if (first < 0 || !at('|')) return first;
    const int alt = node(kNAlt);
    nodes_[alt].child = first;
    int tail = first;
    while (at('|')) {
      ++i_;
      const int next = parseCat(depth);
      if (next < 0) return -1;
      nodes_[tail].next = next;
      tail = next;
    }
    return alt;
  }

  int parseCat(int depth) {
    const int cat = node(kNCat);
    int tail = -1;
    while (i_ < p_.size() && p_[i_] != '|' && p_[i_] != ')') {
      const int item = parseRepeat(depth);
      if (item < 0) return -1;
      if (tail < 0) nodes_[cat].child = item; else nodes_[tail].next = item;
      tail = item;
    }
    return cat;
  }

  bool readInt(int* v) {
    if (i_ >= p_.size() || p_[i_] < '0' || p_[i_] > '9') return false;
    long acc = 0;
    while (i_ < p_.size() && p_[i_] >= '0' && p_[i_] <= '9') {
      acc = acc * 10 + static_cast<long>(p_[i_] - '0');
      if (acc > 100000) return false;
      ++i_;
    }
    *v = static_cast<int>(acc);
    return true;
  }

  int parseRepeat(int depth) {
    const int atom = parseAtom(depth);
    if (atom < 0 || i_ >= p_.size()) return atom;
    int mn = 0, mx = 0;
    const std::uint32_t c = p_[i_];
    if (c == '*') { mn = 0; mx = -1; ++i_; }
    else if (c == '+') { mn = 1; mx = -1; ++i_; }
    else if (c == '?') { mn = 0; mx = 1; ++i_; }
    else if (c == '{') {
      const std::size_t save = i_;
      ++i_;
      int a = 0, b = -1;
      const bool has_a = readInt(&a);
      bool ok = true;
      if (at(',')) {
        ++i_;
        if (!readInt(&b)) b = -1;
      } else {
        b = a;
        ok = has_a;
      }
      if (!ok || !at('}') || (b >= 0 && b < a)) { i_ = save; return atom; }  // Python: a literal '{'
      ++i_;
      mn = has_a ? a : 0;
      mx = b;
    } else {
      return atom;
    }
    const int rep = node(kNRepeat);
    nodes_[rep].child = atom;
    nodes_[rep].min = mn;
    nodes_[rep].max = mx;
    if (at('?')) { nodes_[rep].greedy = false; ++i_; }
    else if (at('+')) return error();  // possessive quantifiers are not used by the gate
    return rep;
  }

  bool escapeCategory(std::uint32_t e, std::uint8_t* cat) const {
    switch (e) {
      case 'w': *cat = kCatWord; return true;
      case 'W': *cat = kCatNotWord; return true;
      case 'd': *cat = kCatDigit; return true;
      case 'D': *cat = kCatNotDigit; return true;
      case 's': *cat = kCatSpace; return true;
      case 'S': *cat = kCatNotSpace; return true;
      default: return false;
    }
  }
  // Escaped literal; false for escapes the engine does not support (back-references, \x, unknown letters).
  bool escapeLiteral(std::uint32_t e, std::uint32_t* c) const {
    switch (e) {
      case 'n': *c = '\n'; return true;
      case 't': *c = '\t'; return true;
      case 'r': *c = '\r'; return true;
      case 'f': *c = '\f'; return true;
      case 'v': *c = '\v'; return true;
      case 'a': *c = 7; return true;
      default: break;
    }
    if ((e >= '0' && e <= '9') || (e >= 'a' && e <= 'z') || (e >= 'A' && e <= 'Z')) return false;
    *c = e;
    return true;
  }

  std::uint32_t newClass(bool negated) {
    RegexPool::ClassDef d = {static_cast<std::uint32_t>(pool_.ranges_.size()), 0, 0, negated};
    pool_.classes_.push_back(d);
    return static_cast<std::uint32_t>(pool_.classes_.size() - 1);
  }
  void addRange(std::uint32_t cls, std::uint32_t lo, std::uint32_t hi) {
    RegexPool::Range r = {lo, hi};
    pool_.ranges_.push_back(r);
    ++pool_.classes_[cls].range_count;
  }

  int parseClass() {  // after '['
    const bool negated = at('^');
    if (negated) ++i_;
    const std::uint32_t cls = newClass(negated);
    bool first = true;
    while (i_ < p_.size() && (p_[i_] != ']' || first)) {
      first = false;
      std::uint32_t lo = p_[i_++];
      if (lo == '\\') {
        if (i_ >= p_.size()) return error();
        const std::uint32_t e = p_[i_++];
        std::uint8_t cat = 0;
        if (escapeCategory(e, &cat)) { pool_.classes_[cls].cats |= cat; continue; }
        if (!escapeLiteral(e, &lo)) return error();
      }
      std::uint32_t hi = lo;
      if (i_ + 1 < p_.size() && p_[i_] == '-' && p_[i_ + 1] != ']') {
        ++i_;
        hi = p_[i_++];
        if (hi == '\\') {
          if (i_ >= p_.size() || !escapeLiteral(p_[i_], &hi)) return error();
          ++i_;
        }
        if (hi < lo) return error();
      }
      addRange(cls, lo, hi);
    }
    if (!at(']')) return error();
    ++i_;
    const int n = node(kNClass);
    nodes_[n].cls = cls;
    return n;
  }

  int singleClassOf(int n) {  // look-around operand -> class index
    while (nodes_[n].type == kNCat && nodes_[n].child >= 0 && nodes_[nodes_[n].child].next < 0) n = nodes_[n].child;
    const Node& x = nodes_[n];
    if (x.type == kNClass) return static_cast<int>(x.cls);
    if (x.type == kNChar) {
      const std::uint32_t cls = newClass(false);
      addRange(cls, x.value, x.value);
      return static_cast<int>(cls);
    }
    if (x.type == kNAny) {  // '.' == [^\n]
      const std::uint32_t cls = newClass(true);
      addRange(cls, '\n', '\n');
      return static_cast<int>(cls);
    }
    return error();
  }

  int parseAtom(int depth) {
    const std::uint32_t c = p_[i_++];
    switch (c) {
      case '(': {
        int look = -1;
        int group = -1;
        if (at('?')) {
          ++i_;
          if (at(':')) { ++i_; }
          else if (at('!')) { ++i_; look = kOpNotAhead; }
          else if (at('=')) { ++i_; look = kOpAhead; }
          else if (at('<') && i_ + 1 < p_.size() && p_[i_ + 1] == '!') { i_ += 2; look = kOpNotBehind; }
          else if (at('<') && i_ + 1 < p_.size() && p_[i_ + 1] == '=') { i_ += 2; look = kOpBehind; }
          else return error();
        } else {
          if (++groups_ > kRegexMaxGroups) return error();
          group = groups_;
        }
        const int inner = parseAlt(depth + 1);
        if (inner < 0 || !at(')')) return error();
        ++i_;
        if (look >= 0) {
          const int cls = singleClassOf(inner);
          if (cls < 0) return -1;
          const int n = node(kNLook);
          nodes_[n].value = static_cast<std::uint32_t>(look);
          nodes_[n].cls = static_cast<std::uint32_t>(cls);
          return n;
        }
        const int n = node(kNGroup);
        nodes_[n].group = group;
        nodes_[n].child = inner;
        return n;
      }
      case '[': return parseClass();
      case '.': return node(kNAny);
      case '^': { const int n = node(kNAssert); nodes_[n].value = kOpBol; return n; }
      case '$': { const int n = node(kNAssert); nodes_[n].value = kOpEol; return n; }
      case ')': case '*': case '+': case '?': return error();
      case '\\': {
        if (i_ >= p_.size()) return error();
        const std::uint32_t e = p_[i_++];
        if (e == 'b' || e == 'B' || e == 'A') {
          const int n = node(kNAssert);
          nodes_[n].value = e == 'b' ? kOpWordB : e == 'B' ? kOpNotWordB : kOpBol;
          return n;
        }
        std::uint8_t cat = 0;
        if (escapeCategory(e, &cat)) {
          const std::uint32_t cls = newClass(false);
          pool_.classes_[cls].cats = cat;
          const int n = node(kNClass);
          nodes_[n].cls = cls;
          return n;
        }
        std::uint32_t lit = 0;
        if (!escapeLiteral(e, &lit)) return error();
        const int n = node(kNChar);
        nodes_[n].value = lit;
        return n;
      }
      default: {
        const int n = node(kNChar);
        nodes_[n].value = c;
        return n;
      }
    }
  }

  std::size_t push(std::uint8_t op, std::uint32_t x = 0, std::uint32_t y = 0) {
    RegexPool::Inst in = {static_cast<std::uint32_t>(op) | (x << 8), y};
    prog_.push_back(in);
    return prog_.size() - 1;
  }

  bool emit(int n, int depth) {
    if (depth > 4 * kRegexMaxNesting) return false;
    const Node nd = nodes_[n];  // copy: nodes_ is not modified while emitting, but keep it simple
    switch (nd.type) {
      case kNChar: {
        std::uint32_t c = nd.value;
        if (ic()) c = v10FoldCase(c, true);  // pattern letters are ASCII-folded once
        push(kOpChar, c);
        return true;
      }
      case kNAny: push(kOpAny); return true;
      case kNClass: push(kOpClass, nd.cls); return true;
      case kNAssert: push(static_cast<std::uint8_t>(nd.value)); return true;
      case kNLook: push(static_cast<std::uint8_t>(nd.value), nd.cls); return true;
      case kNCat:
        for (int c = nd.child; c >= 0; c = nodes_[c].next) if (!emit(c, depth + 1)) return false;
        return true;
      case kNAlt: {
        std::vector<std::size_t> jumps;
        for (int c = nd.child; c >= 0; c = nodes_[c].next) {
          if (nodes_[c].next >= 0) {
            const std::size_t s = push(kOpSplit);
            prog_[s].setX(static_cast<std::uint32_t>(s + 1));
            if (!emit(c, depth + 1)) return false;
            jumps.push_back(push(kOpJmp));
            prog_[s].y = static_cast<std::uint32_t>(prog_.size());
          } else if (!emit(c, depth + 1)) {
            return false;
          }
        }
        for (std::size_t k = 0; k < jumps.size(); ++k) prog_[jumps[k]].setX(static_cast<std::uint32_t>(prog_.size()));
        return true;
      }
      case kNGroup:
        if (nd.group > 0) push(kOpSave, static_cast<std::uint32_t>(2 * nd.group));
        if (!emit(nd.child, depth + 1)) return false;
        if (nd.group > 0) push(kOpSave, static_cast<std::uint32_t>(2 * nd.group + 1));
        return true;
      case kNRepeat: {
        for (int k = 0; k < nd.min; ++k) if (!emit(nd.child, depth + 1)) return false;
        if (nd.max < 0) {
          const std::size_t loop = push(kOpSplit);
          if (!emit(nd.child, depth + 1)) return false;
          push(kOpJmp, static_cast<std::uint32_t>(loop));
          const std::uint32_t end = static_cast<std::uint32_t>(prog_.size());
          const std::uint32_t body = static_cast<std::uint32_t>(loop + 1);
          prog_[loop].setX(nd.greedy ? body : end);
          prog_[loop].y = nd.greedy ? end : body;
          return true;
        }
        std::vector<std::size_t> splits;
        for (int k = nd.min; k < nd.max; ++k) {  // x{0,n}: (x(x(...)?)?)? -- each skip exits
          splits.push_back(push(kOpSplit));
          if (!emit(nd.child, depth + 1)) return false;
        }
        const std::uint32_t end = static_cast<std::uint32_t>(prog_.size());
        for (std::size_t k = 0; k < splits.size(); ++k) {
          const std::uint32_t body = static_cast<std::uint32_t>(splits[k] + 1);
          prog_[splits[k]].setX(nd.greedy ? body : end);
          prog_[splits[k]].y = nd.greedy ? end : body;
        }
        return true;
      }
      default:
        return false;
    }
  }

  RegexPool& pool_;
  unsigned flags_;
  std::vector<std::uint32_t> p_;
  std::size_t i_;
  int groups_;
  bool error_;
  std::vector<Node> nodes_;
  std::vector<RegexPool::Inst> prog_;
};

bool RegexPool::compile(const char* pattern_utf8, unsigned flags, Regex* out) {
  *out = Regex();
  RegexCompiler c(*this, flags);
  return c.run(pattern_utf8, out);
}

void RegexPool::reserve(std::size_t insts, std::size_t classes, std::size_t ranges) {
  insts_.reserve(insts);
  classes_.reserve(classes);
  ranges_.reserve(ranges);
}

void RegexPool::shrinkToFit() {
  std::vector<Inst>(insts_).swap(insts_);
  std::vector<ClassDef>(classes_).swap(classes_);
  std::vector<Range>(ranges_).swap(ranges_);
}

std::size_t RegexPool::memoryBytes() const {
  return insts_.capacity() * sizeof(Inst) + classes_.capacity() * sizeof(ClassDef) +
         ranges_.capacity() * sizeof(Range);
}

bool RegexPool::classMatch(std::uint32_t cls, std::uint32_t c, unsigned flags) const {
  const ClassDef& d = classes_[cls];
  const bool ascii = (flags & kRegexAscii) != 0;
  const Range* r = &ranges_[d.first_range];
  std::uint32_t probes[3] = {c, c, c};
  int count = 1;
  if (flags & kRegexIgnoreCase) {
    const std::uint32_t f = v10FoldCase(c, ascii);
    probes[count++] = f;
    if (f >= 'a' && f <= 'z') probes[count++] = f - 32;
  }
  bool hit = false;
  for (int k = 0; k < count && !hit; ++k) {
    const std::uint32_t x = probes[k];
    for (std::uint16_t i = 0; i < d.range_count && !hit; ++i) hit = x >= r[i].lo && x <= r[i].hi;
    if (!hit && d.cats) {
      if ((d.cats & kCatWord) && v10IsWord(x, ascii)) hit = true;
      else if ((d.cats & kCatNotWord) && !v10IsWord(x, ascii)) hit = true;
      else if ((d.cats & kCatDigit) && v10DecimalValue(x, ascii) >= 0) hit = true;
      else if ((d.cats & kCatNotDigit) && v10DecimalValue(x, ascii) < 0) hit = true;
      else if ((d.cats & kCatSpace) && v10IsSpace(x, ascii)) hit = true;
      else if ((d.cats & kCatNotSpace) && !v10IsSpace(x, ascii)) hit = true;
    }
  }
  return d.negated ? !hit : hit;
}

// ------------------------------------------------------------------------------------------ Pike VM
bool RegexMatcher::reserve(std::size_t program_size) {
  if (program_size <= capacity_) return true;
  for (int k = 0; k < 2; ++k) {
    lists_[k].sparse.assign(program_size, 0);
    lists_[k].dense.assign(program_size, 0);
    lists_[k].pcs.assign(program_size, 0);
    lists_[k].caps.assign(program_size * kRegexSlots, -1);
  }
  stack_.assign(2 * program_size + 2, Frame());
  capacity_ = program_size;
  return true;
}

void RegexMatcher::add(const RegexPool& pool, const Regex& re, List& list, int pc0, const std::uint32_t* text,
                       int n, int pos, const int* caps) {
  const RegexPool::Inst* prog = pool.program(re);
  const bool ascii = (re.flags & kRegexAscii) != 0;
  int cur[kRegexSlots];
  std::memcpy(cur, caps, sizeof(cur));
  std::size_t sp = 0;
  Frame f0 = {pc0, -1, 0};
  stack_[sp++] = f0;
  while (sp) {
    const Frame f = stack_[--sp];
    if (f.slot >= 0) { cur[f.slot] = f.old; continue; }
    const int pc = f.pc;
    const int k = list.sparse[pc];
    if (k < list.visited && list.dense[k] == pc) continue;
    list.sparse[pc] = list.visited;
    list.dense[list.visited++] = pc;
    const RegexPool::Inst& in = prog[pc];
    bool next = false;
    switch (in.op()) {
      case kOpJmp: { Frame g = {static_cast<int>(in.x()), -1, 0}; stack_[sp++] = g; break; }
      case kOpSplit: {
        Frame b = {static_cast<int>(in.y), -1, 0};
        Frame a = {static_cast<int>(in.x()), -1, 0};
        stack_[sp++] = b;
        stack_[sp++] = a;
        break;
      }
      case kOpSave: {
        if (in.x() < static_cast<std::uint32_t>(kRegexSlots)) {
          Frame r = {0, static_cast<int>(in.x()), cur[in.x()]};
          stack_[sp++] = r;
          cur[in.x()] = pos;
        }
        next = true;
        break;
      }
      case kOpBol: next = pos == 0; break;
      case kOpEol: next = pos == n || (pos == n - 1 && text[n - 1] == '\n'); break;
      case kOpWordB: case kOpNotWordB: {
        const bool a = pos > 0 && v10IsWord(text[pos - 1], ascii);
        const bool b = pos < n && v10IsWord(text[pos], ascii);
        next = (a != b) == (in.op() == kOpWordB);
        break;
      }
      case kOpNotBehind: next = !(pos > 0 && pool.classMatch(in.x(), text[pos - 1], re.flags)); break;
      case kOpBehind: next = pos > 0 && pool.classMatch(in.x(), text[pos - 1], re.flags); break;
      case kOpNotAhead: next = !(pos < n && pool.classMatch(in.x(), text[pos], re.flags)); break;
      case kOpAhead: next = pos < n && pool.classMatch(in.x(), text[pos], re.flags); break;
      default:  // consuming instruction or match: becomes a thread
        list.pcs[list.threads] = pc;
        std::memcpy(&list.caps[static_cast<std::size_t>(list.threads) * kRegexSlots], cur, sizeof(cur));
        ++list.threads;
        break;
    }
    if (next) { Frame g = {pc + 1, -1, 0}; stack_[sp++] = g; }
  }
}

bool RegexMatcher::run(const RegexPool& pool, const Regex& re, const std::uint32_t* text, int n, int start,
                       bool anchored, RegexMatch* m) {
  if (!re.ok || start < 0 || start > n || re.size > capacity_) return false;
  const RegexPool::Inst* prog = pool.program(re);
  const bool ic = (re.flags & kRegexIgnoreCase) != 0;
  const bool ascii = (re.flags & kRegexAscii) != 0;
  List* cl = &lists_[0];
  List* nl = &lists_[1];
  cl->visited = cl->threads = 0;
  int init[kRegexSlots];
  for (int k = 0; k < kRegexSlots; ++k) init[k] = -1;
  bool matched = false;
  for (int pos = start;; ++pos) {
    if (!matched && (!anchored || pos == start)) add(pool, re, *cl, 0, text, n, pos, init);
    if (cl->threads == 0) {
      if (matched || anchored || pos >= n) break;
      cl->visited = 0;
      continue;
    }
    nl->visited = nl->threads = 0;
    for (int t = 0; t < cl->threads; ++t) {
      const int pc = cl->pcs[t];
      const int* caps = &cl->caps[static_cast<std::size_t>(t) * kRegexSlots];
      const RegexPool::Inst& in = prog[pc];
      bool ok = false;
      if (in.op() == kOpMatch) {
        matched = true;
        std::memcpy(m->slot, caps, sizeof(m->slot));
        break;  // lower-priority threads can no longer win
      }
      if (pos < n) {
        const std::uint32_t c = text[pos];
        if (in.op() == kOpChar) ok = (ic ? v10FoldCase(c, ascii) : c) == in.x();
        else if (in.op() == kOpAny) ok = c != '\n';
        else if (in.op() == kOpClass) ok = pool.classMatch(in.x(), c, re.flags);
      }
      if (ok) add(pool, re, *nl, pc + 1, text, n, pos + 1, caps);
    }
    List* tmp = cl;
    cl = nl;
    nl = tmp;
    if (pos >= n) break;
  }
  return matched;
}

bool RegexMatcher::search(const RegexPool& pool, const Regex& re, const std::uint32_t* text, int n, int start,
                          RegexMatch* m) {
  return run(pool, re, text, n, start, false, m);
}

bool RegexMatcher::matchAt(const RegexPool& pool, const Regex& re, const std::uint32_t* text, int n, int start,
                           RegexMatch* m) {
  return run(pool, re, text, n, start, true, m);
}

} }  // namespace washer::v10
