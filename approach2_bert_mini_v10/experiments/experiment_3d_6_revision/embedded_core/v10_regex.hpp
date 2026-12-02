#pragma once

// Small regular-expression engine for the schema-10 gate (replaces std::regex).
//
// Why: std::regex in libstdc++ matches by recursive backtracking; on the ESP32-S3 its stack use grows with the input
// and with patterns like `[^.;]{0,40}` and can overflow an 8 KB task stack. This engine is a Pike VM (Thompson NFA
// simulation with priority-ordered threads):
//   * matching never recurses and never backtracks: time O(text x program), memory fixed by RegexMatcher::reserve();
//   * leftmost-first match spans and capture groups are identical to Python's `re` (no back-references are used);
//   * compilation (once, at gate init) is a recursive-descent parser whose depth is bounded by the pattern's group
//     nesting (<= kRegexMaxNesting, 4 in the shipped patterns), so its stack use is small and fixed.
//
// Supported syntax = what the Python gate uses: literals (UTF-8), escapes \b \B \d \D \w \W \s \S \A and
// `\<punct>`, classes [...] / [^...] with ranges and \d \w \s, `.`, `^`, `$` (end or before a final '\n', as Python),
// groups (...) (?:...), single-character look-arounds (?<!x) (?!x) (?<=x) (?=x), quantifiers * + ? {m} {m,} {m,n}
// {,n} and their lazy forms. Flags: kRegexIgnoreCase (Python re.I), kRegexAscii (re.ASCII).
// Text is matched as Unicode code points; \w \d \s and case folding follow Python's str rules (tables generated
// from the Python build that produced the golden files).

#include "v10_tables.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace washer { namespace v10 {

static const int kRegexMaxGroups = 2;                  // capture groups besides group 0
static const int kRegexSlots = 2 * (kRegexMaxGroups + 1);
static const int kRegexMaxNesting = 16;

struct Regex {
  std::uint32_t first;   // first instruction in the pool
  std::uint32_t size;    // instruction count
  std::uint8_t flags;
  std::uint8_t groups;
  bool ok;
  Regex() : first(0), size(0), flags(0), groups(0), ok(false) {}
};

struct RegexMatch {
  int slot[kRegexSlots];  // begin/end per group, -1 when the group did not take part
  int begin(int g = 0) const { return slot[2 * g]; }
  int end(int g = 0) const { return slot[2 * g + 1]; }
};

// Owns compiled programs. Compile everything at init; the pool is read-only afterwards.
class RegexPool {
 public:
  // 8 bytes: opcode in the low 8 bits of `opx`, operand x (code point <= 0x10FFFF, class index or jump target)
  // in the high 24 bits; y = second jump target of a split.
  struct Inst {
    std::uint32_t opx;
    std::uint32_t y;
    std::uint8_t op() const { return static_cast<std::uint8_t>(opx & 0xFFu); }
    std::uint32_t x() const { return opx >> 8; }
    void setX(std::uint32_t v) { opx = (opx & 0xFFu) | (v << 8); }
  };
  struct ClassDef { std::uint32_t first_range; std::uint16_t range_count; std::uint8_t cats; bool negated; };
  struct Range { std::uint32_t lo; std::uint32_t hi; };

  bool compile(const char* pattern_utf8, unsigned flags, Regex* out);
  std::size_t largestProgram() const { return largest_; }
  std::size_t instructionCount() const { return insts_.size(); }
  std::size_t memoryBytes() const;
  void reserve(std::size_t insts, std::size_t classes, std::size_t ranges);
  void shrinkToFit();  // after the last compile()

  const Inst* program(const Regex& re) const { return &insts_[re.first]; }
  bool classMatch(std::uint32_t cls, std::uint32_t c, unsigned flags) const;

 private:
  friend class RegexCompiler;
  std::vector<Inst> insts_;
  std::vector<ClassDef> classes_;
  std::vector<Range> ranges_;
  std::size_t largest_ = 0;
};

// Caller-owned scratch for matching. reserve() once with RegexPool::largestProgram(); no allocation afterwards.
class RegexMatcher {
 public:
  bool reserve(std::size_t program_size);
  std::size_t capacity() const { return capacity_; }  // largest program this scratch can run
  // re.search(text, pos): leftmost match starting at or after `start` (assertions see the whole text[0..n)).
  bool search(const RegexPool& pool, const Regex& re, const std::uint32_t* text, int n, int start, RegexMatch* m);
  // re.match(text, pos): match anchored at `start`.
  bool matchAt(const RegexPool& pool, const Regex& re, const std::uint32_t* text, int n, int start, RegexMatch* m);

 private:
  struct List {
    std::vector<int> sparse, dense;  // visited pcs (sparse set)
    std::vector<int> pcs;            // runnable threads, priority order
    std::vector<int> caps;           // kRegexSlots per thread
    int visited = 0;
    int threads = 0;
  };
  struct Frame { int pc; int slot; int old; };
  bool run(const RegexPool& pool, const Regex& re, const std::uint32_t* text, int n, int start, bool anchored,
           RegexMatch* m);
  void add(const RegexPool& pool, const Regex& re, List& list, int pc0, const std::uint32_t* text, int n, int pos,
           const int* caps);
  List lists_[2];
  std::vector<Frame> stack_;
  std::size_t capacity_ = 0;
};

// Character classes with Python str semantics.
bool v10IsWord(std::uint32_t c, bool ascii);
bool v10IsSpace(std::uint32_t c, bool ascii);
int v10DecimalValue(std::uint32_t c, bool ascii);  // 0..9, or -1
std::uint32_t v10FoldCase(std::uint32_t c, bool ascii);  // re.I comparison key (lower-case ASCII, 4 special letters)

// UTF-8 <-> code points. Invalid UTF-8 decodes to U+FFFD per bad byte.
void v10DecodeUtf8(const char* s, std::size_t n, std::vector<std::uint32_t>* out);
void v10AppendUtf8(std::uint32_t c, std::string* out);

} }  // namespace washer::v10
