// Regex parity runner: one request per line, "pattern_hex|flags|text_hex|start|mode" (mode s = search,
// m = match, f = finditer). Prints the match spans (code point indices) of every group, ";"-separated per match.
#include "../v10_regex.hpp"
#include <iostream>
#include <string>
#include <vector>

using namespace washer::v10;

static int hexDigit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}
static std::string unhex(const std::string& s) {
  std::string o;
  for (std::size_t i = 0; i + 1 < s.size(); i += 2) o.push_back(static_cast<char>(hexDigit(s[i]) * 16 + hexDigit(s[i + 1])));
  return o;
}
static std::vector<std::string> split(const std::string& s, char d) {
  std::vector<std::string> v;
  std::size_t a = 0;
  for (std::size_t i = 0; i <= s.size(); ++i) if (i == s.size() || s[i] == d) { v.push_back(s.substr(a, i - a)); a = i + 1; }
  return v;
}
static void print(const Regex& re, const RegexMatch& m) {
  for (int g = 0; g <= re.groups; ++g) std::cout << (g ? "," : "") << m.begin(g) << ":" << m.end(g);
}

int main() {
  std::string line;
  RegexMatcher matcher;
  RegexPool pool;
  Regex re;
  std::string key;
  bool compiled = false;
  while (std::getline(std::cin, line)) {
    const std::vector<std::string> f = split(line, '|');
    if (f.size() != 5) return 2;
    if (f[0] + "|" + f[1] != key) {  // requests are grouped by pattern: compile once per group
      key = f[0] + "|" + f[1];
      pool = RegexPool();
      compiled = pool.compile(unhex(f[0]).c_str(), static_cast<unsigned>(std::stoi(f[1])), &re);
      matcher.reserve(pool.largestProgram());
    }
    if (!compiled) { std::cout << "ERR\n"; continue; }
    std::vector<std::uint32_t> text;
    const std::string t = unhex(f[2]);
    v10DecodeUtf8(t.data(), t.size(), &text);
    const int n = static_cast<int>(text.size());
    const int start = std::stoi(f[3]);
    RegexMatch m;
    if (f[4] == "m") {
      if (matcher.matchAt(pool, re, text.data(), n, start, &m)) print(re, m);
    } else if (f[4] == "s") {
      if (matcher.search(pool, re, text.data(), n, start, &m)) print(re, m);
    } else {
      int pos = start;
      bool first = true;
      while (pos <= n && matcher.search(pool, re, text.data(), n, pos, &m)) {
        if (!first) std::cout << ";";
        print(re, m);
        first = false;
        pos = m.end() > m.begin() ? m.end() : m.end() + 1;
      }
    }
    std::cout << "\n";
  }
  return 0;
}
