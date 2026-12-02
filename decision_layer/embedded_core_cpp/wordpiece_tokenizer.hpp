#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace washer {
namespace tokenizer {

static const std::size_t kMaxSequenceLength = 96;
static const std::size_t kMaxInputCharsPerWord = 100;
// Bounds scratch/result growth for malformed or excessively long user input.
// Normal short commands and the 96-token sequence behavior are unchanged.
static const std::size_t kMaxInputBytes = 4096;
static const int32_t kPadTokenId = 0;
static const int32_t kUnknownTokenId = 100;
static const int32_t kClassTokenId = 101;
static const int32_t kSeparatorTokenId = 102;
static const int32_t kMaskTokenId = 103;

// The caller owns vocabulary storage. ESP-IDF can implement this interface over
// a sorted, read-only flash table without constructing a large RAM hash map.
class Vocabulary {
 public:
  virtual ~Vocabulary() {}
  virtual bool lookup(const std::string& token, int32_t& id) const = 0;
};

// Exact 30,522-entry tokenizer.json vocabulary in a binary-searched read-only
// table. Its data is stored as const arrays so embedded builds can keep it in
// flash instead of allocating a hash map in RAM.
class BertMiniVocabulary : public Vocabulary {
 public:
  bool lookup(const std::string& token, int32_t& id) const override;
  static const char* tokenizerSha256();
  static std::size_t size();
};

// Caller-owned mutable scratch for one tokenizer call at a time. Keep one
// workspace per concurrent caller. Returned TokenizedInput values never alias
// these buffers. reset() clears sizes while retaining capacity; trimTo() drops
// all scratch capacity when the reported payload exceeds the supplied budget.
struct TokenizerWorkspace {
  std::vector<uint32_t> cleaned;
  std::vector<uint32_t> lowered;
  std::vector<uint32_t> normalized;
  std::vector<uint32_t> decoded_chars;
  std::vector<int32_t> wordpiece_ids;
  std::string encoded_token;
  std::string candidate_piece;

  void reset();
  // Capacity-payload estimate: vectors use capacity * sizeof(value_type),
  // strings use capacity + 1. The latter may count small-string inline space.
  std::size_t retainedBytes() const;
  // Clears scratch and releases every buffer if the estimate exceeds budget.
  // A C++11 string's implementation-defined inline capacity can remain.
  void trimTo(std::size_t byte_budget);
};

struct TokenizedInput {
  enum Error { kNone, kVocabularySpecialTokenMismatch, kInputTooLong,
               kInvalidSegmentRange } error{kNone};
  std::vector<int64_t> input_ids;       // int64, matching Python tensors and Studio BigInt64Array.
  std::vector<int64_t> attention_mask;  // int64; 1 through [SEP], then 0 padding.
  std::vector<std::string> basic_tokens;
  std::vector<int64_t> active_token_ids;  // [CLS], WordPieces, [SEP], no padding.
};

// Implements the pinned tokenizer.json BertNormalizer + BertPreTokenizer +
// greedy WordPiece configuration. Input and vocabulary strings are UTF-8.
// Invalid UTF-8 bytes are replaced by U+FFFD and then removed by clean_text,
// matching the tokenizer's replacement-character cleanup behavior. Invalid
// special-token IDs are reported through TokenizedInput::error (no exceptions).
TokenizedInput tokenize(const std::string& text, const Vocabulary& vocabulary);
TokenizedInput tokenize(const std::string& text);
TokenizedInput tokenize(const std::string& text, const Vocabulary& vocabulary,
                        TokenizerWorkspace& workspace);
TokenizedInput tokenize(const std::string& text, TokenizerWorkspace& workspace);

const char* unicodeDataVersion();

}  // namespace tokenizer
}  // namespace washer
