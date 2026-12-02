#include "../wordpiece_tokenizer.hpp"

#include <iostream>
#include <string>

namespace {

bool sameResult(const washer::tokenizer::TokenizedInput& left,
                const washer::tokenizer::TokenizedInput& right) {
  return left.error == right.error && left.input_ids == right.input_ids &&
         left.attention_mask == right.attention_mask &&
         left.basic_tokens == right.basic_tokens &&
         left.active_token_ids == right.active_token_ids;
}

bool emptyScratch(const washer::tokenizer::TokenizerWorkspace& workspace) {
  return workspace.cleaned.empty() && workspace.lowered.empty() &&
         workspace.normalized.empty() && workspace.decoded_chars.empty() &&
         workspace.wordpiece_ids.empty() && workspace.encoded_token.empty() &&
         workspace.candidate_piece.empty();
}

class MissingSpecialVocabulary : public washer::tokenizer::Vocabulary {
 public:
  bool lookup(const std::string&, int32_t&) const override { return false; }
};

}  // namespace

int main() {
  using namespace washer::tokenizer;
  TokenizerWorkspace shared;
  const std::string request_a = "café [MASK] wash 洗 gently";
  const TokenizedInput expected_a = tokenize(request_a);
  const TokenizedInput retained_a = tokenize(request_a, shared);
  if (!sameResult(expected_a, retained_a)) return 1;

  std::string maximum_ascii;
  maximum_ascii.reserve(kMaxInputBytes);
  for (std::size_t i = 0; i < kMaxInputBytes / 2; ++i) maximum_ascii.append("a ");
  const TokenizedInput expected_b = tokenize(maximum_ascii);
  const TokenizedInput result_b = tokenize(maximum_ascii, shared);
  if (!sameResult(expected_b, result_b)) return 2;
  if (!sameResult(expected_a, retained_a)) return 3;

  TokenizerWorkspace independent;
  const TokenizedInput independent_result = tokenize("각 Ελληνικά 洗", independent);
  const TokenizedInput independent_expected = tokenize("각 Ελληνικά 洗");
  if (!sameResult(independent_expected, independent_result)) return 4;
  if (!sameResult(expected_a, retained_a) || !sameResult(expected_b, result_b)) return 5;

  const std::size_t retained_before_reset = shared.retainedBytes();
  if (retained_before_reset == 0) return 6;
  shared.reset();
  if (!emptyScratch(shared) || shared.retainedBytes() != retained_before_reset) return 7;

  const TokenizedInput primed = tokenize("A sufficiently long unknown-like word", shared);
  if (primed.error != TokenizedInput::kNone) return 8;
  MissingSpecialVocabulary missing_vocabulary;
  const TokenizedInput vocabulary_error = tokenize("request", missing_vocabulary, shared);
  if (vocabulary_error.error != TokenizedInput::kVocabularySpecialTokenMismatch ||
      !emptyScratch(shared)) return 9;

  const TokenizedInput too_long = tokenize(std::string(kMaxInputBytes + 1, 'x'), shared);
  if (too_long.error != TokenizedInput::kInputTooLong || !emptyScratch(shared)) return 10;

  (void)tokenize(maximum_ascii, shared);
  const std::size_t before_trim = shared.retainedBytes();
  shared.trimTo(0);
  if (!emptyScratch(shared) || shared.cleaned.capacity() != 0 ||
      shared.lowered.capacity() != 0 || shared.normalized.capacity() != 0 ||
      shared.decoded_chars.capacity() != 0 || shared.wordpiece_ids.capacity() != 0 ||
      shared.retainedBytes() >= before_trim) return 11;

  // The original overloads remain usable and produce the same result.
  const TokenizedInput legacy = tokenize(request_a);
  const BertMiniVocabulary vocabulary;
  const TokenizedInput legacy_with_vocabulary = tokenize(request_a, vocabulary);
  if (!sameResult(expected_a, legacy) || !sameResult(expected_a, legacy_with_vocabulary)) return 12;

  std::cout << "PASS workspace ownership reset trim early-errors independent-workspaces backward-compatibility\n";
  return 0;
}
