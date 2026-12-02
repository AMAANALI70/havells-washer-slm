#include "wordpiece_tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace washer {
namespace tokenizer {
namespace {

struct LowerEntry {
  uint32_t codepoint;
  uint32_t offset;
  uint8_t length;
};
struct DecompEntry {
  uint32_t codepoint;
  uint32_t offset;
  uint8_t length;
};
struct CccEntry {
  uint32_t codepoint;
  uint8_t value;
};
struct CodepointRange {
  uint32_t first;
  uint32_t last;
};
struct VocabularyEntry {
  uint32_t offset;
  uint16_t length;
  uint16_t id;
};
struct AddedTokenEntry {
  const char* content;
  int32_t id;
  bool single_word;
  bool lstrip;
  bool rstrip;
  bool normalized;
  bool special;
};

#include "unicode_tables.inc"
#include "bert_mini_vocab.inc"

template <typename T, std::size_t N>
const T* findByCodepoint(const T (&items)[N], uint32_t cp) {
  std::size_t lo = 0;
  std::size_t hi = N;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (items[mid].codepoint < cp) lo = mid + 1;
    else hi = mid;
  }
  return lo < N && items[lo].codepoint == cp ? &items[lo] : NULL;
}

template <std::size_t N>
bool contains(const CodepointRange (&items)[N], uint32_t cp) {
  std::size_t lo = 0;
  std::size_t hi = N;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (items[mid].last < cp) lo = mid + 1;
    else hi = mid;
  }
  return lo < N && items[lo].first <= cp;
}

struct DecodedScalar {
  uint32_t codepoint;
  std::size_t width;
};

DecodedScalar decodeUtf8Scalar(const char* value, std::size_t length,
                               std::size_t offset) {
  const unsigned char a = static_cast<unsigned char>(value[offset]);
  uint32_t cp = 0xFFFD;
  std::size_t width = 1;
  if (a < 0x80) cp = a;
  else if (a >= 0xC2 && a <= 0xDF && length - offset >= 2) {
    const unsigned char b = static_cast<unsigned char>(value[offset + 1]);
    if ((b & 0xC0) == 0x80) { cp = ((a & 0x1F) << 6) | (b & 0x3F); width = 2; }
  } else if (a >= 0xE0 && a <= 0xEF && length - offset >= 3) {
    const unsigned char b = static_cast<unsigned char>(value[offset + 1]);
    const unsigned char c = static_cast<unsigned char>(value[offset + 2]);
    if ((b & 0xC0) == 0x80 && (c & 0xC0) == 0x80 &&
        !(a == 0xE0 && b < 0xA0) && !(a == 0xED && b >= 0xA0)) {
      cp = ((a & 0x0F) << 12) | ((b & 0x3F) << 6) | (c & 0x3F); width = 3;
    }
  } else if (a >= 0xF0 && a <= 0xF4 && length - offset >= 4) {
    const unsigned char b = static_cast<unsigned char>(value[offset + 1]);
    const unsigned char c = static_cast<unsigned char>(value[offset + 2]);
    const unsigned char d = static_cast<unsigned char>(value[offset + 3]);
    if ((b & 0xC0) == 0x80 && (c & 0xC0) == 0x80 && (d & 0xC0) == 0x80 &&
        !(a == 0xF0 && b < 0x90) && !(a == 0xF4 && b >= 0x90)) {
      cp = ((a & 0x07) << 18) | ((b & 0x3F) << 12) | ((c & 0x3F) << 6) | (d & 0x3F); width = 4;
    }
  }
  const DecodedScalar result = {cp, width};
  return result;
}

void decodeUtf8(const char* value, std::size_t length,
                std::vector<uint32_t>& out) {
  out.clear();
  for (std::size_t i = 0; i < length;) {
    const DecodedScalar scalar = decodeUtf8Scalar(value, length, i);
    out.push_back(scalar.codepoint);
    i += scalar.width;
  }
}

void appendUtf8(uint32_t cp, std::string& out) {
  if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
  else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

uint8_t combiningClass(uint32_t cp) {
  const CccEntry* entry = findByCodepoint(kCccEntries, cp);
  return entry ? entry->value : 0;
}

void decomposeCanonical(uint32_t cp, std::vector<uint32_t>& out) {
  // Unicode Hangul syllable decomposition, UAX #15.
  const uint32_t sIndex = cp - 0xAC00;
  if (cp >= 0xAC00 && cp <= 0xD7A3) {
    const uint32_t l = 0x1100 + sIndex / 588;
    const uint32_t v = 0x1161 + (sIndex % 588) / 28;
    const uint32_t tIndex = sIndex % 28;
    out.push_back(l);
    out.push_back(v);
    if (tIndex) out.push_back(0x11A7 + tIndex);
    return;
  }
  const DecompEntry* entry = findByCodepoint(kDecompEntries, cp);
  if (!entry) { out.push_back(cp); return; }
  for (uint8_t i = 0; i < entry->length; ++i) {
    decomposeCanonical(kDecompData[entry->offset + i], out);
  }
}

bool isCased(uint32_t cp) { return contains(kCasedRanges, cp); }
bool isCaseIgnorable(uint32_t cp) { return contains(kCaseIgnorableRanges, cp); }

bool isFinalSigma(const std::vector<uint32_t>& input, std::size_t i) {
  bool precedingCased = false;
  for (std::size_t j = i; j > 0;) {
    const uint32_t cp = input[--j];
    if (isCaseIgnorable(cp)) continue;
    precedingCased = isCased(cp);
    break;
  }
  if (!precedingCased) return false;
  for (std::size_t j = i + 1; j < input.size(); ++j) {
    const uint32_t cp = input[j];
    if (isCaseIgnorable(cp)) continue;
    return !isCased(cp);
  }
  return true;
}

bool isChinese(uint32_t cp) {
  return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
         (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2B73F) ||
         (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF) ||
         (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
}

enum CleanAction {
  kDropCodepoint,
  kReplaceWithSpace,
  kAddChineseSpacing,
  kKeepCodepoint
};

CleanAction cleanAction(uint32_t cp) {
  if (cp == 0 || cp == 0xFFFD ||
      (contains(kControlRanges, cp) && cp != 9 && cp != 10 && cp != 13))
    return kDropCodepoint;
  if (contains(kWhitespaceRanges, cp)) return kReplaceWithSpace;
  if (isChinese(cp)) return kAddChineseSpacing;
  return kKeepCodepoint;
}

std::size_t cleanedOutputCount(CleanAction action) {
  if (action == kDropCodepoint) return 0;
  if (action == kAddChineseSpacing) return 3;
  return 1;
}

void appendCleaned(uint32_t cp, CleanAction action, std::vector<uint32_t>& cleaned) {
  if (action == kDropCodepoint) return;
  if (action == kReplaceWithSpace) {
    cleaned.push_back(' ');
  } else if (action == kAddChineseSpacing) {
    cleaned.push_back(' ');
    cleaned.push_back(cp);
    cleaned.push_back(' ');
  } else {
    cleaned.push_back(cp);
  }
}

bool isPunctuation(uint32_t cp) {
  return (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) ||
         (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126) ||
         contains(kPunctuationRanges, cp);
}

void normalize(const char* text, std::size_t text_size,
               TokenizerWorkspace& workspace) {
  std::vector<uint32_t>& cleaned = workspace.cleaned;
  std::vector<uint32_t>& lowered = workspace.lowered;
  std::vector<uint32_t>& nfd = workspace.normalized;
  cleaned.clear();
  lowered.clear();
  nfd.clear();
  std::size_t cleanedSize = 0;
  for (std::size_t i = 0; i < text_size;) {
    const DecodedScalar scalar = decodeUtf8Scalar(text, text_size, i);
    cleanedSize += cleanedOutputCount(cleanAction(scalar.codepoint));
    i += scalar.width;
  }

  cleaned.reserve(cleanedSize);
  for (std::size_t i = 0; i < text_size;) {
    const DecodedScalar scalar = decodeUtf8Scalar(text, text_size, i);
    appendCleaned(scalar.codepoint, cleanAction(scalar.codepoint), cleaned);
    i += scalar.width;
  }

  lowered.reserve(cleaned.size());
  for (std::size_t i = 0; i < cleaned.size(); ++i) {
    const uint32_t cp = cleaned[i];
    if (cp == 0x03A3 && isFinalSigma(cleaned, i)) {
      lowered.push_back(0x03C2);
      continue;
    }
    const LowerEntry* entry = findByCodepoint(kLowerEntries, cp);
    if (!entry) lowered.push_back(cp);
    else for (uint8_t n = 0; n < entry->length; ++n) lowered.push_back(kLowerData[entry->offset + n]);
  }

  nfd.reserve(lowered.size() + 8);
  for (std::size_t i = 0; i < lowered.size(); ++i) decomposeCanonical(lowered[i], nfd);
  for (std::size_t i = 1; i < nfd.size(); ++i) {
    const uint8_t ccc = combiningClass(nfd[i]);
    if (!ccc) continue;
    std::size_t j = i;
    while (j > 0) {
      const uint8_t previous = combiningClass(nfd[j - 1]);
      if (!previous || previous <= ccc) break;
      std::swap(nfd[j], nfd[j - 1]);
      --j;
    }
  }
  std::size_t write = 0;
  for (std::size_t read = 0; read < nfd.size(); ++read) {
    if (!contains(kMnRanges, nfd[read])) {
      nfd[write++] = nfd[read];
    }
  }
  nfd.resize(write);
}

void encode(const std::vector<uint32_t>& codepoints, std::size_t begin,
            std::size_t end, std::string& result) {
  result.clear();
  for (std::size_t i = begin; i < end; ++i) appendUtf8(codepoints[i], result);
}

template <typename EmitToken>
bool basicTokenize(const std::vector<uint32_t>& normalized,
                   std::string& token_scratch, EmitToken emitToken) {
  std::size_t tokenStart = 0;
  bool hasCurrent = false;
  for (std::size_t i = 0; i < normalized.size(); ++i) {
    const uint32_t cp = normalized[i];
    if (contains(kWhitespaceRanges, cp) || cp == ' ') {
      if (hasCurrent) {
        encode(normalized, tokenStart, i, token_scratch);
        if (!emitToken(token_scratch)) return false;
        hasCurrent = false;
      }
    } else if (isPunctuation(cp)) {
      if (hasCurrent) {
        encode(normalized, tokenStart, i, token_scratch);
        if (!emitToken(token_scratch)) return false;
        hasCurrent = false;
      }
      encode(normalized, i, i + 1, token_scratch);
      if (!emitToken(token_scratch)) return false;
    } else {
      if (!hasCurrent) {
        tokenStart = i;
        hasCurrent = true;
      }
    }
  }
  if (!hasCurrent) return true;
  encode(normalized, tokenStart, normalized.size(), token_scratch);
  return emitToken(token_scratch);
}

const std::vector<int32_t>& wordpiece(const std::string& word,
                                      const Vocabulary& vocabulary,
                                      TokenizerWorkspace& workspace) {
  std::vector<uint32_t>& chars = workspace.decoded_chars;
  std::vector<int32_t>& ids = workspace.wordpiece_ids;
  std::string& piece = workspace.candidate_piece;
  chars.clear();
  ids.clear();
  int32_t directId = -1;
  if (vocabulary.lookup(word, directId)) {
    ids.push_back(directId);
    return ids;
  }
  decodeUtf8(word.data(), word.size(), chars);
  if (chars.size() > kMaxInputCharsPerWord) {
    ids.push_back(kUnknownTokenId);
    return ids;
  }
  std::size_t start = 0;
  while (start < chars.size()) {
    std::size_t end = chars.size();
    int32_t found = -1;
    while (start < end) {
      piece.clear();
      if (start != 0) piece.append("##");
      for (std::size_t i = start; i < end; ++i) appendUtf8(chars[i], piece);
      if (vocabulary.lookup(piece, found)) break;
      --end;
    }
    if (found < 0) {
      ids.clear();
      ids.push_back(kUnknownTokenId);
      return ids;
    }
    ids.push_back(found);
    start = end;
  }
  return ids;
}

struct InputSegment {
  std::size_t offset;
  std::size_t length;
  int32_t added_token_id;
  bool is_added_token;
};

std::vector<InputSegment> splitAddedTokens(const std::string& text) {
  std::vector<InputSegment> segments;
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    std::size_t nextAt = std::string::npos;
    const AddedTokenEntry* next = NULL;
    for (uint32_t i = 0; i < kBertAddedTokenCount; ++i) {
      const AddedTokenEntry& added = kBertAddedTokens[i];
      if (added.normalized) continue;
      const std::size_t at = text.find(added.content, cursor);
      if (at != std::string::npos &&
          (nextAt == std::string::npos || at < nextAt ||
           (at == nextAt && std::char_traits<char>::length(added.content) > std::char_traits<char>::length(next->content)))) {
        nextAt = at;
        next = &added;
      }
    }
    const std::size_t ordinaryEnd = next ? nextAt : text.size();
    if (ordinaryEnd > cursor) {
      InputSegment ordinary = {cursor, ordinaryEnd - cursor, -1, false};
      segments.push_back(ordinary);
    }
    if (next) {
      const std::size_t token_length = std::char_traits<char>::length(next->content);
      InputSegment special = {nextAt, token_length, next->id, true};
      segments.push_back(special);
      cursor = nextAt + token_length;
    } else {
      cursor = text.size();
    }
  }
  return segments;
}

template <typename T>
std::size_t saturatedCapacityBytes(const std::vector<T>& values) {
  const std::size_t maximum = (std::numeric_limits<std::size_t>::max)();
  if (values.capacity() > maximum / sizeof(T)) return maximum;
  return values.capacity() * sizeof(T);
}

std::size_t saturatedAdd(std::size_t left, std::size_t right) {
  const std::size_t maximum = (std::numeric_limits<std::size_t>::max)();
  return right > maximum - left ? maximum : left + right;
}

}  // namespace

void TokenizerWorkspace::reset() {
  cleaned.clear();
  lowered.clear();
  normalized.clear();
  decoded_chars.clear();
  wordpiece_ids.clear();
  encoded_token.clear();
  candidate_piece.clear();
}

std::size_t TokenizerWorkspace::retainedBytes() const {
  const std::size_t maximum = (std::numeric_limits<std::size_t>::max)();
  std::size_t total = 0;
  total = saturatedAdd(total, saturatedCapacityBytes(cleaned));
  total = saturatedAdd(total, saturatedCapacityBytes(lowered));
  total = saturatedAdd(total, saturatedCapacityBytes(normalized));
  total = saturatedAdd(total, saturatedCapacityBytes(decoded_chars));
  total = saturatedAdd(total, saturatedCapacityBytes(wordpiece_ids));
  total = saturatedAdd(total, encoded_token.capacity() == maximum
                                  ? maximum : encoded_token.capacity() + 1);
  return saturatedAdd(total, candidate_piece.capacity() == maximum
                                ? maximum : candidate_piece.capacity() + 1);
}

void TokenizerWorkspace::trimTo(std::size_t byte_budget) {
  reset();
  if (retainedBytes() <= byte_budget) return;
  std::vector<uint32_t>().swap(cleaned);
  std::vector<uint32_t>().swap(lowered);
  std::vector<uint32_t>().swap(normalized);
  std::vector<uint32_t>().swap(decoded_chars);
  std::vector<int32_t>().swap(wordpiece_ids);
  std::string().swap(encoded_token);
  std::string().swap(candidate_piece);
}

const char* unicodeDataVersion() { return kUnicodeDataVersion; }

bool BertMiniVocabulary::lookup(const std::string& token, int32_t& id) const {
  std::size_t lo = 0;
  std::size_t hi = kBertVocabSize;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    const VocabularyEntry& entry = kBertVocabEntries[mid];
    const std::size_t common = std::min(token.size(), static_cast<std::size_t>(entry.length));
    const int cmp = std::memcmp(token.data(), kBertVocabBytes + entry.offset, common);
    if (cmp < 0 || (cmp == 0 && token.size() < entry.length)) hi = mid;
    else if (cmp > 0 || (cmp == 0 && token.size() > entry.length)) lo = mid + 1;
    else { id = entry.id; return true; }
  }
  return false;
}

const char* BertMiniVocabulary::tokenizerSha256() { return kBertTokenizerSha256; }
std::size_t BertMiniVocabulary::size() { return kBertVocabSize; }

TokenizedInput tokenize(const std::string& text, const Vocabulary& vocabulary,
                        TokenizerWorkspace& workspace) {
  workspace.reset();
  TokenizedInput result;
  if (text.size() > kMaxInputBytes) {
    result.error = TokenizedInput::kInputTooLong;
    return result;
  }
  int32_t id = -1;
  if (!vocabulary.lookup("[PAD]", id) || id != kPadTokenId ||
      !vocabulary.lookup("[UNK]", id) || id != kUnknownTokenId ||
      !vocabulary.lookup("[CLS]", id) || id != kClassTokenId ||
      !vocabulary.lookup("[SEP]", id) || id != kSeparatorTokenId ||
      !vocabulary.lookup("[MASK]", id) || id != kMaskTokenId) {
    result.error = TokenizedInput::kVocabularySpecialTokenMismatch;
    return result;
  }

  result.active_token_ids.push_back(kClassTokenId);
  bool truncated = false;
  const std::vector<InputSegment> segments = splitAddedTokens(text);
  for (std::size_t s = 0; s < segments.size() && !truncated; ++s) {
    if (segments[s].offset > text.size() ||
        segments[s].length > text.size() - segments[s].offset) {
      workspace.reset();
      result.error = TokenizedInput::kInvalidSegmentRange;
      return result;
    }
    const char* const segment_data = text.data() + segments[s].offset;
    if (segments[s].is_added_token) {
      result.basic_tokens.emplace_back(segment_data, segments[s].length);
      const std::size_t remaining = kMaxSequenceLength - 1 - result.active_token_ids.size();
      if (remaining == 0) { truncated = true; break; }
      result.active_token_ids.push_back(segments[s].added_token_id);
      continue;
    }
    normalize(segment_data, segments[s].length, workspace);
    basicTokenize(workspace.normalized, workspace.encoded_token,
                  [&](const std::string& basicToken) {
      result.basic_tokens.push_back(basicToken);
      const std::vector<int32_t>& pieces = wordpiece(basicToken, vocabulary, workspace);
      const std::size_t remaining = kMaxSequenceLength - 1 - result.active_token_ids.size();
      if (pieces.size() > remaining) {
        result.active_token_ids.insert(result.active_token_ids.end(), pieces.begin(), pieces.begin() + remaining);
        truncated = true;
        return false;
      }
      result.active_token_ids.insert(result.active_token_ids.end(), pieces.begin(), pieces.end());
      return true;
    });
  }
  result.active_token_ids.push_back(kSeparatorTokenId);
  result.input_ids.assign(kMaxSequenceLength, kPadTokenId);
  result.attention_mask.assign(kMaxSequenceLength, 0);
  for (std::size_t i = 0; i < result.active_token_ids.size(); ++i) {
    result.input_ids[i] = result.active_token_ids[i];
    result.attention_mask[i] = 1;
  }
  return result;
}

TokenizedInput tokenize(const std::string& text, const Vocabulary& vocabulary) {
  TokenizerWorkspace workspace;
  return tokenize(text, vocabulary, workspace);
}

TokenizedInput tokenize(const std::string& text, TokenizerWorkspace& workspace) {
  static const BertMiniVocabulary vocabulary;
  return tokenize(text, vocabulary, workspace);
}

TokenizedInput tokenize(const std::string& text) {
  static const BertMiniVocabulary vocabulary;
  return tokenize(text, vocabulary);
}

}  // namespace tokenizer
}  // namespace washer
