#pragma once

#include "wordpiece_tokenizer.hpp"

#include <cstddef>
#include <cstdint>

namespace washer {
namespace model_input {

static const std::size_t kBatchSize = 1;
static const std::size_t kSequenceLength = tokenizer::kMaxSequenceLength;

enum class TensorDataType { kInt64 };

enum class PreparationError {
  kNone,
  kTokenizerFailed,
  kInputIdsLengthMismatch,
  kAttentionMaskLengthMismatch,
  kInvalidAttentionMask,
  kInvalidPadding,
  kInvalidSpecialTokens,
  kNegativeTokenId,
};

// Non-owning, row-major view. Its pointer remains valid while the source
// TokenizedInput vectors remain alive and unmodified.
struct TensorView {
  const char* name;
  TensorDataType data_type;
  const int64_t* data;
  std::size_t rank;
  std::size_t dimensions[2];
  std::size_t strides[2];

  std::size_t elementCount() const;
  bool isContiguous() const;
};

struct PreparedInputs {
  PreparationError error;
  TensorView input_ids;
  TensorView attention_mask;

  bool valid() const;
};

// Validates the tokenizer's fixed-width output and exposes it as the exact
// frozen ONNX input contract without copying or allocating tensor buffers.
PreparedInputs prepare(const tokenizer::TokenizedInput& tokenized);

const char* errorName(PreparationError error);

}  // namespace model_input
}  // namespace washer
