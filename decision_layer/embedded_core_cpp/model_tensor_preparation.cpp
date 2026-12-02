#include "model_tensor_preparation.hpp"

namespace washer {
namespace model_input {

std::size_t TensorView::elementCount() const {
  if (rank != 2) return 0;
  return dimensions[0] * dimensions[1];
}

bool TensorView::isContiguous() const {
  return data != NULL && rank == 2 && dimensions[0] == kBatchSize &&
         dimensions[1] == kSequenceLength && strides[1] == 1 &&
         strides[0] == dimensions[1];
}

bool PreparedInputs::valid() const { return error == PreparationError::kNone; }

PreparedInputs prepare(const tokenizer::TokenizedInput& tokenized) {
  PreparedInputs result = {};
  result.error = PreparationError::kNone;
  result.input_ids.name = "input_ids";
  result.input_ids.data_type = TensorDataType::kInt64;
  result.input_ids.rank = 2;
  result.input_ids.dimensions[0] = kBatchSize;
  result.input_ids.dimensions[1] = kSequenceLength;
  result.input_ids.strides[0] = kSequenceLength;
  result.input_ids.strides[1] = 1;
  result.input_ids.data = tokenized.input_ids.size() == kSequenceLength
                              ? tokenized.input_ids.data()
                              : NULL;
  result.attention_mask.name = "attention_mask";
  result.attention_mask.data_type = TensorDataType::kInt64;
  result.attention_mask.rank = 2;
  result.attention_mask.dimensions[0] = kBatchSize;
  result.attention_mask.dimensions[1] = kSequenceLength;
  result.attention_mask.strides[0] = kSequenceLength;
  result.attention_mask.strides[1] = 1;
  result.attention_mask.data = tokenized.attention_mask.size() == kSequenceLength
                                   ? tokenized.attention_mask.data()
                                   : NULL;

  if (tokenized.error != tokenizer::TokenizedInput::kNone) {
    result.error = PreparationError::kTokenizerFailed;
    return result;
  }
  if (tokenized.input_ids.size() != kSequenceLength) {
    result.error = PreparationError::kInputIdsLengthMismatch;
    return result;
  }
  if (tokenized.attention_mask.size() != kSequenceLength) {
    result.error = PreparationError::kAttentionMaskLengthMismatch;
    return result;
  }
  if (tokenized.input_ids[0] != tokenizer::kClassTokenId) {
    result.error = PreparationError::kInvalidSpecialTokens;
    return result;
  }

  bool paddingStarted = false;
  std::size_t activeLength = 0;
  for (std::size_t i = 0; i < kSequenceLength; ++i) {
    const int64_t tokenId = tokenized.input_ids[i];
    const int64_t mask = tokenized.attention_mask[i];
    if (tokenId < 0) {
      result.error = PreparationError::kNegativeTokenId;
      return result;
    }
    if (mask != 0 && mask != 1) {
      result.error = PreparationError::kInvalidAttentionMask;
      return result;
    }
    if (mask == 0) {
      paddingStarted = true;
      if (tokenId != tokenizer::kPadTokenId) {
        result.error = PreparationError::kInvalidPadding;
        return result;
      }
    } else {
      if (paddingStarted) {
        result.error = PreparationError::kInvalidAttentionMask;
        return result;
      }
      activeLength = i + 1;
    }
  }
  if (activeLength < 2 ||
      tokenized.input_ids[activeLength - 1] != tokenizer::kSeparatorTokenId) {
    result.error = PreparationError::kInvalidSpecialTokens;
    return result;
  }
  return result;
}

const char* errorName(PreparationError error) {
  switch (error) {
    case PreparationError::kNone: return "none";
    case PreparationError::kTokenizerFailed: return "tokenizer_failed";
    case PreparationError::kInputIdsLengthMismatch: return "input_ids_length_mismatch";
    case PreparationError::kAttentionMaskLengthMismatch: return "attention_mask_length_mismatch";
    case PreparationError::kInvalidAttentionMask: return "invalid_attention_mask";
    case PreparationError::kInvalidPadding: return "invalid_padding";
    case PreparationError::kInvalidSpecialTokens: return "invalid_special_tokens";
    case PreparationError::kNegativeTokenId: return "negative_token_id";
  }
  return "unknown_error";
}

}  // namespace model_input
}  // namespace washer
