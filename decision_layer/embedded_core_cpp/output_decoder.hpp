#pragma once

#include <cstddef>

namespace washer { namespace output_decoder {

static const std::size_t kHeadCount = 31;
static const std::size_t kMaxWidth = 18;
static const std::size_t kLogitCount = 189;
enum class DataType { kFloat32, kOther };
enum class Error { kNone, kMissingHead, kUnexpectedHead, kDuplicateHead, kWrongType, kWrongRank, kWrongShape, kNullData, kNonFinite };
struct TensorView { const char* name; DataType type; std::size_t rank; std::size_t dimensions[2]; const float* data; };
struct HeadSpec { const char* name; std::size_t width; const char* const* labels; bool multilabel; bool constraint; };
enum class ValueType { kNull, kString, kNumber, kBoolean };
struct ScalarValue { ValueType type; char value[32]; bool is_null; std::size_t class_index; float confidence; };
struct MultiLabelValue { bool selected[kMaxWidth]; };
struct Result {
  Error error; const char* error_head;
  // Flat, head-ordered copy of all 189 logits (756 bytes), not 31 padded rows.
  float logits[kLogitCount];
  ScalarValue scalar[26];
  MultiLabelValue multilabel[2];
  ScalarValue constraints[3];
  float intent_distribution[18];
  bool valid() const { return error == Error::kNone; }
};

const HeadSpec* headSpecs(std::size_t* count);
Result decode(const TensorView* tensors, std::size_t count);
const char* errorName(Error error);

} }
