#include "../wordpiece_tokenizer.hpp"
#include "../model_tensor_preparation.hpp"

#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

static int hexValue(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static std::string fromHex(const std::string& hex) {
  if (hex.size() % 2) throw std::runtime_error("odd-length hex input");
  std::string value;
  value.reserve(hex.size() / 2);
  for (std::size_t i = 0; i < hex.size(); i += 2) {
    const int high = hexValue(hex[i]);
    const int low = hexValue(hex[i + 1]);
    if (high < 0 || low < 0) throw std::runtime_error("invalid hex input");
    value.push_back(static_cast<char>((high << 4) | low));
  }
  return value;
}

template <typename Integer>
static std::string join(const std::vector<Integer>& values) {
  std::ostringstream out;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) out << ',';
    out << values[i];
  }
  return out.str();
}

static std::string joinData(const int64_t* data, std::size_t count) {
  std::ostringstream out;
  for (std::size_t i = 0; i < count; ++i) {
    if (i) out << ',';
    out << data[i];
  }
  return out.str();
}

static std::string joinTokenHex(const std::vector<std::string>& tokens) {
  static const char digits[] = "0123456789abcdef";
  std::string encoded;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (i) encoded.push_back(',');
    for (std::size_t j = 0; j < tokens[i].size(); ++j) {
      const unsigned char byte = static_cast<unsigned char>(tokens[i][j]);
      encoded.push_back(digits[byte >> 4]);
      encoded.push_back(digits[byte & 0x0F]);
    }
  }
  return encoded;
}

int main() {
  const washer::tokenizer::BertMiniVocabulary vocabulary;
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      if (!line.empty() && line[0] == '!') {
        int32_t id = -1;
        std::cout << (vocabulary.lookup(fromHex(line.substr(1)), id) ? id : -1) << '\n';
        continue;
      }
      if (!line.empty() && line[0] == '@') {
        const washer::tokenizer::TokenizedInput tokenized = washer::tokenizer::tokenize(fromHex(line.substr(1)));
        const washer::model_input::PreparedInputs prepared = washer::model_input::prepare(tokenized);
        if (!prepared.valid()) {
          std::cout << "ERROR|" << washer::model_input::errorName(prepared.error) << '\n';
          continue;
        }
        const washer::model_input::TensorView* tensors[] = {&prepared.input_ids, &prepared.attention_mask};
        for (int i = 0; i < 2; ++i) {
          if (i) std::cout << ';';
          const washer::model_input::TensorView& tensor = *tensors[i];
          std::cout << tensor.name << "|int64|" << tensor.rank << '|'
                    << tensor.dimensions[0] << ',' << tensor.dimensions[1] << '|'
                    << tensor.strides[0] << ',' << tensor.strides[1] << '|'
                    << (tensor.isContiguous() ? 1 : 0) << '|'
                    << (tensor.data == (i == 0 ? tokenized.input_ids.data() : tokenized.attention_mask.data()) ? 1 : 0) << '|'
                    << joinData(tensor.data, tensor.elementCount());
        }
        std::cout << '\n';
        continue;
      }
      const washer::tokenizer::TokenizedInput result = washer::tokenizer::tokenize(fromHex(line));
      std::cout << join(result.active_token_ids) << '|' << join(result.input_ids) << '|'
                << join(result.attention_mask) << '|' << joinTokenHex(result.basic_tokens) << '\n';
    } catch (const std::exception& error) {
      std::cerr << error.what() << '\n';
      return 6;
    }
  }
  return 0;
}
