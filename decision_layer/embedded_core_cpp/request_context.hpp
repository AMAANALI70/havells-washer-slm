#pragma once

#include "candidate_intent_resolver.hpp"
#include "execution_safety_gate.hpp"
#include "model_tensor_preparation.hpp"
#include "wordpiece_tokenizer.hpp"

namespace washer {

// Caller-owned storage for one in-flight request. Keep one instance per
// concurrent request; do not place this aggregate on a constrained task stack
// or share it without external synchronization. The decoder input tensors are
// borrowed by decode(); PreparedInputs borrows tokenized arrays; resolver
// output borrows clause-adjusted predictions and the resolver workspace trace.
// Consume all borrowed views before reusing this context for another request.
struct RequestContext {
  tokenizer::TokenizedInput tokenized;
  tokenizer::TokenizerWorkspace tokenizer_workspace;
  model_input::PreparedInputs model_inputs;
  output_decoder::Result decoded_predictions;
  clause_rules::Workspace clause_workspace;
  clause_rules::Result clause_result;
  candidate_resolver::Workspace resolver_workspace;
  candidate_resolver::Result resolver_result;
  execution_safety::Workspace gate_workspace;
  execution_safety::Decision gate_decision;
};

}  // namespace washer
