#include "../execution_safety_gate.hpp"
#include "../request_context.hpp"
#include <cstring>
#include <iostream>

int main() {
  using namespace washer;
  if (sizeof(RequestContext) <= sizeof(execution_safety::Workspace)) return 1;
  output_decoder::Result predictions = {};
  predictions.error = output_decoder::Error::kNone;
  predictions.scalar[0].type = output_decoder::ValueType::kString;
  predictions.scalar[0].is_null = false;
  std::strcpy(predictions.scalar[0].value, "START_CYCLE");
  predictions.scalar[1].type = output_decoder::ValueType::kString;
  predictions.scalar[1].is_null = false;
  std::strcpy(predictions.scalar[1].value, "COTTON");
  const std::string request = "Start the cotton cycle.";
  execution_safety::Input input;
  input.text = &request;
  input.predictions = &predictions;
  execution_safety::Workspace workspace;
  if (!workspace.setTextCapacity(10)) return 2;
  execution_safety::Decision tooLong = execution_safety::evaluate(input, workspace);
  if (tooLong.error != execution_safety::Error::kInputTooLong) return 3;
  if (!workspace.setTextCapacity(execution_safety::kMaxInputBytes)) return 4;
  execution_safety::Decision accepted = execution_safety::evaluate(input, workspace);
  if (accepted.error != execution_safety::Error::kNone || !accepted.valid) return 5;
  const std::string unsupported = "Turn on the washing machine light.";
  input.text = &unsupported;
  const execution_safety::Decision rejected = execution_safety::evaluate(input, workspace);
  if (!rejected.valid || rejected.status != execution_safety::Status::kRejected ||
      !rejected.suppress_all_predictions) return 6;
  input.text = &request;
  const execution_safety::Decision acceptedAgain = execution_safety::evaluate(input, workspace);
  if (acceptedAgain.status != accepted.status || acceptedAgain.action != accepted.action ||
      acceptedAgain.reasons != accepted.reasons ||
      acceptedAgain.dispatched_scalar_mask != accepted.dispatched_scalar_mask ||
      acceptedAgain.suppressed_scalar_mask != accepted.suppressed_scalar_mask) return 7;
  const std::string maximum(execution_safety::kMaxInputBytes, ' ');
  input.text = &maximum;
  execution_safety::Decision atMaximum = execution_safety::evaluate(input, workspace);
  if (atMaximum.error != execution_safety::Error::kNone) return 8;
  const std::string overMaximum(execution_safety::kMaxInputBytes + 1, ' ');
  input.text = &overMaximum;
  execution_safety::Decision over = execution_safety::evaluate(input, workspace);
  if (over.error != execution_safety::Error::kInputTooLong) return 9;
  input.text = &request;
  const char* tooMany[execution_safety::kMaxUnresolvedConstraints + 1] = {};
  input.unresolved_constraints = tooMany;
  input.unresolved_count = execution_safety::kMaxUnresolvedConstraints + 1;
  execution_safety::Decision capacity = execution_safety::evaluate(input, workspace);
  if (capacity.error != execution_safety::Error::kTooManyUnresolved) return 10;
  std::cout << "gate_capacity_checks=4 workspace_reuse=pass request_context_bytes="
            << sizeof(RequestContext) << '\n';
  return 0;
}
