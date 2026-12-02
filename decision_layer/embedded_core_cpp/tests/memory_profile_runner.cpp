#include "allocation_tracker.hpp"
#include "../request_context.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {
using namespace washer;

struct Fixture {
  float logits[output_decoder::kHeadCount][output_decoder::kMaxWidth];
  output_decoder::TensorView tensors[output_decoder::kHeadCount];
  std::size_t head_count;
  Fixture() : logits(), tensors(), head_count(0) {
    const output_decoder::HeadSpec* specs = output_decoder::headSpecs(&head_count);
    for (std::size_t i = 0; i < head_count; ++i) {
      logits[i][0] = 1.0f;
      tensors[i].name = specs[i].name;
      tensors[i].type = output_decoder::DataType::kFloat32;
      tensors[i].rank = 2;
      tensors[i].dimensions[0] = 1;
      tensors[i].dimensions[1] = specs[i].width;
      tensors[i].data = logits[i];
    }
  }
};

struct PipelineInput {
  std::string text;
  Fixture fixture;
  PipelineInput(const std::string& value) : text(value), fixture() {}
};

bool process(RequestContext& context, const PipelineInput& input) {
  context.tokenized = tokenizer::tokenize(input.text, context.tokenizer_workspace);
  if (context.tokenized.error != tokenizer::TokenizedInput::kNone) return false;
  context.model_inputs = model_input::prepare(context.tokenized);
  if (!context.model_inputs.valid()) return false;
  context.decoded_predictions = output_decoder::decode(input.fixture.tensors, input.fixture.head_count);
  if (!context.decoded_predictions.valid()) return false;
  clause_rules::apply(input.text, context.decoded_predictions, context.clause_workspace, context.clause_result);
  if (!context.clause_result.valid()) return false;
  candidate_resolver::resolve(input.text, context.decoded_predictions, context.clause_result,
                              context.resolver_workspace, context.resolver_result);
  if (!context.resolver_result.valid()) return false;

  const char* unresolved[candidate_resolver::kMaxUnresolved] = {};
  for (std::size_t i = 0; i < context.resolver_result.unresolved_count; ++i)
    unresolved[i] = context.resolver_result.unresolved[i];
  execution_safety::Input gate;
  gate.text = &input.text;
  gate.predictions = context.resolver_result.resolved_predictions;
  gate.unresolved_constraints = context.resolver_result.unresolved_count ? unresolved : 0;
  gate.unresolved_count = context.resolver_result.unresolved_count;
  gate.temperature_rule_applied = context.clause_result.trace.temperature_rule.applied;
  context.gate_decision = execution_safety::evaluate(gate, context.gate_workspace);
  return context.gate_decision.valid;
}

void writeStats(const allocation_tracker::Stats& s) {
  std::cout << "{\"allocations\":" << s.allocations
            << ",\"deallocations\":" << s.deallocations
            << ",\"gross_allocated_bytes\":" << s.gross_bytes
            << ",\"gross_freed_bytes\":" << s.freed_bytes
            << ",\"peak_live_requested_bytes\":" << s.peak_live_bytes
            << ",\"live_at_snapshot_bytes\":" << s.current_live_bytes
            << ",\"gross_wrapper_header_bytes\":" << s.gross_wrapper_header_bytes
            << ",\"peak_wrapper_header_bytes_live\":" << s.peak_wrapper_header_bytes_live
            << ",\"wrapper_header_live_at_snapshot_bytes\":" << s.wrapper_header_bytes_live
            << ",\"peak_live_forwarded_bytes\":" << s.peak_live_forwarded_bytes
            << ",\"live_at_epoch_start_bytes\":" << s.live_at_epoch_start_bytes
            << ",\"peak_total_live_bytes\":" << s.peak_total_live_bytes
            << ",\"peak_total_live_delta_bytes\":"
            << (s.peak_total_live_bytes >= s.live_at_epoch_start_bytes
                    ? s.peak_total_live_bytes - s.live_at_epoch_start_bytes : 0)
            << ",\"total_live_at_snapshot_bytes\":" << s.total_live_at_snapshot_bytes
            << ",\"largest_request_bytes\":" << s.largest_allocation
            << ",\"size_bins_le_16_32_64_128_256_512_1024_4096_gt4096\":[";
  for (std::size_t i = 0; i < 9; ++i) {
    if (i) std::cout << ',';
    std::cout << s.histogram[i];
  }
  std::cout << "]}";
}

void writeWorkspaceCapacities(const tokenizer::TokenizerWorkspace& workspace) {
  std::cout << "{\"cleaned\":" << workspace.cleaned.capacity() * sizeof(uint32_t)
            << ",\"lowered\":" << workspace.lowered.capacity() * sizeof(uint32_t)
            << ",\"normalized\":" << workspace.normalized.capacity() * sizeof(uint32_t)
            << ",\"decoded_chars\":" << workspace.decoded_chars.capacity() * sizeof(uint32_t)
            << ",\"wordpiece_ids\":" << workspace.wordpiece_ids.capacity() * sizeof(int32_t)
            << ",\"encoded_token\":" << workspace.encoded_token.capacity() + 1
            << ",\"candidate_piece\":" << workspace.candidate_piece.capacity() + 1
            << ",\"retained_bytes\":" << workspace.retainedBytes()
            << ",\"workspace_object_bytes\":" << sizeof(workspace) << '}';
}

void writeWorkspaceMeasurement(const char* name, const allocation_tracker::Stats& stats,
                               const tokenizer::TokenizerWorkspace& workspace,
                               std::size_t call_count = 1) {
  std::cout << "\"" << name << "\":{\"stats\":";
  writeStats(stats);
  std::cout << ",\"per_call\":{\"calls\":" << call_count
            << ",\"allocations_total\":" << stats.allocations
            << ",\"allocations_average\":"
            << static_cast<double>(stats.allocations) / call_count
            << ",\"gross_allocated_bytes_total\":" << stats.gross_bytes
            << ",\"gross_allocated_bytes_average\":"
            << static_cast<double>(stats.gross_bytes) / call_count
            << "},\"workspace_capacity\":";
  writeWorkspaceCapacities(workspace);
  std::cout << '}';
}

void profileWarmCase(const PipelineInput& input, const char* name) {
  tokenizer::TokenizerWorkspace workspace;
  tokenizer::TokenizedInput result = tokenizer::tokenize(input.text, workspace);
  if (result.error != tokenizer::TokenizedInput::kNone) std::abort();
  result = tokenizer::TokenizedInput();
  workspace.reset();
  allocation_tracker::begin();
  result = tokenizer::tokenize(input.text, workspace);
  allocation_tracker::end();
  if (result.error != tokenizer::TokenizedInput::kNone) std::abort();
  writeWorkspaceMeasurement(name, allocation_tracker::snapshot(), workspace);
}

void profileReusableWorkspace(const PipelineInput& short_input,
                              const PipelineInput& maximum_input,
                              const PipelineInput& cjk_input,
                              const PipelineInput& all_removed_input,
                              const PipelineInput& maximum_single_token_input) {
  const PipelineInput* const cases[] = {
      &short_input, &maximum_input, &cjk_input, &all_removed_input,
      &maximum_single_token_input};
  const char* const names[] = {
      "short", "maximum_ascii", "cjk_heavy", "all_removed", "maximum_single_token"};
  const std::size_t case_count = sizeof(cases) / sizeof(cases[0]);
  std::cout << "\"cold_first_call\":{";
  for (std::size_t i = 0; i < case_count; ++i) {
    tokenizer::TokenizerWorkspace cold_workspace;
    allocation_tracker::begin();
    const tokenizer::TokenizedInput cold_result =
        tokenizer::tokenize(cases[i]->text, cold_workspace);
    allocation_tracker::end();
    if (cold_result.error != tokenizer::TokenizedInput::kNone) std::abort();
    const allocation_tracker::Stats cold_stats = allocation_tracker::snapshot();
    writeWorkspaceMeasurement(names[i], cold_stats, cold_workspace);
    if (i + 1 < case_count) std::cout << ',';
  }
  std::cout << "},";

  std::cout << "\"warm_repeated\":{";
  for (std::size_t i = 0; i < case_count; ++i) {
    profileWarmCase(*cases[i], names[i]);
    if (i + 1 < case_count) std::cout << ',';
  }
  std::cout << "},";

  tokenizer::TokenizerWorkspace workspace;
  tokenizer::TokenizedInput result = tokenizer::tokenize(short_input.text, workspace);
  result = tokenizer::TokenizedInput();
  workspace.reset();
  allocation_tracker::begin();
  bool same_size_ok = true;
  for (std::size_t i = 0; i < 20; ++i) {
    result = tokenizer::tokenize(short_input.text, workspace);
    same_size_ok = same_size_ok && result.error == tokenizer::TokenizedInput::kNone;
  }
  allocation_tracker::end();
  if (!same_size_ok) std::abort();
  const allocation_tracker::Stats same_stats = allocation_tracker::snapshot();
  writeWorkspaceMeasurement("same_size_20_calls", same_stats, workspace, 20);
  std::cout << ',';

  result = tokenizer::TokenizedInput();
  allocation_tracker::begin();
  bool alternating_ok = true;
  for (std::size_t i = 0; i < 20; ++i) {
    const std::size_t index = i % 4;
    result = tokenizer::tokenize(cases[index]->text, workspace);
    alternating_ok = alternating_ok && result.error == tokenizer::TokenizedInput::kNone;
  }
  allocation_tracker::end();
  if (!alternating_ok) std::abort();
  const allocation_tracker::Stats alternating_stats = allocation_tracker::snapshot();
  writeWorkspaceMeasurement("alternating_20_calls", alternating_stats, workspace, 20);
}

template <typename F>
void profileStage(const char* name, F operation) {
  allocation_tracker::begin();
  operation();
  allocation_tracker::end();
  std::cout << "\"" << name << "\":";
  writeStats(allocation_tracker::snapshot());
}

bool instrumentationSelfTest() {
  allocation_tracker::begin();
  {
    std::string string_value;
    string_value.reserve(1000);
    std::vector<int> vector_value(100);
    char* array_value = new char[17];
    delete[] array_value;
    int* nothrow_value = new (std::nothrow) int(5);
    delete nothrow_value;
    char* nothrow_array = new (std::nothrow) char[19];
    delete[] nothrow_array;
    if (vector_value.size() != 100 || string_value.capacity() < 1000) return false;
  }
  allocation_tracker::end();
  const allocation_tracker::Stats probe = allocation_tracker::snapshot();
  // Known string/vector/array allocations must all be observed and released.
  return probe.allocations >= 5 && probe.gross_bytes >= 1441 &&
         probe.deallocations == probe.allocations && probe.freed_bytes == probe.gross_bytes &&
         probe.current_live_bytes == 0 && probe.peak_live_bytes > 0;
}

}  // namespace

int main() {
  using namespace washer;
  if (!instrumentationSelfTest()) return 2;
  allocation_tracker::begin();
  allocation_tracker::Stats context_constructed = {};
  allocation_tracker::Stats context_released = {};
  {
    RequestContext* fresh = new RequestContext();
    context_constructed = allocation_tracker::snapshot();
    delete fresh;
    context_released = allocation_tracker::snapshot();
  }
  allocation_tracker::end();
  const PipelineInput short_input("Start the cotton cycle at 40 C and add an extra rinse.");
  const PipelineInput medium_input("Start a gentle wash at 30 degrees, without hot water.");
  const PipelineInput long_input(std::string(1000, 'x'));
  std::string maximum_text;
  maximum_text.reserve(tokenizer::kMaxInputBytes);
  for (std::size_t i = 0; i < tokenizer::kMaxInputBytes / 2; ++i) maximum_text.append("a ");
  const PipelineInput maximum_input(maximum_text);
  std::string cjk_text;
  cjk_text.reserve(tokenizer::kMaxInputBytes);
  for (std::size_t i = 0; i < tokenizer::kMaxInputBytes / 3; ++i)
    cjk_text.append("\xE6\xB4\x97", 3);
  cjk_text.push_back('a');
  const PipelineInput cjk_input(cjk_text);
  const PipelineInput all_removed_input(std::string(tokenizer::kMaxInputBytes, '\0'));
  const PipelineInput maximum_single_token_input(
      std::string(tokenizer::kMaxInputBytes, 'x'));
  std::unique_ptr<RequestContext> context(new RequestContext());

  // Warm static expressions, tokenizer table initialization, and workspaces.
  if (!process(*context, short_input) || !process(*context, medium_input) || !process(*context, short_input)) return 3;

  std::cout << "{\"method\":\"GNU ld operator-new/delete symbol wrapping; static libstdc++/libgcc\","
            << "\"request_context_construction\":{";
  std::cout << "\"live_at_creation\":";
  writeStats(context_constructed);
  std::cout << ",\"after_release\":";
  writeStats(context_released);
  std::cout << "},\"warmed_stage_samples\":{";
  profileStage("tokenizer", [&]() { context->tokenized = tokenizer::tokenize(short_input.text, context->tokenizer_workspace); });
  std::cout << ',';
  profileStage("tensor_preparation", [&]() { context->model_inputs = model_input::prepare(context->tokenized); });
  std::cout << ',';
  profileStage("decoder", [&]() { context->decoded_predictions = output_decoder::decode(short_input.fixture.tensors, short_input.fixture.head_count); });
  std::cout << ',';
  profileStage("clause_processor", [&]() { clause_rules::apply(short_input.text, context->decoded_predictions, context->clause_workspace, context->clause_result); });
  std::cout << ',';
  profileStage("candidate_resolver", [&]() { candidate_resolver::resolve(short_input.text, context->decoded_predictions, context->clause_result, context->resolver_workspace, context->resolver_result); });
  std::cout << ',';
  profileStage("execution_gate", [&]() {
    const char* unresolved[candidate_resolver::kMaxUnresolved] = {};
    for (std::size_t i = 0; i < context->resolver_result.unresolved_count; ++i)
      unresolved[i] = context->resolver_result.unresolved[i];
    execution_safety::Input gate;
    gate.text = &short_input.text;
    gate.predictions = context->resolver_result.resolved_predictions;
    gate.unresolved_constraints = context->resolver_result.unresolved_count ? unresolved : 0;
    gate.unresolved_count = context->resolver_result.unresolved_count;
    gate.temperature_rule_applied = context->clause_result.trace.temperature_rule.applied;
    context->gate_decision = execution_safety::evaluate(gate, context->gate_workspace);
  });
  std::cout << "},";
  profileStage("complete_pipeline_warmed", [&]() { if (!process(*context, short_input)) std::abort(); });

  allocation_tracker::begin();
  bool reused_ok = true;
  const PipelineInput* sequence[] = {&short_input, &medium_input, &long_input, &maximum_input};
  for (std::size_t i = 0; i < 100; ++i) reused_ok = process(*context, *sequence[i % 4]) && reused_ok;
  allocation_tracker::end();
  if (!reused_ok) return 4;
  std::cout << ",\"one_context_100_mixed_requests\":";
  writeStats(allocation_tracker::snapshot());
  std::cout << ',';
  profileStage("maximum_input_tokenizer", [&]() {
    context->tokenized = tokenizer::tokenize(maximum_input.text, context->tokenizer_workspace);
  });
  std::cout << ',';
  profileStage("cjk_input_tokenizer", [&]() {
    context->tokenized = tokenizer::tokenize(cjk_input.text, context->tokenizer_workspace);
  });
  std::cout << ',';
  profileStage("all_removed_tokenizer", [&]() {
    context->tokenized = tokenizer::tokenize(all_removed_input.text, context->tokenizer_workspace);
  });
  std::cout << ',';
  profileStage("maximum_input_complete_pipeline", [&]() {
    if (!process(*context, maximum_input)) std::abort();
  });

  // Measure independent contexts sequentially, including context objects,
  // their gate workspace reservations and one request each.
  allocation_tracker::begin();
  bool contexts_ok = true;
  {
    RequestContext* first = new RequestContext();
    contexts_ok = process(*first, short_input) && contexts_ok;
    const allocation_tracker::Stats after_first = allocation_tracker::snapshot();
    RequestContext* second = new RequestContext();
    contexts_ok = process(*second, maximum_input) && contexts_ok;
    const allocation_tracker::Stats after_second = allocation_tracker::snapshot();
    delete second;
    delete first;
    const allocation_tracker::Stats after_release = allocation_tracker::snapshot();
    allocation_tracker::end();
    if (!contexts_ok) return 5;
    std::cout << ",\"independent_contexts\":{\"one_live\":";
    writeStats(after_first);
    std::cout << ",\"two_live\":";
    writeStats(after_second);
    std::cout << ",\"after_release\":";
    writeStats(after_release);
    std::cout << '}';
  }
  std::cout << ",\"workspace_profiles\":{";
  profileReusableWorkspace(short_input, maximum_input, cjk_input, all_removed_input,
                           maximum_single_token_input);
  std::cout << "},\"fixed_sizes_bytes\":{\"request_context\":" << sizeof(RequestContext)
            << ",\"tokenized_input\":" << sizeof(tokenizer::TokenizedInput)
            << ",\"tokenizer_workspace\":" << sizeof(tokenizer::TokenizerWorkspace)
            << ",\"prepared_inputs\":" << sizeof(model_input::PreparedInputs)
            << ",\"decoder_result\":" << sizeof(output_decoder::Result)
            << ",\"clause_workspace\":" << sizeof(clause_rules::Workspace)
            << ",\"clause_result\":" << sizeof(clause_rules::Result)
            << ",\"resolver_workspace\":" << sizeof(candidate_resolver::Workspace)
            << ",\"resolver_result\":" << sizeof(candidate_resolver::Result)
            << ",\"gate_workspace\":" << sizeof(execution_safety::Workspace)
            << ",\"gate_decision\":" << sizeof(execution_safety::Decision)
            << ",\"instrumentation_header\":" << sizeof(allocation_tracker::Header) << "}"
            << ",\"max_input_bytes\":" << tokenizer::kMaxInputBytes
            << ",\"instrumentation_self_test\":\"PASS\"}\n";
  return 0;
}
