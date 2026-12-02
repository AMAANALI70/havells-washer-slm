#include "../candidate_intent_resolver.hpp"

#include <cstring>
#include <iostream>
#include <string>

using namespace washer;

static void setString(output_decoder::ScalarValue& value,const char* text){
  value.type=output_decoder::ValueType::kString;value.is_null=false;
  std::strncpy(value.value,text,sizeof(value.value)-1);
}

int main(){
  output_decoder::Result raw={};raw.error=output_decoder::Error::kNone;
  setString(raw.scalar[0],"START_CYCLE");setString(raw.scalar[1],"COTTON");

  clause_rules::Workspace clauseWorkspace;clause_rules::Result clauseResult;
  candidate_resolver::Workspace resolverWorkspace;candidate_resolver::Result resolverResult;
  std::string clauseProgramText="Use quick cycle.";
  clauseWorkspace.setCapacities(0,clause_rules::kMaxTemperatureMentions);
  clause_rules::apply(clauseProgramText,raw,clauseWorkspace,clauseResult);
  if(clauseResult.error!=clause_rules::Error::kInsufficientWorkspace)return 5;
  clauseWorkspace.setCapacities(clause_rules::kMaxProgramMatches,clause_rules::kMaxTemperatureMentions);
  std::string programText="Start the cotton cycle.";
  clause_rules::apply(programText,raw,clauseWorkspace,clauseResult);
  resolverWorkspace.setCapacities(0,candidate_resolver::kMaxTemperatureMentions);
  candidate_resolver::resolve(programText,raw,clauseResult,resolverWorkspace,resolverResult);
  if(resolverResult.error!=candidate_resolver::Error::kInsufficientWorkspace)return 1;

  std::string temperatureText="Use 20 and 40 degrees C.";
  clause_rules::apply(temperatureText,raw,clauseWorkspace,clauseResult);
  resolverWorkspace.setCapacities(candidate_resolver::kMaxProgramMentions,1);
  candidate_resolver::resolve(temperatureText,raw,clauseResult,resolverWorkspace,resolverResult);
  if(resolverResult.error!=candidate_resolver::Error::kInsufficientWorkspace)return 2;

  resolverWorkspace.setCapacities(candidate_resolver::kMaxProgramMentions,candidate_resolver::kMaxTemperatureMentions);
  temperatureText="Set temperature to 20 C and 40 C.";
  clause_rules::apply(temperatureText,raw,clauseWorkspace,clauseResult);
  candidate_resolver::resolve(temperatureText,raw,clauseResult,resolverWorkspace,resolverResult);
  if(!resolverResult.valid()||resolverResult.trace!=&resolverWorkspace.trace||resolverResult.trace->temperature_recovery.positive_count!=2||resolverResult.unresolved_count==0)return 3;

  programText="Start a cotton wash.";
  clause_rules::apply(programText,raw,clauseWorkspace,clauseResult);
  candidate_resolver::resolve(programText,raw,clauseResult,resolverWorkspace,resolverResult);
  if(!resolverResult.valid()||resolverResult.trace!=&resolverWorkspace.trace||resolverResult.trace->temperature_recovery.positive_count!=0||resolverResult.trace->temperature_recovery.prohibition_count!=0||resolverResult.unresolved_count!=0)return 4;
  std::cout<<"capacity_errors=3 workspace_reuse=pass stale_state=none\n";
  return 0;
}
