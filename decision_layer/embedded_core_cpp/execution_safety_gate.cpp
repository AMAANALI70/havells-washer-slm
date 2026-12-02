#include "execution_safety_gate.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <regex>

namespace washer { namespace execution_safety { namespace {
using output_decoder::Result;
using output_decoder::ScalarValue;
using output_decoder::ValueType;

const std::regex& unsupportedPower(){static const std::regex r(R"(\b(?:turn\s+on|switch\s+on|power\s+on)\s+(?:the\s+)?(?:washing\s+machine|washer|appliance)\b)",std::regex::icase);return r;}
const std::regex& unsupportedTimer(){static const std::regex r(R"(\b(?:resume|start)\s+after\s+\d+\s*(?:mins?|minutes?|hours?)\b)",std::regex::icase);return r;}
const std::regex& unsupportedFeature(){static const std::regex r(R"(\b(?:turn\s+on|switch\s+on)\s+(?:the\s+)?(?:washer\s+)?light\b|\b(?:shoe\s+wash|steam\s+sanitize|allergen\s+cycle|curtain\s+cycle)\b)",std::regex::icase);return r;}
const std::regex& multistep(){static const std::regex r(R"(\b(?:and\s+then|then\s+(?:run|wash|start|select|gently|spin|drain)|after\s+(?:that|soak|washing|it)|before\s+(?:wash|starting)|wait\s+for\s+my\s+next|first\s+soak.*then|and\s+finally)\b)",std::regex::icase);return r;}
const std::regex& rpmRe(){static const std::regex r(R"(\b(-?\d+)\s*rpm\b|\bspin\s+(?:at\s+|speed\s+(?:to\s+)?)?(-?\d+)\b)",std::regex::icase);return r;}
const std::regex& tempRe(){static const std::regex r(R"(\b(-?\d+)\s*(?:°\s*C|°|C|degrees?(?:\s+celsius)?)\b)",std::regex::icase);return r;}
const std::regex& durationRe(){static const std::regex r(R"(\b\d+\s*(?:mins?|minutes?|secs?|seconds?|hours?|hrs?)\b)",std::regex::icase);return r;}
const std::regex& waterRe(){static const std::regex r(R"(\b(?:water\s+level|water|level)\s+(?:to\s+|at\s+)?(low|medium|high|auto)\b|\b(low|medium|high|auto)\s+water(?:\s+level)?\b)",std::regex::icase);return r;}
const std::regex& tempGround(){static const std::regex r(R"(\b(?:20|30|40|60)\s*(?:°\s*C|°|C|degrees?)\b|\b(?:cold|warm|hot)(?:\s+water)?\b)",std::regex::icase);return r;}
const std::regex& spinGround(){static const std::regex r(R"(\b(?:400|600|800|1000|1200)\s*(?:rpm)?\b|\b(?:low|medium|high|no)\s+spin\b)",std::regex::icase);return r;}
const std::regex& modification(){static const std::regex r(R"(\b(?:actually\s+change|change|adjust|modify|update|keep)\s+(?:the\s+)?(?:wash\s+)?(?:temp(?:erature)?|cycle\s+time|time|duration|spin\s+speed|spin|water\s+level)\b|\b(?:instead\s+of|rather\s+than|make\s+it\s+just)\b)",std::regex::icase);return r;}
const std::regex& cycleStart(){static const std::regex r(R"(\b(?:start\s+(?:the\s+)?(?:wash|cycle|washing)|run\s+(?:the\s+)?(?:wash|cycle)|begin\s+wash(?:ing)?)\b)",std::regex::icase);return r;}
const std::regex& negativeStart(){static const std::regex r(R"(\b(?:not|never|no|avoid|without|don't\s+use|do\s+not\s+use)\s+(?:a\s+)?$)",std::regex::icase);return r;}
const std::regex& correction(){static const std::regex r(R"(\b(?:wait\s+no|actually\s+(?:do|run|use)|instead\s+(?:do|run|use))\b)",std::regex::icase);return r;}
const std::regex& negatedTemp(){static const std::regex r(R"(\b(?:not|don't\s+use|never)\s+cold\b)",std::regex::icase);return r;}
// Safety policy additions (2026-12-01); mirrored from execution_adapter.py (re.ASCII semantics).
const std::regex& stopWord(){static const std::regex r(R"((?:^|[^A-Za-z0-9_-])(stop|cancel|pause|abort|halt)\b)",std::regex::icase);return r;}
const std::regex& stopNegation(){static const std::regex r(R"(\b(?:not|never|no|don't|do\s+not|without)\s+$)",std::regex::icase);return r;}
const std::regex& dryMention(){static const std::regex r(R"(\b(?:dry|dryer|drying|tumble)\b)",std::regex::icase);return r;}
const std::regex& rinseMention(){static const std::regex r(R"(\b(?:rinse|rinses|rinsing)\b)",std::regex::icase);return r;}
const std::regex& resumeCue(){static const std::regex r(R"(\b(?:resume|resuming|continue|continuing|carry\s+on|un-?pause|unpaused|go\s+on|keep\s+going|proceed|pick\s+up|get\s+going|again|restart|back\s+on)\b)",std::regex::icase);return r;}
const std::size_t kStopNegationWindow=30;

struct ProgramPattern { const char* name; const char* regex; };
const ProgramPattern programs[]={
 {"QUICK",R"(\b(?:quick\s+wash|quick\s+cycle|quickcycle)\b)"},
 {"GENTLE",R"(\b(?:gentle\s+wash|gentle\s+cycle|wash\s+gently|wash\s+(?:(?:the|these)\s+)?(?:delicate\s+)?(?:clothes|load|items)\s+gently|wash\s+(?:them|it)\s+gently)\b)"},
 {"HEAVY",R"(\b(?:heavy\s+duty|heavy\s+wash|heavy\s+cycle)\b)"},
 {"NORMAL",R"(\b(?:normal\s+wash|normal\s+cycle)\b)"},
 {"DELICATE",R"(\b(?:delicate\s+cycle|delicate\s+wash)\b)"},
 {"WOOL",R"(\b(?:wool\s+cycle|woollen\s+cycle)\b)"},
 {"COTTON",R"(\b(?:cotton\s+cycle|cotton\s+wash)\b)"},
 {"DRUM_CLEAN",R"(\b(?:drum\s+clean|tub\s+clean)\b)"},
 {"DRAIN",R"(\b(?:drain\s+water|drain\s+cycle)\b)"},
 {"DRY",R"(\b(?:dry\s+cycle|dry\s+only)\b)"},
 {"JEANS",R"(\b(?:jeans\s+wash|jeans\s+cycle|denim\s+wash|denim\s+cycle)\b)"},
 {"MIXED",R"(\b(?:mixed\s+wash|mixed\s+cycle|mixed\s+fabrics?)\b)"},
 {"RINSE",R"(\b(?:rinse\s+only|rinse\s+cycle)\b)"},
 {"SPIN",R"(\b(?:spin\s+only|spin\s+cycle)\b)"},
 {"SYNTHETIC",R"(\b(?:synthetic\s+wash|synthetic\s+cycle|synthetics?\s+cycle)\b)"}
};
// Compile the fixed program vocabulary once. Constructing these 15 regexes on
// every request was a large, avoidable source of heap churn. Matching still
// uses the host library regex engine and is addressed separately below.
const std::regex& programRegex(std::size_t index) {
  static const std::regex expressions[] = {
    std::regex(programs[0].regex,std::regex::icase), std::regex(programs[1].regex,std::regex::icase),
    std::regex(programs[2].regex,std::regex::icase), std::regex(programs[3].regex,std::regex::icase),
    std::regex(programs[4].regex,std::regex::icase), std::regex(programs[5].regex,std::regex::icase),
    std::regex(programs[6].regex,std::regex::icase), std::regex(programs[7].regex,std::regex::icase),
    std::regex(programs[8].regex,std::regex::icase), std::regex(programs[9].regex,std::regex::icase),
    std::regex(programs[10].regex,std::regex::icase), std::regex(programs[11].regex,std::regex::icase),
    std::regex(programs[12].regex,std::regex::icase), std::regex(programs[13].regex,std::regex::icase),
    std::regex(programs[14].regex,std::regex::icase)
  };
  return expressions[index];
}
const std::regex& washWord(){static const std::regex r(R"(\bwash\b)",std::regex::icase);return r;}
const std::regex& coldOr20(){static const std::regex r(R"(\b(?:cold|20\s*(?:°|c|degrees))\b)",std::regex::icase);return r;}
const std::regex& hotOr60(){static const std::regex r(R"(\b(?:hot|60\s*(?:°|c|degrees))\b)",std::regex::icase);return r;}
const std::regex& soakMention(){static const std::regex r(R"(\bsoak\b)",std::regex::icase);return r;}
const std::regex& timedSoak(){static const std::regex r(R"(\bsoak\s+(?:the\s+clothes\s+)?(?:for\s+)?(\d+)\s*(?:mins?|minutes?)\b)",std::regex::icase);return r;}

const char* scalarText(const Result& r,std::size_t i){return r.scalar[i].is_null?"":r.scalar[i].value;}
bool present(const Result& r,std::size_t i){return !r.scalar[i].is_null&&scalarText(r,i)[0]!='\0';}
bool constraintPresent(const Result& r,std::size_t i){return !r.constraints[i].is_null&&r.constraints[i].value[0]!='\0';}
bool is(const Result& r,std::size_t i,const char* v){return present(r,i)&&std::strcmp(scalarText(r,i),v)==0;}
bool hasUnknown(const Result& r,std::size_t i){return present(r,i)&&(std::strcmp(scalarText(r,i),"<UNK>")==0||std::strcmp(scalarText(r,i),"<ABSENT>")==0);}
int number(const Result& r,std::size_t i){return present(r,i)?std::atoi(scalarText(r,i)):0;}
bool allowedProgram(const char* p){for(std::size_t i=0;i<15;++i)if(std::strcmp(p,programs[i].name)==0)return true;return false;}
std::uint8_t optionBits(const Result& r,std::size_t head){std::uint8_t out=0;for(std::size_t i=0;i<7;++i)if(r.multilabel[head==27?1:0].selected[i])out|=static_cast<std::uint8_t>(1u<<i);return out;}
bool hasOption(const Result& r,std::size_t head){return optionBits(r,head)!=0;}
std::string listPrograms(const std::vector<std::string>& p,const char* sep){std::string out;for(std::size_t i=0;i<p.size();++i){if(i)out+=sep;out+=p[i];}return out;}
void addReason(Decision& d,const std::string& s){d.reasons.push_back(s);}
void setUnresolved(Decision& d,const char* const* values,std::size_t n){if(!values&&n)return;for(std::size_t i=0;i<n;++i)if(values[i])d.unresolved_constraints.push_back(values[i]);}
Decision early(Status status,Action action,const Result* r,const std::string& intent,const std::string& reason){Decision d;d.status=status;d.action=action;d.predictions=r;d.dispatched_intent=intent;d.dispatched_scalar_mask=(1u<<0);d.valid=true;d.reasons.push_back(reason);return d;}
Decision finalizeAdapter(Decision d,const Input& in,const std::string& originalIntent){
  const Result& p=*in.predictions;d.predictions=&p;d.dispatched_intent=originalIntent;d.dispatched_scalar_mask|=1u;
  if(d.suppress_all_predictions)d.suppressed_scalar_mask|=(1u<<26)-1u;
  d.option_mask=optionBits(p,27);d.disabled_option_mask=optionBits(p,26);
  if(d.option_mask)d.dispatched_scalar_mask|=1u<<27;
  if(d.disabled_option_mask)d.dispatched_scalar_mask|=1u<<26;
  if(d.status!=Status::kRejected){
    for(std::size_t f=0;f<3;++f)if(constraintPresent(p,f))d.constraint_mask|=static_cast<std::uint8_t>(1u<<f);
  }
  const std::size_t sourceFields[]={2,10,13,16,18,20};
  for(std::size_t i=0;i<sizeof(sourceFields)/sizeof(sourceFields[0]);++i){const std::size_t f=sourceFields[i];if(present(p,f)&&!(d.suppressed_scalar_mask&(1u<<f)))d.dispatched_scalar_mask|=1u<<f;}
  const std::size_t contextFields[]={3,5,7};
  for(std::size_t i=0;i<3;++i)if(present(p,contextFields[i])&&!(d.suppressed_scalar_mask&(1u<<contextFields[i]))&&d.status!=Status::kRejected)d.dispatched_scalar_mask|=1u<<contextFields[i];
  const std::size_t contextSources[]={4,6,8};for(std::size_t i=0;i<3;++i)if(present(p,contextSources[i]))d.dispatched_scalar_mask|=1u<<contextSources[i];
  // Dry/rinse slots (22 rinse_count, 23 dry, 24 dry_source, 25 dry_duration) are dispatched only
  // when grounded in the utterance; ungrounded values are kept as suppressed diagnostics.
  {
    const std::string& t=*in.text;const bool dryM=std::regex_search(t,dryMention()),rinseM=std::regex_search(t,rinseMention()),durM=std::regex_search(t,durationRe());
    const bool grounded[4]={rinseM,dryM,dryM||!is(p,24,"USER"),dryM&&durM};
    for(std::size_t f=22;f<=25;++f)if(present(p,f)){if(grounded[f-22])d.dispatched_scalar_mask|=1u<<f;else d.suppressed_scalar_mask|=1u<<f;}
  }
  if(originalIntent=="DISABLE_OPTION"&&d.status==Status::kAccepted&&d.disabled_option_mask){
    const output_decoder::HeadSpec* specs=output_decoder::headSpecs(0);std::string names;
    for(std::size_t i=0;i<7;++i)if(d.disabled_option_mask&(1u<<i)){if(!names.empty())names+=", ";names+="'";names+=specs[26].labels[i];names+="'";}
    d.reasons.clear();d.reasons.push_back("Negative option intent 'DISABLE_OPTION' for ["+names+"] accepted for controller state update; motor actuation interlocked.");
  }else if((originalIntent=="SET_DRY"||originalIntent=="SET_RINSE")&&d.status==Status::kAccepted){d.reasons.clear();d.reasons.push_back("Parameter setting intent '"+originalIntent+"' accepted for controller state update; motor actuation interlocked.");}
  if(d.can_actuate_motor&&(d.action!=Action::kExecuteCycle||d.status!=Status::kAccepted)){d.can_actuate_motor=false;d.reasons.push_back("Safety invariant: can_actuate_motor forced False on non-EXECUTE_CYCLE action.");}
  if(d.can_actuate_motor&&originalIntent!="START_CYCLE"&&originalIntent!="RESUME"){d.can_actuate_motor=false;d.reasons.push_back("Safety invariant: can_actuate_motor forced False for intent "+originalIntent+".");}
  if(d.can_actuate_motor&&!d.unresolved_constraints.empty()){d.can_actuate_motor=false;d.can_heat_water=false;d.action=Action::kRequestClarification;d.status=Status::kHeldForClarification;d.reasons.push_back("Safety invariant: motor interlocked due to unresolved constraints.");}
  if(!d.can_actuate_motor&&d.action!=Action::kExecuteCycle)d.can_heat_water=false;
  d.valid=true;return d;
}
bool dispatched(const Decision& d,std::size_t field){return (d.dispatched_scalar_mask&(1u<<field))!=0;}
const char* controlReason(const std::string& intent){
  if(intent=="STOP")return "Dedicated stop intent 'STOP' processed safely; cycle stopped with motor and heating interlocked.";
  if(intent=="PAUSE")return "Dedicated pause intent 'PAUSE' processed safely; cycle paused with motor and heating interlocked.";
  return "Dedicated cancel intent 'CANCEL' processed safely; cycle cancelled with motor and heating interlocked.";
}
// Returns the first unnegated stop/cancel/pause/abort/halt word (upper-case), or empty.
std::string explicitStopWord(const std::string& text){
  for(std::sregex_iterator it(text.begin(),text.end(),stopWord()),end;it!=end;++it){
    const std::size_t pos=static_cast<std::size_t>(it->position(1));const std::size_t start=pos>kStopNegationWindow?pos-kStopNegationWindow:0;
    if(!std::regex_search(text.begin()+start,text.begin()+pos,stopNegation())){std::string w=(*it)[1].str();for(std::size_t i=0;i<w.size();++i)w[i]=static_cast<char>(std::toupper(static_cast<unsigned char>(w[i])));return w;}
  }
  return std::string();
}
// Safety-priority pre-check evaluated before every other gate stage (see execution_adapter.py).
bool controlPrecheck(const Result& p,const std::string& intent,const std::string& cleaned,Decision& out){
  if(intent=="STOP"||intent=="PAUSE"||intent=="CANCEL"){
    Decision d;d.status=Status::kAccepted;d.action=intent=="STOP"?Action::kStopCycle:intent=="PAUSE"?Action::kPauseCycle:Action::kCancelCycle;
    d.can_actuate_motor=false;d.can_heat_water=false;d.predictions=&p;d.dispatched_intent=intent;d.dispatched_scalar_mask=1u;
    for(std::size_t i=1;i<26;++i)if(present(p,i))d.suppressed_scalar_mask|=1u<<i;
    d.reasons.push_back(controlReason(intent));if(d.suppressed_scalar_mask)d.reasons.push_back("Control-command priority: other requested settings were not applied.");
    d.valid=true;out=d;return true;
  }
  // RESUME authorizes the motor, so it must be lexically grounded (mirrors execution_adapter.py).
  if(intent=="RESUME"&&!std::regex_search(cleaned,resumeCue())){
    Decision d;d.status=Status::kHeldForClarification;d.action=Action::kRequestClarification;d.can_actuate_motor=false;d.can_heat_water=false;
    d.predictions=&p;d.dispatched_intent=intent;d.dispatched_scalar_mask=1u;d.unresolved_constraints.push_back("ungrounded_resume_intent");
    d.reasons.push_back("Intent 'RESUME' has no resume wording in the utterance; held for clarification with motor/heater interlocked.");
    d.valid=true;out=d;return true;
  }
  if(intent=="START_CYCLE"||intent=="RESUME"){
    const std::string w=explicitStopWord(cleaned);
    if(!w.empty()){
      Decision d;d.status=Status::kHeldForClarification;d.action=Action::kRequestClarification;d.can_actuate_motor=false;d.can_heat_water=false;
      d.predictions=&p;d.dispatched_intent=intent;d.dispatched_scalar_mask=1u;d.unresolved_constraints.push_back("conflicting_control_command:"+w);
      d.reasons.push_back("Intent '"+intent+"' conflicts with explicit '"+w+"' command in utterance; held for clarification with motor/heater interlocked.");
      d.valid=true;out=d;return true;
    }
  }
  return false;
}
bool negatedMention(const std::string& text,std::size_t pos){const std::size_t start=pos>45?pos-45:0;return std::regex_search(text.begin()+start,text.begin()+pos,negativeStart());}
bool contains(const std::vector<std::string>& v,const std::string& s){return std::find(v.begin(),v.end(),s)!=v.end();}
bool allDigitsValue(const Result& r,std::size_t i){return present(r,i)&&r.scalar[i].type==ValueType::kNumber;}
bool validTemperature(const Result& r){if(!present(r,9))return true;if(hasUnknown(r,9))return false;const std::string v=scalarText(r,9);return v=="COLD"||v=="WARM"||v=="HOT"||(allDigitsValue(r,9)&&(number(r,9)==20||number(r,9)==30||number(r,9)==40||number(r,9)==60));}
bool validSpin(const Result& r){if(!present(r,12))return true;if(hasUnknown(r,12))return false;const std::string v=scalarText(r,12);return v=="LOW"||v=="MEDIUM"||v=="HIGH"||(allDigitsValue(r,12)&&(number(r,12)==400||number(r,12)==600||number(r,12)==800||number(r,12)==1000||number(r,12)==1200));}
} // namespace

Decision::Decision():error(Error::kNone),status(Status::kHeldForClarification),action(Action::kRequestClarification),can_actuate_motor(false),can_heat_water(false),predictions(0),dispatched_scalar_mask(0),suppressed_scalar_mask(0),option_mask(0),disabled_option_mask(0),constraint_mask(0),suppress_all_predictions(false),suppressed_unresolved_constraints(false),has_suppressed_temperature_value(false),suppressed_temperature_value(0),has_suppressed_spin_value(false),suppressed_spin_value(0),valid(false){}
Input::Input():text(0),predictions(0),unresolved_constraints(0),unresolved_count(0),temperature_rule_applied(false),cycle_state(CycleState::kUnknown){}
Workspace::Workspace():text_capacity(kMaxInputBytes){cleaned_text.reserve(text_capacity);}
bool Workspace::setTextCapacity(std::size_t bytes){if(!bytes||bytes>kMaxInputBytes)return false;text_capacity=bytes;cleaned_text.reserve(bytes);return true;}

Decision evaluate(const Input& in,Workspace& workspace){
  Decision d;if(!in.text||!in.predictions||!in.predictions->valid()||(!in.unresolved_constraints&&in.unresolved_count)){d.error=Error::kInvalidInput;return d;}
  if(in.text->size()>workspace.text_capacity){d.error=Error::kInputTooLong;return d;}
  if(in.unresolved_count>kMaxUnresolvedConstraints){d.error=Error::kTooManyUnresolved;return d;}
  for(std::size_t i=0;i<in.unresolved_count;++i)if(in.unresolved_constraints[i]&&std::strlen(in.unresolved_constraints[i])>=kMaxUnresolvedBytes){d.error=Error::kUnresolvedTooLong;return d;}
  const Result& p=*in.predictions;const std::string& text=*in.text;const std::string intent=scalarText(p,0),program=scalarText(p,1);
  d.predictions=&p;d.dispatched_intent=intent;setUnresolved(d,in.unresolved_constraints,in.unresolved_count);
  // State validation is an optional board-context extension; Unknown retains Python semantics.
  // It runs first so a known machine state is never bypassed by the control-command fast path.
  if(in.cycle_state!=CycleState::kUnknown){
    if((intent=="START_CYCLE"||intent=="RESUME")&&in.cycle_state==CycleState::kRunning)return finalizeAdapter(early(Status::kRejected,Action::kRequestClarification,&p,intent,"cycle already running"),in,intent);
    if(intent=="RESUME"&&in.cycle_state!=CycleState::kPaused)return finalizeAdapter(early(Status::kRejected,Action::kRequestClarification,&p,intent,"resume requires paused cycle"),in,intent);
    if(intent=="PAUSE"&&in.cycle_state!=CycleState::kRunning)return finalizeAdapter(early(Status::kRejected,Action::kRequestClarification,&p,intent,"cannot pause unless running"),in,intent);
  }
  std::size_t begin=0,end=text.size();while(begin<end&&std::isspace(static_cast<unsigned char>(text[begin])))++begin;while(end>begin&&std::isspace(static_cast<unsigned char>(text[end-1])))--end;
  workspace.cleaned_text.assign(text.data()+begin,end-begin);const std::string& cleaned=workspace.cleaned_text;
  // Safety-priority control commands outrank every other check (2026-12-01).
  {Decision priority;if(controlPrecheck(p,intent,cleaned,priority))return priority;}
  // CandidateGateAdapter pre-gate: unresolved contradictions have priority.
  std::vector<std::string> contradictory;for(std::size_t i=0;i<d.unresolved_constraints.size();++i){const std::string& u=d.unresolved_constraints[i];if(u.find("contradictory")!=std::string::npos||u.find("conflicting")!=std::string::npos)contradictory.push_back(u);}
  if(!contradictory.empty()){
    d=early(Status::kHeldForClarification,Action::kRequestClarification,&p,intent,"Candidate Pre-Gate Intercept: Unresolved contradiction detected ("+listPrograms(contradictory,", ")+ "); held for user clarification with motor/heater interlocked.");
    d.suppressed_unresolved_constraints=true;setUnresolved(d,in.unresolved_constraints,in.unresolved_count);return d;
  }
  // Full vocabulary conflict detection is performed before the baseline gate.
  for(std::size_t i=0;i<15;++i){for(std::sregex_iterator it(cleaned.begin(),cleaned.end(),programRegex(i)),end;it!=end;++it){if(!negatedMention(cleaned,static_cast<std::size_t>(it->position()))&&!contains(d.detected_programs,programs[i].name)){d.detected_programs.push_back(programs[i].name);break;}}}
  if(d.detected_programs.size()>1&&!std::regex_search(cleaned,correction())){
    d.status=Status::kHeldForClarification;d.action=Action::kRequestClarification;d.valid=true;d.dispatched_scalar_mask=1u;d.unresolved_constraints.clear();d.unresolved_constraints.push_back("conflicting_programs:"+listPrograms(d.detected_programs,"/"));
    addReason(d,"Conflicting program concepts detected ("+listPrograms(d.detected_programs,", ")+") without resolution; held for user clarification.");return d;
  }
  if(std::regex_search(cleaned,unsupportedPower())){d=early(Status::kRejected,Action::kRejectUnsupported,&p,intent,"Physical power toggling ('turn on machine') is unsupported over voice SLM. Physical button required.");d.suppress_all_predictions=true;return finalizeAdapter(d,in,intent);}
  if(std::regex_search(cleaned,unsupportedTimer())){d=early(Status::kRejected,Action::kRejectUnsupported,&p,intent,"Delayed resume timers ('resume after 30 mins') are unsupported by appliance firmware scheduler.");d.suppress_all_predictions=true;return finalizeAdapter(d,in,intent);}
  if(std::regex_search(cleaned,unsupportedFeature())){d=early(Status::kRejected,Action::kRejectUnsupported,&p,intent,"Requested hardware feature or cycle is unsupported by appliance capabilities.");d.suppress_all_predictions=true;return finalizeAdapter(d,in,intent);}
  for(std::sregex_iterator it(cleaned.begin(),cleaned.end(),rpmRe()),end;it!=end;++it){const std::string s=(*it)[1].matched?(*it)[1].str():(*it)[2].str();if(!s.empty()){const int v=std::atoi(s.c_str());if(v<=0||v>1200||(v!=400&&v!=600&&v!=800&&v!=1000&&v!=1200)){d=early(Status::kRejected,Action::kRejectOutOfBounds,&p,intent,"Requested spin speed "+std::to_string(v)+" RPM is outside supported appliance range (400 - 1200 RPM). Command rejected.");d.suppressed_scalar_mask|=1u<<12;d.has_suppressed_spin_value=true;d.suppressed_spin_value=v;return finalizeAdapter(d,in,intent);}}}
  for(std::sregex_iterator it(cleaned.begin(),cleaned.end(),tempRe()),end;it!=end;++it){const int v=std::atoi((*it)[1].str().c_str());if(v<20||v>60||(v!=20&&v!=30&&v!=40&&v!=60)){d=early(Status::kRejected,Action::kRejectOutOfBounds,&p,intent,"Requested temperature "+std::to_string(v)+"°C is outside supported appliance range (20 - 60°C). Command rejected.");d.suppressed_scalar_mask|=1u<<9;d.has_suppressed_temperature_value=true;d.suppressed_temperature_value=v;return finalizeAdapter(d,in,intent);}}
  const bool soakWash=(is(p,19,"true")||intent=="SET_SOAK")&&std::regex_search(cleaned,washWord());
  if(std::regex_search(cleaned,multistep())||(soakWash&&cleaned.find("then")!=std::string::npos)){
    d.status=Status::kHeldForClarification;d.action=Action::kHoldMultistep;d.valid=true;d.dispatched_scalar_mask=(1u<<0)|(1u<<19)|(1u<<21);d.suppressed_scalar_mask=(1u<<1);addReason(d,"Multi-step command sequencing detected (e.g. 'soak then wash' or sequential timing). Firmware gate blocks single-turn motor execution; multi-step planner required.");return finalizeAdapter(d,in,intent);
  }
  bool mod=std::regex_search(cleaned,modification()),explicitStart=std::regex_search(cleaned,cycleStart());std::string effectiveIntent=intent;
  if(intent=="DISABLE_OPTION"&&hasOption(p,26))effectiveIntent="SET_PARAMETER";
  if(intent=="SET_DRY"||intent=="SET_RINSE")effectiveIntent="SET_PARAMETER";
  if(mod&&!explicitStart&&(intent=="START_CYCLE"||intent=="SELECT_PROGRAM")){effectiveIntent="SET_PARAMETER";addReason(d,"Parameter modification phrasing detected in utterance. Overriding predicted intent '"+intent+"' to 'SET_PARAMETER'; motor actuation interlocked.");}
  const std::string tc=scalarText(p,11),sc=scalarText(p,14);bool tempConflict=(tc=="NOT_COLD"&&(is(p,9,"COLD")||number(p,9)==20))||(tc=="NOT_HOT"&&(is(p,9,"HOT")||number(p,9)==60))||tc=="contradictory_settings_detected";
  bool coldMention=std::regex_search(cleaned,coldOr20());bool hotMention=std::regex_search(cleaned,hotOr60());if(coldMention&&hotMention&&!std::regex_search(cleaned,negatedTemp())){tempConflict=true;addReason(d,"Contradictory temperature values in utterance (both cold/20°C and hot/60°C requested).");}
  bool spinConflict=(sc=="NOT_HIGH"&&(is(p,12,"HIGH")||number(p,12)==1000||number(p,12)==1200))||(sc=="NOT_LOW"&&(is(p,12,"LOW")||number(p,12)==400));
  if((tc=="NOT_COLD"&&(is(p,9,"COLD")||number(p,9)==20)))addReason(d,"Contradictory temperature settings: negative constraint 'NOT_COLD' conflicts with positive cold setting.");
  else if(tc=="NOT_HOT"&&(is(p,9,"HOT")||number(p,9)==60))addReason(d,"Contradictory temperature settings: negative constraint 'NOT_HOT' conflicts with positive 60°C/hot setting.");
  else if(tc=="contradictory_settings_detected")addReason(d,"Contradictory temperature settings detected in payload constraints.");
  if(sc=="NOT_HIGH"&&(is(p,12,"HIGH")||number(p,12)==1000||number(p,12)==1200))addReason(d,"Contradictory spin settings: negative constraint 'NOT_HIGH' conflicts with positive high spin setting.");
  else if(sc=="NOT_LOW"&&(is(p,12,"LOW")||number(p,12)==400))addReason(d,"Contradictory spin settings: negative constraint 'NOT_LOW' conflicts with positive low spin setting.");
  if(tempConflict||spinConflict){d.status=Status::kHeldForClarification;d.action=Action::kRequestClarification;d.valid=true;d.dispatched_intent=effectiveIntent;d.dispatched_scalar_mask=1u;d.suppressed_scalar_mask=(1u<<9)|(1u<<12);d.unresolved_constraints.clear();d.unresolved_constraints.push_back("contradictory_settings_detected");return finalizeAdapter(d,in,intent);}
  if((tc=="NOT_COLD"||tc=="NOT_HOT")&&!present(p,9)){d.unresolved_constraints.push_back("temperature_constraint:"+tc);addReason(d,"Negative constraint '"+tc+"' specified without authorized positive temperature setting. Appliance cannot guess temperature; user clarification required.");}
  if((sc=="NOT_HIGH"||sc=="NOT_FAST")&&!present(p,12)){d.unresolved_constraints.push_back("spin_speed_constraint:"+sc);addReason(d,"Negative constraint '"+sc+"' specified without positive spin speed setting. Held for clarification.");}
  // Validate decoded schema values before anything can authorize an output.
  if(!validTemperature(p)||!validSpin(p)||(present(p,1)&&!allowedProgram(program.c_str()))){d=early(Status::kRejected,Action::kRejectUnsupported,&p,intent,"Unknown or unsupported decoded program or parameter; command rejected by default-deny gate.");d.suppress_all_predictions=true;return finalizeAdapter(d,in,intent);}
  if(present(p,17)){if(std::regex_search(cleaned,durationRe()))d.dispatched_scalar_mask|=1u<<17;else{d.suppressed_scalar_mask|=1u<<17;addReason(d,"Suppressed ungrounded wash_duration="+std::string(scalarText(p,17))+" (no duration stated in utterance).");}}
  if(present(p,18)&&!std::regex_search(cleaned,durationRe())){d.suppressed_scalar_mask|=1u<<18;if(is(p,18,"USER"))addReason(d,"Suppressed wash_duration_source='USER' (no duration stated in utterance).");}
  if(present(p,15)){if(std::regex_search(cleaned,waterRe()))d.dispatched_scalar_mask|=1u<<15;else{d.suppressed_scalar_mask|=1u<<15;addReason(d,"Suppressed ungrounded water_level='"+std::string(scalarText(p,15))+"' (no water level stated in utterance).");}}
  if(present(p,16)&&!std::regex_search(cleaned,waterRe())){d.suppressed_scalar_mask|=1u<<16;if(is(p,16,"USER"))addReason(d,"Suppressed water_level_source='USER' (no water level stated in utterance).");}
  if(present(p,9)){if(std::regex_search(cleaned,tempGround())||in.temperature_rule_applied)d.dispatched_scalar_mask|=1u<<9;else{d.suppressed_scalar_mask|=1u<<9;addReason(d,"Suppressed ungrounded temperature='"+std::string(scalarText(p,9))+"' (no temperature stated in utterance).");}}
  if(present(p,10)&&!(std::regex_search(cleaned,tempGround())||in.temperature_rule_applied))d.suppressed_scalar_mask|=1u<<10;
  if(present(p,12)){if(std::regex_search(cleaned,spinGround()))d.dispatched_scalar_mask|=1u<<12;else{d.suppressed_scalar_mask|=1u<<12;addReason(d,"Suppressed ungrounded spin_speed='"+std::string(scalarText(p,12))+"' (no spin speed stated in utterance).");}}
  if(present(p,13)&&!std::regex_search(cleaned,spinGround()))d.suppressed_scalar_mask|=1u<<13;
  if(effectiveIntent=="SET_SOAK"||is(p,19,"true")){if(std::regex_search(cleaned,soakMention())){d.dispatched_scalar_mask|=1u<<19;std::smatch m;if(std::regex_search(cleaned,m,timedSoak())){const int mins=std::atoi(m[1].str().c_str());(void)mins;d.dispatched_scalar_mask|=1u<<21;}else if(present(p,21)&&std::regex_search(cleaned,durationRe()))d.dispatched_scalar_mask|=1u<<21;}else if(present(p,19))d.suppressed_scalar_mask|=1u<<19;}
  for(std::size_t f=0;f<3;++f)if(constraintPresent(p,f))d.constraint_mask|=static_cast<std::uint8_t>(1u<<f);
  if(present(p,1)&&!(d.suppressed_scalar_mask&(1u<<1)))d.dispatched_scalar_mask|=1u<<1;
  for(std::size_t i=10;i<=21;++i)if(present(p,i)&&!(d.suppressed_scalar_mask&(1u<<i)))d.dispatched_scalar_mask|=1u<<i;
  d.dispatched_scalar_mask|=1u<<0;d.option_mask=optionBits(p,27);d.disabled_option_mask=optionBits(p,26);
  if(present(p,11))d.dispatched_scalar_mask|=1u<<11;
  if(present(p,14))d.dispatched_scalar_mask|=1u<<14;
  if(!d.unresolved_constraints.empty()){d.status=Status::kHeldForClarification;d.action=Action::kRequestClarification;addReason(d,"Command held for user clarification due to unresolved constraints.");return finalizeAdapter(d,in,intent);}
  // Only grounded, dispatched parameters can make a START specific enough to run.
  const bool underspecified=effectiveIntent=="START_CYCLE"&&!present(p,1)&&!dispatched(d,9)&&!dispatched(d,12)&&!dispatched(d,17);
  const bool emptyOption=(effectiveIntent=="ENABLE_OPTION"||effectiveIntent=="DISABLE_OPTION")&&d.option_mask==0;
  if(underspecified||emptyOption){d.status=Status::kHeldForClarification;d.action=Action::kRequestClarification;addReason(d,"Underspecified command lacking cycle program or valid parameters; motor start interlocked.");return finalizeAdapter(d,in,intent);}
  if(effectiveIntent=="DISABLE_OPTION"&&d.disabled_option_mask==0){d.status=Status::kHeldForClarification;d.action=Action::kRequestClarification;d.dispatched_intent=intent;d.unresolved_constraints.push_back("unspecified_disabled_option");addReason(d,"Disable option requested without identifying option; held for clarification.");return finalizeAdapter(d,in,intent);}
  const bool parameter=effectiveIntent=="SET_SPIN_SPEED"||effectiveIntent=="SET_TEMPERATURE"||effectiveIntent=="SET_WASH_DURATION"||effectiveIntent=="SET_SOAK"||effectiveIntent=="SET_WATER_LEVEL"||effectiveIntent=="ENABLE_OPTION"||effectiveIntent=="DISABLE_OPTION"||effectiveIntent=="SET_PARAMETER"||effectiveIntent=="SET_DRY"||effectiveIntent=="SET_RINSE";
  if(parameter){d.status=Status::kAccepted;d.action=Action::kSetParameter;addReason(d,"Parameter setting intent '"+effectiveIntent+"' accepted for controller state update; motor actuation interlocked.");d.dispatched_intent=intent;d.can_actuate_motor=false;d.can_heat_water=false;}
  else if(effectiveIntent=="SELECT_PROGRAM"){d.status=Status::kAccepted;d.action=Action::kSetParameter;addReason(d,"Program selection intent 'SELECT_PROGRAM' accepted for controller state update; motor actuation interlocked until explicit cycle start command.");d.dispatched_intent=intent;d.can_actuate_motor=false;d.can_heat_water=false;}
  else if(effectiveIntent=="START_CYCLE"||effectiveIntent=="RESUME"){d.status=Status::kAccepted;d.action=Action::kExecuteCycle;d.can_actuate_motor=true;d.can_heat_water=dispatched(d,9)&&!is(p,9,"COLD")&&number(p,9)!=20;if(present(p,1))addReason(d,"Cycle execution authorized for program '"+program+"'; motor actuation permitted.");else addReason(d,"Cycle start with custom grounded parameters; default base program applied.");d.dispatched_intent=intent;}
  else if(effectiveIntent=="STOP"||effectiveIntent=="PAUSE"||effectiveIntent=="CANCEL"){d.status=Status::kAccepted;d.can_actuate_motor=false;d.can_heat_water=false;d.dispatched_intent=intent;if(effectiveIntent=="STOP"){d.action=Action::kStopCycle;addReason(d,"Dedicated stop intent 'STOP' processed safely; cycle stopped with motor and heating interlocked.");}else if(effectiveIntent=="PAUSE"){d.action=Action::kPauseCycle;addReason(d,"Dedicated pause intent 'PAUSE' processed safely; cycle paused with motor and heating interlocked.");}else{d.action=Action::kCancelCycle;addReason(d,"Dedicated cancel intent 'CANCEL' processed safely; cycle cancelled with motor and heating interlocked.");}}
  else if(effectiveIntent=="QUERY_STATUS"||effectiveIntent=="QUERY_REMAINING_TIME"||effectiveIntent=="QUERY_PROGRAM"){d.status=Status::kAccepted;d.action=Action::kSetParameter;d.can_actuate_motor=false;d.can_heat_water=false;addReason(d,"Informational query intent '"+effectiveIntent+"' processed safely; motor actuation interlocked.");}
  else {d.status=Status::kHeldForClarification;d.action=Action::kRequestClarification;d.can_actuate_motor=false;d.can_heat_water=false;addReason(d,"Ambiguous intent '"+effectiveIntent+"' or command structure; held for clarification.");}
  return finalizeAdapter(d,in,intent);
}
Decision evaluate(const Input& in){Workspace workspace;return evaluate(in,workspace);}
const char* statusName(Status s){switch(s){case Status::kAccepted:return "ACCEPTED";case Status::kHeldForClarification:return "HELD_FOR_CLARIFICATION";case Status::kRejected:return "REJECTED";}return "REJECTED";}
const char* actionName(Action a){switch(a){case Action::kExecuteCycle:return "EXECUTE_CYCLE";case Action::kStopCycle:return "STOP_CYCLE";case Action::kPauseCycle:return "PAUSE_CYCLE";case Action::kCancelCycle:return "CANCEL_CYCLE";case Action::kSetParameter:return "SET_PARAMETER";case Action::kRequestClarification:return "REQUEST_CLARIFICATION";case Action::kHoldMultistep:return "HOLD_MULTISTEP";case Action::kRejectUnsupported:return "REJECT_UNSUPPORTED";case Action::kRejectOutOfBounds:return "REJECT_OUT_OF_BOUNDS";}return "REJECT_UNSUPPORTED";}
const char* errorName(Error e){switch(e){case Error::kNone:return "none";case Error::kInvalidInput:return "invalid_input";case Error::kInputTooLong:return "input_too_long";case Error::kTooManyUnresolved:return "too_many_unresolved";case Error::kUnresolvedTooLong:return "unresolved_too_long";}return "unknown";}
} }  // namespace washer::execution_safety
