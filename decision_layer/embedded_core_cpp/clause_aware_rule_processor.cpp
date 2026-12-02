#include "clause_aware_rule_processor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <tuple>

namespace washer { namespace clause_rules { namespace {

struct ProgramPattern {
  const char* label;
  const char* source;
  std::regex expression;
  ProgramPattern(const char* l, const char* s) : label(l), source(s), expression(s, std::regex_constants::icase) {}
};
const ProgramPattern kProgramPatterns[] = {
  {"DRUM_CLEAN", R"(\bdrum[\s-]*clean(?:ing)?\b)"}, {"DRUM_CLEAN", R"(\btub[\s-]*clean(?:ing)?\b)"},
  {"DRAIN", R"(\bdrain[\s-]+only\b)"}, {"DRAIN", R"(\bdrain[\s-]+cycle\b)"}, {"DRAIN", R"(\bdrain[\s-]+program\b)"}, {"DRAIN", R"(\bempty(?:ing)?\s+the\s+water\b)"},
  {"DRY", R"(\bspin[\s-]*dry\b)"}, {"DRY", R"(\bdrying\s+program\b)"}, {"DRY", R"(\bdry(?:ing)?\s+cycle\b)"}, {"DRY", R"(\bdry\s+program\b)"},
  {"QUICK", R"(\bfast\s+wash\b)"}, {"QUICK", R"(\bquick\s+wash\b)"}, {"QUICK", R"(\bexpress\s+cycle\b)"}, {"QUICK", R"(\bexpress\s+wash\b)"}, {"QUICK", R"(\bswift\s+wash\b)"}, {"QUICK", R"(\bshort\s+cycle\b)"}, {"QUICK", R"(\bquick[\s-]+cycle\b)"}, {"QUICK", R"(\bquickcycle\b)"},
  {"NORMAL", R"(\bregular\s+cycle\b)"}, {"NORMAL", R"(\bregular\s+wash\b)"}, {"NORMAL", R"(\bstandard\s+program\b)"}, {"NORMAL", R"(\bnormal\s+wash\b)"}, {"NORMAL", R"(\bdaily\s+wash\b)"},
  {"GENTLE", R"(\bgentle[\s-]+wash\b)"}, {"GENTLE", R"(\bgentle[\s-]+cycle\b)"}, {"GENTLE", R"(\bwash[\s-]+gently\b)"}, {"GENTLE", R"(\bwash\s+(?:(?:the|these)\s+)?(?:delicate\s+)?(?:clothes|load|items)\s+gently\b)"}, {"GENTLE", R"(\bwash\s+(?:them|it)\s+gently\b)"}, {"GENTLE", R"(\bgently[\s-]+wash(?:ing)?\b)"},
  {"HEAVY", R"(\bheavy[\s-]+duty[\s-]+wash\b)"}, {"HEAVY", R"(\bheavy[\s-]+duty[\s-]+cycle\b)"}, {"HEAVY", R"(\bheavy[\s-]+wash\b)"}, {"HEAVY", R"(\bheavy[\s-]+cycle\b)"}
};

const std::regex& negationRegex() { static const std::regex r(R"(\b(?:no|not|don't|do not|doesn't|does not|never|avoid|skip|without|don't use|do not use)\b)", std::regex_constants::icase); return r; }
const std::regex& ceilingRegex() { static const std::regex r(R"((?:\b(?:don't|do not|never)\s+(?:let\s+(?:the\s+)?(?:wash\s+)?temp(?:erature)?\s+)?(?:go\s+above|exceed)\b)\s+(\d+)\s*(?:°\s*C|°|C|degrees?(?:\s*celsius)?)?\b)", std::regex_constants::icase); return r; }
const std::regex& numberRegex() { static const std::regex r(R"(\b(20|30|40|60)\s*(?:°\s*C|°|C|degrees?(?:\s*celsius)?)\b)", std::regex_constants::icase); return r; }
const std::regex& coldRegex() { static const std::regex r(R"(\bcold(?:[\s-]+water)?\b)", std::regex_constants::icase); return r; }
const std::regex& hotRegex() { static const std::regex r(R"(\bhot(?:[\s-]+water)?\b)", std::regex_constants::icase); return r; }
const std::regex& warmRegex() { static const std::regex r(R"(\bwarm(?:[\s-]+water)?\b)", std::regex_constants::icase); return r; }
// A program label that is also an option (DRUM_CLEAN) directly preceded by an option verb is an
// option mention, not a program selection ("add tub clean", "turn on drum clean"). (2026-12-01)
const std::regex& optionContextRegex() { static const std::regex r(R"(\b(?:add|enable|disable|turn\s+(?:on|off)|switch\s+(?:on|off)|with|plus|and)\s+(?:the\s+|a\s+)?$)", std::regex_constants::icase); return r; }
const std::size_t kOptionContextWindow = 20;

void copyText(char* dst, std::size_t capacity, const std::string& value) {
  if (!capacity) return;
  const std::size_t n = std::min(capacity - 1, value.size());
  std::memcpy(dst, value.data(), n); dst[n] = '\0';
}
void copyText(char* dst,std::size_t capacity,const char* value,std::size_t length){if(!capacity)return;const std::size_t n=std::min(capacity-1,length);if(n)std::memcpy(dst,value,n);dst[n]='\0';}
std::string normalized(const char* label) {
  std::string s(label ? label : "");
  if (s.size() >= 2 && s[0] == '"' && s[s.size()-1] == '"') return s.substr(1, s.size()-2);
  if (s == "<NULL>" || s == "<ABSENT>") return "";
  return s;
}
std::size_t utf8SuffixStart(const std::string& text, std::size_t start, std::size_t end, std::size_t maxChars) {
  std::size_t pos=end, chars=0;
  while(pos>start && chars<maxChars){--pos; while(pos>start && (static_cast<unsigned char>(text[pos])&0xC0)==0x80)--pos; ++chars;}
  return pos;
}
std::size_t clauseStart(const std::string& text, std::size_t pos) {
  std::size_t best=0;const std::string::const_iterator begin=text.begin(),end=begin+pos;
  static const std::regex punctuation(R"([;.!?]|--)"), conjunction(R"(\b(?:but|however|instead|rather|actually|wait\s+no)\b)",std::regex_constants::icase),
    comma(R"(,\s*(?:(?:not|never|no)\b|(?:please\s+)?(?:use|set|change|make|wash|run|start|choose|select)\b))",std::regex_constants::icase),
    verb(R"(\b(?:water|wash|cycle|clean|load|clothes|c|degrees|mins|minutes)\s+(?=(?:use|set|make|start|run|choose|select)\b))",std::regex_constants::icase);
  for(std::regex_iterator<std::string::const_iterator> i(begin,end,punctuation),e;i!=e;++i)best=std::max(best,static_cast<std::size_t>(i->position()+i->length()));
  for(std::regex_iterator<std::string::const_iterator> i(begin,end,conjunction),e;i!=e;++i)best=std::max(best,static_cast<std::size_t>(i->position()));
  for(std::regex_iterator<std::string::const_iterator> i(begin,end,comma),e;i!=e;++i)best=std::max(best,static_cast<std::size_t>(i->position()+1));
  for(std::regex_iterator<std::string::const_iterator> i(begin,end,verb),e;i!=e;++i)best=std::max(best,static_cast<std::size_t>(i->position()+i->length()));
  return best;
}
bool locallyNegated(const std::string& text,std::size_t pos){const std::size_t start=utf8SuffixStart(text,clauseStart(text,pos),pos,45);return std::regex_search(text.begin()+start,text.begin()+pos,negationRegex());}
// Python is_option_context: search text[max(0, start - 20):start] (code points) for an option verb.
bool optionContext(const std::string& text,std::size_t pos){const std::size_t start=utf8SuffixStart(text,0,pos,kOptionContextWindow);return std::regex_search(text.begin()+start,text.begin()+pos,optionContextRegex());}
bool isOptionProgramLabel(const char* label){return std::strcmp(label,"DRUM_CLEAN")==0;}
bool decodeCodepoint(const std::string& text,std::size_t pos,std::size_t& length,unsigned int& value){
  if(pos>=text.size())return false;
  const unsigned char a=static_cast<unsigned char>(text[pos]);
  if(a<0x80){length=1;value=a;return true;}
  if((a&0xE0)==0xC0&&pos+1<text.size()){length=2;value=((a&0x1F)<<6)|(static_cast<unsigned char>(text[pos+1])&0x3F);return true;}
  if((a&0xF0)==0xE0&&pos+2<text.size()){length=3;value=((a&0x0F)<<12)|((static_cast<unsigned char>(text[pos+1])&0x3F)<<6)|(static_cast<unsigned char>(text[pos+2])&0x3F);return true;}
  if((a&0xF8)==0xF0&&pos+3<text.size()){length=4;value=((a&0x07)<<18)|((static_cast<unsigned char>(text[pos+1])&0x3F)<<12)|((static_cast<unsigned char>(text[pos+2])&0x3F)<<6)|(static_cast<unsigned char>(text[pos+3])&0x3F);return true;}
  length=1;value=a;return true;
}
bool unicodeWhitespace(unsigned int c){return (c>=0x09&&c<=0x0D)||(c>=0x1C&&c<=0x20)||c==0x85||c==0xA0||c==0x1680||(c>=0x2000&&c<=0x200A)||c==0x2028||c==0x2029||c==0x202F||c==0x205F||c==0x3000;}
std::string trimText(const std::string& text) {
  std::size_t a=0,b=text.size(),len=0;unsigned int cp=0;
  while(a<b&&decodeCodepoint(text,a,len,cp)&&unicodeWhitespace(cp))a+=len;
  while(b>a){std::size_t start=b-1;while(start>a&&(static_cast<unsigned char>(text[start])&0xC0)==0x80)--start;if(!decodeCodepoint(text,start,len,cp)||start+len!=b||!unicodeWhitespace(cp))break;b=start;}
  return text.substr(a,b-a);
}
output_decoder::ScalarValue makeValue(const char* value, output_decoder::ValueType type, float confidence=0.0f) {
  output_decoder::ScalarValue out={}; out.type=type; out.is_null=type==output_decoder::ValueType::kNull; out.confidence=confidence;
  copyText(out.value,sizeof(out.value),value?value:""); return out;
}
output_decoder::ScalarValue mapValue(const output_decoder::HeadSpec& spec,const std::string& target,float oldConfidence) {
  for(std::size_t i=0;i<spec.width;++i){const char* label=spec.labels[i]; if(normalized(label)==target){
    output_decoder::ValueType type=output_decoder::ValueType::kString; std::string value=target;
    if(std::strcmp(label,"<NULL>")==0||std::strcmp(label,"<ABSENT>")==0)return makeValue("",output_decoder::ValueType::kNull,oldConfidence);
    if(target=="true"||target=="false")type=output_decoder::ValueType::kBoolean;
    else {char* end=0;std::strtod(target.c_str(),&end);if(end&&*end=='\0'&&!target.empty())type=output_decoder::ValueType::kNumber;}
    output_decoder::ScalarValue out=makeValue(value.c_str(),type,oldConfidence);out.class_index=i;return out;
  }}
  return makeValue("",output_decoder::ValueType::kNull,oldConfidence);
}
std::string valueString(const output_decoder::ScalarValue& v){return v.is_null?"None":std::string(v.value);}

bool candidateLess(const ProgramCandidate& a,const ProgramCandidate& b){if(a.start!=b.start)return a.start<b.start;if(a.length!=b.length)return a.length>b.length;if(std::strcmp(a.label,b.label)!=0)return std::strcmp(a.label,b.label)<0;return std::strcmp(a.pattern,b.pattern)<0;}
bool positiveLess(const Positive& a,const Positive& b){return a.start<b.start;}
bool spanContains(const Prohibition& p,std::size_t pos){return p.start<=pos&&pos<p.end;}
bool hasTarget(const Prohibition* v,std::size_t count,const char* target){for(std::size_t i=0;i<count;++i)if(!v[i].numeric&&std::strcmp(v[i].target,target)==0)return true;return false;}
bool appendProhibition(Prohibition* list,std::size_t& count,std::size_t capacity,const Prohibition& p){if(count>=capacity)return false;list[count++]=p;return true;}

}  // namespace

Workspace::Workspace():program_capacity(kMaxProgramMatches),temperature_capacity(kMaxTemperatureMentions){}
void Workspace::setCapacities(std::size_t programs,std::size_t temperatures){program_capacity=programs;temperature_capacity=temperatures;}

void apply(const std::string& originalText,const output_decoder::Result& raw,Workspace& workspace,Result& result) {
  std::memset(&result,0,sizeof(result));result.error=Error::kNone;
  if(!raw.valid()){result.error=Error::kInvalidPredictions;return;}
  if(workspace.program_capacity>kMaxProgramMatches||workspace.temperature_capacity>kMaxTemperatureMentions){result.error=Error::kInsufficientWorkspace;return;}
  result.adjusted_predictions=raw;
  const std::string text=trimText(originalText);
  const std::size_t patternCount=sizeof(kProgramPatterns)/sizeof(kProgramPatterns[0]);
  ProgramCandidate* candidates=workspace.program_candidates; std::size_t candidateCount=0;
  for(std::size_t p=0;p<patternCount;++p){const ProgramPattern& pattern=kProgramPatterns[p];
    for(std::sregex_iterator i(text.begin(),text.end(),pattern.expression),e;i!=e;++i){
      const std::size_t start=static_cast<std::size_t>(i->position()),length=static_cast<std::size_t>(i->length());
      if(isOptionProgramLabel(pattern.label)&&optionContext(text,start))continue;
      if(locallyNegated(text,start))continue;
      if(candidateCount>=workspace.program_capacity){result.error=workspace.program_capacity<kMaxProgramMatches?Error::kInsufficientWorkspace:Error::kTooManyProgramMatches;return;}
      ProgramCandidate c={start,length,pattern.label,pattern.source}; candidates[candidateCount++]=c;
    }
  }
  std::sort(candidates,candidates+candidateCount,candidateLess);
  const bool programMatched=candidateCount>0;
  std::string targetProgram;
  if(programMatched){
    const ProgramCandidate& c=candidates[0]; targetProgram=c.label;
    std::size_t n=0; const output_decoder::HeadSpec* specs=output_decoder::headSpecs(&n);
    if(c.length>=sizeof(result.trace.program_rule.matched_text)){result.error=Error::kDiagnosticTooLong;return;}
    result.trace.program_rule.matched=true;
    copyText(result.trace.program_rule.matched_text,sizeof(result.trace.program_rule.matched_text),text.data()+c.start,c.length);
    copyText(result.trace.program_rule.pattern,sizeof(result.trace.program_rule.pattern),c.pattern);
    copyText(result.trace.program_rule.target_label,sizeof(result.trace.program_rule.target_label),targetProgram);
    const output_decoder::ScalarValue& rawProgram=raw.scalar[1];
    if(rawProgram.is_null||std::string(rawProgram.value)!=targetProgram){
      result.trace.program_rule.applied=true;
      result.adjusted_predictions.scalar[1]=mapValue(specs[1],targetProgram,rawProgram.confidence);
      char effect[kTraceTextCapacity]; std::snprintf(effect,sizeof(effect),"'%s' -> '%s'",valueString(rawProgram).c_str(),targetProgram.c_str());
      copyText(result.trace.program_rule.effect,sizeof(result.trace.program_rule.effect),effect);
    }else copyText(result.trace.program_rule.effect,sizeof(result.trace.program_rule.effect),"None");
  }else {
    copyText(result.trace.program_rule.effect,sizeof(result.trace.program_rule.effect),"None");
  }

  Prohibition* prohibitions=workspace.prohibitions; std::size_t prohibitionCount=0;
  std::smatch ceiling; bool hasCeiling=std::regex_search(text,ceiling,ceilingRegex());
  std::size_t ceilingStart=0,ceilingEnd=0;
  if(hasCeiling){ceilingStart=static_cast<std::size_t>(ceiling.position());ceilingEnd=ceilingStart+static_cast<std::size_t>(ceiling.length());Prohibition p={false,0,"CEILING_HOT","NOT_HOT",ceilingStart,ceilingEnd};if(!appendProhibition(prohibitions,prohibitionCount,workspace.temperature_capacity,p)){result.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}}

  const std::regex* keywordPatterns[]={&coldRegex(),&hotRegex(),&warmRegex()};
  const char* keywordLabels[]={"COLD","HOT","WARM"}; const char* keywordConstraints[]={"NOT_COLD","NOT_HOT",""};
  for(std::size_t k=0;k<3;++k)for(std::sregex_iterator i(text.begin(),text.end(),*keywordPatterns[k]),e;i!=e;++i){
    const std::size_t start=static_cast<std::size_t>(i->position()); if(!locallyNegated(text,start))continue;
    Prohibition p={false,0,keywordLabels[k],keywordConstraints[k],start,start+static_cast<std::size_t>(i->length())};
    if(!appendProhibition(prohibitions,prohibitionCount,workspace.temperature_capacity,p)){result.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}
  }
  for(std::sregex_iterator i(text.begin(),text.end(),numberRegex()),e;i!=e;++i){
    const std::size_t start=static_cast<std::size_t>(i->position()),end=start+static_cast<std::size_t>(i->length());
    if(hasCeiling&&ceilingStart<=start&&start<ceilingEnd)continue;
    if(!locallyNegated(text,start))continue;
    const std::string number=(*i)[1].str();Prohibition p={true,std::atoi(number.c_str()),"","",start,end};if(!appendProhibition(prohibitions,prohibitionCount,workspace.temperature_capacity,p)){result.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}
  }

  bool tempApplied=prohibitionCount>0;
  if(tempApplied){
    Positive* positives=workspace.positives; std::size_t positiveCount=0;
    for(std::sregex_iterator i(text.begin(),text.end(),numberRegex()),e;i!=e;++i){const std::size_t start=static_cast<std::size_t>(i->position());bool blocked=false;for(std::size_t j=0;j<prohibitionCount;++j)if(spanContains(prohibitions[j],start)){blocked=true;break;}if(!blocked&&!locallyNegated(text,start)){if(positiveCount>=workspace.temperature_capacity){result.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}const std::string number=(*i)[1].str();Positive p={start,true,std::atoi(number.c_str()),""};positives[positiveCount++]=p;}}
    const std::regex* positivePatterns[]={&warmRegex(),&coldRegex()}; const char* positiveLabels[]={"WARM","COLD"};
    for(std::size_t k=0;k<2;++k){if(hasTarget(prohibitions,prohibitionCount,positiveLabels[k]))continue;for(std::sregex_iterator i(text.begin(),text.end(),*positivePatterns[k]),e;i!=e;++i){const std::size_t start=static_cast<std::size_t>(i->position());if(!locallyNegated(text,start)){if(positiveCount>=workspace.temperature_capacity){result.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}Positive p={start,false,0,positiveLabels[k]};positives[positiveCount++]=p;}}}
    for(std::size_t i=1;i<positiveCount;++i){const Positive value=positives[i];std::size_t j=i;while(j>0&&positiveLess(value,positives[j-1])){positives[j]=positives[j-1];--j;}positives[j]=value;}
    output_decoder::ScalarValue effective=makeValue("",output_decoder::ValueType::kNull);
    if(positiveCount>0){char v[16];if(positives[0].numeric){std::snprintf(v,sizeof(v),"%d",positives[0].number);effective=mapValue(output_decoder::headSpecs(0)[9],v,raw.scalar[9].confidence);}else effective=mapValue(output_decoder::headSpecs(0)[9],positives[0].label,raw.scalar[9].confidence);}
    const char* primary=prohibitions[0].constraint;
    result.adjusted_predictions.scalar[9]=effective;
    const output_decoder::HeadSpec* specs=output_decoder::headSpecs(0);
    result.adjusted_predictions.scalar[10]=mapValue(specs[10],positiveCount?"USER":"UNSPECIFIED",raw.scalar[10].confidence);
    result.adjusted_predictions.scalar[11]=primary[0]=='\0'?mapValue(specs[11],"",raw.scalar[11].confidence):mapValue(specs[11],primary,raw.scalar[11].confidence);
    TemperatureTrace& trace=result.trace.temperature_rule;trace.negation_detected=true;trace.applied=true;trace.action=TemperatureAction::kApplied;trace.prohibition_count=prohibitionCount;
    for(std::size_t i=0;i<prohibitionCount;++i)copyText(trace.prohibitions[i],kTraceTextCapacity,text.data()+prohibitions[i].start,prohibitions[i].end-prohibitions[i].start);
    trace.effective_temperature=effective;trace.effective_constraint=primary[0]=='\0'?makeValue("",output_decoder::ValueType::kNull):mapValue(specs[11],primary,0.0f);
    const char* tempText=effective.is_null?"None":effective.value;const char* constraintText=primary[0]=='\0'?"None":primary;
    char reason[kTraceTextCapacity*2];std::snprintf(reason,sizeof(reason),"Prohibited %u temp mention(s); effective temp: %s, constraint: %s",static_cast<unsigned>(prohibitionCount),tempText,constraintText);copyText(trace.reason,sizeof(trace.reason),reason);
  }else {
    TemperatureTrace& trace=result.trace.temperature_rule;trace.negation_detected=false;trace.applied=false;trace.action=TemperatureAction::kNone;trace.effective_temperature=raw.scalar[9];trace.effective_constraint=raw.scalar[11];copyText(trace.reason,sizeof(trace.reason),"No temperature negation pattern detected.");
  }
  result.trace.matched=programMatched||tempApplied;
  result.trace.applied=result.trace.program_rule.applied||tempApplied;
  return;
}

const char* errorName(Error e){switch(e){case Error::kNone:return "none";case Error::kInvalidPredictions:return "invalid_predictions";case Error::kInsufficientWorkspace:return "insufficient_workspace";case Error::kDiagnosticTooLong:return "diagnostic_too_long";case Error::kTooManyProgramMatches:return "too_many_program_matches";case Error::kTooManyTemperatureMentions:return "too_many_temperature_mentions";}return "unknown";}
const char* actionName(TemperatureAction a){switch(a){case TemperatureAction::kNone:return "NONE";case TemperatureAction::kApplied:return "APPLIED";case TemperatureAction::kDisabled:return "DISABLED";}return "NONE";}
} }
