#include "candidate_intent_resolver.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>

namespace washer { namespace candidate_resolver { namespace {

struct NamedRegex { const char* name; const char* source; std::regex re; NamedRegex(const char* n,const char* s):name(n),source(s),re(s,std::regex_constants::icase){} };
// Phrase-level program keywords (program word + wash/cycle/program/programme/mode, or a train-split
// program phrase), in Python dict order. These may add programs and create conflicts. (2026-12-01)
#define WASHER_PROGRAM_NOUN "(?:wash|cycle|program|programme|mode)"
const NamedRegex kProgramKeywords[]={
 {"COTTON",R"(\bcottons?\s+)" WASHER_PROGRAM_NOUN R"(\b|\bprogram\s+for\s+cotton\b)"},
 {"DELICATE",R"(\bdelicates?\s+)" WASHER_PROGRAM_NOUN R"(\b|\bgentle\s+delicate\s+wash\b)"},
 {"GENTLE",R"(\b(?:gentle|soft|mild|careful)\s+)" WASHER_PROGRAM_NOUN R"(\b|\bwash\s+(?:[a-z0-9_]+\s+){0,3}gently\b)"},
 {"HEAVY",R"(\b(?:heavy|intensive|strong|tough)\s+)" WASHER_PROGRAM_NOUN R"(\b|\bheavy[\s-]+duty\b|\bdeep\s+clean\b)"},
 {"JEANS",R"(\b(?:jeans|denim)\s+)" WASHER_PROGRAM_NOUN R"(\b|\bcycle\s+for\s+(?:jeans|denim)\b)"},
 {"NORMAL",R"(\b(?:normal|regular|daily|standard)\s+)" WASHER_PROGRAM_NOUN R"(\b)"},
 {"QUICK",R"(\b(?:quick|fast|swift|express|short|rapid|speedy)\s+)" WASHER_PROGRAM_NOUN R"(\b|\bquickcycle\b)"},
 {"SYNTHETIC",R"(\bsynthetics?\s+)" WASHER_PROGRAM_NOUN R"(\b|\bwash\s+for\s+synthetic\b)"},
 {"WOOL",R"(\b(?:wool|woollens?|woolens?|sweaters?)\s+)" WASHER_PROGRAM_NOUN R"(\b)"},
 {"MIXED",R"(\bmixed\s+(?:)" WASHER_PROGRAM_NOUN R"(|load|clothes\s+cycle|fabrics?(?:\s+wash)?)\b)"},
 {"DRUM_CLEAN",R"(\b(?:drum|tub)[\s-]?clean\b|\bclean\s+the\s+(?:drum|tub)\b)"},
 {"DRAIN",R"(\bdrain\s+(?:)" WASHER_PROGRAM_NOUN R"(|only|water|the\s+water)\b|\bempty\s+the\s+water\b)"},
 {"DRY",R"(\bspin[\s-]+dry\b|\bdry(?:ing)?\s+(?:)" WASHER_PROGRAM_NOUN R"(|only)\b)"},
 {"RINSE",R"(\brinse\s+(?:)" WASHER_PROGRAM_NOUN R"(|only)\b|\bjust\s+rinse\b)"},
 {"SPIN",R"(\bspin\s+(?:)" WASHER_PROGRAM_NOUN R"(|only)\b|\bjust\s+spin\b)"}
};
#undef WASHER_PROGRAM_NOUN
// Looser single-word evidence: may only CONFIRM (ground) the model's predicted program and feed the
// explicit "X or Y" alternatives scan; never adds a program on its own.
const NamedRegex kProgramConfirmKeywords[]={
 {"COTTON",R"(\bcottons?\b)"},{"DELICATE",R"(\bdelicates?\b)"},{"GENTLE",R"(\bgentle\b)"},{"HEAVY",R"(\b(?:heavy(?:\s+duty)?|tough)\b)"},{"JEANS",R"(\b(?:jeans?|denim)\b)"},{"NORMAL",R"(\bnormal\b)"},{"QUICK",R"(\b(?:quick|rapid|speedy|fast)\b)"},{"SYNTHETIC",R"(\bsynthetics?\b)"},{"WOOL",R"(\bwool(?:s|lens?|ens?)?\b)"},{"MIXED",R"(\bmixed\b)"}
};
const std::size_t kProgramConfirmCount=sizeof(kProgramConfirmKeywords)/sizeof(kProgramConfirmKeywords[0]);
struct OptionRegex { const char* label; std::regex re; OptionRegex(const char* n,const char* p):label(n),re(p,std::regex_constants::icase){} };
// Keys match the model's option vocabulary; phrasings mined from the TRAIN split only (2026-12-01).
const OptionRegex kOptionKeywords[]={
 {"CHILD_LOCK",R"(\bchild[\s-]?lock\b|\block\s+the\s+controls\b)"},
 {"DRUM_CLEAN",R"(\b(?:drum|tub)[\s-]?clean(?:ing)?\b|\bclean\s+the\s+(?:drum|tub)\b)"},
 {"EXTRA_RINSE",R"(\b(?:extra|additional|more|one\s+more)\s+rinse\b)"},
 {"PREWASH",R"(\bpre[\s-]?wash\b|\bwash\s+before\s+the\s+main\s+wash\b)"},
 {"SOAK",R"(\bsoak(?:ing)?\b)"},
 {"STAIN_REMOVAL",R"(\bstain\s+(?:removal|remover|treatment|mode)\b)"},
 {"STEAM",R"(\bsteam\b)"}
};
// "wash my jeans" / "washing my delicates": a garment as the object of the wash verb selects the
// matching program when nothing else does.
const std::regex& garmentProgramRe(){static const std::regex r(R"(\bwash(?:ing)?\s+(?:(?:my|the|these|those|our|some)\s+)?(?:(jeans|denims?|delicates|woollens|woolens|wools|sweaters|synthetics)\b|(cotton|woollen|woolen|wool|synthetic|delicate|denim)\s+(?:clothes|garments|items|clothing)\b))",std::regex_constants::icase);return r;}
struct GarmentProgram { const char* garment; const char* program; };
const GarmentProgram kGarmentProgramMap[]={
 {"jeans","JEANS"},{"denim","JEANS"},{"denims","JEANS"},{"delicates","DELICATE"},{"delicate","DELICATE"},
 {"woollens","WOOL"},{"woolens","WOOL"},{"wools","WOOL"},{"sweaters","WOOL"},{"woollen","WOOL"},
 {"woolen","WOOL"},{"wool","WOOL"},{"synthetics","SYNTHETIC"},{"synthetic","SYNTHETIC"},{"cotton","COTTON"}
};
// A program that is also an option (DRUM_CLEAN) preceded by an option verb is an option mention.
const std::regex& optionContextRe(){static const std::regex r(R"(\b(?:add|enable|disable|turn\s+(?:on|off)|switch\s+(?:on|off)|with|plus|and)\s+(?:the\s+|a\s+)?$)",std::regex_constants::icase);return r;}
const std::size_t kOptionContextWindow=20;
const std::size_t kAlternativeWindow=25;
const std::regex& alternativeOrRe(){static const std::regex r(R"(\bor\b)",std::regex_constants::icase);return r;}
// Selection verb opening the utterance (after optional fillers / courtesy words).
const std::regex& leadingSelectionRe(){static const std::regex r(R"(^(?:(?:hey|ok|okay|actually|please|so|now|just|kindly)[\s,]+)*(?:select|choose|pick|switch\s+(?:the\s+)?program\s+to)\b)",std::regex_constants::icase);return r;}
const std::regex& negationRe(){static const std::regex r(R"(\b(?:no|not|don't|do not|doesn't|does not|never|avoid|avoiding|without|skip|don't use|do not use|cancel|stop)\b)",std::regex_constants::icase);return r;}
const std::regex& selfCorrectionRe(){static const std::regex r(R"(\b(?:wait\s+no|actually\s+(?:do|run|use|set|make)|instead\s+(?:do|run|use|set|make))\b)",std::regex_constants::icase);return r;}
const std::regex& pureParamRe(){static const std::regex r(R"(\b(?:set|change|adjust|modify|switch|increase|decrease|turn\s+(?:up|down))\s+(?:the\s+)?(?:wash\s+|cycle\s+)?(?:temp(?:erature)?|spin(?:\s+speed)?|water\s+level|wash\s+duration|time)\b|\b(?:adjust|modify|set)\s+(?:spin|temperature)\s+for\s+(?:this\s+)?(?:wash|cycle)\b)",std::regex_constants::icase);return r;}
const std::regex& pureSelectionRe(){static const std::regex r(R"(\b(?:select|choose|pick|switch\s+(?:the\s+)?program\s+to)\s+(?:the\s+|a\s+)?(?:[a-z-]+\s+)*(?:cycle|program|wash)\b)",std::regex_constants::icase);return r;}
const std::regex& toggleRe(){static const std::regex r(R"(^\s*(?:please\s+)?(?:enable|turn\s+on)\s+[a-z\s-]+\b)",std::regex_constants::icase);return r;}
const std::regex& startMentionRe(){static const std::regex r(R"(\b(?:start|begin|run|launch)\s+(?:the\s+|a\s+|my\s+)?(?:[a-z-]+\s+)*(?:cycle|wash|machine|load)\b)",std::regex_constants::icase);return r;}
const std::regex& cancelRe(){static const std::regex r(R"(\bcancel\b)",std::regex_constants::icase);return r;}
const std::regex& tempNumericRe(){static const std::regex r(R"(\b(20|30|40|60)\s*(?:°\s*C|°|C|degrees?(?:\s*celsius)?)\b)",std::regex_constants::icase);return r;}
const std::regex& tempConjoinedRe(){static const std::regex r(R"(\b(?:between\s+)?(20|30|40|60|90)\s*(?:and|or|/|to)\s*(20|30|40|60|90)\s*(?:°\s*C|°|C|degrees?(?:\s*celsius)?)\b)",std::regex_constants::icase);return r;}
const std::regex& coldRe(){static const std::regex r(R"(\bcold(?:[\s-]+water)?\b)",std::regex_constants::icase);return r;}
const std::regex& hotRe(){static const std::regex r(R"(\bhot(?:[\s-]+water)?\b)",std::regex_constants::icase);return r;}
const std::regex& warmRe(){static const std::regex r(R"(\bwarm(?:[\s-]+water)?\b)",std::regex_constants::icase);return r;}
const std::regex& cycleStartRegexes(std::size_t i){
  static const std::regex p[]={
    std::regex(R"(\b(?:start|begin|run|launch|do)\s+(?:the\s+|a\s+|my\s+)?(?:cycle|wash|machine|load|laundry)\b)",std::regex_constants::icase),
    std::regex(R"(\b(?:start|begin|run|launch|do)\s+(?:the\s+|a\s+)?(?:[a-z-]+\s+)*(?:wash|cycle)\b)",std::regex_constants::icase),
    std::regex(R"(\bwash\s+(?:my\s+|these\s+|the\s+)?(?:clothes|[a-z-]+\s+clothes|jeans|delicates?|laundry|items?|load|garments?)\b)",std::regex_constants::icase),
    std::regex(R"(\b(?:just\s+)?wash\s+(?:it|them)\b)",std::regex_constants::icase),
    std::regex(R"(\b(?:start\s+washing|start\s+running)\b)",std::regex_constants::icase),
    std::regex(R"(\bdo\s+(?:a\s+|the\s+)?(?:wash|cycle)\b)",std::regex_constants::icase),
    std::regex(R"(\bclean\s+(?:the\s+|my\s+)?clothes\b)",std::regex_constants::icase),
    std::regex(R"(\bwash\s+with\b)",std::regex_constants::icase)
  };
  return p[i];
}
const std::size_t kCycleStartPatternCount=8;
const std::regex& boundaryPunct(){static const std::regex r(R"([;.!?]|--)");return r;}
const std::regex& boundaryConj(){static const std::regex r(R"(\b(?:but|however|instead|rather|actually|wait\s+no)\b)",std::regex_constants::icase);return r;}
const std::regex& boundaryComma(){static const std::regex r(R"(,\s*(?:(?:not|never|no|without)\b|(?:please\s+)?(?:use|set|change|make|wash|run|start|choose|select)\b))",std::regex_constants::icase);return r;}
const std::regex& boundaryVerb(){static const std::regex r(R"(\b(?:water|wash|cycle|clean|load|clothes|c|degrees|mins|minutes)\s+(?=(?:use|set|make|start|run|choose|select)\b))",std::regex_constants::icase);return r;}

void copy(char* dst,std::size_t cap,const std::string& s){if(!cap)return;const std::size_t n=std::min(cap-1,s.size());std::memcpy(dst,s.data(),n);dst[n]='\0';}
Value nullValue(){Value v={};v.type=output_decoder::ValueType::kNull;v.is_null=true;return v;}
Value stringValue(const char* s){Value v={};v.type=output_decoder::ValueType::kString;copy(v.text,sizeof(v.text),s?s:"");return v;}
Value numberValue(int n){Value v={};v.type=output_decoder::ValueType::kNumber;v.number=n;return v;}
Value fromDecoder(const output_decoder::ScalarValue& s){if(s.is_null)return nullValue();Value v={};v.type=s.type;v.is_null=false;if(s.type==output_decoder::ValueType::kNumber)v.number=std::atoi(s.value);else copy(v.text,sizeof(v.text),s.value);return v;}
bool equalValue(const Value& a,const Value& b){if(a.is_null||b.is_null)return a.is_null==b.is_null;if(a.type!=b.type)return false;if(a.type==output_decoder::ValueType::kNumber)return a.number==b.number;if(a.type==output_decoder::ValueType::kBoolean)return std::strcmp(a.text,b.text)==0;return std::strcmp(a.text,b.text)==0;}
std::string valueToString(const Value& v){if(v.is_null)return "None";if(v.type==output_decoder::ValueType::kNumber){char b[24];std::snprintf(b,sizeof(b),"%d",v.number);return b;}return v.text;}
std::string normalizedLabel(const char* s){std::string v=s?s:"";if(v.size()>1&&v[0]=='"'&&v[v.size()-1]=='"')return v.substr(1,v.size()-2);if(v=="<NULL>"||v=="<ABSENT>")return "";return v;}
void writeToScalar(output_decoder::Result& dst,std::size_t index,const Value& v,const output_decoder::HeadSpec& spec){
  output_decoder::ScalarValue out={};out.is_null=v.is_null;out.class_index=0;out.confidence=dst.scalar[index].confidence;
  if(v.is_null){out.type=output_decoder::ValueType::kNull;}
  else {out.type=v.type;if(v.type==output_decoder::ValueType::kNumber)std::snprintf(out.value,sizeof(out.value),"%d",v.number);else copy(out.value,sizeof(out.value),v.text);
    for(std::size_t i=0;i<spec.width;++i)if(normalizedLabel(spec.labels[i])==(v.type==output_decoder::ValueType::kNumber?valueToString(v):std::string(v.text))){out.class_index=i;break;}}
  dst.scalar[index]=out;
}
std::size_t codepointIndex(const std::string& text,std::size_t bytePos){std::size_t count=0;for(std::size_t i=0;i<bytePos&&i<text.size();++i)if((static_cast<unsigned char>(text[i])&0xC0)!=0x80)++count;return count;}
std::size_t utf8Suffix(const std::string& text,std::size_t start,std::size_t end,std::size_t n){std::size_t pos=end,count=0;while(pos>start&&count<n){--pos;while(pos>start&&(static_cast<unsigned char>(text[pos])&0xC0)==0x80)--pos;++count;}return pos;}
std::size_t utf8Prefix(const std::string& text,std::size_t start,std::size_t n){std::size_t pos=start,count=0;while(pos<text.size()&&count<n){++pos;while(pos<text.size()&&(static_cast<unsigned char>(text[pos])&0xC0)==0x80)++pos;++count;}return pos;}
std::size_t findClauseStart(const std::string& text,std::size_t pos){const std::string prefix=text.substr(0,pos);std::size_t best=0;
  for(std::sregex_iterator i(prefix.begin(),prefix.end(),boundaryPunct()),e;i!=e;++i)best=std::max(best,static_cast<std::size_t>(i->position()+i->length()));
  for(std::sregex_iterator i(prefix.begin(),prefix.end(),boundaryConj()),e;i!=e;++i)best=std::max(best,static_cast<std::size_t>(i->position()));
  for(std::sregex_iterator i(prefix.begin(),prefix.end(),boundaryComma()),e;i!=e;++i)best=std::max(best,static_cast<std::size_t>(i->position()+1));
  for(std::sregex_iterator i(prefix.begin(),prefix.end(),boundaryVerb()),e;i!=e;++i)best=std::max(best,static_cast<std::size_t>(i->position()+i->length()));
  return best;}
bool locallyNegated(const std::string& text,std::size_t pos){const std::size_t start=findClauseStart(text,pos),window=utf8Suffix(text,start,pos,45);return std::regex_search(text.begin()+window,text.begin()+pos,negationRe());}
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
std::string trim(const std::string& text){std::size_t a=0,b=text.size(),len=0;unsigned int cp=0;while(a<b&&decodeCodepoint(text,a,len,cp)&&unicodeWhitespace(cp))a+=len;while(b>a){std::size_t start=b-1;while(start>a&&(static_cast<unsigned char>(text[start])&0xC0)==0x80)--start;if(!decodeCodepoint(text,start,len,cp)||start+len!=b||!unicodeWhitespace(cp))break;b=start;}return text.substr(a,b-a);}
// Python: option_context_re.search(text[max(0, start - 20):start]) over code points.
bool optionContext(const std::string& text,std::size_t pos){const std::size_t start=utf8Suffix(text,0,pos,kOptionContextWindow);return std::regex_search(text.begin()+start,text.begin()+pos,optionContextRe());}
bool isOptionProgramLabel(const char* name){return std::strcmp(name,"DRUM_CLEAN")==0;}
bool confirmMatches(std::size_t index,const std::string& text,std::size_t begin,std::size_t end){return std::regex_search(text.begin()+begin,text.begin()+end,kProgramConfirmKeywords[index].re);}
const char* garmentProgram(const std::string& garment){std::string lower(garment);for(std::size_t i=0;i<lower.size();++i)if(lower[i]>='A'&&lower[i]<='Z')lower[i]=static_cast<char>(lower[i]-'A'+'a');
  for(std::size_t i=0;i<sizeof(kGarmentProgramMap)/sizeof(kGarmentProgramMap[0]);++i)if(lower==kGarmentProgramMap[i].garment)return kGarmentProgramMap[i].program;
  return 0;}
bool isStringValue(const Value& v,const char* s){return !v.is_null&&v.type==output_decoder::ValueType::kString&&std::strcmp(v.text,s)==0;}
bool hasSelfCorrection(const std::string& text){return std::regex_search(text,selfCorrectionRe());}
bool appendUnresolved(Result& result,const std::string& value){for(std::size_t i=0;i<result.unresolved_count;++i)if(value==result.unresolved[i])return true;if(result.unresolved_count>=kMaxUnresolved)return false;copy(result.unresolved[result.unresolved_count++],sizeof(result.unresolved[0]),value);return true;}
bool containsProgram(const char* list[kMaxProgramMentions],std::size_t n,const char* value){for(std::size_t i=0;i<n;++i)if(std::strcmp(list[i],value)==0)return true;return false;}
bool appendMention(Mention* list,std::size_t& count,std::size_t capacity,const Mention& m){if(count>=capacity)return false;list[count++]=m;return true;}
Mention makeMention(const Value& value,std::size_t position,const std::string& text,const std::string& constraint){Mention m={};m.value=value;m.position=position;copy(m.text,sizeof(m.text),text);m.has_constraint=!constraint.empty();copy(m.constraint,sizeof(m.constraint),constraint);return m;}
bool mentionLess(const Mention& a,const Mention& b){return a.position<b.position;}
bool valueIn(const Value* values,std::size_t n,const Value& v){for(std::size_t i=0;i<n;++i)if(equalValue(values[i],v))return true;return false;}
bool optionGrounded(const std::string& text,const char* option){for(std::size_t i=0;i<sizeof(kOptionKeywords)/sizeof(kOptionKeywords[0]);++i)if(std::strcmp(kOptionKeywords[i].label,option)==0)return std::regex_search(text,kOptionKeywords[i].re);
  const std::string escaped=std::string("\\b")+option+"\\b";return std::regex_search(text,std::regex(escaped,std::regex_constants::icase));}
const char* gateProgramOrder[]={"QUICK","GENTLE","HEAVY","NORMAL","DELICATE","WOOL","COTTON","DRUM_CLEAN","DRAIN","DRY","JEANS","MIXED","RINSE","SPIN","SYNTHETIC"};
int gateOrder(const char* name){for(std::size_t i=0;i<sizeof(gateProgramOrder)/sizeof(gateProgramOrder[0]);++i)if(std::strcmp(gateProgramOrder[i],name)==0)return static_cast<int>(i);return 99;}

} // namespace

Workspace::Workspace():program_capacity(kMaxProgramMentions),temperature_capacity(kMaxTemperatureMentions){}
void Workspace::setCapacities(std::size_t programs,std::size_t temperatures){program_capacity=programs;temperature_capacity=temperatures;}

void resolve(const std::string& originalText,const output_decoder::Result& raw,clause_rules::Result& clause,
             Workspace& workspace,Result& out,const char* const* initialUnresolved,std::size_t initialCount){
  std::memset(&out,0,sizeof(out));out.error=Error::kNone;out.resolved_predictions=&clause.adjusted_predictions;std::memset(&workspace.trace,0,sizeof(workspace.trace));out.trace=&workspace.trace;
  if(!raw.valid()||!clause.valid()||(!initialUnresolved&&initialCount)){out.error=Error::kInvalidInput;return;}
  if(workspace.program_capacity>kMaxProgramMentions||workspace.temperature_capacity>kMaxTemperatureMentions){out.error=Error::kInsufficientWorkspace;return;}
  output_decoder::Result& predictions=*out.resolved_predictions;
  for(std::size_t i=0;i<initialCount;++i){const char* value=initialUnresolved[i]?initialUnresolved[i]:"";if(std::strlen(value)>=sizeof(out.unresolved[0])){out.error=Error::kDiagnosticTooLong;return;}if(!appendUnresolved(out,value)){out.error=Error::kTooManyUnresolved;return;}}
  const std::string text=trim(originalText);
  const output_decoder::HeadSpec* specs=output_decoder::headSpecs(0);
  const Value rawIntent=fromDecoder(raw.scalar[0]),currentIntent=fromDecoder(clause.adjusted_predictions.scalar[0]);
  Value program=fromDecoder(clause.adjusted_predictions.scalar[1]);
  Value temp=fromDecoder(clause.adjusted_predictions.scalar[9]),tempConstraint=fromDecoder(clause.adjusted_predictions.scalar[11]);
  // Ground both positive and disabled option predictions; order remains model/vocabulary order.
  for(std::size_t j=0;j<2;++j){const std::size_t dst=j==0?1:0,head=j==0?27:26;for(std::size_t k=0;k<specs[head].width;++k){const bool keep=predictions.multilabel[dst].selected[k]&&optionGrounded(text,specs[head].labels[k]);predictions.multilabel[dst].selected[k]=keep;if(j==0)workspace.trace.grounded_options[k]=keep;else workspace.trace.grounded_disabled_options[k]=keep;}}
  // A predicted program is grounded by a phrase-level keyword or by the looser confirm keyword.
  if(!program.is_null){bool grounded=false;for(std::size_t i=0;i<sizeof(kProgramKeywords)/sizeof(kProgramKeywords[0]);++i)if(normalizedLabel(kProgramKeywords[i].name)==valueToString(program)&&std::regex_search(text,kProgramKeywords[i].re)){grounded=true;break;}
    for(std::size_t i=0;!grounded&&i<kProgramConfirmCount;++i)if(normalizedLabel(kProgramConfirmKeywords[i].name)==valueToString(program)&&std::regex_search(text,kProgramConfirmKeywords[i].re))grounded=true;
    if(!grounded&&!clause.trace.program_rule.matched){program=nullValue();writeToScalar(predictions,1,program,specs[1]);}}

  // Hit positions are stored as byte position + 1 so the Python "or" left-hit position m.start()-1
  // (which is -1 for a leading "or") stays representable; only relative order is used.
  ProgramHit* hits=workspace.program_hits;std::size_t hitCount=0;
  const Error capacityError=workspace.program_capacity<kMaxProgramMentions?Error::kInsufficientWorkspace:Error::kTooManyPrograms;
  for(std::size_t p=0;p<sizeof(kProgramKeywords)/sizeof(kProgramKeywords[0]);++p)for(std::sregex_iterator i(text.begin(),text.end(),kProgramKeywords[p].re),e;i!=e;++i){const std::size_t pos=static_cast<std::size_t>(i->position());if(isOptionProgramLabel(kProgramKeywords[p].name)&&optionContext(text,pos))continue;if(locallyNegated(text,pos))continue;if(hitCount>=workspace.program_capacity){out.error=capacityError;return;}hits[hitCount++]={pos+1,kProgramKeywords[p].name};}
  // Explicit alternatives ("cotton or synthetic") are always a conflict, even when the program words are
  // not full program phrases: left[-1] before and right[0] after each "or" (25-code-point windows).
  for(std::sregex_iterator i(text.begin(),text.end(),alternativeOrRe()),e;i!=e;++i){
    const std::size_t start=static_cast<std::size_t>(i->position()),end=start+static_cast<std::size_t>(i->length());
    const std::size_t beforeBegin=utf8Suffix(text,0,start,kAlternativeWindow),afterEnd=utf8Prefix(text,end,kAlternativeWindow);
    std::size_t lastLeft=kProgramConfirmCount,firstRight=kProgramConfirmCount;bool same=true;
    for(std::size_t k=0;k<kProgramConfirmCount;++k){const bool left=confirmMatches(k,text,beforeBegin,start),right=confirmMatches(k,text,end,afterEnd);if(left)lastLeft=k;if(right&&firstRight==kProgramConfirmCount)firstRight=k;if(left!=right)same=false;}
    if(lastLeft==kProgramConfirmCount||firstRight==kProgramConfirmCount||same)continue;
    if(hitCount+2>workspace.program_capacity){out.error=capacityError;return;}
    hits[hitCount++]={start,kProgramConfirmKeywords[lastLeft].name};hits[hitCount++]={end+1,kProgramConfirmKeywords[firstRight].name};
  }
  // Garment object ("wash my jeans") fills the program only when nothing else names one.
  if(hitCount==0&&predictions.scalar[1].is_null){
    for(std::sregex_iterator i(text.begin(),text.end(),garmentProgramRe()),e;i!=e;++i){const std::size_t pos=static_cast<std::size_t>(i->position());if(locallyNegated(text,pos))continue;
      const char* name=garmentProgram((*i)[1].matched?(*i)[1].str():(*i)[2].str());if(!name)continue;if(hitCount>=workspace.program_capacity){out.error=capacityError;return;}hits[hitCount++]={pos+1,name};break;}
  }
  for(std::size_t i=1;i<hitCount;++i){const ProgramHit value=hits[i];std::size_t j=i;while(j>0&&value.pos<hits[j-1].pos){hits[j]=hits[j-1];--j;}hits[j]=value;}
  const char** unique=workspace.unique_programs;std::size_t uniqueCount=0;for(std::size_t i=0;i<hitCount;++i)if(!containsProgram(unique,uniqueCount,hits[i].name))unique[uniqueCount++]=hits[i].name;
  const bool correction=hasSelfCorrection(text);
  if(uniqueCount>1&&!correction){
    std::sort(unique,unique+uniqueCount,[](const char*a,const char*b){return gateOrder(a)<gateOrder(b);});
    writeToScalar(predictions,1,nullValue(),specs[1]);char conflict[96];std::size_t n=static_cast<std::size_t>(std::snprintf(conflict,sizeof(conflict),"conflicting_programs:"));
    for(std::size_t i=0;i<uniqueCount;++i){const std::size_t l=std::strlen(unique[i]),needed=l+(i?1:0);if(needed>=sizeof(conflict)-n){out.error=Error::kDiagnosticTooLong;return;}if(i)conflict[n++]='/';std::memcpy(conflict+n,unique[i],l);n+=l;conflict[n]='\0';}
    if(!appendUnresolved(out,conflict)){out.error=Error::kTooManyUnresolved;return;}
  }else if(uniqueCount>1&&correction){program=stringValue(unique[uniqueCount-1]);writeToScalar(predictions,1,program,specs[1]);}
  else if(uniqueCount==1&&predictions.scalar[1].is_null){program=stringValue(unique[0]);writeToScalar(predictions,1,program,specs[1]);}

  // Temperature recovery: conjoined values first, then ordinary numeric, then qualitative.
  Mention* prohibitions=workspace.trace.temperature_recovery.prohibitions;Mention* positives=workspace.trace.temperature_recovery.positive_candidates;std::size_t prohibitionCount=0,positiveCount=0;
  Span* conjoined=workspace.conjoined_spans;std::size_t conjoinedCount=0;const bool correctionAll=correction;
  for(std::sregex_iterator i(text.begin(),text.end(),tempConjoinedRe()),e;i!=e;++i){if(conjoinedCount>=workspace.temperature_capacity){out.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}
    const std::size_t start=static_cast<std::size_t>(i->position()),end=start+static_cast<std::size_t>(i->length());conjoined[conjoinedCount++]={start,end};const int v1=std::atoi((*i)[1].str().c_str()),v2=std::atoi((*i)[2].str().c_str());
    if(locallyNegated(text,start)){const int vals[]={v1,v2};for(int val:vals){const char* c=val==60?"NOT_HOT":(val==20?"NOT_COLD":"");Mention m=makeMention(numberValue(val),codepointIndex(text,start),i->str(),c);if(!appendMention(prohibitions,prohibitionCount,workspace.temperature_capacity,m)){out.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}}}
    else {Mention a=makeMention(numberValue(v1),codepointIndex(text,static_cast<std::size_t>(i->position(1))),"","");Mention b=makeMention(numberValue(v2),codepointIndex(text,static_cast<std::size_t>(i->position(2))),"","");if(!appendMention(positives,positiveCount,workspace.temperature_capacity,a)||!appendMention(positives,positiveCount,workspace.temperature_capacity,b)){out.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}}
  }
  for(std::sregex_iterator i(text.begin(),text.end(),tempNumericRe()),e;i!=e;++i){const std::size_t pos=static_cast<std::size_t>(i->position());bool inConjoined=false;for(std::size_t j=0;j<conjoinedCount;++j)if(conjoined[j].start<=pos&&pos<conjoined[j].end){inConjoined=true;break;}if(inConjoined)continue;const int val=std::atoi((*i)[1].str().c_str());
    if(locallyNegated(text,pos)){const char* c=val==60?"NOT_HOT":(val==20?"NOT_COLD":"");Mention m=makeMention(numberValue(val),codepointIndex(text,pos),i->str(),c);if(!appendMention(prohibitions,prohibitionCount,workspace.temperature_capacity,m)){out.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}}
    else {Mention m=makeMention(numberValue(val),codepointIndex(text,pos),"","");if(!appendMention(positives,positiveCount,workspace.temperature_capacity,m)){out.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}}
  }
  const std::regex* qualRe[]={&coldRe(),&hotRe(),&warmRe()};const char* qualName[]={"COLD","HOT","WARM"};const char* qualConstraint[]={"NOT_COLD","NOT_HOT",""};
  for(std::size_t q=0;q<3;++q)for(std::sregex_iterator i(text.begin(),text.end(),*qualRe[q]),e;i!=e;++i){const std::size_t pos=static_cast<std::size_t>(i->position());const Value v=stringValue(qualName[q]);if(locallyNegated(text,pos)){Mention m=makeMention(v,codepointIndex(text,pos),i->str(),qualConstraint[q]);if(!appendMention(prohibitions,prohibitionCount,workspace.temperature_capacity,m)){out.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}}
    else {Mention m=makeMention(v,codepointIndex(text,pos),"","");if(!appendMention(positives,positiveCount,workspace.temperature_capacity,m)){out.error=workspace.temperature_capacity<kMaxTemperatureMentions?Error::kInsufficientWorkspace:Error::kTooManyTemperatureMentions;return;}}}
  std::stable_sort(positives,positives+positiveCount,mentionLess);
  Value* distinct=workspace.distinct_temperatures;std::size_t distinctCount=0;for(std::size_t i=0;i<positiveCount;++i)if(!valueIn(distinct,distinctCount,positives[i].value))distinct[distinctCount++]=positives[i].value;
  bool coldPos=false,hotPos=false;std::size_t numericCount=0;for(std::size_t i=0;i<distinctCount;++i){const Value& v=distinct[i];if(v.type==output_decoder::ValueType::kNumber){++numericCount;if(v.number==20)coldPos=true;if(v.number==60)hotPos=true;}else if(!v.is_null&&v.type==output_decoder::ValueType::kString){if(std::strcmp(v.text,"COLD")==0)coldPos=true;if(std::strcmp(v.text,"HOT")==0)hotPos=true;}}
  const bool contradictory=(coldPos&&hotPos)||numericCount>1;Value effectiveTemp=temp,effectiveConstraint=tempConstraint;std::string recoveryReason="No temperature recovery applied.";std::size_t tempUnresolvedBefore=out.unresolved_count;
  if(contradictory&&!correctionAll){effectiveTemp=nullValue();effectiveConstraint=stringValue("contradictory_settings_detected");char message[96];std::size_t at=static_cast<std::size_t>(std::snprintf(message,sizeof(message),"contradictory_temperatures:"));for(std::size_t i=0;i<positiveCount;++i){const std::string val=valueToString(positives[i].value);const std::size_t needed=val.size()+(i?1:0);if(needed>=sizeof(message)-at){out.error=Error::kDiagnosticTooLong;return;}if(i)message[at++]='/';std::memcpy(message+at,val.data(),val.size());at+=val.size();message[at]='\0';}if(!appendUnresolved(out,message)){out.error=Error::kTooManyUnresolved;return;}recoveryReason="Contradictory affirmative temperatures detected in utterance without self-correction.";}
  else if(positiveCount){const Value selected=correctionAll?positives[positiveCount-1].value:positives[0].value;effectiveTemp=selected;if(prohibitionCount&&prohibitions[0].has_constraint)effectiveConstraint=stringValue(prohibitions[0].constraint);recoveryReason="Recovered affirmative temperature "+valueToString(effectiveTemp)+" from utterance.";}
  else if(prohibitionCount){effectiveTemp=nullValue();effectiveConstraint=prohibitions[0].has_constraint?stringValue(prohibitions[0].constraint):nullValue();if(!effectiveConstraint.is_null&&!appendUnresolved(out,"temperature_constraint:"+valueToString(effectiveConstraint))){out.error=Error::kTooManyUnresolved;return;}recoveryReason="Prohibited temperature "+valueToString(prohibitions[0].value)+"; set constraint "+valueToString(effectiveConstraint)+" with no positive temp.";}
  writeToScalar(predictions,9,effectiveTemp,specs[9]);writeToScalar(predictions,11,effectiveConstraint,specs[11]);if(!effectiveTemp.is_null)writeToScalar(predictions,10,stringValue("USER"),specs[10]);
  CandidateTrace& trace=workspace.trace;trace.original_raw_intent=rawIntent;trace.post_rule_intent=currentIntent;trace.resolved_intent=fromDecoder(predictions.scalar[0]);trace.intent_modified=!equalValue(trace.resolved_intent,currentIntent);
  trace.temperature_recovery.prohibition_count=prohibitionCount;trace.temperature_recovery.positive_count=positiveCount;trace.temperature_recovery.is_contradictory=contradictory;trace.temperature_recovery.effective_temperature=effectiveTemp;trace.temperature_recovery.effective_constraint=effectiveConstraint;copy(trace.temperature_recovery.reason,sizeof(trace.temperature_recovery.reason),recoveryReason);
  for(std::size_t i=0;i<prohibitionCount;++i)trace.temperature_recovery.prohibitions[i]=prohibitions[i];
  for(std::size_t i=0;i<positiveCount;++i)trace.temperature_recovery.positive_candidates[i]=positives[i];

  bool hasStart=false;std::string startMatch;for(std::size_t p=0;p<kCycleStartPatternCount&&!hasStart;++p)for(std::sregex_iterator i(text.begin(),text.end(),cycleStartRegexes(p)),e;i!=e;++i){const std::size_t pos=static_cast<std::size_t>(i->position());if(!locallyNegated(text,pos)){hasStart=true;startMatch=i->str();break;}}
  trace.has_unnegated_cycle_start=hasStart;trace.has_cycle_start_match=hasStart;if(hasStart){if(startMatch.size()>=sizeof(trace.cycle_start_match)){out.error=Error::kDiagnosticTooLong;return;}copy(trace.cycle_start_match,sizeof(trace.cycle_start_match),startMatch);}
  const bool pureParam=std::regex_search(text,pureParamRe()),pureSelection=std::regex_search(text,pureSelectionRe());
  bool negatedStart=false;std::smatch startMention;if(std::regex_search(text,startMention,startMentionRe()))negatedStart=locallyNegated(text,static_cast<std::size_t>(startMention.position()));
  Value intent=currentIntent;std::string intentReason="Preserved original model intent.";
  if(negatedStart){if(std::regex_search(text,cancelRe())||(!currentIntent.is_null&&currentIntent.type==output_decoder::ValueType::kString&&std::strcmp(currentIntent.text,"CANCEL")==0)){intent=stringValue("CANCEL");intentReason="Explicit cancellation detected in negated start context. Resolved to CANCEL (motor interlocked).";}else{intent=stringValue("STOP");intentReason="Negated cycle-start instruction detected. Resolved to STOP (motor interlocked).";}}
  else if(pureParam&&!hasStart){intentReason="Protected pure parameter modification request; preserved parameter intent.";if(!currentIntent.is_null&&currentIntent.type==output_decoder::ValueType::kString&&std::strcmp(currentIntent.text,"START_CYCLE")==0){static const std::regex tempWord(R"(\btemp\b)",std::regex_constants::icase),spinWord(R"(\bspin\b)",std::regex_constants::icase);if(std::regex_search(text,tempWord))intent=stringValue("SET_TEMPERATURE");else if(std::regex_search(text,spinWord))intent=stringValue("SET_SPIN_SPEED");}}
  // Rule B (2026-12-01): a selection opening the utterance is always protected; otherwise a model
  // START_CYCLE is trusted over a later selection phrase.
  else if(pureSelection&&!hasStart&&(!isStringValue(currentIntent,"START_CYCLE")||std::regex_search(text,leadingSelectionRe()))){intent=stringValue("SELECT_PROGRAM");intentReason="Protected program selection request; preserved SELECT_PROGRAM.";}
  else if(std::regex_search(text,toggleRe())&&!hasStart){intent=stringValue("ENABLE_OPTION");intentReason="Option enable request without cycle-start imperative. Preserved ENABLE_OPTION.";}
  else if(hasStart){intent=stringValue("START_CYCLE");intentReason="Explicit unnegated cycle-start imperative detected ('"+startMatch+"'). Escalated intent to START_CYCLE.";}
  writeToScalar(predictions,0,intent,specs[0]);trace.resolved_intent=intent;trace.intent_modified=!equalValue(intent,currentIntent);copy(trace.reason,sizeof(trace.reason),intentReason);
  trace.unresolved_count=out.unresolved_count;
  if(!predictions.scalar[1].is_null){trace.has_resolved_program=true;copy(trace.resolved_program,sizeof(trace.resolved_program),predictions.scalar[1].value);}
  (void)tempUnresolvedBefore;
  return;
}

const char* errorName(Error e){switch(e){case Error::kNone:return "none";case Error::kInvalidInput:return "invalid_input";case Error::kInsufficientWorkspace:return "insufficient_workspace";case Error::kDiagnosticTooLong:return "diagnostic_too_long";case Error::kTooManyPrograms:return "too_many_programs";case Error::kTooManyTemperatureMentions:return "too_many_temperature_mentions";case Error::kTooManyUnresolved:return "too_many_unresolved";}return "unknown";}
} }
