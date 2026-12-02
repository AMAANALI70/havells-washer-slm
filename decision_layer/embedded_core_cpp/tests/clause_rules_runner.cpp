#include "../clause_aware_rule_processor.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using washer::output_decoder::Result;
using washer::output_decoder::ScalarValue;
using washer::output_decoder::ValueType;

static int hexDigit(char c){if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;if(c>='A'&&c<='F')return c-'A'+10;return -1;}
static std::string unhex(const std::string& s){std::string o;for(std::size_t i=0;i+1<s.size();i+=2){int a=hexDigit(s[i]),b=hexDigit(s[i+1]);if(a<0||b<0)return std::string();o.push_back(static_cast<char>((a<<4)|b));}return o;}
static std::vector<std::string> split(const std::string& s,char d){std::vector<std::string> v;std::size_t a=0;for(std::size_t i=0;i<=s.size();++i)if(i==s.size()||s[i]==d){v.push_back(s.substr(a,i-a));a=i+1;}return v;}
static ScalarValue parseValue(const std::string& encoded,const washer::output_decoder::HeadSpec& spec){
  ScalarValue v={};v.is_null=false;v.confidence=.5f;std::string value;
  if(encoded=="~"){v.type=ValueType::kNull;v.is_null=true;return v;}
  if(encoded.size()<2||encoded[1]!=':'){v.type=ValueType::kNull;v.is_null=true;return v;}
  if(encoded[0]=='s'){v.type=ValueType::kString;value=unhex(encoded.substr(2));}
  else if(encoded[0]=='n'){v.type=ValueType::kNumber;value=encoded.substr(2);}
  else {v.type=ValueType::kBoolean;value=encoded.substr(2)=="1"?"true":"false";}
  for(std::size_t i=0;i<spec.width;++i){std::string label=spec.labels[i];if(label.size()>1&&label[0]=='"'&&label[label.size()-1]=='"')label=label.substr(1,label.size()-2);if(label==value){v.class_index=i;break;}}
  std::strncpy(v.value,value.c_str(),sizeof(v.value)-1);return v;
}
static void jsonString(const char* s){std::cout<<'"';for(const unsigned char* p=reinterpret_cast<const unsigned char*>(s);*p;++p){switch(*p){case '"':std::cout<<"\\\"";break;case '\\':std::cout<<"\\\\";break;case '\n':std::cout<<"\\n";break;case '\r':std::cout<<"\\r";break;case '\t':std::cout<<"\\t";break;default:if(*p<0x20)std::cout<<" ";else std::cout<<static_cast<char>(*p);}}std::cout<<'"';}
static void jsonValue(const ScalarValue& v){if(v.is_null){std::cout<<"null";return;}if(v.type==ValueType::kBoolean){std::cout<<v.value;return;}if(v.type==ValueType::kNumber){std::cout<<v.value;return;}jsonString(v.value);}
static void jsonList(const washer::output_decoder::MultiLabelValue& value,const washer::output_decoder::HeadSpec& spec){std::cout<<'[';bool first=true;for(std::size_t i=0;i<spec.width;++i)if(value.selected[i]){if(!first)std::cout<<',';jsonString(spec.labels[i]);first=false;}std::cout<<']';}

int main(){
  std::size_t count=0;const washer::output_decoder::HeadSpec* specs=washer::output_decoder::headSpecs(&count);std::string line;washer::clause_rules::Workspace workspace;washer::clause_rules::Result result;
  while(std::getline(std::cin,line)){
    std::vector<std::string> f=split(line,'|');if(f.size()!=8)return 2;
    Result raw={};raw.error=washer::output_decoder::Error::kNone;
    raw.scalar[1]=parseValue(f[1],specs[1]);raw.scalar[9]=parseValue(f[2],specs[9]);raw.scalar[10]=parseValue(f[3],specs[10]);raw.scalar[11]=parseValue(f[4],specs[11]);raw.scalar[12]=parseValue(f[5],specs[12]);
    const std::string options=f[6],disabled=f[7];
    for(std::size_t i=0;i<7;++i){raw.multilabel[1].selected[i]=i<options.size()&&options[i]=='1';raw.multilabel[0].selected[i]=i<disabled.size()&&disabled[i]=='1';}
    washer::clause_rules::apply(unhex(f[0]),raw,workspace,result);
    if(!result.valid()){std::cout<<"{\"error\":";jsonString(washer::clause_rules::errorName(result.error));std::cout<<"}\n";continue;}
    const Result& a=result.adjusted_predictions;const washer::clause_rules::RuleTrace& t=result.trace;
    std::cout<<"{\"adjusted_predictions\":{\"program_concept\":";jsonValue(a.scalar[1]);std::cout<<",\"temperature\":";jsonValue(a.scalar[9]);std::cout<<",\"temperature_source\":";jsonValue(a.scalar[10]);std::cout<<",\"temperature_constraint\":";jsonValue(a.scalar[11]);std::cout<<",\"spin_speed\":";jsonValue(a.scalar[12]);std::cout<<",\"options\":";jsonList(a.multilabel[1],specs[27]);std::cout<<",\"disabled_options\":";jsonList(a.multilabel[0],specs[26]);
    std::cout<<"},\"rule_trace\":{\"matched\":"<<(t.matched?"true":"false")<<",\"applied\":"<<(t.applied?"true":"false")<<",\"program_rule\":{\"matched\":"<<(t.program_rule.matched?"true":"false")<<",\"applied\":"<<(t.program_rule.applied?"true":"false")<<",\"matched_text\":";if(t.program_rule.matched)jsonString(t.program_rule.matched_text);else std::cout<<"null";std::cout<<",\"pattern\":";if(t.program_rule.matched)jsonString(t.program_rule.pattern);else std::cout<<"null";std::cout<<",\"target_label\":";if(t.program_rule.matched)jsonString(t.program_rule.target_label);else std::cout<<"null";std::cout<<",\"effect\":";jsonString(t.program_rule.effect);std::cout<<"},\"temperature_rule\":{\"negation_detected\":"<<(t.temperature_rule.negation_detected?"true":"false")<<",\"applied\":"<<(t.temperature_rule.applied?"true":"false")<<",\"action\":";jsonString(washer::clause_rules::actionName(t.temperature_rule.action));
    if(t.temperature_rule.applied){std::cout<<",\"prohibitions\":[";for(std::size_t i=0;i<t.temperature_rule.prohibition_count;++i){if(i)std::cout<<',';jsonString(t.temperature_rule.prohibitions[i]);}std::cout<<"],\"effective_temp\":";jsonValue(t.temperature_rule.effective_temperature);std::cout<<",\"effective_constraint\":";jsonValue(t.temperature_rule.effective_constraint);}
    std::cout<<",\"reason\":";jsonString(t.temperature_rule.reason);std::cout<<"}}}\n";
  }
  return 0;
}
