#include "../candidate_intent_resolver.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using washer::output_decoder::Result;
using washer::output_decoder::ScalarValue;
using washer::output_decoder::ValueType;
using washer::candidate_resolver::Value;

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
static Value asValue(const ScalarValue& s){Value v={};v.is_null=s.is_null;v.type=s.type;if(s.is_null)return v;if(s.type==ValueType::kNumber)v.number=std::atoi(s.value);else std::strncpy(v.text,s.value,sizeof(v.text)-1);return v;}
static void jsonString(const char* s){std::cout<<'"';for(const unsigned char* p=reinterpret_cast<const unsigned char*>(s);*p;++p){switch(*p){case '"':std::cout<<"\\\"";break;case '\\':std::cout<<"\\\\";break;case '\n':std::cout<<"\\n";break;case '\r':std::cout<<"\\r";break;case '\t':std::cout<<"\\t";break;default:if(*p<0x20)std::cout<<" ";else std::cout<<static_cast<char>(*p);}}std::cout<<'"';}
static void jsonValue(const Value& v){if(v.is_null){std::cout<<"null";return;}if(v.type==ValueType::kNumber){std::cout<<v.number;return;}if(v.type==ValueType::kBoolean){std::cout<<v.text;return;}jsonString(v.text);}
static void jsonDecoderValue(const ScalarValue& s){jsonValue(asValue(s));}
static void jsonList(const washer::output_decoder::MultiLabelValue& values,const washer::output_decoder::HeadSpec& spec){std::cout<<'[';bool first=true;for(std::size_t i=0;i<spec.width;++i)if(values.selected[i]){if(!first)std::cout<<',';jsonString(spec.labels[i]);first=false;}std::cout<<']';}
static void jsonStringList(const char values[][96],std::size_t n){std::cout<<'[';for(std::size_t i=0;i<n;++i){if(i)std::cout<<',';jsonString(values[i]);}std::cout<<']';}

int main(){
  std::size_t n=0;const washer::output_decoder::HeadSpec* specs=washer::output_decoder::headSpecs(&n);std::string line;washer::candidate_resolver::Workspace workspace;washer::candidate_resolver::Result out;
  while(std::getline(std::cin,line)){
    const std::vector<std::string> f=split(line,'|');if(f.size()!=18)return 2;
    Result raw={};raw.error=washer::output_decoder::Error::kNone;raw.scalar[0]=parseValue(f[1],specs[0]);raw.scalar[1]=parseValue(f[2],specs[1]);raw.scalar[9]=parseValue(f[3],specs[9]);raw.scalar[10]=parseValue(f[4],specs[10]);raw.scalar[11]=parseValue(f[5],specs[11]);raw.scalar[12]=parseValue(f[6],specs[12]);
    Result adjusted={};adjusted.error=washer::output_decoder::Error::kNone;adjusted.scalar[0]=parseValue(f[8],specs[0]);adjusted.scalar[1]=parseValue(f[9],specs[1]);adjusted.scalar[9]=parseValue(f[10],specs[9]);adjusted.scalar[10]=parseValue(f[11],specs[10]);adjusted.scalar[11]=parseValue(f[12],specs[11]);adjusted.scalar[12]=parseValue(f[13],specs[12]);
    for(std::size_t i=0;i<7;++i){raw.multilabel[1].selected[i]=i<f[7].size()&&f[7][i]=='1';raw.multilabel[0].selected[i]=i<f[14].size()&&f[14][i]=='1';adjusted.multilabel[1].selected[i]=i<f[15].size()&&f[15][i]=='1';adjusted.multilabel[0].selected[i]=i<f[16].size()&&f[16][i]=='1';}
    washer::clause_rules::Result clause={};clause.error=washer::clause_rules::Error::kNone;clause.adjusted_predictions=adjusted;clause.trace.program_rule.matched=f[17]=="1";
    washer::candidate_resolver::resolve(unhex(f[0]),raw,clause,workspace,out);
    if(!out.valid()){std::cout<<"{\"error\":";jsonString(washer::candidate_resolver::errorName(out.error));std::cout<<"}\n";continue;}
    const Result& r=*out.resolved_predictions;const washer::candidate_resolver::CandidateTrace& t=*out.trace;const washer::candidate_resolver::TemperatureRecoveryTrace& tr=t.temperature_recovery;
    std::cout<<"{\"resolved_predictions\":{\"intent\":";jsonDecoderValue(r.scalar[0]);std::cout<<",\"program_concept\":";jsonDecoderValue(r.scalar[1]);std::cout<<",\"temperature\":";jsonDecoderValue(r.scalar[9]);std::cout<<",\"temperature_source\":";jsonDecoderValue(r.scalar[10]);std::cout<<",\"temperature_constraint\":";jsonDecoderValue(r.scalar[11]);std::cout<<",\"spin_speed\":";jsonDecoderValue(r.scalar[12]);std::cout<<",\"options\":";jsonList(r.multilabel[1],specs[27]);std::cout<<",\"disabled_options\":";jsonList(r.multilabel[0],specs[26]);std::cout<<",\"constraints\":{},\"unresolved_constraints\":";jsonStringList(out.unresolved,out.unresolved_count);
    std::cout<<"},\"candidate_trace\":{\"original_raw_intent\":";jsonValue(t.original_raw_intent);std::cout<<",\"post_rule_intent\":";jsonValue(t.post_rule_intent);std::cout<<",\"resolved_intent\":";jsonValue(t.resolved_intent);std::cout<<",\"intent_modified\":"<<(t.intent_modified?"true":"false")<<",\"reason\":";jsonString(t.reason);std::cout<<",\"has_unnegated_cycle_start\":"<<(t.has_unnegated_cycle_start?"true":"false")<<",\"cycle_start_match\":";if(t.has_cycle_start_match)jsonString(t.cycle_start_match);else std::cout<<"null";std::cout<<",\"grounded_options\":";std::cout<<'[';{bool first=true;for(std::size_t i=0;i<7;++i)if(t.grounded_options[i]){if(!first)std::cout<<',';jsonString(specs[27].labels[i]);first=false;}}std::cout<<"],\"grounded_disabled_options\":";std::cout<<'[';{bool first=true;for(std::size_t i=0;i<7;++i)if(t.grounded_disabled_options[i]){if(!first)std::cout<<',';jsonString(specs[26].labels[i]);first=false;}}std::cout<<"],\"resolved_program_concept\":";if(t.has_resolved_program)jsonString(t.resolved_program);else std::cout<<"null";std::cout<<",\"unresolved_constraints\":";jsonStringList(out.unresolved,out.unresolved_count);
    std::cout<<",\"temperature_recovery\":{\"prohibitions\":[";for(std::size_t i=0;i<tr.prohibition_count;++i){if(i)std::cout<<',';const washer::candidate_resolver::Mention& m=tr.prohibitions[i];std::cout<<"{\"val\":";jsonValue(m.value);std::cout<<",\"constraint\":";if(m.has_constraint)jsonString(m.constraint);else std::cout<<"null";std::cout<<",\"text\":";jsonString(m.text);std::cout<<",\"pos\":"<<m.position<<'}';}std::cout<<"],\"positive_candidates\":[";for(std::size_t i=0;i<tr.positive_count;++i){if(i)std::cout<<',';std::cout<<"{\"val\":";jsonValue(tr.positive_candidates[i].value);std::cout<<",\"pos\":"<<tr.positive_candidates[i].position<<'}';}std::cout<<"],\"is_contradictory\":"<<(tr.is_contradictory?"true":"false")<<",\"effective_temp\":";jsonValue(tr.effective_temperature);std::cout<<",\"effective_constraint\":";jsonValue(tr.effective_constraint);std::cout<<",\"reason\":";jsonString(tr.reason);std::cout<<"}}}\n";
  }
  return 0;
}
