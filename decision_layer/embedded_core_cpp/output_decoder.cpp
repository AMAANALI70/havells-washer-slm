#include "output_decoder.hpp"
#include <cmath>
#include <cstring>
#include <cstdlib>

namespace washer { namespace output_decoder { namespace {
#define LABELS(n, ...) static const char* const n[] = { __VA_ARGS__ }
LABELS(intent, "CANCEL","DISABLE_OPTION","ENABLE_OPTION","PAUSE","QUERY_PROGRAM","QUERY_REMAINING_TIME","QUERY_STATUS","RESUME","SELECT_PROGRAM","SET_DRY","SET_RINSE","SET_SOAK","SET_SPIN_SPEED","SET_TEMPERATURE","SET_WASH_DURATION","SET_WATER_LEVEL","START_CYCLE","STOP");
LABELS(program_concept,"<NULL>","<UNK>","\"COTTON\"","\"DELICATE\"","\"DRAIN\"","\"DRUM_CLEAN\"","\"DRY\"","\"GENTLE\"","\"HEAVY\"","\"JEANS\"","\"MIXED\"","\"NORMAL\"","\"QUICK\"","\"RINSE\"","\"SPIN\"","\"SYNTHETIC\"","\"WOOL\"");
LABELS(program_source,"<NULL>","<UNK>","\"INFERRED\"","\"UNSPECIFIED\"","\"USER\"");
LABELS(load_type,"<NULL>","<UNK>","\"BABY_CLOTHES\"","\"COTTON\"","\"DELICATE\"","\"JEANS\"","\"MIXED\"","\"SYNTHETIC\"","\"WOOL\"");
LABELS(source4,"<NULL>","<UNK>","\"UNSPECIFIED\"","\"USER\"");
LABELS(soil_level,"<NULL>","<UNK>","\"HEAVY\"","\"LIGHT\"","\"NORMAL\"");
LABELS(source_inferred,"<NULL>","<UNK>","\"INFERRED\"","\"UNSPECIFIED\"");
LABELS(stain_type,"<NULL>","<UNK>","\"DIRT\"","\"FOOD\"","\"OIL\"","\"SWEAT\"");
LABELS(temperature,"<NULL>","<UNK>","\"COLD\"","\"WARM\"","20","30","40","60");
LABELS(temp_constraint,"<NULL>","<UNK>","\"NOT_COLD\"","\"NOT_HOT\"");
LABELS(spin_speed,"<NULL>","<UNK>","\"HIGH\"","\"LOW\"","\"MEDIUM\"","1000","1200","400","600","800");
LABELS(spin_constraint,"<NULL>","<UNK>","\"NOT_HIGH\"","\"NOT_LOW\"");
LABELS(water_level,"<NULL>","<UNK>","\"AUTO\"","\"HIGH\"","\"LOW\"","\"MEDIUM\"");
LABELS(duration11,"<NULL>","<UNK>","10","15","20","25","30","40","45","60","90");
LABELS(bool4,"<NULL>","<UNK>","false","true");
LABELS(duration7,"<NULL>","<UNK>","10","15","20","30","45");
LABELS(rinse,"<NULL>","<UNK>","1","2","3");
LABELS(dry_duration,"<NULL>","<UNK>","10","20","30","45","60");
LABELS(options,"CHILD_LOCK","DRUM_CLEAN","EXTRA_RINSE","PREWASH","SOAK","STAIN_REMOVAL","STEAM");
LABELS(constraint,"<ABSENT>","<UNK>","\"HIGH\"");
const HeadSpec specs[] = {
 {"intent",18,intent,false,false},{"program_concept",17,program_concept,false,false},{"program_source",5,program_source,false,false},{"load_type",9,load_type,false,false},{"load_type_source",4,source4,false,false},{"soil_level",5,soil_level,false,false},{"soil_level_source",4,source_inferred,false,false},{"stain_type",6,stain_type,false,false},{"stain_type_source",4,source4,false,false},{"temperature",8,temperature,false,false},{"temperature_source",4,source4,false,false},{"temperature_constraint",4,temp_constraint,false,false},{"spin_speed",10,spin_speed,false,false},{"spin_speed_source",4,source4,false,false},{"spin_speed_constraint",4,spin_constraint,false,false},{"water_level",6,water_level,false,false},{"water_level_source",4,source4,false,false},{"wash_duration",11,duration11,false,false},{"wash_duration_source",4,source4,false,false},{"soak",4,bool4,false,false},{"soak_source",4,source4,false,false},{"soak_duration",7,duration7,false,false},{"rinse_count",5,rinse,false,false},{"dry",4,bool4,false,false},{"dry_source",4,source4,false,false},{"dry_duration",7,dry_duration,false,false},
 {"disabled_options",7,options,true,false},{"options",7,options,true,false},{"constraint::cleaning_priority",3,constraint,false,true},{"constraint::fabric_care_priority",3,constraint,false,true},{"constraint::time_priority",3,constraint,false,true}
};
float sigmoid(float x) { if (x < -30.0f) x=-30.0f; if (x > 30.0f) x=30.0f; volatile float result=static_cast<float>(1.0f/(1.0f+std::exp(-x))); return result; }
float softmaxSelected(const float* x, std::size_t n, std::size_t idx) { float m=x[0]; for(std::size_t i=1;i<n;++i) if(x[i]>m)m=x[i]; float s=0; for(std::size_t i=0;i<n;++i)s+=std::exp(x[i]-m); return std::exp(x[idx]-m)/s; }
bool nullLabel(const char* s) { return std::strcmp(s,"<NULL>")==0 || std::strcmp(s,"<ABSENT>")==0; }
ScalarValue scalar(const char* label,std::size_t idx,float conf) {
 ScalarValue v={}; v.is_null=nullLabel(label); v.class_index=idx; v.confidence=conf;
 if(v.is_null){v.type=ValueType::kNull; return v;}
 const std::size_t len=std::strlen(label); const char* start=label; std::size_t n=len;
 if(len>=2 && label[0]=='"' && label[len-1]=='"'){start=label+1;n=len-2;v.type=ValueType::kString;}
 else if(std::strcmp(label,"true")==0 || std::strcmp(label,"false")==0)v.type=ValueType::kBoolean;
 else { char* end=0; std::strtod(label,&end); v.type=(end && *label && *end=='\0')?ValueType::kNumber:ValueType::kString; }
 if(n>=sizeof(v.value)) n=sizeof(v.value)-1;
 std::memcpy(v.value,start,n);
 v.value[n]='\0';
 return v;
}
} 
const HeadSpec* headSpecs(std::size_t* count) { if(count)*count=sizeof(specs)/sizeof(specs[0]); return specs; }
Result decode(const TensorView* tensors,std::size_t count) {
 Result r={}; r.error=Error::kNone;
 if(!tensors && count){r.error=Error::kNullData;return r;}
 const std::size_t n=sizeof(specs)/sizeof(specs[0]);
 if(count<n){r.error=Error::kMissingHead;return r;} if(count>n){r.error=Error::kUnexpectedHead;return r;}
 bool seen[kHeadCount]={false}; const TensorView* ordered[kHeadCount]={0};
 for(std::size_t i=0;i<count;++i){
  std::size_t j=0; while(j<n && std::strcmp(tensors[i].name?tensors[i].name:"",specs[j].name)!=0)++j;
  if(j==n){r.error=Error::kUnexpectedHead;r.error_head=tensors[i].name;return r;} if(seen[j]){r.error=Error::kDuplicateHead;r.error_head=specs[j].name;return r;} seen[j]=true; ordered[j]=&tensors[i];
 }
 std::size_t offsets[kHeadCount]; std::size_t total=0;
 for(std::size_t j=0;j<n;++j){offsets[j]=total;total+=specs[j].width;}
 if(total!=kLogitCount){r.error=Error::kWrongShape;return r;}
 for(std::size_t j=0;j<n;++j){ const TensorView& t=*ordered[j]; const HeadSpec& s=specs[j]; r.error_head=s.name;
  if(t.type!=DataType::kFloat32){r.error=Error::kWrongType;return r;} if(t.rank!=2){r.error=Error::kWrongRank;return r;} if(t.dimensions[0]!=1||t.dimensions[1]!=s.width){r.error=Error::kWrongShape;return r;} if(!t.data){r.error=Error::kNullData;return r;}
  for(std::size_t k=0;k<s.width;++k){if(!std::isfinite(t.data[k])){r.error=Error::kNonFinite;return r;} r.logits[offsets[j]+k]=t.data[k];}
 }
 for(std::size_t j=0;j<n;++j){ const HeadSpec& s=specs[j]; const float* x=r.logits+offsets[j];
  if(s.multilabel){const std::size_t dst=(std::strcmp(s.name,"options")==0)?1:0; for(std::size_t k=0;k<s.width;++k){double threshold=0.8; if(dst==1){threshold=0.35; if(k==0)threshold=.70;else if(k==1)threshold=.75;else if(k==2)threshold=.65;else if(k==3)threshold=.60;else if(k==4)threshold=.70;else if(k==5)threshold=.40;else if(k==6)threshold=.60;} r.multilabel[dst].selected[k]=static_cast<double>(sigmoid(x[k]))>=threshold;} continue; }
  std::size_t best=0; for(std::size_t k=1;k<s.width;++k)if(x[k]>x[best])best=k; ScalarValue v=scalar(s.labels[best],best,softmaxSelected(x,s.width,best));
  if(s.constraint)r.constraints[j-(n-3)]=v; else {std::size_t scalarIndex=j; r.scalar[scalarIndex]=v; if(scalarIndex==0){float m=x[0],sum=0;for(std::size_t k=1;k<s.width;++k)if(x[k]>m)m=x[k];for(std::size_t k=0;k<s.width;++k)sum+=std::exp(x[k]-m);for(std::size_t k=0;k<s.width;++k)r.intent_distribution[k]=std::exp(x[k]-m)/sum;}}
 }
 return r;
}
const char* errorName(Error e){switch(e){case Error::kNone:return "none";case Error::kMissingHead:return "missing_head";case Error::kUnexpectedHead:return "unexpected_head";case Error::kDuplicateHead:return "duplicate_head";case Error::kWrongType:return "wrong_type";case Error::kWrongRank:return "wrong_rank";case Error::kWrongShape:return "wrong_shape";case Error::kNullData:return "null_data";case Error::kNonFinite:return "non_finite";}return "unknown";}
} }
