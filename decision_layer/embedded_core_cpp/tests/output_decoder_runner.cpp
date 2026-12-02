#include "../output_decoder.hpp"
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  using namespace washer::output_decoder;
  std::size_t count=0; const HeadSpec* specs=headSpecs(&count);
  std::vector<std::vector<float> > storage(count);
  TensorView views[kHeadCount+1];
  for(std::size_t i=0;i<count;++i){
    std::size_t width=specs[i].width;
    storage[i].resize(width);
    for(std::size_t j=0;j<width;++j) if(!(std::cin>>storage[i][j])) return 3;
    views[i].name=specs[i].name; views[i].type=DataType::kFloat32; views[i].rank=2;
    views[i].dimensions[0]=1; views[i].dimensions[1]=width; views[i].data=storage[i].data();
  }
  if(argc>1 && std::string(argv[1])=="wrong_width") views[0].dimensions[1]++;
  if(argc>1 && std::string(argv[1])=="wrong_type") views[0].type=DataType::kOther;
  if(argc>1 && std::string(argv[1])=="wrong_rank") views[0].rank=1;
  if(argc>1 && std::string(argv[1])=="duplicate") views[1].name=views[0].name;
  if(argc>1 && std::string(argv[1])=="nonfinite") storage[0][0]=std::numeric_limits<float>::quiet_NaN();
  std::size_t supplied=count;
  if(argc>1 && std::string(argv[1])=="missing") supplied=count-1;
  if(argc>1 && std::string(argv[1])=="extra") { views[count]=views[0]; supplied=count+1; }
  Result r=decode(views,supplied);
  if(!r.valid()){std::cout<<"ERROR "<<errorName(r.error)<<"\n";return 0;}
  std::cout<<std::setprecision(9);
  std::cout<<"OK\n";
  for(std::size_t i=0;i<26;++i) std::cout<<r.scalar[i].class_index<<" "<<r.scalar[i].confidence<<" "<<static_cast<int>(r.scalar[i].type)<<" "<<(r.scalar[i].is_null?"_":r.scalar[i].value)<<"\n";
  for(std::size_t h=0;h<2;++h){for(std::size_t j=0;j<7;++j)std::cout<<(r.multilabel[h].selected[j]?1:0);std::cout<<"\n";}
  for(std::size_t i=0;i<3;++i)std::cout<<r.constraints[i].class_index<<" "<<r.constraints[i].confidence<<" "<<static_cast<int>(r.constraints[i].type)<<" "<<(r.constraints[i].is_null?"_":r.constraints[i].value)<<"\n";
  for(std::size_t i=0;i<18;++i)std::cout<<r.intent_distribution[i]<<(i==17?'\n':' ');
}
