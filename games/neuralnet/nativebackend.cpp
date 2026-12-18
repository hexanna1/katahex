#include "../core/config_parser.h"
#include "../neuralnet/nninterface.h"
#include "../neuralnet/nneval.h"
#include "native/bridge.h"

#include <algorithm>
#include <array>
#include <memory>
#include <string_view>

using namespace std;
using NativeTensor::Packing;

static constexpr bool metal = string_view(KG_BACKEND) == "metal";

struct LoadedModel {
  void* native;
};

struct ComputeContext {
  int x;
  int y;
  enabled_t fp16;
  BoardShape boardShape;
  ConfigParser cfg;
};

struct ComputeHandle {
  ComputeContext* context;
  bool nhwc;
  void* model;
  int maxBatch;
  int device;
  int serverThreadIdx;
  Logger* logger;
  Packing initialPacking;
  array<void*,3> handles{};
  const size_t spatialRowSize = NativeTensor::NUM_SPATIAL_FEATURES * context->x * context->y;
  vector<float> spatial = vector<float>(maxBatch * spatialRowSize);
  vector<float> global = vector<float>(maxBatch * NativeTensor::NUM_GLOBAL_FEATURES);
  vector<float> output = vector<float>(maxBatch * (context->x * context->y + NativeTensor::NUM_EXTRA_OUTPUTS));
  vector<float> scratch = vector<float>(nhwc ? spatialRowSize : 0);

  void* create(Packing packing) {
    void* handle = kg_create(model,context->x,context->y,maxBatch,context->fp16.x,device,packing,serverThreadIdx,&context->cfg);
    if(!handle)
      throw StringError(kg_error());
    return handle;
  }

  ~ComputeHandle() {
    for(void* handle : handles) {
      if(handle)
        kg_free(handle);
    }
  }
};

LoadedModel* NeuralNet::loadModelFile(const string& file) {
  void* model = kg_load(file.c_str());
  if(!model)
    throw StringError(kg_error());
  return new LoadedModel{model};
}

void NeuralNet::freeLoadedModel(LoadedModel* m) {
  kg_free_model(m->native);
  delete m;
}

string NeuralNet::getModelName(const LoadedModel* m) {
  return kg_name(m->native);
}

ComputeContext* NeuralNet::createComputeContext(
  int x,
  int y,
  enabled_t fp16,
  BoardShape boardShape,
  const ConfigParser& cfg
) {
  return new ComputeContext{x,y,fp16,boardShape,cfg};
}

void NeuralNet::freeComputeContext(ComputeContext* c) {
  delete c;
}

static Packing packingForShape(BoardShape shape) {
  if(shape == BoardShape::Y)
    return Packing::Y;
  if(shape == BoardShape::Yavalath)
    return Packing::Yavalath;
  return Packing::Dense;
}

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext* c,
  const LoadedModel* m,
  Logger* logger,
  int batch,
  bool nhwc,
  int device,
  int serverThreadIdx
) {
  const Packing preferred = metal ? packingForShape(c->boardShape) : Packing::Dense;
  auto h = unique_ptr<ComputeHandle>(new ComputeHandle{c,nhwc,m->native,batch,device,serverThreadIdx,logger,preferred});
  void*& initial = h->handles[static_cast<size_t>(preferred)];
  initial = h->create(preferred);
  if(preferred != Packing::Dense && !kg_can_pack(initial,preferred)) {
    std::swap(initial,h->handles[static_cast<size_t>(Packing::Dense)]);
    h->initialPacking = Packing::Dense;
  }
  if(logger) {
    logger->write(string("Native " KG_BACKEND ": ") + kg_name(m->native));
    if(h->initialPacking != Packing::Dense)
      logger->write("Native " KG_BACKEND ": packed " + BoardShapeIO::toString(c->boardShape) + " transformer graph initialized");
  }
  return h.release();
}

void NeuralNet::freeComputeHandle(ComputeHandle* h) {
  delete h;
}

void NeuralNet::getOutput(ComputeHandle* h, const vector<NNResultBuf*>& inputs) {
  const int n = (int)inputs.size();
  if(n == 0)
    return;
  int x = h->context->x;
  int y = h->context->y;
  int area = x*y;
  for(int i = 0; i < n; i++) {
    float* spatial = h->spatial.data() + i * h->spatialRowSize;
    SymmetryHelpers::copyInputsWithSymmetry(
      inputs[i]->rowSpatial.data(),h->nhwc ? h->scratch.data() : spatial,
      1,y,x,NativeTensor::NUM_SPATIAL_FEATURES,h->nhwc,inputs[i]->symmetry,
      inputs[i]->boardShapeForServer,inputs[i]->boardXSizeForServer,inputs[i]->boardYSizeForServer
    );
    if(h->nhwc) {
      for(int c = 0; c < NativeTensor::NUM_SPATIAL_FEATURES; c++) {
        for(int j = 0; j < area; j++)
          spatial[c*area+j] = h->scratch[j*NativeTensor::NUM_SPATIAL_FEATURES+c];
      }
    }
    copy(inputs[i]->rowGlobal.begin(),inputs[i]->rowGlobal.end(),
      h->global.data() + i * NativeTensor::NUM_GLOBAL_FEATURES);
  }
  const auto shape = inputs[0]->boardShapeForServer;
  Packing packing = (metal || (shape == BoardShape::Y && n >= 16)) ? packingForShape(shape) : Packing::Dense;
  if(packing != Packing::Dense &&
     (!kg_can_pack(h->handles[static_cast<size_t>(h->initialPacking)],packing) ||
       !std::all_of(inputs.begin(),inputs.end(),[shape](const auto* row) { return row->boardShapeForServer == shape; })))
    packing = Packing::Dense;
  void*& inference = h->handles[static_cast<size_t>(packing)];
  if(!inference) {
    inference = h->create(packing);
    if(h->logger && packing != Packing::Dense)
      h->logger->write("Native " KG_BACKEND ": packed " +
        BoardShapeIO::toString(shape) + " transformer graph enabled at batch " + Global::intToString(n));
  }
  if(!kg_evaluate(inference,n,h->spatial.data(),h->global.data(),h->output.data()))
    throw StringError(kg_error());
  for(int i = 0; i < n; i++) {
    NNOutput& out = *inputs[i]->result;
    const float* row = h->output.data() + i * (area + NativeTensor::NUM_EXTRA_OUTPUTS);
    SymmetryHelpers::copyOutputsWithSymmetry(
      row,out.policyProbs,1,y,x,inputs[i]->symmetry,
      inputs[i]->boardShapeForServer,inputs[i]->boardXSizeForServer,inputs[i]->boardYSizeForServer
    );
    out.policyProbs[area] = row[area + NativeTensor::POLICY_PASS];
    out.whiteWinProb = row[area + NativeTensor::WIN];
    out.whiteLossProb = row[area + NativeTensor::LOSS];
    out.whiteNoResultProb = row[area + NativeTensor::NO_RESULT];
    out.varTimeLeft = row[area + NativeTensor::VAR_TIME_LEFT];
    out.shorttermWinlossError = row[area + NativeTensor::SHORTTERM_WINLOSS_ERROR];
  }
}
