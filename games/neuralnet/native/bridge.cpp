#include "bridge.h"
#include "neuralnet/nninterface.h"
#include "neuralnet/nneval.h"
#include "neuralnet/tensorlimits.h"

#include <memory>
#include <mutex>
#include "core/logger.h"
#include "benty-graph-bridge.h"

#ifdef USE_METAL_BACKEND
bool evaluateMetalTensor(ComputeHandle* handle, int n, const float* spatial, const float* global, float* output);
#endif

// The bridge uses input buffers without constructing an upstream search engine.
NNResultBuf::NNResultBuf()
  : hasResult(false),
    includeOwnerMap(false),
    boardXSizeForServer(0),
    boardYSizeForServer(0),
    hasRowMeta(false),
    errorLogLockout(false),
    symmetry(0),
    policyOptimism(0)
{}

NNResultBuf::~NNResultBuf() = default;

namespace {
thread_local std::string error;

struct Handle {
  Logger logger;
  ComputeContext* context = nullptr;
  ComputeHandle* compute = nullptr;
  InputBuffers* buffers = nullptr;
  int x;
  int y;
  float outputScale;
  bool canPack;
  bool graphAttention;
  LoadedModel* model;
  int maxBatch;
  enabled_t::value precision;
  int device;
  int serverThreadIdx;
  const ConfigParser* options;
  std::map<int,std::unique_ptr<Handle>> graphHandles;
  std::vector<std::unique_ptr<NNResultBuf>> rows;
  std::vector<std::unique_ptr<NNOutput>> results;
  std::vector<NNResultBuf*> inputs;
  std::vector<NNOutput*> outputs;

  static std::unique_ptr<Handle> create(
    LoadedModel* model, int x, int y, int batch, enabled_t::value precision, int device,
    NativeTensor::Packing packing, int serverThreadIdx, const ConfigParser* options
  );
  void evaluateGraph(int n, const float* spatial, const float* global, float* output);
  void evaluate(int n, const float* spatial, const float* global, float* output);

  ~Handle() {
    graphHandles.clear();
    if(buffers)
      NeuralNet::freeInputBuffers(buffers);
    if(compute)
      NeuralNet::freeComputeHandle(compute);
    if(context)
      NeuralNet::freeComputeContext(context);
  }
};
}

const char* kg_error() {
  return error.c_str();
}

void* kg_load(const char* path) {
  try {
    static std::once_flag initialized;
    std::call_once(initialized, NeuralNet::globalInitialize);
    return NeuralNet::loadModelFile(path, "");
  }
  catch(const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}

void kg_free_model(void* m) {
  NeuralNet::freeLoadedModel(static_cast<LoadedModel*>(m));
}

const char* kg_name(void* m) {
  return NeuralNet::getModelDesc(static_cast<LoadedModel*>(m)).name.c_str();
}

namespace {
std::unique_ptr<Handle> Handle::create(
  LoadedModel* model, int x, int y, int batch, enabled_t::value precision, int device,
    NativeTensor::Packing packing, int serverThreadIdx, const ConfigParser* options
) {
  auto h = std::make_unique<Handle>();
  h->x = x;
  h->y = y;
  h->model = model;
  h->maxBatch = batch;
  h->precision = precision;
  h->device = device;
  h->serverThreadIdx = serverThreadIdx;
  h->options = options;
  const auto& desc = NeuralNet::getModelDesc(model);
  h->graphAttention = BentYGraph::hasAttention(desc.trunk.blocks);
  ConfigParser cfg = options ? ConfigParser(*options) : ConfigParser();
#if defined(USE_METAL_BACKEND) || defined(USE_OPENCL_BACKEND)
  h->canPack = !h->graphAttention && x == y && desc.hasAnyTransformerBlocks();
  cfg.overrideKey("packY",h->canPack && packing == NativeTensor::Packing::Y ? "true" : "false");
#else
  (void)packing;
  h->canPack = false;
#endif
#ifdef USE_ONNX_BACKEND
  if(!cfg.contains("onnxProvider"))
    cfg.overrideKey("onnxProvider","cpu");
#endif
#ifdef USE_METAL_BACKEND
  // Streaming attention does not materialize the score matrix. Limit only
  // the dense fallback and its temporary buffers to the Metal tensor budget.
  const int64_t positions = (int64_t)x * y;
  const int64_t scores = desc.maxAttentionHeads() * positions * positions;
  if(scores > 0)
    batch = std::min<int64_t>(batch, std::max<int64_t>(1, TensorLimits::MAX_ELEMENTS_4GB_BUFFERS / scores));
  cfg.overrideKey("packYavalath",h->canPack && packing == NativeTensor::Packing::Yavalath ? "true" : "false");
#endif
  h->context = NeuralNet::createComputeContext(
    {device},&h->logger,x,y,cfg.contains("homeDataDir") ? cfg.getString("homeDataDir") : "",
    precision,model,cfg
  );
#ifdef USE_EIGEN_BACKEND
  constexpr bool nhwc = true;
#else
  constexpr bool nhwc = false;
#endif
  // An exact canvas can still contain off-board points on a non-square geometry.
  h->compute = NeuralNet::createComputeHandle(h->context,model,&h->logger,batch,false,nhwc,device,serverThreadIdx);
  h->outputScale = desc.postProcessParams.outputScaleMultiplier;
  h->buffers = NeuralNet::createInputBuffers(model,batch,x,y);
  h->outputs.reserve(batch);
  for(int i = 0; i < batch; i++) {
    auto r = std::make_unique<NNResultBuf>();
    r->boardXSizeForServer = x;
    r->boardYSizeForServer = y;
    r->rowSpatialBuf.resize(NativeTensor::NUM_SPATIAL_FEATURES * x * y);
    r->rowGlobalBuf.resize(NativeTensor::NUM_GLOBAL_FEATURES);
    // The tensor interface supplies no player metadata. Keep those inputs
    // zeroed for models whose graph reads a metadata row.
    r->rowMetaBuf.resize(desc.numInputMetaChannels,0.0f);
    r->hasRowMeta = !r->rowMetaBuf.empty();
    h->inputs.push_back(r.get());
    h->rows.push_back(std::move(r));
    auto o = std::make_unique<NNOutput>();
    o->nnXLen = x;
    o->nnYLen = y;
    h->results.push_back(std::move(o));
  }
  return h;
}
}

void* kg_create(void* model, int x, int y, int batch, enabled_t::value precision, int device,
    NativeTensor::Packing packing, int serverThreadIdx, const ConfigParser* options) {
  try {
    return Handle::create(static_cast<LoadedModel*>(model),x,y,batch,precision,device,packing,serverThreadIdx,options).release();
  }
  catch(const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}

void kg_free(void* handle) {
  delete static_cast<Handle*>(handle);
}

bool kg_fp16(void* handle) {
  return NeuralNet::isUsingFP16(static_cast<Handle*>(handle)->compute);
}

bool kg_can_pack(void* handle, NativeTensor::Packing packing) {
  const auto& h = *static_cast<Handle*>(handle);
  if(packing == NativeTensor::Packing::Y)
    return h.canPack;
#ifdef USE_METAL_BACKEND
  if(packing == NativeTensor::Packing::Yavalath)
    return h.canPack;
#endif
  return false;
}

namespace {
void Handle::evaluate(int n, const float* spatial, const float* global, float* output) {
  if(graphAttention && BentYGraph::evaluateMixed(*this,n,spatial,global,output))
    return;
  int area = x*y;
#ifdef USE_METAL_BACKEND
  // The engine has already applied symmetry. Direct kernels consume its NCHW tensors
  // and return the flat policy and scalar layout declared in bridge.h.
  if(evaluateMetalTensor(compute,n,spatial,global,output)) {
    for(int i = 0; i < n * (area + NativeTensor::NUM_EXTRA_OUTPUTS); i++)
      output[i] *= outputScale;
    return;
  }
#endif
  const int limit = (int)rows.size();
  for(int offset = 0; offset < n; offset += limit) {
    evaluateGraph(std::min(n-offset,limit),
      spatial + offset * NativeTensor::NUM_SPATIAL_FEATURES * area,
      global + offset * NativeTensor::NUM_GLOBAL_FEATURES,
      output + offset * (area + NativeTensor::NUM_EXTRA_OUTPUTS));
  }
}

void Handle::evaluateGraph(int n, const float* spatial, const float* global, float* output) {
  const int area = x*y;
  int batch = n;
#ifdef USE_METAL_BACKEND
  // Reuse MPSGraph shapes with at most seven padding rows above batch eight.
  batch = n <= 8 ? 1 : ((n+7)/8)*8;
  while(batch < n)
    batch *= 2;
  batch = std::min(batch,static_cast<int>(rows.size()));
#endif
  outputs.resize(batch);
  for(int i = 0; i < batch; i++) {
    int source = std::min(i,n-1);
    const float* input = spatial + source * NativeTensor::NUM_SPATIAL_FEATURES * area;
#ifdef USE_EIGEN_BACKEND
    for(int j = 0; j < area; j++)
      for(int c = 0; c < NativeTensor::NUM_SPATIAL_FEATURES; c++)
        rows[i]->rowSpatialBuf[j * NativeTensor::NUM_SPATIAL_FEATURES + c] = input[c * area + j];
#else
    std::copy_n(input,NativeTensor::NUM_SPATIAL_FEATURES * area,rows[i]->rowSpatialBuf.data());
#endif
    std::copy_n(global + source * NativeTensor::NUM_GLOBAL_FEATURES,
      NativeTensor::NUM_GLOBAL_FEATURES,rows[i]->rowGlobalBuf.data());
    outputs[i] = results[i].get();
  }
  NeuralNet::getOutput(compute,buffers,batch,inputs.data(),outputs);
  for(int i = 0; i < n; i++) {
    auto& o = *outputs[i];
    float* dst = output + i * (area + NativeTensor::NUM_EXTRA_OUTPUTS);
    std::copy_n(o.policyProbs,area+1,dst);
    dst[area + NativeTensor::WIN] = o.whiteWinProb;
    dst[area + NativeTensor::LOSS] = o.whiteLossProb;
    dst[area + NativeTensor::NO_RESULT] = o.whiteNoResultProb;
    dst[area + NativeTensor::VAR_TIME_LEFT] = o.varTimeLeft;
    dst[area + NativeTensor::SHORTTERM_WINLOSS_ERROR] = o.shorttermWinlossError;
    // Return logits in the model's output scale for the client's postprocessing.
    for(int j = 0; j < area + NativeTensor::NUM_EXTRA_OUTPUTS; j++)
      dst[j] *= outputScale;
  }
}
}

bool kg_evaluate(void* handle, int n, const float* spatial, const float* global, float* output) {
  try {
    static_cast<Handle*>(handle)->evaluate(n,spatial,global,output);
    return true;
  }
  catch(const std::exception& e) {
    error = e.what();
    return false;
  }
}
