BoardShape Setup::loadBoardShape(ConfigParser& cfg) {
  return cfg.contains("boardShape") ? BoardShapeIO::parse(cfg.getString("boardShape")) : Board::DEFAULT_SHAPE;
}

Setup::NNBufferConfig Setup::loadNNBufferConfig(ConfigParser& cfg, int defaultXLen, int defaultYLen, bool defaultRequireExact, int modelIdx) {
  const string idxStr = Global::intToString(modelIdx);
  auto bufferLen = [&](const string& axisKey, int defaultLen) {
    const string key = cfg.firstFoundOrEmpty({
      axisKey+idxStr, axisKey, "maxBoardSizeForNNBuffer"+idxStr, "maxBoardSizeForNNBuffer"
    });
    return key.empty() ? std::max(defaultLen,2) : cfg.getInt(key,2,NNPos::MAX_BOARD_LEN);
  };
  const string requireKey = cfg.firstFoundOrEmpty({"requireMaxBoardSize"+idxStr, "requireMaxBoardSize"});
  return {
    modelIdx,
    bufferLen("maxBoardXSizeForNNBuffer",defaultXLen),
    bufferLen("maxBoardYSizeForNNBuffer",defaultYLen),
    requireKey.empty() ? defaultRequireExact : cfg.getBool(requireKey)
  };
}

NNEvaluator* Setup::initializeNNEvaluator(
  const string& nnModelName,
  const string& nnModelFile,
  ConfigParser& cfg,
  Logger& logger,
  Rand& seedRand,
  int expectedConcurrentEvals,
  const NNBufferConfig& buffer,
  setup_for_t setupFor
) {
  const string idxStr = Global::intToString(buffer.modelIdx);
  const string backend = KG_BACKEND;
  const string backendPrefix = backend == "tensorrt" ? "trt" : backend;
  for(const char* prefix : {"cuda", "trt", "rocm", "opencl", "metal", "onnx", "eigen"})
    cfg.markAllKeysUsedWithPrefix(prefix);

  bool debugSkipNeuralNetDefault = (nnModelFile == "/dev/null");
  bool debugSkipNeuralNet =
    cfg.contains("debugSkipNeuralNet") ? cfg.getBool("debugSkipNeuralNet") :
    debugSkipNeuralNetDefault;

  NNOptions options{cfg,backendPrefix,[&](const vector<KeyCandidate>& candidates) {
    for(const KeyCandidate& candidate : candidates) {
      string key = candidate.perModel ? candidate.prefix + idxStr + candidate.suffix : candidate.prefix;
      if(cfg.contains(key))
        return key;
    }
    return string();
  }};
  const bool inputsUseNHWC = options.inputsUseNHWC(
    backend == "eigen" || backend == "cuda" || backend == "rocm" || backend == "metal"
  );
  const bool nnRandomize = !cfg.contains("nnRandomize") || cfg.getBool("nnRandomize");
  const string nnRandSeed = options.randomSeed(seedRand,false);
  logger.write("nnRandSeed" + idxStr + " = " + nnRandSeed);

  int numNNServerThreadsPerModel;
  if(backend == "eigen") {
    int cores = std::max(1,(int)std::thread::hardware_concurrency());
    numNNServerThreadsPerModel = cfg.contains("numEigenThreadsPerModel") ?
      cfg.getInt("numEigenThreadsPerModel",1,1024) : std::max(1,std::min(cores,expectedConcurrentEvals));
    cfg.markKeyUsed("numNNServerThreadsPerModel");
  }
  else {
    cfg.markKeyUsed("numEigenThreadsPerModel");
    numNNServerThreadsPerModel = cfg.contains("numNNServerThreadsPerModel") ?
      cfg.getInt("numNNServerThreadsPerModel",1,1024) : 1;
  }

  auto gpuIdxByServerThread = options.devices(numNNServerThreadsPerModel);
  if(cfg.contains("homeDataDir"))
    cfg.markKeyUsed("homeDataDir");

  const enabled_t useFP16Mode = options.fp16();

  const BoardShape boardShape = Setup::loadBoardShape(cfg);
  int forcedSymmetry = -1;
  if(cfg.contains("nnForcedSymmetry")) {
    forcedSymmetry = cfg.getInt("nnForcedSymmetry",0,SymmetryHelpers::numSymmetries(boardShape)-1);
  }

  logger.write(
    "nnModelFile" + idxStr + " = " + nnModelFile
    + " useFP16 " + useFP16Mode.toString()
    + " backend " + backend
  );

  const auto [nnCacheSizePowerOfTwo,nnMutexPoolSizePowerOfTwo] = loadNNCacheSizes(cfg,setupFor);

  int nnMaxBatchSize;
  if(backend == "eigen") {
    nnMaxBatchSize = 4;
    cfg.markKeyUsed("nnMaxBatchSize");
  }
  else if(setupFor == SETUP_FOR_GTP && !cfg.contains("nnMaxBatchSize"))
    nnMaxBatchSize = std::max(8,((expectedConcurrentEvals+3)/4)*4);
  else
    nnMaxBatchSize = cfg.getInt("nnMaxBatchSize", 1, 65536);

  int defaultSymmetry = forcedSymmetry >= 0 ? forcedSymmetry : 0;
  NNEvaluator* nnEval = new NNEvaluator(
    nnModelName,
    nnModelFile,
    &logger,
    nnMaxBatchSize,
    buffer.xLen,
    buffer.yLen,
    buffer.requireExact,
    inputsUseNHWC,
    nnCacheSizePowerOfTwo,
    nnMutexPoolSizePowerOfTwo,
    debugSkipNeuralNet,
    cfg,
    useFP16Mode,
    gpuIdxByServerThread,
    nnRandSeed,
    (forcedSymmetry >= 0 ? false : nnRandomize),
    defaultSymmetry,
    boardShape
  );

  nnEval->spawnServerThreads();
  return nnEval;
}

SearchParams Setup::loadSingleParams(
  ConfigParser& cfg,
  setup_for_t setupFor
) {
  vector<SearchParams> paramss = loadParams(cfg, setupFor);
  if(paramss.size() != 1)
    throw StringError("Config contains parameters for multiple bot configurations, but this KataGo command only supports a single configuration");
  return paramss[0];
}

Rules Setup::loadSingleRules(ConfigParser& cfg) {
  if(cfg.contains("rules")) {
    if(cfg.contains("scoringRule"))
      throw StringError("Cannot both specify 'rules' and individual rules like scoringRule");
    return Rules::parseRules(cfg.getString("rules"));
  }
  cfg.getString("scoringRule",{"AREA"});
  return Rules();
}
