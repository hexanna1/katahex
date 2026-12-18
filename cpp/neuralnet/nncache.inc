// Compile with the NNOutput definition of each evaluator.
// Uncomment this to lower the effective hash size down to one where we get true collisions
// #define SIMULATE_TRUE_HASH_COLLISIONS

NNCacheTable::Bucket::Bucket()
  :clock(0)
{
  for(int i = 0; i<BUCKET_SIZE; i++) {
    tags[i] = 0;
    lastUsed[i] = 0;
  }
}
NNCacheTable::Bucket::~Bucket()
{}

static inline uint32_t nnCacheTag(Hash128 nnHash) {
#if defined(SIMULATE_TRUE_HASH_COLLISIONS)
  return (uint32_t)(nnHash.hash0 & 0xFFF);
#else
  return (uint32_t)nnHash.hash1;
#endif
}
static inline bool nnCacheSameKey(const NNOutput& output, Hash128 nnHash) {
#if defined(SIMULATE_TRUE_HASH_COLLISIONS)
  return ((output.nnHash.hash0 ^ nnHash.hash0) & 0xFFF) == 0;
#else
  return output.nnHash == nnHash;
#endif
}

NNCacheTable::NNCacheTable(int sizePowerOfTwo, int mutexPoolSizePowerOfTwo) {
  if(sizePowerOfTwo < 0 || sizePowerOfTwo > 63)
    throw StringError("NNCacheTable: Invalid sizePowerOfTwo: " + Global::intToString(sizePowerOfTwo));
  if(mutexPoolSizePowerOfTwo < 0 || mutexPoolSizePowerOfTwo > 31)
    throw StringError("NNCacheTable: Invalid mutexPoolSizePowerOfTwo: " + Global::intToString(mutexPoolSizePowerOfTwo));
#if defined(SIMULATE_TRUE_HASH_COLLISIONS)
  sizePowerOfTwo = sizePowerOfTwo > 12 ? 12 : sizePowerOfTwo;
#endif
  static_assert((BUCKET_SIZE & (BUCKET_SIZE-1)) == 0, "BUCKET_SIZE must be a power of two");
  int bucketSizePowerOfTwo = 0;
  while((1 << bucketSizePowerOfTwo) < BUCKET_SIZE)
    bucketSizePowerOfTwo++;
  int numBucketsPowerOfTwo = sizePowerOfTwo > bucketSizePowerOfTwo ? sizePowerOfTwo - bucketSizePowerOfTwo : 0;
  if(mutexPoolSizePowerOfTwo > numBucketsPowerOfTwo)
    mutexPoolSizePowerOfTwo = numBucketsPowerOfTwo;

  numBuckets = ((uint64_t)1) << numBucketsPowerOfTwo;
  bucketMask = numBuckets-1;
  buckets = new Bucket[numBuckets];
  uint32_t mutexPoolSize = ((uint32_t)1) << mutexPoolSizePowerOfTwo;
  mutexPoolMask = mutexPoolSize-1;
  mutexPool = new MutexPool(mutexPoolSize);
}
NNCacheTable::~NNCacheTable() {
  delete[] buckets;
  delete mutexPool;
}

bool NNCacheTable::get(Hash128 nnHash, shared_ptr<NNOutput>& ret) {
  // Free ret BEFORE locking, to avoid any expensive operations while locked.
  if(ret != nullptr)
    ret.reset();

  uint64_t bucketIdx = nnHash.hash0 & bucketMask;
  uint32_t mutexIdx = (uint32_t)bucketIdx & mutexPoolMask;
  Bucket& bucket = buckets[bucketIdx];
  const uint32_t tag = nnCacheTag(nnHash);
  std::mutex& mutex = mutexPool->getMutex(mutexIdx);

  std::lock_guard<std::mutex> lock(mutex);

  for(int i = 0; i<BUCKET_SIZE; i++) {
    if(bucket.tags[i] != tag || bucket.ptrs[i] == nullptr)
      continue;
    if(nnCacheSameKey(*bucket.ptrs[i], nnHash)) {
      ret = bucket.ptrs[i];
      bucket.lastUsed[i] = ++bucket.clock;
      return true;
    }
  }
  return false;
}

void NNCacheTable::set(const shared_ptr<NNOutput>& p) {
  // Immediately copy p right now, before locking, to avoid any expensive operations while locked.
  shared_ptr<NNOutput> buf(p);

  const Hash128 nnHash = p->nnHash;
  uint64_t bucketIdx = nnHash.hash0 & bucketMask;
  uint32_t mutexIdx = (uint32_t)bucketIdx & mutexPoolMask;
  Bucket& bucket = buckets[bucketIdx];
  const uint32_t tag = nnCacheTag(nnHash);
  std::mutex& mutex = mutexPool->getMutex(mutexIdx);

  {
    std::lock_guard<std::mutex> lock(mutex);
    // Reuse the slot already holding this position if there is one, else the first empty slot, else the least
    // recently used slot.
    int target = -1;
    int empty = -1;
    int oldest = 0;
    uint32_t oldestAge = 0;
    for(int i = 0; i<BUCKET_SIZE; i++) {
      if(bucket.ptrs[i] == nullptr) {
        if(empty < 0)
          empty = i;
        continue;
      }
      if(bucket.tags[i] == tag && nnCacheSameKey(*bucket.ptrs[i], nnHash)) {
        target = i;
        break;
      }
      uint32_t age = bucket.clock - bucket.lastUsed[i];
      if(age >= oldestAge) {
        oldestAge = age;
        oldest = i;
      }
    }
    if(target < 0)
      target = empty >= 0 ? empty : oldest;

    // Perform a swap, to avoid any expensive free under the mutex.
    bucket.ptrs[target].swap(buf);
    bucket.tags[target] = tag;
    bucket.lastUsed[target] = ++bucket.clock;
  }

  // No longer locked, allow buf to fall out of scope now, will free whatever used to be present in the table.
}

void NNCacheTable::clear() {
  shared_ptr<NNOutput> bufs[BUCKET_SIZE];
  for(uint64_t bucketIdx = 0; bucketIdx<numBuckets; bucketIdx++) {
    Bucket& bucket = buckets[bucketIdx];
    uint32_t mutexIdx = (uint32_t)bucketIdx & mutexPoolMask;
    std::mutex& mutex = mutexPool->getMutex(mutexIdx);
    {
      std::lock_guard<std::mutex> lock(mutex);
      for(int i = 0; i<BUCKET_SIZE; i++) {
        bucket.ptrs[i].swap(bufs[i]);
        bucket.tags[i] = 0;
        bucket.lastUsed[i] = 0;
      }
    }
    // Free the old entries outside the lock.
    for(int i = 0; i<BUCKET_SIZE; i++)
      bufs[i].reset();
  }
}
