#ifndef NEURALNET_NNCACHE_H_
#define NEURALNET_NNCACHE_H_

#include <memory>
#include <cstdint>

class MutexPool;
struct NNOutput;
struct Hash128;

// Set-associative cache of neural net outputs. The table is split into buckets of BUCKET_SIZE slots and a position
// may occupy any slot of the bucket chosen by its hash. When a bucket is full, the least recently used slot (by get
// hits and sets) is replaced. Compared to a direct-mapped table, this keeps recently used entries that would otherwise
// be overwritten by unrelated positions that happen to share their slot.
class NNCacheTable {
 public:
  static constexpr int BUCKET_SIZE = 8;

 private:
  struct Bucket {
    // Low 32 bits of hash1 of each occupied slot, so that a lookup only dereferences an entry whose tag matches.
    uint32_t tags[BUCKET_SIZE];
    // Value of the bucket's clock at the slot's last use. Ages are unsigned differences from the clock, so wraparound
    // can only matter for a slot unused for 2^32 uses of its bucket, and then only affects which slot is replaced.
    uint32_t lastUsed[BUCKET_SIZE];
    uint32_t clock;
    std::shared_ptr<NNOutput> ptrs[BUCKET_SIZE];
    Bucket();
    ~Bucket();
  };

  Bucket* buckets;
  MutexPool* mutexPool;
  uint64_t numBuckets;
  uint64_t bucketMask;
  uint32_t mutexPoolMask;

 public:
  // The table holds 2^sizePowerOfTwo entries in total, rounded up to at least one bucket.
  NNCacheTable(int sizePowerOfTwo, int mutexPoolSizePowerOfTwo);
  ~NNCacheTable();

  NNCacheTable(const NNCacheTable& other) = delete;
  NNCacheTable& operator=(const NNCacheTable& other) = delete;

  // These are thread-safe. For get, ret will be set to nullptr upon a failure to find.
  bool get(Hash128 nnHash, std::shared_ptr<NNOutput>& ret);
  void set(const std::shared_ptr<NNOutput>& p);
  void clear();
};

#endif
