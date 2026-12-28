#pragma once
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

#include "simulator.h"

namespace apex {

// Many cars stepped at once by a pool of threads. Each car has its own state and
// its own random track sequence, so the result does not depend on the threads.
class Fleet {
public:
    Fleet(int cars, int threads, std::uint64_t first_seed, std::uint64_t seed_count);
    ~Fleet();

    void reset(float* obs);
    // A car that crashes or times out restarts on a new track. final_obs keeps
    // what it saw last, which training needs for time-outs.
    void step(const float* actions, float* obs, float* rewards, std::uint8_t* crashed, std::uint8_t* timeout,
              float* final_obs);
    int size() const { return static_cast<int>(cars_.size()); }

private:
    std::uint64_t next_seed(int car);
    void run(const std::function<void(int)>& job);   // calls job(i) for every car
    void share(int thread);
    void worker(int thread);

    std::vector<Simulator> cars_;
    std::vector<std::uint64_t> random_;
    std::uint64_t first_seed_, seed_count_;

    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable start_, finished_;
    const std::function<void(int)>* job_ = nullptr;
    std::uint64_t round_ = 0;
    int busy_ = 0;
    bool stopping_ = false;
};

}  // namespace apex
