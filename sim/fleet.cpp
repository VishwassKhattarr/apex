#include "fleet.h"

#include <algorithm>

namespace apex {

Fleet::Fleet(int cars, int threads, std::uint64_t first_seed, std::uint64_t seed_count)
    : first_seed_(first_seed), seed_count_(std::max<std::uint64_t>(seed_count, 1)) {
    cars_.reserve(cars);
    for (int i = 0; i < cars; ++i) {
        random_.push_back(i);
        cars_.emplace_back(next_seed(i));
    }
    for (int t = 1; t < threads; ++t) threads_.emplace_back([this, t] { worker(t); });
}

Fleet::~Fleet() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    start_.notify_all();
    for (auto& t : threads_) t.join();
}

std::uint64_t Fleet::next_seed(int car) {   // splitmix64, a small and good generator
    std::uint64_t z = (random_[car] += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return first_seed_ + (z ^ (z >> 31)) % seed_count_;
}

void Fleet::share(int thread) {
    const int parts = static_cast<int>(threads_.size()) + 1;
    for (int i = size() * thread / parts; i < size() * (thread + 1) / parts; ++i) (*job_)(i);
}

void Fleet::worker(int thread) {
    std::uint64_t seen = 0;
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        start_.wait(lock, [&] { return stopping_ || round_ != seen; });
        if (stopping_) return;
        seen = round_;
        lock.unlock();
        share(thread);
        lock.lock();
        if (--busy_ == 0) finished_.notify_one();
    }
}

void Fleet::run(const std::function<void(int)>& job) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        job_ = &job;
        busy_ = static_cast<int>(threads_.size());
        ++round_;
    }
    start_.notify_all();
    share(0);
    std::unique_lock<std::mutex> lock(mutex_);
    finished_.wait(lock, [&] { return busy_ == 0; });
}

void Fleet::reset(float* obs) {
    run([&](int i) {
        cars_[i].reset(next_seed(i));
        cars_[i].observe(obs + i * kObs);
    });
}

void Fleet::step(const float* actions, float* obs, float* rewards, std::uint8_t* crashed, std::uint8_t* timeout,
                 float* final_obs) {
    run([&](int i) {
        const StepResult r = cars_[i].step(actions[2 * i], actions[2 * i + 1]);
        rewards[i] = r.reward;
        crashed[i] = r.crashed;
        timeout[i] = r.timeout;
        cars_[i].observe(final_obs + i * kObs);
        if (r.crashed || r.timeout) {
            cars_[i].reset(next_seed(i));
            cars_[i].observe(obs + i * kObs);
        } else {
            std::copy_n(final_obs + i * kObs, kObs, obs + i * kObs);
        }
    });
}

}  // namespace apex
