// Plain C functions, so Python can call the simulator with ctypes.
#include "fleet.h"

using apex::Fleet;
using apex::Simulator;

extern "C" {

int apex_obs_size() { return apex::kObs; }
int apex_beams() { return apex::kBeams; }

Fleet* fleet_new(int cars, int threads, std::uint64_t first_seed, std::uint64_t seeds) {
    return new Fleet(cars, threads, first_seed, seeds);
}
void fleet_free(Fleet* f) { delete f; }
void fleet_reset(Fleet* f, float* obs) { f->reset(obs); }
void fleet_step(Fleet* f, const float* actions, float* obs, float* rewards, std::uint8_t* crashed,
                std::uint8_t* timeout, float* final_obs) {
    f->step(actions, obs, rewards, crashed, timeout, final_obs);
}

Simulator* sim_new(std::uint64_t seed) { return new Simulator(seed); }
void sim_free(Simulator* s) { delete s; }
void sim_observe(const Simulator* s, float* obs) { s->observe(obs); }
// Returns 0 while driving, 1 after a crash, 2 when time is up.
int sim_step(Simulator* s, float steer, float throttle, float* reward) {
    const auto r = s->step(steer, throttle);
    *reward = r.reward;
    return r.crashed ? 1 : r.timeout ? 2 : 0;
}
// x, y, heading, speed, metres travelled, track length
void sim_state(const Simulator* s, float* out) {
    const auto& c = s->car();
    const float v[] = {c.x, c.y, c.heading, c.speed, s->travelled(), s->track().length};
    for (int i = 0; i < 6; ++i) out[i] = v[i];
}
int sim_track(const Simulator* s, float* left, float* right) {
    const auto& t = s->track();
    for (std::size_t i = 0; i < t.left.size() && left; ++i) {
        left[2 * i] = t.left[i].x;
        left[2 * i + 1] = t.left[i].y;
        right[2 * i] = t.right[i].x;
        right[2 * i + 1] = t.right[i].y;
    }
    return static_cast<int>(t.left.size());
}

}  // extern "C"
