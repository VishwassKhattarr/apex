// The browser demo: the learned driver and the rule-based driver on the same
// track, compiled to WebAssembly. The simulator and the policy are the same
// files the training and the 'drive' program use.
#include <cmath>
#include <memory>

#include "policy.h"
#include "simulator.h"

namespace {

using apex::kBeams;

float beam_angle(int k) {   // as in Simulator::observe
    const float u = 2.0f * k / (kBeams - 1) - 1.0f;
    return 1.5707963f * u * std::fabs(u);
}

// apex/rules.py in C++, with the tuned numbers from results/rules.json.
void rules(const float* obs, float* action) {
    constexpr double sharpness = 75.2555209947991, steer = 6.075439367534242, center = 0.06652945718078108,
                     brake = 7.043673074078304, margin = 5.821172028266559, top = 29.396272952203585,
                     gain = 0.4370459982500366;
    double sum = 0, total = 0;
    for (int k = 0; k < kBeams; ++k) {
        const int lo = std::max(k - 1, 0), hi = std::min(k + 1, kBeams - 1);
        const double covers = (beam_angle(hi) - beam_angle(lo)) / (hi - lo);   // sparse beams cover more
        const double weight = std::pow(obs[k] + 1e-3, sharpness) * covers;
        sum += weight * beam_angle(k);
        total += weight;
    }
    const double left = obs[kBeams - 1], right = obs[0], speed = obs[kBeams] * apex::kMaxSpeed;
    const int m = kBeams / 2;
    const double ahead = std::max({obs[m - 1], obs[m], obs[m + 1]}) * apex::kRange;
    const double target = std::min(std::sqrt(2 * brake * std::max(ahead - margin, 0.5)), top);
    action[0] = std::clamp(steer * sum / total + center * (left - right) / (left + right), -1.0, 1.0);
    action[1] = std::clamp(gain * (target - speed), -1.0, 1.0);
}

struct Driver {
    std::unique_ptr<apex::Simulator> sim;
    int status = 0;    // 0 driving, 1 crashed, 2 time is up
    float lap = 0;     // seconds for the first lap, 0 until it is finished
} drivers[2];          // 0 learned, 1 rules

float state[8 + 2 * kBeams];
float walls[4 * 1024];

}  // namespace

extern "C" {

void race_new(unsigned seed) {
    for (Driver& d : drivers) {
        d = Driver{};
        d.sim = std::make_unique<apex::Simulator>(seed);
    }
}

void race_step() {
    static apex::Policy policy("agent.bin");
    for (int i = 0; i < 2; ++i) {
        Driver& d = drivers[i];
        if (d.status) continue;
        float obs[apex::kObs], action[2];
        d.sim->observe(obs);
        if (i == 0) {
            const auto& a = policy.act(obs);
            action[0] = a[0];
            action[1] = a[1];
        } else {
            rules(obs, action);
        }
        const auto r = d.sim->step(action[0], action[1]);
        if (d.lap == 0 && d.sim->travelled() >= d.sim->track().length) d.lap = d.sim->steps() * apex::kDt;
        d.status = r.crashed ? 1 : r.timeout ? 2 : 0;
    }
}

// x, y, heading, speed, metres driven, seconds, lap, status, then for each
// sensor its angle and how far it sees
const float* race_state(int i) {
    const Driver& d = drivers[i];
    const auto& c = d.sim->car();
    const float v[] = {c.x, c.y, c.heading, c.speed, d.sim->travelled(), d.sim->steps() * apex::kDt,
                       d.lap, static_cast<float>(d.status)};
    std::copy(v, v + 8, state);
    float obs[apex::kObs];
    d.sim->observe(obs);
    for (int k = 0; k < kBeams; ++k) {
        state[8 + 2 * k] = beam_angle(k);
        state[9 + 2 * k] = obs[k] * apex::kRange;
    }
    return state;
}

int race_points() { return static_cast<int>(drivers[0].sim->track().left.size()); }
float race_length() { return drivers[0].sim->track().length; }
const float* race_walls() {   // left x, left y, right x, right y for every point
    const auto& t = drivers[0].sim->track();
    for (std::size_t i = 0; i < t.left.size(); ++i) {
        walls[4 * i] = t.left[i].x;
        walls[4 * i + 1] = t.left[i].y;
        walls[4 * i + 2] = t.right[i].x;
        walls[4 * i + 3] = t.right[i].y;
    }
    return walls;
}

}  // extern "C"
