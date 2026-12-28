#include "simulator.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace apex {
namespace {

constexpr float kPi = 3.14159265f;
constexpr int kPoints = 240;

constexpr float kWheelbase = 2.6f;         // m
constexpr float kMaxSteer = 0.45f;         // rad
constexpr float kSteerRate = 2.0f;         // rad/s, the wheel cannot jump
constexpr float kEngine = 6.0f;            // m/s^2
constexpr float kBrakes = 10.0f;           // m/s^2
constexpr float kDrag = 0.0035f;           // slows the car by drag * speed^2
constexpr float kGrip = 9.0f;              // m/s^2 the tyres can hold in total

float uniform(std::mt19937_64& rng, float lo, float hi) {
    // Not std::uniform_real_distribution: its results differ between compilers.
    return lo + (hi - lo) * static_cast<float>(rng() >> 40) / static_cast<float>(1 << 24);
}

}  // namespace

// A circle whose radius changes smoothly with the angle. Bends that would be
// tighter than the road is wide are thrown away and tried again.
Track::Track(std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    while (true) {
        const float base = uniform(rng, 55, 95);
        float size[5], phase[5];
        for (int k = 0; k < 5; ++k) {
            size[k] = uniform(rng, 0, 0.34f / (k + 1.5f));
            phase[k] = uniform(rng, 0, 2 * kPi);
        }
        center.assign(kPoints, {});
        for (int i = 0; i < kPoints; ++i) {
            const float a = 2 * kPi * i / kPoints;
            float r = 1;
            for (int k = 0; k < 5; ++k) r += size[k] * std::cos((k + 2) * a + phase[k]);
            center[i] = {base * r * std::cos(a), base * r * std::sin(a)};
        }

        direction.assign(kPoints, {});
        distance.assign(kPoints, 0);
        length = 0;
        float tightest = 1e9f;
        for (int i = 0; i < kPoints; ++i) {
            const Vec p = center[(i + kPoints - 1) % kPoints], c = center[i], n = center[(i + 1) % kPoints];
            const float dx = n.x - p.x, dy = n.y - p.y, len = std::hypot(dx, dy);
            direction[i] = {dx / len, dy / len};
            distance[i] = length;
            length += std::hypot(n.x - c.x, n.y - c.y);
            // radius of the circle through three neighbouring points
            const float a = std::hypot(c.x - p.x, c.y - p.y), b = std::hypot(n.x - c.x, n.y - c.y);
            const float area2 = std::fabs((c.x - p.x) * (n.y - p.y) - (c.y - p.y) * (n.x - p.x));
            tightest = std::min(tightest, a * b * len / (2 * area2 + 1e-6f));
        }
        if (tightest > 2.0f * kHalfWidth) break;
    }
    if (rng() & 1) {   // half of the tracks run the other way round
        std::reverse(center.begin(), center.end());
        std::reverse(direction.begin(), direction.end());
        for (Vec& d : direction) d = {-d.x, -d.y};
        length = 0;
        for (int i = 0; i < kPoints; ++i) {
            const Vec c = center[i], n = center[(i + 1) % kPoints];
            distance[i] = length;
            length += std::hypot(n.x - c.x, n.y - c.y);
        }
    }
    left.resize(kPoints);
    right.resize(kPoints);
    for (int i = 0; i < kPoints; ++i) {
        const Vec c = center[i], d = direction[i];
        left[i] = {c.x - d.y * kHalfWidth, c.y + d.x * kHalfWidth};
        right[i] = {c.x + d.y * kHalfWidth, c.y - d.x * kHalfWidth};
    }
}

void Simulator::reset(std::uint64_t track_seed) {
    track_ = Track(track_seed);
    near_ = static_cast<int>(track_seed % kPoints);
    const Vec c = track_.center[near_], d = track_.direction[near_];
    car_ = Car{};
    car_.x = c.x;
    car_.y = c.y;
    car_.heading = std::atan2(d.y, d.x);
    travelled_ = 0;
    steps_ = 0;
    locate();
}

// The car moves less than 2 m per step, so only nearby points are checked.
void Simulator::locate() {
    float best = 1e18f;
    int best_i = near_;
    for (int k = -4; k <= 4; ++k) {
        const int i = (near_ + k + kPoints) % kPoints;
        const float dx = car_.x - track_.center[i].x, dy = car_.y - track_.center[i].y;
        if (dx * dx + dy * dy < best) {
            best = dx * dx + dy * dy;
            best_i = i;
        }
    }
    near_ = best_i;
    const Vec c = track_.center[near_], d = track_.direction[near_];
    const float dx = car_.x - c.x, dy = car_.y - c.y;
    along_ = track_.distance[near_] + dx * d.x + dy * d.y;
    sideways_ = -dx * d.y + dy * d.x;
}

StepResult Simulator::step(float steer, float throttle) {
    steer = std::clamp(steer, -1.0f, 1.0f);
    throttle = std::clamp(throttle, -1.0f, 1.0f);

    const float target = steer * kMaxSteer;
    const float steer_change = std::clamp(target - car_.steer, -kSteerRate * kDt, kSteerRate * kDt);
    car_.steer += steer_change;

    // Tyres share one amount of grip between turning and braking (the "friction
    // circle"). Too fast into a bend, and the car runs wide whatever the wheel does.
    const float wanted = car_.speed * std::tan(car_.steer) / kWheelbase;
    const float limit = kGrip / std::max(car_.speed, 1.0f);
    car_.turn_rate = std::clamp(wanted, -limit, limit);
    const float sideways_force = std::fabs(car_.turn_rate) * car_.speed;
    const float grip_left = std::sqrt(std::max(0.0f, kGrip * kGrip - sideways_force * sideways_force));
    float accel = throttle >= 0 ? throttle * kEngine : throttle * kBrakes;
    accel = std::clamp(accel, -grip_left, grip_left);

    car_.speed = std::clamp(car_.speed + (accel - kDrag * car_.speed * car_.speed) * kDt, 0.0f, kMaxSpeed);
    car_.heading = std::remainder(car_.heading + car_.turn_rate * kDt, 2 * kPi);
    car_.x += car_.speed * std::cos(car_.heading) * kDt;
    car_.y += car_.speed * std::sin(car_.heading) * kDt;

    const float before = along_;
    locate();
    float moved = along_ - before;
    if (moved > track_.length / 2) moved -= track_.length;   // crossed the start line
    if (moved < -track_.length / 2) moved += track_.length;
    travelled_ += moved;
    ++steps_;

    StepResult r;
    r.crashed = std::fabs(sideways_) > kHalfWidth;
    r.timeout = !r.crashed && steps_ >= kMaxSteps;
    // Metres gained along the road, minus a little for jerky steering. The cost
    // of a crash is added by the training code, because it changes over time.
    r.reward = 0.1f * moved - 0.05f * std::fabs(steer_change);
    return r;
}

// Distance to the road edge. The car is on the road, so the first wall hit is
// always on a stretch close to it, and only that stretch is tested.
float Simulator::beam(float angle) const {
    const float dx = std::cos(car_.heading + angle), dy = std::sin(car_.heading + angle);
    const float spacing = track_.length / kPoints;
    const int reach = std::min(kPoints / 2, static_cast<int>(1.6f * kRange / spacing) + 2);
    float best = kRange;
    for (const auto* wall : {&track_.left, &track_.right}) {
        int i = (near_ - reach + kPoints) % kPoints;
        Vec a = (*wall)[i];
        float ax = a.x - car_.x, ay = a.y - car_.y;
        float side_a = dx * ay - dy * ax;                    // which side of the ray is it on?
        for (int k = 0; k < 2 * reach; ++k) {
            if (++i == kPoints) i = 0;
            const Vec b = (*wall)[i];
            const float bx = b.x - car_.x, by = b.y - car_.y;
            const float side_b = dx * by - dy * bx;
            if ((side_a > 0) != (side_b > 0)) {              // the wall crosses the ray's line
                const float t = side_a / (side_a - side_b);
                const float hit = dx * (ax + t * (bx - ax)) + dy * (ay + t * (by - ay));
                if (hit >= 0 && hit < best) best = hit;
            }
            ax = bx;
            ay = by;
            side_a = side_b;
        }
    }
    return best;
}

void Simulator::observe(float* out) const {
    // Sensors at 0, 4, 14, 32, 58 and 90 degrees on each side: dense straight
    // ahead, where a fast car needs detail, and sparse at the sides.
    for (int k = 0; k < kBeams; ++k) {
        const float u = 2.0f * k / (kBeams - 1) - 1.0f;   // -1..1
        out[k] = beam(0.5f * kPi * u * std::fabs(u)) / kRange;
    }
    out[kBeams] = car_.speed / kMaxSpeed;
    out[kBeams + 1] = car_.steer / kMaxSteer;
    out[kBeams + 2] = car_.turn_rate;
}

}  // namespace apex
