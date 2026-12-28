#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace apex {

constexpr int kBeams = 11;                 // distance sensors, from -90 to +90 degrees, denser ahead
constexpr int kObs = kBeams + 3;           // sensors, speed, steering, turning rate
constexpr int kActions = 2;                // steering and throttle/brake, each -1..1
constexpr float kDt = 0.05f;               // 20 steps per second
constexpr float kRange = 60.0f;            // how far a sensor sees, in metres
constexpr float kMaxSpeed = 40.0f;         // m/s
constexpr float kHalfWidth = 4.5f;         // from the middle of the road to its edge
constexpr int kMaxSteps = 1200;            // 60 seconds

struct Vec {
    float x, y;
};

// A closed road made from a seed. The same seed always gives the same track.
struct Track {
    explicit Track(std::uint64_t seed);
    std::vector<Vec> center, left, right;
    std::vector<Vec> direction;            // unit vector along the road at each point
    std::vector<float> distance;           // metres from the start
    float length = 0;
};

struct Car {
    float x = 0, y = 0, heading = 0;
    float speed = 0, steer = 0, turn_rate = 0;
};

struct StepResult {
    float reward = 0;
    bool crashed = false;
    bool timeout = false;
};

class Simulator {
public:
    explicit Simulator(std::uint64_t track_seed) { reset(track_seed); }

    void reset(std::uint64_t track_seed);
    StepResult step(float steer, float throttle);
    void observe(float* out) const;

    const Track& track() const { return track_; }
    const Car& car() const { return car_; }
    float travelled() const { return travelled_; }   // metres along the road
    int steps() const { return steps_; }

private:
    void locate();                         // finds the closest point of the road
    float beam(float angle) const;

    Track track_{0};
    Car car_;
    int near_ = 0;                         // index of that closest point
    float along_ = 0, sideways_ = 0;       // position measured along and across the road
    float travelled_ = 0;
    int steps_ = 0;
};

}  // namespace apex
