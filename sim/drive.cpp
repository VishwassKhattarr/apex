// Drives with the trained agent in plain C++, for small computers such as a
// Raspberry Pi. Needs no Python and no PyTorch.
//   drive agent.bin [track]      drive one track and measure the decision time
//   drive agent.bin --stdin      read observations, print actions (used by the tests)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>

#include "policy.h"
#include "simulator.h"

int main(int argc, char** argv) try {
    if (argc < 2) {
        std::cerr << "usage: drive agent.bin [track | --stdin]\n";
        return 2;
    }
    apex::Policy policy(argv[1]);
    if (policy.inputs() != apex::kObs || policy.outputs() != apex::kActions)
        throw std::runtime_error("this agent does not fit the simulator");
    float obs[apex::kObs];

    if (argc > 2 && std::string(argv[2]) == "--stdin") {
        while (true) {
            for (float& v : obs)
                if (!(std::cin >> v)) return 0;
            const auto& a = policy.act(obs);
            std::printf("%.9g %.9g\n", a[0], a[1]);
        }
    }

    apex::Simulator sim(argc > 2 ? std::stoull(argv[2]) : 20000000);
    std::vector<double> micros;
    double lap = 0;
    while (true) {
        sim.observe(obs);
        const auto start = std::chrono::steady_clock::now();
        const auto& a = policy.act(obs);
        const float steer = a[0], throttle = a[1];
        micros.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
        const auto r = sim.step(steer, throttle);
        if (!lap && sim.travelled() >= sim.track().length) lap = sim.steps() * apex::kDt;
        if (r.crashed || r.timeout) {
            std::sort(micros.begin(), micros.end());
            std::printf("%s after %.1f s, %.0f m driven, first lap %.2f s\n", r.crashed ? "crashed" : "clean run",
                        sim.steps() * apex::kDt, sim.travelled(), lap);
            std::printf("decision time: median %.2f us, 99%% under %.2f us\n", micros[micros.size() / 2],
                        micros[micros.size() * 99 / 100]);
            return 0;
        }
    }
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
}
