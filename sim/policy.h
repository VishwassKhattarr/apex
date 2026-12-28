#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace apex {

// Runs the trained network without PyTorch: three layers, tanh in between.
// File: number of layers, then for each layer its inputs, outputs, weights, biases.
class Policy {
public:
    explicit Policy(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        const int layers = read_int(in);
        if (!in || layers < 1 || layers > 16) throw std::runtime_error("cannot read " + path);
        for (int l = 0; l < layers; ++l) {
            Layer layer;
            layer.in = read_int(in);
            layer.out = read_int(in);
            if (!in || layer.in < 1 || layer.out < 1 || layer.in > 4096 || layer.out > 4096)
                throw std::runtime_error("bad layer in " + path);
            layer.weights.resize(static_cast<std::size_t>(layer.in) * layer.out);
            layer.bias.resize(layer.out);
            in.read(reinterpret_cast<char*>(layer.weights.data()), layer.weights.size() * sizeof(float));
            in.read(reinterpret_cast<char*>(layer.bias.data()), layer.bias.size() * sizeof(float));
            if (!in) throw std::runtime_error("file is too short: " + path);
            if (l > 0 && layers_.back().out != layer.in) throw std::runtime_error("layers do not fit together");
            layers_.push_back(std::move(layer));
        }
    }

    int inputs() const { return layers_.front().in; }
    int outputs() const { return layers_.back().out; }

    const std::vector<float>& act(const float* obs) {
        now_.assign(obs, obs + inputs());
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const Layer& layer = layers_[l];
            next_.assign(layer.out, 0);
            for (int o = 0; o < layer.out; ++o) {
                float sum = layer.bias[o];
                for (int i = 0; i < layer.in; ++i) sum += layer.weights[o * layer.in + i] * now_[i];
                next_[o] = l + 1 < layers_.size() ? std::tanh(sum) : std::clamp(sum, -1.0f, 1.0f);
            }
            std::swap(now_, next_);
        }
        return now_;
    }

private:
    struct Layer {
        int in = 0, out = 0;
        std::vector<float> weights, bias;
    };
    static int read_int(std::ifstream& in) {
        int v = 0;
        in.read(reinterpret_cast<char*>(&v), sizeof v);
        return v;
    }
    std::vector<Layer> layers_;
    std::vector<float> now_, next_;
};

}  // namespace apex
