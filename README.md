# Apex

A racing car that learns to drive from scratch. The simulator is multithreaded C++, the learning algorithm (PPO) is written out in PyTorch, and the trained driver runs in plain C++ in about 4 microseconds per decision.

**[Watch it drive in your browser](https://vishwasskhattarr.github.io/apex/)**

![One lap by each driver](docs/lap.png)

The car has 11 distance sensors and limited tyre grip. Turning and braking share that grip, so arriving too fast means running wide, and the car has to learn to brake *before* the bend.

## Results

Each driver had one 60-second attempt on each of 500 tracks that were never used for training or tuning. The learned driver was trained three times from different random seeds.

| Driver | Runs without a crash | Average speed | Lap time compared with rules |
|---|---|---|---|
| Rules, tuned | 97.2% | 19.1 m/s | |
| Learned, seed 1 | **98.4%** | 18.5 m/s | 3.3% slower |
| Learned, seed 2 | **98.4%** | 18.5 m/s | 3.4% slower |
| Learned, seed 3 | 92.0% | 18.6 m/s | 2.8% slower |

The learned scores move by about one point from rounding alone. Adding noise of 0.000001 to the sensors of seed 1 gave 97.2% to 98.4%, and the C++ version of the same agent gets 97.8%. So seeds 1 and 2 and the rules are equally reliable.

**The learned driver does not beat the rules.** Two of three agents are about as reliable, and all are around 3% slower. The rules are a strong opponent: they use the physics formula for stopping distance, and 150 rounds of automatic tuning. The agent got the same sensors, a reward for distance and a penalty for crashing, and had to discover braking by itself.

![Training](docs/training.png)

## How it works

```
 C++ simulator, 256 cars ──sensors, rewards──▶ PPO in PyTorch
 (thread pool)           ◀──steer, throttle───  (learns)
                                                   │ export, 21 KB
                                                   ▼
                                      C++ driver, no Python needed
```

- **Tracks** are generated from a seed, so training has a million different ones
- **Three separate sets of tracks:** for training, for tuning, and for the final test
- **Simulator speed:** about 260,000 steps per second on 2 CPU cores
- **Training:** 12 million steps, about 8 minutes on one CPU core. A GPU is not needed, because the network is tiny

## Run it

Needs Linux or WSL, CMake, a C++17 compiler and Python 3.10 or newer.

```bash
cmake -S . -B build && cmake --build build
pip install numpy torch matplotlib pytest

./build/drive results/agent_1.bin 20000003     # drive one track in C++
python -m apex.evaluate                        # the table above
python -m apex.ppo --seed 4                    # train a new driver
python -m apex.export results/agent_4.pt results/agent_4.bin
python -m pytest tests
```

The browser demo is in `web/`. `web/build.sh` compiles the same simulator and agent to WebAssembly.

On a Raspberry Pi, only the first line and `./build/drive` are needed. It prints the decision time. This has not been measured on a Pi yet.

## Limits

- Simple 2D physics: no weight transfer, no tyre temperature, no other cars
- The sensors are exact. Real ones have noise and delay
- The agent sees one moment at a time and has no memory
