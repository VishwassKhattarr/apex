# Study guide: Apex

| Order | File | What to take from it | Rewrite it? |
|---|---|---|---|
| 1 | `sim/simulator.cpp`, `step` | the car's physics | **Yes** |
| 2 | `sim/simulator.cpp`, `beam` | where a ray hits a wall | Yes |
| 3 | `apex/rules.py` | the opponent | Yes, it is short |
| 4 | `apex/ppo.py`, `advantages` | how good was an action? | **Yes** |
| 5 | `apex/ppo.py`, `train` | the whole algorithm | **Yes, step 2** |
| 6 | `sim/fleet.cpp` | the same thread pool idea as ConcurrentETL and Taar | Read |
| 7 | `sim/policy.h` | a neural network in 20 lines of C++ | Yes |

## PPO in plain words

1. **Drive** with the current policy and write everything down.
2. **Judge** each action: did it go better or worse than the critic expected? That is the *advantage*.
3. **Adjust:** make better-than-expected actions more likely, but never move far from the policy that collected the data. That limit is the *clip*.
4. Throw the data away and start again.

**Actor:** picks the action. **Critic:** guesses how much reward is still to come.

## Remember these

- **ratio** = new probability / old probability. Clipping it to 0.8 to 1.2 stops one update from wrecking the policy.
- **gamma** = 0.995: a reward 10 seconds away counts for about 37%. It decides how far ahead the car plans.
- **Crash or time-out?** After a crash the future is worth 0. After a time-out the road goes on, so the critic's guess still counts. Mixing these up is a very common bug.
- **Friction circle:** turning force and braking force share one amount of grip.

## Why each choice, and what else was possible

**Own simulator.** 260,000 steps per second, and you can explain every line. *Alternative:* CARLA, which looks real but is far heavier and slower.

**PPO.** Stable and simple. *Alternative:* SAC, which learns from old data too and needs fewer steps, but has more parts. When simulation is this cheap, that matters less.

**A tuned rule-based driver.** Without it, "18.5 m/s" means nothing. Comparing with a weak opponent would look better and prove nothing.

**Three seeds.** Seed 3 crashes four times as often as seeds 1 and 2, with the same code. One run would have hidden that.

## What went wrong: the interview story

All of these were measured on the tuning tracks.

| Step | Clean runs | What I learned |
|---|---|---|
| First version | 30 to 52% | Fast but reckless. A crash cost too little |
| Crash cost raised during training | 91% | Better, and level with the rules on speed |
| Denser sensors straight ahead | 90 to 91% | Helped the rules more than the agent |
| Scaled the inputs | up to 97%, but slower | "2 m from a wall" had looked almost like "5 m" |
| Constant crash cost instead | 99% | The rising cost had only been covering for the input problem |

Shrinking the random noise much further made it worse. A higher learning rate made training blow up. Both were dropped.

## Questions an interviewer may ask

1. Why does the learned driver lose to the rules, and what would you try next?
2. Why is it wrong to pick the best agent using the test tracks?
3. Why does the thread count not change the results?
4. What would break first on a real car?
5. Why is a GPU no help here?

## Make it yours

- **Easy:** run `drive` on your Raspberry Pi and add the time to the README
- **Medium:** add sensor noise, and see which driver suffers more
- **Hard:** start from the rules and let the agent learn only a correction. This may be the way to beat them
