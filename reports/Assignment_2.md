# Assignment 2: Reinforcement learning

**Author:** Vadim Poponnikov  
**Group:** AA-03  
**Email:** v.poponnikov@innopolis.university

## 1. Experimental setup and model

The experiment trains a policy to drive the vehicle from Assignment 1 to the goal. The policy receives the 26 observation values and outputs acceleration and steering inputs. An episode ends at the goal, on collision, or after 600 steps. The reward includes route progress, control penalties, and the final outcome.

The experiments use map 0. At reset, the starting position changes by up to 0.15 units, heading changes by up to 0.12 radians, and moving obstacles are advanced by a random time between zero and eight seconds. Evaluation uses separate random keys for 32 new resets on the same map. This tests small changes in the starting conditions, rather than driving on an unseen map.

The implementation uses [Proximal Policy Optimization (PPO), Schulman et al. (2017)](https://arxiv.org/abs/1707.06347) in `src/algorithms/ppo.py`. There are two neural networks:

- The actor chooses acceleration and steering. It outputs the means of two Gaussian distributions, with learned standard deviations. During training, actions are sampled to allow exploration. Applying tanh keeps each input between -1 and 1. The probability calculation accounts for this transformation.
- The critic estimates the expected discounted return from an observation. This estimate helps judge whether an action led to a better result than expected.

Each network has two hidden layers of 64 units with tanh activations. The actor has two output means, and the critic has one output value. Evaluation uses tanh of the actor's means, so it does not add action sampling noise.

PPO first collects trajectories with the current policy. It then uses these observations, actions, and rewards for several training passes. Its clipped objective is:

$$
L=\mathbb{E}_t\left[\min\left(\rho_t A_t,
\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\right)\right],
\qquad
\rho_t=\frac{\pi_\theta(u_t\mid o_t)}{\pi_{\mathrm{old}}(u_t\mid o_t)}.
$$

Here, $A_t$ is the estimated advantage of the action, and $\rho_t$ compares its probability under the updated and previous policies. Clipping reduces the incentive to make a large policy change from one batch. The critic is trained with a clipped value loss. A small exploration bonus uses the Gaussian entropy before tanh, rather than the exact entropy of the final bounded actions.

Advantage estimates use [generalized advantage estimation, Schulman et al.](https://arxiv.org/abs/1506.02438), with discount 0.99 and parameter 0.95. At a goal or collision, there is no next-state value. At a time limit, the critic estimates the value of the final observation before reset. Advantage calculation stops across every reset, so rewards from different episodes are not mixed.

| Setting | Value |
| --- | --- |
| Training seed | 7 |
| Parallel environments | 32 |
| Steps collected per environment | 128 per rollout |
| Total batch size | 4,096 transitions |
| Training budgets | 524,288 and 2,097,152 transitions |
| PPO passes per rollout | 4 |
| Minibatches per pass | 4, with 1,024 transitions each |
| Learning rate | 0.0003, using Adam |
| Discount / GAE parameter | 0.99 / 0.95 |
| PPO clipping value | 0.2 |
| Value loss / exploration coefficients | 0.5 / 0.001 |
| Gradient norm limit | 0.5 |

The two runs start from the same network weights and use the same settings. Only the training budget changes. The route from the environment helps through the observation and reward; there is no imitation-learning stage or hand-written teacher policy.

## 2. Computational optimizations

Both the environment and the networks use JAX. `vmap` runs the 32 environments as a batch. `lax.scan` handles repeated rollout steps, advantage calculation, and training passes. `jit` compiles these operations, reducing the amount of work handled by Python during training. These tools follow the approach described in the [JAX documentation](https://docs.jax.dev/en/latest/jit-compilation.html).

Arrays keep the same shapes during a run, and calculations use float32. The route is planned once when the environment is initialized. Observation scaling uses fixed ranges, so no running normalization statistics are needed. Training copies summary statistics to the CPU-side Python code once per update, rather than copying every observation.

The short run took 29.28 seconds, or about 17,908 transitions per second. The long run took 107.34 seconds, or about 19,537 transitions per second. These are recorded CPU training-loop times, including rollout and update compilation. They exclude installation, initial environment and network construction, evaluation, and video recording. Different hardware can give different times. The run used Python 3.12.13, JAX 0.12.0.1, and NumPy 2.5.4 on Windows 11; exact dependencies are in `requirements.txt`.

## 3. Reflection

I'm glad I had a reinforcement learning course this semester. I was already familiar with the basics, so it was easier to follow what PPO was doing. For example, I could see how the critic's estimate helps the actor tell if an action turned out better than expected.

I had to be a bit careful with how PPO handles the car's actions. The policy samples acceleration and steering and uses `tanh` to keep both values between -1 and 1. I had to account for that when I worked out the log probabilities. I kept the original samples so I could compare the old and current policies on the same actions. I also tried some large samples to check that the log probability and its gradient stayed finite.

I also had to figure out how to reset the cars in JAX. I was running 32 environments together, and they could finish on different steps. The arrays in `lax.scan` had to keep the same shape, so I used a mask to reset the cars that had finished and let the others keep going.

Timeouts took a bit of care too. If the car reached the goal or crashed, I set the critic's next value to zero. If it ran out of time, I used the critic's estimate from the last observation before the reset. I cut off the advantage calculation at each reset to keep rewards from different episodes separate. I put a goal and a timeout in the same test batch to check both cases.

After the short run, the average return went up from about 2 to 112. The car still ran out of time in all 32 evaluation episodes. I tried training for longer with the same reward, seed, and PPO settings. This time, the car reached the goal in all 32 episodes. Seeing both runs made it clear to me why I needed to look at goals, crashes, and timeouts as well as the average return.

I got the same evaluation results when I loaded the saved model again. I tested it on one map and changed the starting conditions a little between episodes. Next time I'd like to try a few more maps and make bigger changes to the starting conditions.

## 4. Results and reproduction

All policies are evaluated deterministically on the same 32 resets, using evaluation seed 10000.

| Policy | Goals | Collisions | Timeouts | Mean return ± standard deviation | Mean steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before training | 0/32 | 0/32 | 32/32 | 2.076 ± 0.647 | 600.00 |
| After 524,288 transitions | 0/32 | 0/32 | 32/32 | 112.057 ± 1.776 | 600.00 |
| After 2,097,152 transitions | 32/32 | 0/32 | 0/32 | 188.998 ± 0.279 | 150.97 |

The final episodes took 150–152 steps, or 15.0–15.2 simulated seconds. There were no collisions in this evaluation. The result comes from one training seed and one map, so it does not establish performance on unseen maps.

The submitted results are:

- [Trained policy video](../artifacts/ppo/trained.mp4): reaches the goal in 150 steps, with return 188.616.
- [Untrained policy video](../artifacts/ppo/untrained.mp4): times out after 600 steps, with return 1.9135.
- [Final model checkpoint](../artifacts/ppo/checkpoint.npz) and [untrained model](../artifacts/ppo/initial.npz).
- [Final evaluation](../artifacts/ppo/evaluation.json), [training log](../artifacts/ppo/metrics.csv), and [configuration](../artifacts/ppo/config.json).
- [Short-run evaluation](../artifacts/ppo_524288/evaluation.json), [checkpoint](../artifacts/ppo_524288/checkpoint.npz), [training log](../artifacts/ppo_524288/metrics.csv), and [configuration](../artifacts/ppo_524288/config.json).

The two videos use the same direct reset key, 10000. Batch evaluation splits its seed into separate keys, so its first episode is not the video episode. Reloading the final checkpoint reproduces the saved evaluation exactly on this machine. The checkpoint stores the model weights and settings needed for replay. It does not store Adam's optimizer state for resuming training exactly.

After installing the dependencies as described in the [README](../readme.md), run these commands from the repository root to evaluate the saved model and recreate the videos:

```powershell
.venv\Scripts\python.exe src/algorithms/ppo.py evaluate --checkpoint artifacts/ppo/checkpoint.npz --episodes 32 --seed 10000 --output artifacts/ppo/evaluation_reproduced.json
.venv\Scripts\python.exe src/main.py --mode policy --checkpoint artifacts/ppo/checkpoint.npz --headless --seed 10000 --record artifacts/ppo/trained.mp4
.venv\Scripts\python.exe src/main.py --mode policy --checkpoint artifacts/ppo/initial.npz --headless --seed 10000 --record artifacts/ppo/untrained.mp4
```

To repeat training from the beginning:

```powershell
.venv\Scripts\python.exe src/algorithms/ppo.py train --steps 524288 --num-envs 32 --rollout-steps 128 --seed 7 --eval-episodes 32 --output artifacts/ppo_524288
.venv\Scripts\python.exe src/algorithms/ppo.py train --steps 2097152 --num-envs 32 --rollout-steps 128 --seed 7 --eval-episodes 32 --output artifacts/ppo
```

Omit `--headless` to watch the replay in a window. On Linux or macOS, replace `.venv\Scripts\python.exe` with `.venv/bin/python`. Small numerical differences are possible across systems.
