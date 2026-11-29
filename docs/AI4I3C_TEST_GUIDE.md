# AI4i.3c — Dynamic speed-aware reward experiment

Install over AI4i.3b. No DLL rebuild or navigation changes. Preserve the v3 stable and item-experimental checkpoints. The opt-in `--dynamic-speed-rewards` requires `--st-effects`, which already requires `--item-profiles`, stable Q mode and an explicit checkpoint.

First training run (Windows cmd, from AI-Kart-WII):

```cmd
python -m ai_kart_wii trial-drive --q-learning --enable-input --track-id 0x0c --szs-dir "..\..\..\..\GameManagerSolution\bin\Debug\net10.0\games\MTW\DEV\szs" --max-steer 0.75 --epsilon 0.15 --item-vision --item-profiles --st-effects --dynamic-speed-rewards --own-team blue --q-file "ai_kart_wii\training\models\kart_q_st_dynamic_v5.json" --q-warm-start "ai_kart_wii\training\models\kart_q_items_experimental.json"
```

Type ARM. Warm start imports the v3 Q values, resets counters and saves a separate v5 schema. Use an unused destination for the first run; subsequent runs omit `--q-warm-start`. Evaluation of the saved v5 uses `--q-evaluate` and omits warm start. To revert, remove `--dynamic-speed-rewards` and select the original v3 checkpoint; to restore baseline also remove `--st-effects` and `--item-profiles`.

The reward subtracts the same progress, lateral, idle, and low-speed penalties as before, plus a momentum penalty `0.006 * clamp(previous_speed - current_speed - C - 5, 0, 100)`. C is zero unless a valid Q-action window contains an inked or shock onset and a net SoftSpeedLimit decline. C is bounded by measured speed loss, net limit loss, and limit loss since immediately before onset. Ambiguous windows (boost, Star, Mega, Crush, airborne, respawn, invalid values, effect expiration, or sample gap over 12 frames) get no credit. Duplicate frames do not advance evidence. Bullet suppression, recovery, profile modification and other existing transition boundaries remain unchanged. The absolute low-speed penalty is intentionally retained, even when the imposed limit is below 60. Distance-tier changes alone do not earn credit; simultaneous collision and effect onset cannot always be disambiguated. No state or action change.

CSV: `dynamic_speed_rewards` indicates mode; `q_external_speed_loss` is the credit at the last completed Q update (not a per-row new event; deduplicate by Q-update counter and epoch). `speed_penalty` includes the unchanged low-speed component. `expected_base_speed_estimate` remains diagnostic and now defaults to a 0.80 ink multiplier, overridden by valid EVA data. Course length is not required for the reward.

Recorded example from 2026-11-26 16:02:36, frames 2776–2782 during existing shock: speed 56.097→45.097, limit 58.62584→45.0968, ink byte 0→1. A synthetic window using these recorded samples gives C=11.0, momentum penalty 0 instead of 0.036; this is an illustrative sub-window, not a full replay of the Q action. Local tests: 152 passed, 2 skipped. Live validation of the new reward is pending.
