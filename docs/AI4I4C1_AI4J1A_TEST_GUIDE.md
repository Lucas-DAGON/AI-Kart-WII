# AI4i.4c.1 / AI4j.1a — item corrections and branch experiment

Overlay this patch on AI4i.4c. No DLL, SZS, Q-table or reward changes. Python tests only; live Dolphin validation pending.

## Item policy
- Opponent batches now request eight resources per slot (48 total for six enemies), adding RaceCompletion. Missing/invalid completion does not invalidate position tracking. Red Shell and Triple Red Shell require a fresh enemy with greater RaceCompletion, no physical-distance or direction constraint. Reevaluate each activation; no guarantee of actual homing target or cumulative progress semantics until live verified.
- Bob-omb: retain existing nearby-forward-target preference for diagnostic target selection; otherwise issue ordinary L pulse (`discard_bob_omb`). No special directional throwing input, no steering changes.
- Temporary invalid control cancels the pulse but preserves frame cooldown and last consumed visual observation. Verified race restart, epoch/slot change or frame rollback reset state. Bullet cooldown remains 90 frames. Star/Golden Mushroom still blocked in Bullet Bill.

## Route experiment
`--enph-branch 3:5` reorders the selected group's successor list on an in-memory copy before flattening. Invalid edges or source groups not on the default route are rejected. Requires explicit track, Q file, stable navigation, no warm start. Checkpoint schema adds track and branch signature (e.g. geometry-auto-st-reward-q-v5-branch-c-3-5); incompatible existing tables are rejected. The new route must train from scratch. Removing the flag and selecting the original table restores the default route.

00c.szs KMP rechecked: group 3 has successors 4 and 5, each leads to 6. Original path 0,1,3,4,6 has 145 points; alternative 0,1,3,5,6 has 146. Outer-lane association is inferred from user's screenshot and prior route observations; validate live. The route switch also changes halfpipe approach. No geometry-first planner, predictive safety or active opponent avoidance added.

CSV `enph_branch`, `opponent_observations` (race_completion), `item_policy_reason`, `item_target_slot` identify experiment. Compare original trained model in evaluation first for item changes, then train alternate route separately. Compare fall counts and section durations, with comparable item settings. No claim of matched training exposure.
