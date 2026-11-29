# AI4i.3b — ST effect validation

Opt in using `--st-effects --item-profiles --q-file <experimental checkpoint>` on AI4g. First run with `--q-evaluate`. Do not use geometry-first. Without `--st-effects` the existing control behavior is preserved.

Bullet speed 145 ±0.5 is based on the mod author's stated cap of 120 for ordinary boosts. Immediately suppress pad output and discard the pending Q transition at a candidate sample; confirm after 6 advancing frames, release after 6 advancing frames outside the band. Resume route acquisition and reset recovery. Missing/stale samples still obey the ordinary watchdog. Actual Dolphin behavior not yet tested.

The existing `BlooperCharacterInkTimer` reads a signed big-endian halfword at PlayerSub10+0x18E. Extract its high byte, matching the supplied `lbz`/`cmpwi 1`; do not confuse it with BlooperStateFlag at +0x190. Validate live. `BaseSpeed` and `SoftSpeedLimit` are already present in the supplied GameManager configuration. Optional reads are diagnostic only.

For actual slot-0 EVA floats, stop GameManager and run `python tools/add_st_memory_resources.py <path-to-active-memory.json>`; restart GameManager. The script adds two read-only resource definitions to the existing JSON and saves a backup. No DLL change required assuming the active config supports static resources as in the provided archive. Missing optional values are logged blank. EVA backup is logged for comparison, not assumed to be the incoming f31 in the ST branch.

The ST model uses the supplied assembly thresholds (6000, 12000, 25000) with factors 1.03 leader, 1.04, 1.05, 1.06, 1.10. Supply `--st-course-length <exact game course length>` to optionally read other players' race progress and compute the gap. Without that parameter, non-leading uninked expected speed is left blank. Inked estimate uses incoming base 80 and the valid EVA factor, or provisional 0.85 if unavailable. Additional modifiers are excluded. The diagnostics do not change the reward yet: `unexplained_speed_loss_estimate` is only recorded across nearby samples with no reported boost/timer effects. This is not an exact causal collision measure. Verify all fields against live telemetry before enabling reward compensation. No Q schema changes.

Test: obtain Bullet Bill, verify `bullet_suppressed=1`, neutral applied buttons/sticks and constant Q updates while active; check that A and steering resume after exit. For Blooper compare `inked_byte=1` with the black model and compare estimated and measured speed on straights. Send CSV. The original stable checkpoint should not be overwritten.
