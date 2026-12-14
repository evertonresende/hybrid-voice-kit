# Milestones outside round 1

M1 and M5 are not built in this repository in round 1. This page keeps the
record of each. The round-1 plan and the day-by-day record of the work are in
[PLAN.md](PLAN.md), the engineering log.

## M1 record

- **What M1 is.** The idea document of `0605551` defines M1 as publishing the pt-BR wake word trainer in its own repository, under Apache 2.0, in Python. This repository does not name or link that one (AGENTS.md).
- **Published.** `gh api` on 2026-11-29 showed that repository public, with the Apache-2.0 licence.
- **What ran**, as its public README records it, read through `gh api` on 2026-11-29 at commit `51a9cc3c9371a6b4464590b4d8e436b7f12a1869`, the last commit that changed that file: one example word ran end to end on a Colab GPU runtime on 2026-11-28 (synthetic utterances of the word, the training of a small detection head, and an evaluation on synthetic voices that the training never saw), and the export for mobile runtimes was checked against the reference models on the CPU of that runtime.
- **Not run**, by the same README: a measurement with real people. It records no run on a phone.
- So the README calls M1 `done` as a published trainer that ran on synthetic voices, and makes no phone claim for it.
- **Wake word v2.** On 2026-12-01 the owner approved the start of the wake word v2 (D-W6). The second head (`artifacts/wake_v2/head.onnx`, SHA-256 `e8f8617353694b9b00bcf00a04b4d44ba53c45e7d0e3013c033cc4a078e3809d`) was trained at commit `af6037396b8dd8f549bdf42f32d08573274effbf` (2026-12-04 UTC) and evaluated in the final v2 run at commit `bbaf5831235ac845d320854521fbfee7401d7aa4` (2026-12-14 UTC, Colab Tesla T4, upstream `v0.5.1` feature models; results summarized in [BENCHMARKS.md](BENCHMARKS.md#wake-word-head)). On 2026-12-14, T32b ran this head inside the M4 reference loop (`--wake real`, `e16c698038eb89b7d7820522e04d0a2ff1bb0c94`, [m4-run.json](../benchmarks/results/m4-run.json)) as latency and integration evidence only (D-W1, D-W5). Real people and phone runs remain `not run`.
- **Round 2 commercial wake word (`P1`).** On 2026-12-14 the owner approved `microWakeWord` (Apache-2.0; `kissfft` BSD-3-Clause) as the commercially shippable replacement for the `measuring only` feature models (`R2-A1`–`R2-A3` in [PLAN.md](PLAN.md#round-2-commercial-on-device-voice-stack-and-post-round-1-backlog)). Real human-voice wake word validation (`P1`, local recordings outside git) remains `not run` and depends on `R2-A2`/`R2-A3`.

## M4 mobile prototype

- A thin mobile prototype (`P4` in [PLAN.md](PLAN.md#post-round-1-backlog-p1p5)) is `not started`. It depends on Round 2 Priority 1 (commercial wake word + GPL-free pt-BR TTS), `P2` (real Android phone STT measurement), and `P3` (`decision_v1` ONNX export).

## M5 scope

- M5 is an event API shaped like a realtime speech API, from the idea document of `0605551`. It is out of round 1 (the top of [PLAN.md](PLAN.md)) and tracked as `P5` in [PLAN.md](PLAN.md#post-round-1-backlog-p1p5); it is `not started` and blocked by `P4`.
