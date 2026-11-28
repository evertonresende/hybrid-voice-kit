# Decision model (M3 v0)

Status: **M3 v0, measured on 2026-11-28.** One run exists, on a Colab Tesla T4,
and its JSON is committed at [decision_v0.json](../benchmarks/results/decision_v0.json).
Every number below comes from that file, or from a command this page names with
its date and its machine. Nothing here is a phone measurement, and nothing here
is a promise about real traffic.

The tables in the Results, Confusion matrix, Reliability and worst-errors
sections are rendered by `src/hybrid_voice_kit/decision/report.py` from the JSON
itself. `tests/test_decision_report.py` fails when the block in this page and
the output of that module disagree.

Rule from the plan (principle 3): a number goes in the docs only with the run
that produced it. Anything not executed is written as `not run`.

## 1. The intents

The list is closed, and its order is the label index of the head:

| Index | Intent | Meaning |
|---|---|---|
| 0 | `set_timer` | The speaker asks for a countdown or an alarm to be set. |
| 1 | `play_music` | The speaker asks to play or resume music. |
| 2 | `order_status` | The speaker asks where a placed order is. |
| 3 | `talk_to_support` | The speaker asks to talk to a person about a problem. |
| 4 | `other` | Anything else: no request, an unsupported ask, or a near-miss. |

`other` is last on purpose: a turn whose top intent is `other` always goes to
the server, so the routing rule in §5 only has to look at the other four.

## 2. The data

**Generator.** The training data is generated from hand-written templates, one
set per intent, in `src/hybrid_voice_kit/decision/dataset.py`. A template may
hold slots (`{duration}`, `{genre}`, `{playlist}`, `{order}`, `{topic}`), and
the slot values are generic: durations, music genres, four-digit order numbers
and support topics. Each template expands into up to `VARIANTS_PER_TEMPLATE`
surfaces, which the module sets to 4 (printed by the command below): lowercase,
no punctuation, numbers as words or as digits, and optionally the accents
dropped. The texts are synthetic: no real person, brand or place was recorded
to build them.

Reproducibility has three fixed rules: every draw uses a seeded `random.Random`
built from the seed and the template id; the validation split is by template
id, stratified by intent, so a template is never in both splits; and a text may
appear only once, so a validation text never equals a train text after
normalisation.

**Sizes.** From the JSON: 271 train rows, 66 validation rows and 179 test rows.
The template and row counts below come from a local command, run on the local
machine on 2026-11-28 at `178590a` (Linux x86_64, 8 cores):

```bash
.venv/bin/python -c 'from collections import Counter; from hybrid_voice_kit.decision.dataset import TEMPLATES, VARIANTS_PER_TEMPLATE, generate; import json; tr, va = generate(0); print(len(TEMPLATES), dict(Counter(t.intent for t in TEMPLATES))); print(len(tr), len(va)); print(VARIANTS_PER_TEMPLATE); print(dict(Counter(r["intent"] for r in tr)), dict(Counter(r["intent"] for r in va))); print(dict(Counter(x["intent"] for x in map(json.loads, open("eval/decision_v0_test.jsonl")))))'
```

Its output:

```text
121 {'set_timer': 19, 'play_music': 18, 'order_status': 17, 'talk_to_support': 25, 'other': 42}
271 66
4
{'set_timer': 60, 'play_music': 51, 'order_status': 53, 'talk_to_support': 37, 'other': 70} {'set_timer': 16, 'play_music': 11, 'order_status': 7, 'talk_to_support': 13, 'other': 19}
{'set_timer': 31, 'play_music': 31, 'order_status': 31, 'talk_to_support': 31, 'other': 55}
```

**Test set.** The 179 test rows are hand-written, in
[eval/decision_v0_test.jsonl](../eval/decision_v0_test.jsonl), and they are not
generator output: `tests/test_eval_set.py` checks that no line equals a
generated text for seeds 0, 1 and 2 and that no line matches a template
skeleton. The set has 31 rows for each known intent and 55 for `other`. Of
those 55, 27 name a domain of the closed list and are near-misses; on the local
machine on 2026-11-28 at `178590a` this command printed `55 27`:

```bash
.venv/bin/python -c 'from tests.test_eval_set import read_eval_set, is_near_miss; r = [x for x in read_eval_set() if x["intent"] == "other"]; print(len(r), sum(is_near_miss(x) for x in r))'
```

So the test set and the validation split come from different writers, not just
different splits.

`order_status` is one intent where the two writers can be compared on one word.
On the local machine on 2026-11-28 at `178590a` (Linux x86_64, 8 cores), this
command printed `17 17 53 53 15 31 ['set_timer']`:

```bash
.venv/bin/python -c 'from hybrid_voice_kit.decision.dataset import TEMPLATES, generate; import json; tr, _ = generate(0); t = [x for x in TEMPLATES if x.intent == "order_status"]; r = [x for x in tr if x["intent"] == "order_status"]; e = [json.loads(l) for l in open("eval/decision_v0_test.jsonl")]; e = [x for x in e if x["intent"] == "order_status"]; print(sum("pedido" in x.text for x in t), len(t), sum("pedido" in x["text"] for x in r), len(r), sum("pedido" in x["text"] for x in e), len(e), sorted({x["intent"] for x in tr[:50]}))'
```

That is: all 17 `order_status` templates and all 53 `order_status` train rows
contain the word `pedido`, against 15 of the 31 `order_status` test rows, and
the first 50 train rows are all `set_timer`. This page does not say that the
word causes the errors of §6; no run measured what the head uses.

## 3. The model

**Backbone.** `Qwen/Qwen2.5-0.5B-Instruct`, pinned at revision
`7ae557604adf67be50417f59c2c2f167def9a775`, frozen. The backbone is never
fine-tuned: the whole trained artifact is the head. Its licence is row
`qwen2.5-0.5b-instruct` in [THIRD_PARTY.md](../THIRD_PARTY.md).

**Prompt.** One fixed prompt for every row, so the only thing that varies is
the text:

```text
Classifique o pedido do usuário em uma destas intenções: {intents}.
Pedido: {text}
Intenção:
```

**Pooling.** `mean_last_hidden_state`: the mean of the last hidden state over
the real tokens of the row, with padding masked out. The feature vector is 896
wide, which is the hidden size of the backbone.

**Head.** Multinomial logistic regression with an L2 penalty of 0.0001, fitted
in numpy by full-batch gradient descent with a backtracking line search. It
writes one probability per intent of the closed list. The artifact is two
arrays, `weights` (896 × 5) and `bias` (5): `head.npz` is 36,388 B and the
directory is 36,979 B, from `du -b artifacts/decision_v0/` and
`ls -l artifacts/decision_v0/` on the local machine on 2026-11-28.

- [artifacts/decision_v0/head.npz](../artifacts/decision_v0/head.npz);
- [artifacts/decision_v0/config.json](../artifacts/decision_v0/config.json),
  with the backbone id and revision, the feature size, T and τ.

The two hyper-parameters are fitted on validation only: the temperature of the
calibration and the routing threshold τ of §5. The test set is scored once,
with the T and the τ that validation chose (principle 6). The run records no
validation metric, so this page does not state one.

## 4. The run

| Field | Value |
|---|---|
| Date (UTC) | `2026-11-28T13:19:31Z` |
| Machine | Colab, Tesla T4, Intel(R) Xeon(R) CPU @ 2.00GHz, 2 cores, 12,975 MB RAM |
| Python | 3.13.16 |
| Packages | numpy 2.4.6, torch 2.15.0, transformers 5.24.1 |
| Git SHA | `e26c06fc992bf88e4fb1660bb67a57eb72cae9b5`, `git_dirty` false |
| Command | `python -m hybrid_voice_kit.decision.train --backbone qwen2.5-0.5b-instruct --data data/decision_v0 --out-dir out/decision_v0 --result out/results/decision_v0.json` |

The run is the second T16b attempt (T16c), the `full` branch of
`colab/m3_train.sh`, which runs `python -m hybrid_voice_kit.decision.train` with
the arguments above. Its result JSON,
`benchmarks/results/decision_v0.json`, is committed unchanged: `sha256sum`
gives `e5839510708d98555d0dde48768f0a4731601977246e0ea951895314bfce8544`, which
is the value the same command printed in the T16b hand-over, on
`out/results/decision_v0.json` (line 229 of the cell log `t16b.log`), and again
on the committed copy (`sha256sum benchmarks/results/decision_v0.json`, run on
the local machine on 2026-11-28). The `head.path` and `head.config` strings
inside it keep the paths the run wrote, while the files themselves are copied
under `artifacts/decision_v0/`.

## 5. Results

T is 0.6872, inside the bounds of the search (`temperature.hit` is null), and
the `warnings` list of the JSON is empty. The ECE rose after scaling, and the
phone precision is below the target; the notes under the table are rendered
from the JSON and say only that.

<!-- report:begin -->

### Headline numbers

| Metric | Value |
|---|---|
| Test rows | 179 |
| Accuracy | 0.8101 |
| Macro-F1 | 0.7873 |
| Errors | 34 |
| ECE before temperature scaling | 0.1383 |
| ECE after temperature scaling | 0.1641 |
| Temperature T | 0.6872 |
| τ | 0.5505 |
| Turns kept on the phone | 102 (57.0%) |
| Turns sent to the server | 77 (43.0%) |
| Precision of the kept turns | 0.9216 |

ECE rose after temperature scaling. T = 0.6872 was fitted on validation; T < 1 sharpens the probabilities (T > 1 softens them). On test, the mean top probability went from 93.4% to 95.5%, against an accuracy of 81.0%.

A turn stays on the phone when its top intent is not `other` and its top probability is at least τ; every other turn goes to the server. τ is the smallest of those thresholds that met the target precision on validation.

94 of 102 kept turns were right (92.2%). The target 95.0% is met on validation, where τ was chosen; on test it is not.

### Confusion matrix

| true \ predicted | `set_timer` | `play_music` | `order_status` | `talk_to_support` | `other` |
|---|---|---|---|---|---|
| `set_timer` | 31 | 0 | 0 | 0 | 0 |
| `play_music` | 1 | 25 | 0 | 0 | 5 |
| `order_status` | 0 | 2 | 8 | 2 | 19 |
| `talk_to_support` | 0 | 0 | 0 | 31 | 0 |
| `other` | 1 | 2 | 2 | 0 | 50 |

The 19 `order_status` rows predicted as `other` go to the server, so they cost accuracy and coverage, not phone precision. The phone precision comes from the wrong predictions that are not `other` and that pass τ.

### Reliability before temperature scaling

| Bin | Interval | Count | Share | Mean confidence | Accuracy | Gap |
|---|---|---|---|---|---|---|
| 5 | [0.3333, 0.4000) | 2 | 1.1% | 0.3881 | 0.0000 | 0.3881 |
| 7 | [0.4667, 0.5333) | 4 | 2.2% | 0.5002 | 0.5000 | 0.0002 |
| 8 | [0.5333, 0.6000) | 5 | 2.8% | 0.5698 | 0.6000 | 0.0302 |
| 9 | [0.6000, 0.6667) | 3 | 1.7% | 0.6275 | 0.6667 | 0.0392 |
| 10 | [0.6667, 0.7333) | 5 | 2.8% | 0.6940 | 0.6000 | 0.0940 |
| 11 | [0.7333, 0.8000) | 5 | 2.8% | 0.7528 | 0.8000 | 0.0472 |
| 12 | [0.8000, 0.8667) | 5 | 2.8% | 0.8349 | 1.0000 | 0.1651 |
| 13 | [0.8667, 0.9333) | 12 | 6.7% | 0.8984 | 0.6667 | 0.2317 |
| 14 | [0.9333, 1.0000] | 138 | 77.1% | 0.9957 | 0.8551 | 0.1406 |

### Reliability after temperature scaling

| Bin | Interval | Count | Share | Mean confidence | Accuracy | Gap |
|---|---|---|---|---|---|---|
| 6 | [0.4000, 0.4667) | 2 | 1.1% | 0.4384 | 0.0000 | 0.4384 |
| 7 | [0.4667, 0.5333) | 1 | 0.6% | 0.5106 | 1.0000 | 0.4894 |
| 8 | [0.5333, 0.6000) | 5 | 2.8% | 0.5795 | 0.4000 | 0.1795 |
| 9 | [0.6000, 0.6667) | 2 | 1.1% | 0.6355 | 1.0000 | 0.3645 |
| 10 | [0.6667, 0.7333) | 4 | 2.2% | 0.7215 | 0.5000 | 0.2215 |
| 11 | [0.7333, 0.8000) | 4 | 2.2% | 0.7793 | 0.5000 | 0.2793 |
| 12 | [0.8000, 0.8667) | 3 | 1.7% | 0.8498 | 0.6667 | 0.1832 |
| 13 | [0.8667, 0.9333) | 5 | 2.8% | 0.8918 | 1.0000 | 0.1082 |
| 14 | [0.9333, 1.0000] | 153 | 85.5% | 0.9954 | 0.8431 | 0.1523 |

### The ten worst test errors

| Text | True intent | Predicted | Confidence | Loss |
|---|---|---|---|---|
| em que pé está a entrega | `order_status` | `other` | 0.9999 | 16.5457 |
| quanto tempo até meu pacote chegar | `order_status` | `other` | 1.0000 | 16.3171 |
| me diz se a minha compra já saiu | `order_status` | `other` | 1.0000 | 16.0322 |
| queria acompanhar a entrega | `order_status` | `play_music` | 0.9828 | 15.2267 |
| alguém sabe se meu pedido atrasou | `order_status` | `other` | 1.0000 | 14.5285 |
| onde anda o pacote que eu comprei | `order_status` | `other` | 1.0000 | 13.0411 |
| segue do ponto onde pausou | `play_music` | `other` | 1.0000 | 12.9911 |
| o que houve com a minha encomenda | `order_status` | `other` | 1.0000 | 12.6869 |
| qual a previsão de chegada da minha compra | `order_status` | `other` | 1.0000 | 12.5940 |
| quando sai a entrega do meu pedido | `order_status` | `other` | 0.9997 | 11.6877 |

<!-- report:end -->

τ is chosen by `pick_threshold` on validation: the candidates are the top
probabilities of the validation turns whose top intent is not `other`, and the
chosen τ is the smallest one whose kept turns are right at least 95% of the
time. The number in the table is that τ, not a value touched by the test set.

## 6. Reading the results

**The ECE rose.** `ece_after` is above `ece_before`, so on this test the
temperature fitted on validation does not hold. T is below 1, and a T below 1
sharpens the probabilities rather than softening them; the note above gives the
mean top probability on both sides of the scaling against the accuracy. This
page does not say that the scaling improved calibration, because on this test
it did not, and it does not say why validation picked a T below 1: the run
records no validation metric to check that against.

**The phone precision is below the target.** The 95% target is met on
validation by construction, where τ was chosen. On test it is not, and the note
above gives the count of right turns against the count of kept turns. The
precision here is a measurement on a hand-written test set, not a rate on real
traffic: nothing in this run measured real traffic, so no number here is a
claim about production. No significance test of 0.9216 against 0.95 ran: this
page has one test set of 179 rows and no second draw to compare it with.

**Where the `order_status` errors go.** The confusion matrix shows them mostly
predicted as `other`. Those turns are routed to the server, so they cost
accuracy and coverage, not phone precision. The precision of the kept turns
comes from the wrong predictions that are not `other` and that pass τ.

**No re-tuning from these numbers.** Principle 6 forbids fitting T or τ again,
or changing the templates or the validation split, because a test error was
seen. The numbers above are the result of v0, not a starting point for a second
fit on the same test set. A v1 generator would need a new hand-written test
set, and that is out of round 1.

## 7. Limits

- **The training data is synthetic.** Every train and validation row comes from
  a template, so the split by template id measures how the head generalises to
  held-out templates of the same generator, not to a person speaking.
- **The test set is written by an agent, not collected.** It is hand-written and
  kept out of the generator's reach, but it is not a recording of users, and
  its wording is one writer's idea of how people ask.
- **No real STT errors.** The rows are clean text. The STT stage of the pipeline
  will hand the head transcripts with substitutions and deletions, and this run
  measured none of that effect.
- **No phone export.** There is no runtime for the head on a phone yet. The
  artifact is a numpy `.npz`, and turning it into an on-device model is not part
  of this task.
- **Validation and test come from different writers.** T and τ were fitted on
  held-out templates of the same generator as train, while the test set is
  hand-written. On this test the parameters chosen on validation do not hold:
  the ECE rose and the phone precision is below the target.
- **One run, one machine.** All of it is one Colab T4 run. There is no second
  seed, no second backbone and no repeat measure to state a margin from.

## 8. How to reproduce the page

```bash
.venv/bin/python -m hybrid_voice_kit.decision.report
```

It prints the block between the two markers of §5, read from
`benchmarks/results/decision_v0.json` and from nothing else.
`.venv/bin/python -m pytest -q tests/test_decision_report.py` checks that the
block in this page equals that output.
