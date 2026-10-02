# Penumbra-FHE — Build Roadmap

> A start-to-finish, task-level roadmap for building **Penumbra-FHE**: a library that loads
> ONNX models and runs encrypted inference on them over pluggable FHE backends — `tfhe-rs`
> today, `poulpy-ckks` in Phase 12.
>
> Read [`PROJECT.md`](./PROJECT.md) first — this roadmap assumes its architecture (the
> three-layer "narrow waist," the ~8-op vocabulary, the IR bridge, and the quantization +
> exactness invariant).

## How to use this document

- Work **top to bottom**. Each phase ends in a **working, demoable artifact** — you are
  never blocked on the whole system.
- Every task has a checkbox. Every phase has **Exit Criteria** — do not advance until they
  all pass.
- The **golden invariant** appears throughout: *encrypted output must match the
  quantized-cleartext output — bit-for-bit under TFHE, within the declared error bound under
  CKKS.* Wire it in early (Phase 2) and never let it regress.
- Effort estimates assume one developer new to FHE but comfortable with Rust + Python. They
  are relative, not promises.
- **Phase 12 is out of numeric order by design.** It forks off after Phase 9 and runs *ahead*
  of the still-unstarted Phases 10–11, because the scheme comparison it produces is the
  current priority. It was appended rather than inserted so that every existing "Phase N"
  citation — in these docs and in source comments — stays valid. See the dependency graph.
- **Phases 13–19 are the paper track.** They carry out a research paper comparing TFHE and
  CKKS, with Penumbra as the experimental platform. Every decision behind them — and the
  evidence, prior work, and guardrails — is recorded in [`docs/PAPER.md`](./docs/PAPER.md).
  **Read it before starting any of these phases.** Its decisions (D1–D21) are settled; only
  the owner can reopen one. The paper's LaTeX source lives in a separate repository; these
  phases hold only the library changes, measurements, and publication steps.

### Phase overview

| Phase | Goal | Headline artifact | Rough effort |
|---|---|---|---|
| 0 | Foundations & environment | Repo builds, CI green, hello-FHE runs | 1 week |
| 1 | TFHE primitives spike | Encrypt → LUT → decrypt in Rust | 1 week |
| 2 | Narrow waist, 3 ops | Encrypted logistic regression / 1-layer MNIST | 2 weeks |
| 3 | IR + serialization bridge | Python emits IR, Rust runs it | 1.5 weeks |
| 4 | Multi-layer CNN + bit-width | Encrypted small CNN on MNIST | 2.5 weeks |
| 5 | Quantization service | PTQ/QAT module, calibration | 2 weeks |
| 6 | ONNX front door | `load_onnx()` → validated IR | 2.5 weeks |
| 7 | Second use case (faces) | Face classifier, zero backend edits | 1.5 weeks |
| 8 | Op coverage expansion | Trees, more activations, pooling | 2 weeks |
| 9 | Ergonomics & PyO3 | One-call Python API, real bindings | 2 weeks |
| 10 | Performance & params | Profiling, PBS reduction, param tuning | 2 weeks |
| 11 | Hardening & release | Docs, tests, packaging, v1.0 | 2 weeks |
| 12 | Second backend (CKKS) & scheme comparison | Both backends run the same models under one harness; published comparison numbers | 4 weeks |
| 13 | Evidence audit | Every published number traceable; logreg timing contradiction explained | 1 week |
| 14 | TFHE linear-path spike + per-tensor radix width | Bit-exact TFHE with right-sized radix; before/after numbers | 2 weeks (time-boxed) |
| 15 | Harness & protocol hardening | Criterion-canonical latency, peak memory, PBS split, pre-declared CKKS bounds, security estimates | 2 weeks |
| 16 | Full runs & external calibration | Final results JSON on a frozen commit; Concrete-ML calibration row | 1 week |
| 17 | Paper writing | Complete draft within the venue page limit (separate repo) | 4–6 weeks (setup/related work alongside 14–16) |
| 18 | External review | Feedback from a professor and upstream maintainers, addressed | 2–4 weeks |
| 19 | Publication & artifact | ePrint preprint, Zenodo DOI, WAHC 2027 submission | 1 week + venue wait |

---

## Phase 0 — Foundations & Environment

**Goal:** A clean, reproducible repo where both the Rust runtime and Python front end build
and test in CI, with a trivial `tfhe-rs` program proving the toolchain works.

### Tasks

- [x] Create the repo skeleton from `PROJECT.md` §13 (`python/`, `runtime/`, `examples/`,
      `tests/`, `docs/`).
- [x] Initialize git; add `.gitignore` (Rust `target/`, Python `__pycache__/`, venv, ONNX
      artifacts, `*.fhe` files).
- [x] **Rust:** `cargo init --lib runtime/`; add `tfhe`, `serde`, `serde_json` to
      `Cargo.toml`. Confirm `cargo build` works.
- [x] **Python:** set up `pyproject.toml` managed with **`uv`** (project standard — not
      poetry); add `onnx`, `numpy`, `torch`, `brevitas`, `pytest`. Create
      `python/penumbra/__init__.py`.
- [x] Add the **Apache 2.0** `LICENSE` file.
- [x] Write a minimal `README.md` (one-paragraph pitch + "see PROJECT.md / ROADMAP.md").
- [x] **CI:** GitHub Actions (or equivalent) with two jobs — `cargo test` and `pytest`.
      Make both green on an empty placeholder test.
- [x] Add `rustfmt` + `clippy` (Rust) and `ruff` + `black` (Python) to CI; enforce on PRs.
- [x] Document the dev setup in `docs/DEVELOPMENT.md` (toolchain versions, how to build/test).

### Exit Criteria

- `cargo test` and `pytest` both pass in CI from a clean checkout.
- Linters run clean.
- A new contributor can follow `docs/DEVELOPMENT.md` to a working build.

### Pitfalls

- `tfhe-rs` needs a recent stable Rust and benefits from `--release` for any timing work
  (debug builds are *extremely* slow for FHE). Note this in docs now.

---

## Phase 1 — TFHE Primitives Spike

**Goal:** Internalize the `tfhe-rs` API and the two operations everything is built from:
**plaintext-weight arithmetic** (cheap) and **programmable bootstrapping / LUT** (expensive).
Throwaway exploration — but keep it as a reference example.

### Tasks

- [x] Read the `tfhe-rs` docs for the `shortint` and `integer` high-level APIs. Note the
      types you'll use for small quantized integers.
- [x] Spike A — **keygen + encrypt + decrypt**: generate client/server keys, encrypt a small
      integer, decrypt it back. Confirm round-trip.
- [x] Spike B — **plaintext-weight arithmetic**: multiply an encrypted integer by a *cleartext*
      scalar and add a cleartext bias. Decrypt; confirm correctness. (This is the `Linear`
      core.)
- [x] Spike C — **programmable bootstrapping / LUT**: build a lookup table (e.g. ReLU on a
      small integer range) and apply it to a ciphertext. Decrypt; confirm it matches the
      table. (This is the `Activation`/`Requant` core.)
- [x] Spike D — **bit-width experiment**: measure how PBS latency changes as you increase the
      precision (e.g. 2-bit vs 4-bit vs 6-bit vs 8-bit message). Record numbers in
      `docs/NOTES-tfhe.md`. This directly informs the bit-width budget design.
- [x] Write down, in `docs/NOTES-tfhe.md`: which concrete `tfhe-rs` types/params you chose,
      the default parameter profile, and the cost ratio between a LUT op and an add/mul.

### Exit Criteria

- You can confidently write, from memory, the four primitives: keygen, encrypt/decrypt,
  plaintext-weight mul+add, and LUT-via-PBS.
- You have empirical latency numbers for PBS at several bit-widths.

### Pitfalls

- Choosing too-large message precision early makes everything slow. Confirm small integers
  (≤ 6–8 bits) are your working range.
- `tfhe-rs` parameter sets bundle security + precision + noise; don't hand-roll — start from
  a provided default profile.

---

## Phase 2 — Narrow Waist with 3 Ops (Encrypted Logistic Regression)

**Goal:** Prove the entire end-to-end pipeline with the minimal op set — `Linear`,
`Activation(LUT)`, `Argmax`. This is the spine of the whole project. **Establish the golden
exactness test here.**

### Tasks

- [x] **Runtime — op trait:** define a Rust `Op` interface: takes encrypted inputs + server
      key, returns encrypted outputs. All ops implement it.
- [x] **Runtime — `Linear`:** matvec of encrypted inputs against plaintext weights + bias.
      Cheap (no PBS).
- [x] **Runtime — `Activation(LUT)`:** apply a provided lookup table via PBS. Start with
      sigmoid/ReLU on a small range.
- [x] **Runtime — `Argmax`:** return the index of the max over a small encrypted vector
      (LUT/compare-based). For a first cut, a 2-class threshold is fine.
- [x] **Runtime — eval loop:** a hardcoded sequence `Linear → Activation → Argmax` walking a
      `Vec<Op>`.
- [x] **Python — toy model:** train logistic regression (or a 1-layer net) on a 2-class
      subset of MNIST (e.g. 0 vs 1) with scikit-learn / PyTorch.
- [x] **Python — manual quantization:** by hand, quantize weights to small integers, compute
      scales, and build the activation LUT. (Automated in Phase 5 — manual is fine now.)
- [x] **Python — hand-write IR:** emit the model as a hardcoded structure (JSON or even
      in-code) the Rust side reads. (Real IR is Phase 3.)
- [x] **Cleartext reference:** implement the *quantized-integer* forward pass in plain Python
      (no FHE). This is the oracle.
- [x] **GOLDEN TEST:** assert FHE output == quantized-cleartext output, **bit-for-bit**, over
      a batch of test inputs. Wire into CI.
- [x] Measure and record end-to-end encrypted-inference latency for one sample.

### Exit Criteria

- Encrypted logistic regression classifies MNIST 0-vs-1 with the same labels as the
  quantized-cleartext model.
- The golden exactness test passes in CI.
- You can articulate the data flow: train → quantize → encrypt → eval → decrypt.

### Pitfalls

- If FHE ≠ cleartext, it is **never crypto noise** (TFHE is exact) — it's a quantization or
  indexing bug. Debug the cleartext path first.
- Keep precision tiny; correctness before speed.

---

## Phase 3 — The IR & Serialization Bridge

**Goal:** Replace the hardcoded model with a real, serializable **Intermediate Representation**
defined consistently on both sides. The IR is the product's backbone.

### Tasks

- [x] **Design the IR schema** (see `PROJECT.md` §7): a graph of op nodes, each with op type,
      input/output edges, attributes, quantized params (int weights, bias), scales/zero-points,
      and (for nonlinear ops) the precomputed LUT.
- [x] Start with **JSON** as the wire format (human-inspectable, easy to debug). Document the
      schema in `docs/IR-SPEC.md`.
- [x] **Python — `ir.py`:** data classes for nodes + graph; `to_json()` / `from_json()`.
- [x] **Rust — `ir.rs`:** mirror structs with `serde` deserialization. **Add a schema-version
      field** so format changes are detectable.
- [x] **Cross-language conformance test:** Python emits an IR file; Rust loads it; assert the
      op graph matches expectations. Run in CI (Python writes a fixture, Rust reads it).
- [x] **Refactor the eval loop** to consume the deserialized IR graph instead of a hardcoded
      `Vec` — walk nodes in topological order.
- [x] Re-run the Phase 2 logistic-regression example **through the IR** end to end; golden
      test must still pass.
- [x] Add a small `penumbra inspect model.fhe` debug command (Rust or Python) that prints the
      op graph + bit-widths for human inspection.

### Exit Criteria

- The Phase 2 model runs entirely from a serialized IR file — no hardcoded model anywhere.
- Python-emitted IR and Rust-consumed IR agree (conformance test green).
- Golden exactness test still passes.

### Pitfalls

- Keep the two IR definitions in lockstep. The schema-version field + conformance test is
  what prevents silent drift.
- Don't over-engineer the format yet (no binary format, no compression) — JSON until Phase 10.

---

## Phase 4 — Multi-Layer CNN + Bit-Width Budget

**Goal:** Add the ops needed for a real small CNN and implement the **automatic bit-width
management** that keeps multi-layer models feasible. This is where the hard engineering lives.

### Tasks

- [x] **Runtime — `Conv2d`:** MACs of encrypted input against plaintext kernel weights.
      Reuse the `Linear` plaintext-weight pattern.
- [x] **Runtime — `Pool`:** average pool (adds) and max pool (LUT/compare).
- [x] **Runtime — `Requant`:** rescale a wide accumulator back to a small integer via LUT.
- [x] **Runtime — `Add`:** ciphertext addition (for residuals).
- [x] **Bit-width tracker (Python):** for each op, compute output bit-width from inputs. A
      `Linear`/`Conv` over N terms grows the accumulator by ~`log2(N)` bits (see `PROJECT.md`
      §9).
- [x] **Automatic `Requant` insertion:** the compiler step inserts `Requant` nodes wherever
      accumulator bit-width exceeds the next op's LUT budget. Make this automatic, not manual.
- [x] **Budget enforcement:** emit a clear **error/warning** when required precision exceeds
      what the PBS/LUT can handle, naming the offending layer.
- [x] **Python — small CNN:** define a tiny conv net (e.g. 1–2 conv + pool + 1–2 dense) for
      10-class MNIST; quantize (still manual or semi-manual).
- [x] Run full 10-class MNIST encrypted inference end to end through the IR.
- [x] **Golden test extended:** FHE == quantized-cleartext for the CNN over a test batch.
- [x] Record accuracy (vs float model) and latency. Note the accuracy lost to quantization.

### Exit Criteria

- Encrypted small CNN classifies 10-class MNIST; labels match quantized-cleartext exactly.
- `Requant` is inserted automatically; over-budget models fail loudly with a useful message.
- Accuracy and latency are recorded in `docs/BENCHMARKS.md`.

### Pitfalls

- **Accumulator overflow is the #1 bug here.** A conv summing many products needs many bits;
  if you don't requantize, results wrap or the LUT range is wrong. The bit-width tracker must
  be correct.
- Max pool needs comparisons (LUT) — more expensive than average pool. Prefer average pool in
  early models.

---

## Phase 5 — Quantization Service

**Goal:** Turn quantization from a manual chore into a **library service**. Users supply a
trained model + calibration data; the library produces int weights, scales, and LUTs.

### Tasks

- [x] **Post-Training Quantization (PTQ):** given a trained float model + calibration data,
      compute per-tensor (then optionally per-channel) scales and zero-points; quantize
      weights to N bits.
- [x] **Calibration:** run calibration data through the model to observe activation ranges;
      choose activation scales. Support a configurable `n_bits`.
- [x] **LUT generation:** auto-generate the lookup table for each activation/requant from its
      function + the chosen input/output scales.
- [x] **Quantization-Aware Training (QAT) via Brevitas:** integrate Brevitas so users can
      train with simulated quantization and export to the same int-graph form. Provide a
      documented example.
- [x] **Accuracy harness:** a utility that reports float-accuracy vs quantized-accuracy vs
      FHE-accuracy on a test set, so users can see the quantization gap.
- [x] **Refactor Phases 2 & 4 examples** to use the quantization service instead of manual
      quantization. Golden test still passes.
- [x] Document quantization in `docs/QUANTIZATION.md`: PTQ vs QAT, choosing `n_bits`, the
      accuracy/speed tradeoff, and the bit-width budget link.

### Exit Criteria

- A user can call `model.quantize(calibration_data, n_bits=...)` and get a working int graph
  with no manual scale math.
- QAT path works end to end on at least one example.
- Quantized-cleartext still matches FHE exactly (the service didn't break the invariant).

### Pitfalls

- Per-tensor vs per-channel scales materially affect accuracy; start per-tensor, offer
  per-channel for weights.
- The LUT must be generated in the *quantized integer domain* consistent with the scales —
  an off-by-scale here silently wrecks accuracy.

---

## Phase 6 — The ONNX Front Door

**Goal:** The headline feature. `load_onnx()` parses an ONNX model, **validates** it against
the supported-op registry, quantizes it, and lowers it to IR. This is the inflection point
where Penumbra-FHE becomes a *library*, not a demo.

### Tasks

- [x] **Op registry:** a declarative table mapping supported ONNX ops → internal ops. Start
      with: `Gemm`/`MatMul` → `Linear`, `Conv` → `Conv2d`, `Relu`/`Sigmoid` → `Activation`,
      `MaxPool`/`AveragePool` → `Pool`, `Add` → `Add`, plus shape ops (`Reshape`, `Flatten`).
- [x] **Decide which ONNX ops are FHE-viable** before building the registry: an op is viable
      only if it reduces to your TFHE primitives (plaintext-weight arithmetic, adds, or a
      single-input LUT) within the bit-width budget. Document the rationale per op.
- [x] **Parser:** load ONNX with the `onnx` package; extract the graph, initializers
      (weights), and node attributes.
- [x] **Validator:** walk every node; if any op isn't in the registry, **fail at load time**
      with `"operator X (node 'name') not supported"`. List all unsupported ops at once, not
      one at a time.
- [x] **Lowering:** translate the validated ONNX graph into the internal IR graph, attaching
      quantized params + LUTs from the quantization service.
- [x] **Shape handling:** resolve tensor shapes (needed for bit-width tracking and conv/pool).
      Handle `Reshape`/`Flatten`/`Transpose` as no-ops or layout changes where possible.
- [x] **Round-trip test:** export a PyTorch model → ONNX → `load_onnx()` → IR → encrypted
      inference; assert labels match the original quantized model.
- [x] **Multi-framework test:** repeat with a scikit-learn model and (if feasible) a Keras
      model exported to ONNX, proving "train anywhere."
- [x] Document supported ops + constraints in `docs/SUPPORTED-OPS.md`. Be explicit about the
      bounded meaning of "any model" (`PROJECT.md` §10).

### Exit Criteria

- `load_onnx("model.onnx")` works for at least two models from two different frameworks.
- Unsupported ops fail loudly at load time with actionable messages (verified by a test that
  feeds an unsupported model).
- The documented supported-op list matches what the validator actually accepts (test this).

### Pitfalls

- ONNX has 150+ ops; **resist supporting more than you need.** Each op is real backend work.
- ONNX opset versions differ — pin a supported opset range and validate it.
- Shape inference is fiddly; lean on `onnx.shape_inference` before lowering.

---

## Phase 7 — Second Use Case (Faces): The Abstraction Validation

**Goal:** Add a completely different use case **without touching the Rust backend (Layers
1–2)**. This is the proof that the narrow waist holds.

### Tasks

- [x] Pick a **closed-set face classification** task (is this one of N enrolled people?) — a
      fixed-output small CNN, very FHE-friendly. Avoid open-set embedding+distance for now
      (`PROJECT.md` §11).
- [x] Train a small face classifier (or fine-tune a tiny CNN) on a small face dataset; export
      to ONNX.
- [x] Run it through the **existing** `load_onnx → quantize → IR → encrypted inference`
      pipeline.
- [x] **THE VALIDATION:** confirm this required **zero edits to `runtime/src/ops/` or
      `eval.rs`**. If it did require backend edits, the abstraction leaked — fix the
      abstraction, not the use case.
- [x] Add the example under `examples/faces/` with a README.
- [x] Record accuracy + latency in `docs/BENCHMARKS.md`.
- [ ] (Optional stretch) Prototype open-set: add an encrypted distance + threshold compare,
      noting any new ops needed.

### Exit Criteria

- A face classifier runs encrypted inference through the unchanged backend.
- Git diff for this phase touches **no Layer-1 crypto code** (only Python adapters/examples
  and possibly new declarative registry entries).

### Pitfalls

- If you find yourself editing `Conv2d` or adding a special case to `eval.rs`, stop — the
  right fix is a more general op or a missing registry entry, not a use-case hack.

---

## Phase 8 — Op Coverage Expansion

**Goal:** Broaden the supported model families now that the architecture is proven. Add ops
that unlock new model classes, each via the same add-an-op discipline.

### Tasks

- [x] **Tree ensembles (decision trees / XGBoost):** trees are often *easier* in FHE than NNs
      — comparisons are LUTs. Add a tree-to-IR adapter and the compare/select ops needed.
      *Note:* Delivered in Phase 8 Step 1 via `Compare` op (IR schema 0.7.0), `penumbra.adapters.from_sklearn` and `from_xgboost`, and committed fixtures `phase8_trees_fixture.json` and `phase8_xgb_fixture.json`.
- [x] **More activations:** tanh, GELU, leaky ReLU, hardswish — all are single-input LUTs, so
      mostly LUT-generation work in the quantization service.
      *Note:* Delivered in Phase 8 Step 2 via signed `Requant` (`clamp_lo` + `zero_point`, IR schema 0.8.0), affine `Activation` LUT generation, lowering for 7 ONNX ops (`Tanh`, `LeakyRelu`, `HardSwish`, `Gelu`, `Elu`, `HardSigmoid`, mid-graph `Sigmoid`), and committed fixture `phase8_tanh_fixture.json`.
- [x] **Concat / split / multi-input graphs:** support branching graphs (not just linear
      chains) in the IR walker.
      *Note:* Delivered in Phase 8 Step 3 via `Concat` and `Split` ops (IR schema 0.9.0), stable Kahn topological walker, multi-output evaluation, merge-scale classes in `Model.quantize`, and committed fixture `phase8_branch_fixture.json`.
- [x] **Batch norm folding:** fold BN into preceding conv/linear at quantization time (common
      ONNX pattern) so it costs nothing at runtime.
      *Note:* Delivered in Phase 8 Step 4 via load-time BatchNorm folding (`penumbra.quantization.fold_batchnorm`) into preceding Conv2d/Linear weights and bias, and committed fixture `phase8_bn_cnn_fixture.json`.
- [x] **Additional pooling / global average pool.**
      *Note:* Delivered via symmetric virtual `padding` on `Pool` (IR schema 0.10.0), avg-pool `1/k` carried in the output quantization scale (fixes ONNX AveragePool/GlobalAveragePool lowering fidelity), and committed fixture `phase8_gap_cnn_fixture.json` (padded AvgPool + GlobalAveragePool, TFHE + CKKS goldens).
- [x] For each new op: registry entry + Rust impl + bit-width rule + golden test.
      *Note:* Audited in `docs/SUPPORTED-OPS.md` § "Phase 8 — per-op coverage".
- [x] Expand `docs/SUPPORTED-OPS.md` and add a model-zoo of validated examples.
      *Note:* `docs/MODEL-ZOO.md`, drift-guarded by `tests/test_model_zoo_doc.py`.

### Exit Criteria

- At least one tree-based model and one additional NN architecture run encrypted end to end.
- Every new op has a passing golden test and a documented bit-width rule.

### Pitfalls

- Multi-input/branching graphs break the naive linear eval loop — make sure the walker does
  true topological ordering with intermediate-result storage.

---

## Phase 9 — Ergonomics & PyO3 Bindings

**Goal:** Make the library pleasant to use. Replace the file/subprocess bridge with real
in-process bindings and a clean one-call API.

### Tasks

- [x] **PyO3 bindings:** expose the Rust runtime (keygen, encrypt, evaluate, decrypt) to
      Python directly, eliminating the subprocess/file round-trip.
- [x] **One-call API:** implement `model.predict_encrypted(x)` that internally does
      keygen (or reuse) → encrypt → evaluate → decrypt and returns the prediction
      (`PROJECT.md` §12). *(in-process PyO3 bindings)*
- [x] **Key management API:** `keygen()`, save/load keys, reuse keys across calls; document
      which key goes where (client vs server). *(`penumbra.KeySet` + in-process `_penumbra.keygen`)*
- [x] **Client/server split example:** a runnable demo with an actual process boundary —
      client encrypts and sends, server evaluates and returns, client decrypts. Proves the
      privacy story (server only ever touches ciphertext). *(`examples/client_server/`)*
- [x] **Error messages:** audit all failure modes (unsupported op, over-budget bit-width,
      shape mismatch, key mismatch) for clear, actionable text. *(table in `docs/DEVELOPMENT.md`)*
- [x] **Crypto-param profile API:** ship a secure default; expose a single override knob
      (`PROJECT.md` §12). Do not surface raw `tfhe-rs` params to users.
- [x] Build wheels so `pip install penumbra-fhe` works (PyO3 + maturin).

### Exit Criteria

- `pip install` + `load_onnx` + `predict_encrypted` works in a fresh environment with no
  manual Rust steps.
- A genuine client/server demo runs with a process boundary.
- All known error paths produce actionable messages (tested).

### Pitfalls

- PyO3 + heavy `tfhe-rs` types: be deliberate about what crosses the boundary (pass IR +
  ciphertext handles, not giant copies).
- Key (de)serialization for server keys can be large — measure and document.

---

## Phase 10 — Performance & Parameter Tuning

**Goal:** Make it as fast as the design allows. Runtime ≈ number of bootstraps, so the work
is reducing and parallelizing PBS, plus tuning crypto params.

### Tasks

- [x] **Profile:** instrument the eval loop to count PBS ops and time per op type. Identify
      the dominant cost (almost always activations/requant).
- [x] **Reduce bootstraps:** fuse adjacent requant/activation where possible; skip
      unnecessary requant; choose op orderings that minimize PBS.
      *Note:* the requant/activation fusion rules are implemented in `penumbra-core::optimize` but currently match no committed fixture; the measured reduction came from the `Linear`/`Conv2d`/`Pool(avg)` MAC loop.
- [x] **Parallelism:** evaluate independent ciphertexts/channels in parallel (rayon). PBS over
      a layer's outputs is embarrassingly parallel.
- [x] **Parameter tuning:** experiment with `tfhe-rs` `shortint` parameter sets to trade
      noise/security/speed; keep security fixed, optimize speed for your bit-widths. Record a
      tuned default profile.
      *Note:* five 128-bit secure profiles evaluated; `classic` confirmed as the tuned default profile (`docs/results/phase10-parallel-tuned-sweep.json`), outperforming multi-bit sets under outer rayon parallelism while keeping server keys at 114.84 MB.
- [x] **Bit-width minimization:** revisit models to use the smallest viable precision per
      layer (you own this since there's no optimizer — `PROJECT.md` §3).
      *Note:* deterministic coordinate descent search implemented in `penumbra.quantization.minimize` with 1% accuracy tolerance; `phase2_logreg` reduced from 8 to 6 blocks (3.82x speedup, PBS 555→137), `phase5_digits` and `phase6_onnx` from 11 to 9 blocks (1.42x speedup, PBS 109,045→75,153), and `phase5_qat` from 11 to 8 blocks (1.88x speedup, PBS 119,096→56,470), yielding a 1.46x geometric-mean speedup across all 7 fixtures (`docs/BENCHMARKS.md`).
- [x] **Binary IR format (optional):** replace JSON with a compact binary format if
      load/serialization shows up in profiles.
      *Note:* declined based on profiling evidence: IR load times across all models are 0.38–0.58 ms (< 0.084% of evaluation time) on 5–28 KB payloads (`docs/BENCHMARKS.md`); JSON IR format retained without binary complexity.
- [x] **Benchmark suite:** standardized latency/accuracy numbers for MNIST, the CNN, and faces
      (tree model benchmarking is scoped to Phase 8). Track regressions in CI. If Phase 12 has landed, this is
      `penumbra-bench` and it covers **both backends** — don't build a second one.
      *Note:* `penumbra-bench` covers all seven committed fixtures with latency, accuracy, wire sizes, and cost proxies across both backends (`docs/results/phase10-final-sweep.json`); machine-independent regression baselines gated in CI for both backends (`bench-regression` for TFHE and `ckks-backend` for CKKS in `.github/workflows/ci.yml`). Tree model benchmarking is explicitly deferred to Phase 8, which owns tree-to-IR lowering and ciphertext comparison ops.
- [x] Document tuning guidance in `docs/PERFORMANCE.md` (what knobs exist, their tradeoffs) —
      per backend, since the knobs differ: PBS count and radix width for TFHE, polynomial
      degree and slot packing for CKKS.
      *Note:* documented in `docs/PERFORMANCE.md`: cost models per backend, parameter profile selection, radix width levers, CKKS polynomial and packing knobs, bit-width minimization workflow, and CI regression gating.
### Exit Criteria

- Measurable, documented latency improvement over the Phase 4/7 baselines.
- A benchmark suite runs in CI and flags regressions.
- A tuned default parameter profile is committed and justified.

### Pitfalls

- Never trade away security for speed silently — security level is a hard constraint; only
  optimize within it.
- Premature micro-optimization before profiling wastes time; measure first.

---

## Phase 11 — Hardening & v1.0 Release

**Goal:** Turn a working system into a releasable library: docs, tests, examples, packaging,
and a clear statement of scope.

### Tasks

- [x] **Test coverage:** unit tests per op, integration tests per example, the golden test
      across all models **at each backend's comparator**, the unsupported-op failure test,
      cross-language IR conformance. Target high coverage on Layers 1–2.
- [x] **Property/fuzz tests:** random small models → assert the golden invariant per backend.
- [x] **Documentation site:** getting-started, tutorial (MNIST end to end), supported ops,
      quantization guide, performance guide, backend guide (link `docs/BACKENDS.md`), API
      reference, architecture (link `PROJECT.md`).
- [x] **Examples polished:** `examples/mnist/`, `examples/faces/`, a tabular example, a tree
      example — each with a README and one-command run.
      *Note:* delivered in `examples/mnist/`, `examples/faces/`, `examples/tabular/`, and `examples/trees/`: each contains a comprehensive README and a one-command in-process FHE replay runner (`run.py` via `examples/_replay.py`) with `--model`, `--samples`, and `--backend` options; guarded by `tests/test_examples_smoke.py`.
- [x] **Scope statement:** prominently document the bounded meaning of "any ONNX model"
      (`PROJECT.md` §10, §16) and latency expectations, so users aren't surprised.
      *Note:* documented in `docs/SCOPE.md` and `README.md`: defines the bounded meaning of "any ONNX model", enforced DAG topology, opset bounds, resource limits, latency expectations from benchmark sweeps, accuracy tradeoffs, and prototype status.
- [x] **Security note:** state the threat model (server sees only ciphertext), the parameter
      security level **per backend**, CKKS's IND-CPA^D caveat, and that this is
      research/prototype-grade, not audited production crypto.
      *Note:* documented in `SECURITY.md` and embedded into the documentation site at `docs/security.md`: defines client/server threat model, per-backend parameter security profiles (128-bit classical), CKKS IND-CPA^D vulnerability details and mitigations, and prototype-grade disclaimer.
- [x] **Packaging:** publish wheels (PyPI) and the Rust crates (crates.io if desired);
      versioning + changelog.
      *Note:* the version is single-sourced at 1.0.0; the sdist LICENSE is fixed; `release.yml` publishes to PyPI (trusted publishing) and crates.io (4 crates) on a `v*` tag; see `CHANGELOG.md`.
- [x] **CONTRIBUTING.md:** how to add an op (the canonical extension path: registry entry +
      impl per backend + bit-width rule + golden test) and how to add a backend.
      *Note:* file-level add-op and add-backend paths plus the release process.
- [x] Tag **v1.0.0**.
      *Note:* tagged `v1.0.0` following CONTRIBUTING.md release process after merge to main.

### Exit Criteria

- A new user goes from `pip install` to encrypted MNIST inference using only the docs.
- All tests green in CI; coverage targets met.
- Scope, security, and performance expectations are documented honestly.
- v1.0 is tagged and packages are published.

---

## Phase 12 — Second Backend (CKKS) & Scheme Comparison

**Goal:** A working CKKS backend conforming to a shared `Backend` trait, plus benchmark
output — latency, accuracy degradation, ciphertext/computation overhead — comparing it
against the existing TFHE backend on the same operations, in a form that can go directly into
a short paper or preprint.

The deliverable is **the comparison**, not a general-purpose FHE toolkit (`PROJECT.md` §18).
Correctness and reproducibility of the comparison matter more than breadth of feature
coverage.

> **Out of order on purpose.** This phase forks after Phase 9 and runs ahead of Phases 10–11.
> Phase 10 (performance) subsequently has two backends to tune, not one.

> **Read first:** [`docs/BACKENDS.md`](./docs/BACKENDS.md) (the boundary and the open forks),
> [`docs/NOTES-ckks.md`](./docs/NOTES-ckks.md) (the library and its prerequisites),
> [`docs/COMPARISON.md`](./docs/COMPARISON.md) (what the numbers have to survive).

### Tasks

#### 12.0 — Spike, standalone and blocking

Prove the crypto plumbing before designing anything around it. If something core is missing
or broken upstream, that must surface **now**, not after a trait boundary has been built
around it.

- [x] **Answer the toolchain question.** Does `poulpy-ckks` 0.8.3 build on stable Rust, or
      does it require the nightly its upstream `rust-toolchain.toml` pins (it depends on
      `libm`'s `unstable-float`)? Record the answer in `docs/NOTES-ckks.md`.
- [x] **Answer the platform question.** Confirm `poulpy-cpu-arm` (NEON) works on the
      development machine. `poulpy-cpu-avx` is x86-64 only; CI is x86-64. Decide which HAL
      backend benchmarks are pinned to.
- [x] **Confirm coexistence.** `tfhe` 1.6 and the `poulpy` crates must resolve together in one
      lockfile. Cheaper to discover before the refactor than after.
- [x] **Implement one real operation** from Penumbra's inference path — a packed dot product
      or a single `Linear` layer — directly against `poulpy-ckks`, standalone. Encrypt → op →
      decrypt → correct output, end to end.
- [x] **Implement one nonlinearity** as a polynomial: ReLU via the `approximation` module, and
      measure its error. This is where CKKS and TFHE genuinely diverge; do not defer it.
- [x] Record the parameter profile, the primitives used, and measured costs in
      `docs/NOTES-ckks.md` — the same way `docs/NOTES-tfhe.md` closed the Phase-1 spike.
- [x] **Decide the slot-packing fork** (`docs/BACKENDS.md`) with the spike's evidence in hand.

#### 12.1 — Workspace refactor + `Backend` trait extraction

Keep this **mechanical**. It is a boundary-drawing exercise, not a rewrite.

- [x] Convert to a Cargo workspace under `crates/`: `penumbra-core`, `penumbra-tfhe`,
      `penumbra-bench` (`PROJECT.md` §13).
- [x] Move `ir.rs` and `eval.rs` into `penumbra-core` unchanged — they already have **zero**
      `tfhe` imports.
- [x] Extract the `Backend` trait from the primitives the ops already call
      (`docs/BACKENDS.md`). Generalize `CtVec`/`EvalCtx` over it; change op *logic* as little
      as possible.
- [x] Move `keys.rs`, `encrypt.rs`, and `ops/` into `penumbra-tfhe` and implement the trait.
- [x] **Tag the key and ciphertext wire formats with a backend/scheme identifier.** Today
      `.cts` is bare `bincode` with no tag or version, so a cross-backend mix-up would be a
      deserialization panic rather than an actionable message (`AGENTS.md` §1.4).
- [x] Keep the six binary names (`keygen`, `encrypt`, `serve`, `decrypt`, `predict`,
      `inspect`) resolvable — `python/penumbra/client.py` shells out to them by name.
- [x] Update CI: workspace-aware caching and working directories; decide what
      `--all-features` means now that it could enable two backends at once.

> **Exit criterion for this stage specifically: every existing test passes unchanged.** That
> is the proof the refactor preserved behavior. If a golden test needs editing to pass, the
> refactor stopped being mechanical — stop and reassess.

#### 12.2 — The CKKS backend

- [x] New `penumbra-ckks` crate implementing `Backend` against the pinned `poulpy-ckks`.
- [x] Implement the op set: `Linear`, `Conv2d`, `Pool`, `Add` (native), `Activation` and
      `Requant` (polynomial), `Argmax` (polynomial step, or rejected — decide and document).
- [x] Any op the backend cannot realize is **rejected loudly at load time**, naming the op,
      the node, and the backend. Never silently approximated.
- [x] Depth/scale budget check at the same seam as the TFHE bit-width budget check, failing
      loudly with the offending layer named (`AGENTS.md` §1.3).
- [x] **Declare and commit a per-model error bound**; correctness tests assert against
      `reference.py`'s output at that comparator and always report the measured error.
- [x] Log every `poulpy` API surprise in `docs/NOTES-ckks.md` rather than working around it
      quietly.

#### 12.3 — The shared harness

- [x] Per-node timing and op-counting instrumented once in `penumbra-core`'s graph walker, so
      both backends are measured by the same code. There is **no** timing instrumentation in
      the repo today — this is greenfield, which is good for the comparison.
- [x] `criterion` benchmarks in `penumbra-bench`, parameterized over backend × model.
- [x] Report ciphertext size, key material size, and each scheme's own cost proxy (bootstrap
      count for TFHE; depth, rotations, rescales for CKKS).
- [x] Confirm both backends run the same model/op set through the same entry point.

#### 12.4 — The comparison

- [x] Run both backends over the committed fixtures (Phase-2 logreg through Phase-7 faces) in
      `--release`, on the pinned machine and HAL backend.
- [x] Fill in `docs/BENCHMARKS.md` (the numbers) and `docs/COMPARISON.md` (the argument,
      including which threats to validity are live for each number).
- [x] State the slot-packing decision prominently wherever results appear.

### Exit Criteria

- The spike's toolchain, platform, and coexistence questions are answered in writing.
- The workspace refactor preserved behavior: every pre-existing test passes unchanged.
- `penumbra-ckks` implements the shared trait; adding it required **no IR change, no
  op-vocabulary change, and no scheme branch in `penumbra-core`** — the backend abstraction
  held (`PROJECT.md` §4, M6).
- Both backends run the same IR and the same models under one harness (backend parity).
- TFHE's bit-for-bit gate still passes, unweakened; CKKS passes at its declared bound with
  the measured error reported.
- `docs/BENCHMARKS.md` and `docs/COMPARISON.md` carry real numbers, with threats to validity
  stated alongside them.

### Pitfalls

- **Skipping the spike.** Building the trait boundary first and discovering upstream gaps
  afterwards is the expensive failure mode this phase is sequenced to avoid.
- **Nightly creep.** If `poulpy` forces nightly, do not let it take the *TFHE* backend off
  stable — gate the CKKS crate so the reference backend's CI gate cannot be broken by an
  upstream toolchain change.
- **Wrong HAL backend.** `poulpy-cpu-avx` is x86-64; the dev machine is AArch64. Benchmarks
  that silently fall back to `poulpy-cpu-ref` (the correctness-oriented reference
  implementation) will report meaningless latency.
- **`--all-features` enabling both backends.** CI runs `--all-features`; design for it or
  change the invocation.
- **Untagged wire formats.** Keys and ciphertext are not portable between backends. Without a
  scheme tag the failure is a panic, not a message.
- **Chasing upstream.** `poulpy-ckks`'s API is explicitly subject to change. Pin it and stay
  pinned for the duration; flag breakage, don't absorb it.
- **A hobbled CKKS.** Shipping one value per ciphertext makes the comparison measure our
  implementation rather than the scheme. This is the headline threat to the whole phase.
- **Letting scope grow.** Feature completeness beyond what the comparison needs is out of
  scope, and so is a custom SIMD backend (`PROJECT.md` §18).
- **Two measurement paths.** Any latency number not produced by the shared harness on the
  pinned machine is not a comparison result.

---

## Phase 13 — Evidence Audit: Doc Fixes & Timing Reconciliation

**Goal:** Every number the paper could cite is correct, current, and traceable to a committed
results file and commit. The logreg timing contradiction is explained in writing. No new
measurements yet; this phase repairs the evidence base inherited from Phase 12.

> **Read first:** [`docs/PAPER.md`](./docs/PAPER.md) §2.3 (the six defects) and D6.
> Branch: `docs/<short-description>` or `fix/<short-description>`.

### Tasks

- [x] **Stale CKKS errors.** Replace the pre-fix CKKS error table in `docs/NOTES-ckks.md`
      (digits 188, faces 105, cnn 15.3) with the post-fix values (`docs/results/phase10-final-sweep.json`:
      cnn 4.0, QAT 10, digits/ONNX 38, faces 74; older fixtures in `docs/results/phase12-4-comparison.json`:
      cnn 3, QAT 28, digits/ONNX 35, faces 74). Alternatively keep the old table, explicitly labelled
      as pre-fix history, with the fix commit (`7d04993`, floor-midpoint correction in
      `crates/penumbra-ckks/src/ops/polymap.rs`) named.
- [x] **Wrong "0 bootstraps" prose.** Correct `docs/COMPARISON.md` Discussion §2 (line ~180 at
      `ec06e73`). TFHE linear layers are not PBS-free: the measured counters show 48,888 PBS
      for digits `Conv2d` and 19,137 for `Linear` (`docs/BENCHMARKS.md` Table B;
      `crates/penumbra-tfhe/tests/measured_pbs.rs`). Attribute them to radix carry
      propagation.
- [x] **Mismatched runs.** The same prose quotes 338 s / 287 s for digits `Conv2d`/`Linear`,
      but Table B shows 149.2 s / 51.5 s, and Table A's total is 222.3 s. Identify which run
      and results JSON each figure came from. Make every figure in `docs/COMPARISON.md`,
      `docs/BENCHMARKS.md`, and `docs/NOTES-*.md` cite one named JSON file in `docs/results/`
      plus its commit. Remove or relabel any figure that can't be traced.
- [x] **Explain the logreg timing contradiction.** Table A (per-sample report, N = 2) gives
      TFHE 0.521 s < CKKS 0.647 s. The Criterion check (`docs/BENCHMARKS.md`, "Variance check")
      gives TFHE 488.8 ms [470, 510] > CKKS 350.4 ms [347, 354], with non-overlapping CIs.
      Determine exactly what each path times:
      - key preparation or DFT-domain key loading;
      - `build_op`;
      - thread-pool warm-up and first-iteration effects;
      - thread counts;
      - whether the report's N = 2 includes a cold first sample.
      Reproduce both on the pinned M3 Pro in `--release`, and write the explanation into
      `docs/BENCHMARKS.md`.
- [x] **Mark the logreg verdict provisional.** Until Phase 16 produces Criterion-canonical
      numbers, the claim "TFHE wins on shallow models" in `docs/COMPARISON.md` Verdict (line
      ~204 at `ec06e73`) is unproven. Mark it provisional with a pointer to this phase.
- [x] **State the sample size.** Note in `docs/COMPARISON.md` that current accuracy figures use
      N = 2 samples and are superseded by the Phase 15–16 protocol.
- [x] **Broken table anchors.** `mkdocs build` reports that four links from
      `docs/COMPARISON.md` to `docs/BENCHMARKS.md` Tables A–D point to anchors that don't
      exist. Fix the anchors so readers land on the cited table.

### Exit Criteria

- Every numeric claim in `docs/COMPARISON.md`, `docs/BENCHMARKS.md`, `docs/NOTES-ckks.md`, and
  `docs/NOTES-tfhe.md` names its source results file and commit, or is removed.
- The cause of the logreg disagreement is written down with evidence from a reproduction.
- No code change to any backend or to `penumbra-core` in this phase (a harness bug found during
  the reconciliation is fixed in Phase 15, under that phase's rules).
- `uv run mkdocs build --strict` passes.

### Pitfalls

- **Picking the favourable number.** The job is to explain the gap, not to choose whichever
  path supports the existing verdict.
- **Overwriting history.** Pre-fix numbers can stay if they are labelled. Deleting them loses
  the before/after evidence D17 relies on.

---

## Phase 14 — TFHE Linear-Path Spike & Per-Tensor Radix Width

**Goal:** Remove the main implementation confound on the TFHE side. Today every value in a
model is sized to the widest accumulator (e.g. 9-block (18-bit) radix on digits, 11-block on
faces/branch), so every multiply-add pays carry-propagation PBS across all blocks. After this phase
each tensor has the width its bit-width analysis requires. TFHE stays **bit-for-bit exact**, and both
the pre-fix and post-fix numbers are recorded.

> **Read first:** [`docs/PAPER.md`](./docs/PAPER.md) §2.4 (why TFHE is slow here), D14
> (design, resolved), D17 (time box and before/after), §6 (guardrails).
> **Time box: 2 weeks total, spike included. Freeze at the end regardless of the gain.**
> Branch: `perf/tfhe-per-tensor-radix`.

### Tasks

#### 14.0 — Spike (≤ 2 days, throwaway)

- [x] Write a throwaway microbenchmark in `penumbra-tfhe` (not merged) that runs, in
      `--release` on the pinned M3 Pro:
      - one digits `Conv2d` output neuron (a 9-term weighted MAC + bias);
      - one digits `Linear` output neuron (a 108-term weighted MAC + bias).
      Use the real quantized weights from `examples/mnist/phase5_digits_fixture.json`.
- [x] Measure four variants, recording wall-clock and measured PBS for each:
      - **(a) baseline:** today's `evaluate_weighted_mac`
        (`crates/penumbra-tfhe/src/ops/mod.rs`), with every operand at the global ceiling
        `num_blocks = 9`;
      - **(b) widen-once:** inputs at `acc_blocks`;
      - **(b′) progressive widening:** groups summed at their minimum width and resized to `acc_blocks`;
      - **(c) deferred carries on top of winner:** preshifted radix copies, block shifts, and deferred carry propagation.
- [x] Check that every variant decrypts to exactly the reference value.
- [x] Record the results and the decision in `docs/NOTES-tfhe.md` (`docs/results/phase14-spike-mac.json`).
      b′ beat b (1.64x ≥ 1.05x), and c beat b′ (1.48x ≥ 1.20x) → `mac=b' deferred=yes`.

#### 14.1 — Per-tensor radix width in `penumbra-tfhe`

- [x] Derive per-tensor widths inside the backend from Layer-2 widths passed via `Backend::build_op_with_bits`
      (D14 Amendment, owner decision 2026-09-27). Convert bits to blocks with `MESSAGE_BITS` and include sign handling.
      **No IR field, no schema bump.**
- [x] Input sizing: clients continue encrypting at model ceiling `num_blocks`, and the server trims oversized
      inputs to the input tensor's width for free ($0$ PBS) on arrival (D14 Amendment).
- [x] `Linear`/`Conv2d`: progressive widening across weight groups with deferred carry propagation.
- [x] `Requant`/`Activation`: narrow to the output width after the lookup.
- [x] `Add`, `Concat`, `Pool`, `Argmax`, `Compare`, `Split`: align operand widths explicitly.
      Never rely on implicit width equality.
- [x] Add deferred carries (passed the ≥ 1.2× threshold at 1.48×).
- [x] Keep `Graph::num_blocks` and `check_graph_bit_width_budget` as the model-level ceiling
      and the loud over-budget failure (`AGENTS.md` §1.3). Per-tensor width must never exceed it.
- [x] **Tests:**
      - every TFHE golden test stays green, **bit-for-bit and unedited**;
      - the property/fuzz corpus stays green;
      - add a regression test (`crates/penumbra-tfhe/tests/per_tensor_width.rs`) showing that a narrow
        tensor (e.g. a 2-bit Requant output) is carried at 2 blocks, not at `num_blocks = 8`;
      - `measured_pbs.rs` still passes.
- [x] **Before/after numbers:**
      - committed pre-fix baseline `docs/results/phase14-tfhe-baseline.json` (commit `488f76c`);
      - committed post-fix run `docs/results/phase14-tfhe-per-tensor.json` (commit `b13d0af`);
      - recorded per-model speedup (2.37x overall, up to 3.27x) and PBS reduction (-56.6%) in
        `docs/NOTES-tfhe.md` and `docs/PERFORMANCE.md`.
- [x] Update `docs/BACKENDS.md` with `build_op_with_bits` and per-tensor budget notes.
### Exit Criteria

- TFHE is bit-for-bit exact on every committed model; golden tests unedited and green.
- The diff touches only `crates/penumbra-tfhe/`, its tests, the approved `Backend::build_op_with_bits` seam in `penumbra-core` (D14 Amendment), and docs/benchmarks. **No IR, schema, Python, or CKKS change.**
- Pre-fix and post-fix TFHE latency and PBS are both committed as separate results files.
- `cargo fmt`, `cargo clippy -D warnings` clean.

### Pitfalls

- **Changing `MESSAGE_BITS` or using `MESSAGE_4_CARRY_4`.** Rejected: it changes the IR's
  `clamp_lut` domain and the meaning of `num_blocks`, a Layer-2 change made for a backend
  reason (`docs/PAPER.md` D14).
- **Approximate rounding.** Concrete-ML-style roundPBS with a nonzero error probability
  breaks the bit-exact gate. Forbidden (`AGENTS.md` §1.1).
- **Optimizing past the time box.** The finding is how far one implementation choice moves the
  number (D17), not reaching parity with CKKS.
- **Sign extension bugs.** Signed radix widening must preserve two's-complement value. When
  the golden test fails, debug the cleartext width derivation first.

---

## Phase 15 — Harness & Protocol Hardening

**Goal:** `penumbra-bench` produces every metric the paper needs, through **one code path for
both backends**. CKKS bounds are declared before any test-set run. Both parameter sets have a
security estimate from the same tool.

> **Read first:** [`docs/PAPER.md`](./docs/PAPER.md) D3, D6, D7, D10, D16, D19.
> Branch: `feat/bench-paper-metrics` (and `test/ckks-calibrated-bounds` for the bounds work, if
> split).

### Tasks

- [x] **Criterion as the only source of headline latency (D6).**
      - Criterion benches in `penumbra-bench` for every model × backend, ≥ 10 samples, using
        the Phase 13 explanation to exclude one-time setup consistently for both backends.
      - Emit median and 95% CI into the results JSON.
      - Pin and record the thread count (`RAYON_NUM_THREADS`), machine, OS, rustc version, HAL
        backend, and commit in every output.
      - The per-sample report path keeps the per-op breakdown and cost proxies only, and is
        labelled that way.
- [x] **Peak server memory (D10).** Measure peak RSS of server-side evaluation (keys loaded +
      eval) per model per backend, in a separate process per measurement so runs don't
      contaminate each other. Add it to the results JSON and to `docs/BENCHMARKS.md` Table C.
- [x] **TFHE PBS split (D16).** Report **lookup PBS** (one per logical table lookup in
      `Requant`, `Activation`, `Compare`, `Argmax`) and **carry PBS** (measured total − lookup
      PBS) per op and per model. Add both to the JSON and the cost-proxy table.
- [x] **Calibration split for CKKS bounds (D7).**
      - Extend the committed fixtures (Python/Layer-3 data only; no IR change) with a
        calibration set **separate from** the test inputs.
      - Fix the margin rule before any test run: bound = p99(calibration |err|) × margin, with
        the margin value committed first.
      - Recompute the bounds in `crates/penumbra-ckks/src/bounds.rs` with a derivation comment
        per model.
      - The golden tests keep asserting at those bounds.
- [x] **CKKS accuracy metrics (D7).**
      - **Label-flip rate** vs `evaluate_graph_int`.
      - The |err| distribution relative to each sample's **top-2 logit margin** (median, p95,
        max).
      - Absolute |err| distribution.
      - Emitted per model into the results JSON.
- [x] **Evaluation protocol (D3).**
      - Harness modes for: CKKS encrypted over the **full test split**; TFHE bit-exact
        spot-check on **n = 30** samples per model (fixed, seeded selection).
      - TFHE full-test-set accuracy computed in cleartext via the quantized reference.
      - Float and quantized accuracy on the full test split (`docs/MODEL-ZOO.md` columns).
- [x] **Security estimates (D19).**
      - Run the [lattice-estimator](https://github.com/malb/lattice-estimator) (Sage) on the
        TFHE `classic` parameter set (both its LWE and GLWE components) and on the CKKS set
        (N = 16384, log q = 360, ternary secret, the configured error distribution).
      - Commit the script and its output, and record the estimates in `docs/NOTES-tfhe.md`,
        `docs/NOTES-ckks.md`, and `SECURITY.md`.
      - **Do not retune** if they differ; report both.
- [x] Update `docs/BENCHMARKS.md` (method section) and `docs/COMPARISON.md` (Method, Metrics)
      to describe the new protocol.

### Exit Criteria

- One `penumbra-bench` invocation per backend emits: Criterion latency (median + CI), peak RSS,
  key/ciphertext sizes, cost proxies (with the TFHE PBS split), and accuracy metrics. Both
  backends go through the same code path.
- CKKS bounds are derived from the calibration split. The derivation is committed **before**
  the Phase 16 test-set runs.
- Security estimates for both parameter sets are committed.
- TFHE golden bit-exact and CKKS golden at the new bounds are green; fmt/clippy and ruff/black
  clean; `mkdocs build --strict` passes.

### Pitfalls

- **Peeking at the test set while setting bounds.** Any look at test-set CKKS error before the
  bounds are committed invalidates D7.
- **Backend-specific harness code.** Metrics collected differently per backend reintroduce the
  two-measurement-path problem. Instrument at the shared seam.
- **RSS contamination.** Measuring several models in one process reports the maximum, not each
  model's own peak.

---

## Phase 16 — Full Comparison Runs & External Calibration

**Goal:** Produce the final numbers for the paper on a frozen commit, plus one external
calibration row showing how Penumbra's TFHE compares with Concrete-ML on the same machine.

> **Read first:** [`docs/PAPER.md`](./docs/PAPER.md) D3, D11, D12, D15, D17, D18, §6.
> Branch: `docs/paper-results`.

### Tasks

- [X] **Freeze** the library commit used for the runs and record its hash. Any later library
      change means rerunning this phase. (Frozen at `3833c9436f872642f3e0407a8ae4dc5c0f473023`.
      Note for Phase 17: the measured executable and fixtures remain frozen at this commit; subsequent
      benchmark harness refactors on `main` are excluded from the measured artifact, while committed
      results are read from revision `dffc541071f3b36be91daee7b6f1733f2463cd95`.)
- [X] **Run the full protocol** on the pinned M3 Pro, `--release`, machine otherwise idle,
      pinned thread count, both backends, all committed models:
      - Criterion latency;
      - peak RSS;
      - sizes and cost proxies;
      - CKKS full-test-set accuracy metrics;
      - TFHE n = 30 bit-exact spot-checks.
      Commit the results as new JSON in `docs/results/`, e.g.
      `docs/results/phase16-paper-final.json`.
- [X] **Trees (D11).**
      - Run `phase8_trees` on TFHE.
      - Capture the CKKS depth-budget rejection message verbatim as the finding.
      - Word it as "leveled CKKS at these parameters".
- [X] **28×28 MNIST gate (D18).**
      - Build a small 28×28 MNIST CNN: a new graph and fixture through the normal Layer-3 path
        (`examples/mnist/`, Python quantization, ONNX); **no backend change**.
      - Time one post-fix TFHE sample.
      - Record the full elapsed time and whether it is ≤ 600 seconds. (Server evaluation 119.99 s, 10/10 exact logits.)
      - Owner-approved D18 amendment: keep the raw 784-element input probe separate
        from the controlled suite regardless of timing, because the fixed CKKS
        linear-transform capacity is 256. Record actual capacity evidence and the
        measured TFHE time in `docs/COMPARISON.md` threats; no packing/backend change.
- [X] **Concrete-ML calibration (D15).**
      - In a separate environment in the **paper repo** (not a Penumbra dependency), train or
        import the same architectures and run Concrete-ML unrounded with
        `rounding_threshold_bits=None`, `p_error=2**-40`, `global_p_error=None`.
        This owner-approved D15 amendment uses the pinned default, not a claimed
        universal minimum; disclose configured and compiler-reported probabilities.
      - Record latency and accuracy on the same M3 Pro. (Median 146.97 s, 30/30 spot checks match.)
      - Report it as a calibration row **outside** the controlled comparison (`docs/results/phase16-concrete-calibration.json`).
      - If it won't install on macOS arm64, record the failure and cite published numbers
        (`docs/PAPER.md` §3) instead. (Native execution succeeded on arm64.)
- [X] **Before/after TFHE (D17).** Tabulate pre-fix (Phase 12/13 results) vs post-fix (this
      phase) TFHE latency and PBS per model. Compare the within-scheme change (N×) with the
      cross-scheme gap (M×). (`docs/results/phase16-tfhe-before-after.json`.)
- [X] **Update the write-ups.**
      - `docs/BENCHMARKS.md`: new tables with named source files.
      - `docs/COMPARISON.md`:
        - rewrite the Results and Verdict from the new numbers;
        - replace the provisional logreg verdict;
        - make the threats cover the single machine (D12), slot utilization ≤ 256/8192 (D10),
          leveled CKKS (D11), and model scale (D18).

### Exit Criteria

- [X] Every number the paper will use exists in a committed results JSON tied to the frozen
  commit (`3833c9436f872642f3e0407a8ae4dc5c0f473023`).
- [X] Golden gates pass on the frozen commit (TFHE bit-for-bit; CKKS at its pre-declared bounds).
- [X] `docs/COMPARISON.md` and `docs/BENCHMARKS.md` reflect the final numbers; `mkdocs build
  --strict` passes.

### Pitfalls

- **A busy machine.** Background load skews Criterion. Run overnight, idle, on power.
- **Mixing commits.** Numbers from before and after the freeze must not share a table unless
  labelled as before/after.
- **Treating the calibration row as a result.** Concrete-ML uses a different quantizer and
  cannot be held to Penumbra's reference. It is context, not comparison.

---

## Phase 17 — Paper Writing

**Goal:** A complete draft that fits the target venue's format, every number traceable to
Phase 16 results. Written in a **separate repository** (`docs/PAPER.md` D20).

> **Read first:** [`docs/PAPER.md`](./docs/PAPER.md) D1, D2, D21, §3 (prior work), §5
> (claim-wording rules).
> **Parallelism (D21):** the setup and related-work tasks start alongside Phase 14. Results and
> discussion wait for Phase 16.

### Tasks

- [X] Create the paper repository with the ACM `sigconf` template. Target WAHC-style limits:
      12 pages including references (provisional against the WAHC 2027 CFP). (Completed in
      `Penumbra-FHE-Paper` on branch `docs/paper-writing`; vendored unmodified `acmart.cls` and
      `ACM-Reference-Format.bst`; generated PDF is 11 pages.)
- [X] **Can start now (alongside Phase 14):**
      - **Introduction:** motivation; the controlled-comparison contribution; the
        positioning statement (`docs/PAPER.md` §3).
      - **Background, written for non-FHE ML readers:**
        - TFHE: LWE ciphertexts, PBS as table lookup, radix blocks and carry propagation;
        - CKKS: slots, SIMD, levels/rescaling, polynomial approximation, BSGS rotations.
      - **Setup & method:**
        - the shared IR;
        - the quantized reference and the two comparators;
        - the harness;
        - parameters and security-estimate methodology (numbers from Phase 15);
        - the sample protocol (D3);
        - the bound-declaration rule (D7).
      - **Related work:** HE-MAN, Viand et al. SoK, HEIR, PEGASUS, CHIMERA, LOHEN, TT-TFHE,
        Concrete-ML (Chillotti et al.), EVA, LoLa, CryptoNets. Pull citations from
        `docs/PAPER.md` §3 and verify each against the primary source.
- [X] **After Phase 16:**
      - **Results:**
        - latency with CIs;
        - peak memory;
        - key and ciphertext sizes;
        - the accuracy split (quantization error vs CKKS approximation error, label-flip rate,
          margin-relative error);
        - cost proxies with the TFHE lookup/carry PBS split;
        - TFHE before/after;
        - trees;
        - the Concrete-ML calibration row.
      - **Discussion:**
        - when to pick which scheme (D1);
        - how sensitive scheme comparisons are to implementation choices (D17);
        - what batching would change (described, not claimed).
      - **Threats to validity and limitations:** carry forward `docs/COMPARISON.md`'s list,
        updated.
- [X] Generate every figure and table with a script from the Phase 16 results JSON. No
      hand-typed numbers. (Implemented in `Penumbra-FHE-Paper/scripts/generate_paper.py`; generates
      `values.tex`, `data-index.json`, 8 tables, and 3 TikZ/PGFPlots figures from locked Git blobs.)
- [X] Apply the claim-wording rules (`docs/PAPER.md` §5) in a dedicated pass. (Audited and recorded
      in `Penumbra-FHE-Paper/evidence/phase17-self-check.md`.)
- [X] No AI/agent authorship attribution anywhere (`AGENTS.md` §8). (Verified: anonymous ACM sigconf
      template; no agent signatures, headers, or attribution.)

### Exit Criteria

- [X] A complete draft within the page limit; every number generated from committed results. (11 pages,
      `target/pdf/main.pdf`; verified via `scripts.check_paper`.)
- [X] A self-check against `docs/PAPER.md` §5 is done and recorded in the paper repo. (Recorded in
      `Penumbra-FHE-Paper/evidence/phase17-self-check.md`.)
### Pitfalls

- **Letting results reshape the method.** The method section is written before the final
  numbers exist. Change it afterwards only for factual corrections.
- **Overclaiming the latency headline.** Scheme-level latency statements need the cost-proxy
  backing and the post-fix TFHE (D2).

---

## Phase 18 — External Review

**Goal:** At least one FHE-literate reader, plus upstream maintainers, check the work before
reviewers do. This stands in for the supervisor the project does not have (`docs/PAPER.md`
D9).

### Tasks

- [ ] Approach a professor at the owner's university working in cryptography, systems, or
      security. Ask for an informal read of the draft and, if they are an active arXiv author
      in `cs`, an **arXiv endorsement** for `cs.CR`.
- [ ] Ask the **tfhe-rs / Zama community** (forum or Discord) one narrow question: is the
      post-Phase-14 exact plaintext-weight dot product idiomatic, and is there a faster exact
      path in tfhe-rs 1.8.1? Include a minimal code snippet.
- [ ] Ask **poulpy's maintainers** one narrow question: are the CKKS usage choices (Option B
      BSGS packing, `PowerBasis` polynomial evaluation, `DEFAULT_PARAMS` in
      `crates/penumbra-ckks/src/params.rs`) reasonable for this workload?
- [ ] Log every piece of feedback and its resolution (fixed, or rebutted with reasons) in the
      paper repo.
- [ ] Any feedback that requires a library change goes back through Phases 14–16 under their
      rules. That includes a rerun if results change.

### Exit Criteria

- At least one external read completed; both upstream questions asked, and answers recorded or
  noted as unanswered.
- All feedback resolved or rebutted in writing.

### Pitfalls

- **Asking for a full review.** Upstream maintainers answer narrow questions; they won't
  review a paper.
- **Silently absorbing a methodology change.** If feedback changes a D-decision in
  `docs/PAPER.md`, the owner decides and the register is updated.

---

## Phase 19 — Publication & Artifact

**Goal:** The work is public, citable, and reproducible: an ePrint preprint, a DOI-backed
artifact, and a WAHC 2027 submission.

> **Read first:** [`docs/PAPER.md`](./docs/PAPER.md) D4/D8, D13, and the undergraduate
> logistics.

### Tasks

- [ ] **Artifact (D13).**
      - Tag the frozen Phase 16 commit in this repo.
      - Archive it on Zenodo (GitHub release integration) for a DOI.
      - The paper repo's script rebuilds every table and figure from this repo's
        `docs/results/*.json`.
      - The README states the exact toolchain: nightly rustc version, `poulpy-ckks 0.8.3`,
        `tfhe 1.8.1`, the HAL backend, and the machine.
- [ ] **IACR ePrint** submission (target Feb–Mar 2027). Only after Phases 14–16 are complete
      (D8).
- [ ] **arXiv `cs.CR`** once an endorsement is secured (Phase 18).
- [ ] **WAHC 2027:**
      - check the CFP when published (deadline, page limit, anonymization, dual-submission
        policy regarding the ePrint preprint);
      - format and submit;
      - look for student registration or travel grants.
- [ ] Link the preprint and DOI from `docs/COMPARISON.md` and `README.md`.
- [ ] Tick the Definition-of-Done item on the published comparison once the preprint is live.

### Exit Criteria

- The ePrint is live; the artifact has a DOI; the WAHC 2027 submission is made (or a documented
  decision to target a different venue).

### Pitfalls

- **Anonymization conflicts.** Check the venue's rules on preprints and on linking the public
  repo before submitting.
- **Artifact drift.** The DOI must point to the frozen Phase 16 commit, not a later `main`.

---

## Cross-Cutting Practices (apply in every phase)

- **The golden invariant is sacred:** every model, every phase — encrypted output matches the
  quantized-cleartext output, **bit-for-bit under TFHE, within the declared bound under
  CKKS**. Same reference, one comparator per backend. It's your truth oracle; never let it
  regress in CI (`AGENTS.md` §1.1).
- **New use case ⇒ new graph, never new crypto.** If a use case forces backend edits, the
  abstraction leaked (`PROJECT.md` §4). Fix the abstraction.
- **New backend ⇒ new crate, never new IR.** If a scheme forces an IR change, an
  op-vocabulary change, or a scheme branch in the eval loop, the backend abstraction leaked.
- **Backend parity.** Both backends consume the same IR, run the same models, and are
  measured by the same harness. Cross-backend numbers from two measurement paths are not
  results (`docs/COMPARISON.md`).
- **Fail loudly, early.** Unsupported ops, over-budget bit-widths, ops a backend cannot
  realize, and key/ciphertext handed to the wrong backend are all caught at compile/load time
  with actionable messages — never silently at runtime.
- **Resource budgets are everything** (`PROJECT.md` §9). Track centrally; TFHE's is radix
  capacity, CKKS's is depth/scale. They govern both accuracy and speed.
- **Runtime ≈ number of bootstraps — under TFHE.** Keep PBS count in mind for every op you
  add. Under CKKS the equivalent discipline is minimizing depth and packing slots.
- **Build in release mode for any timing.** Debug FHE is misleadingly slow, for `poulpy` as
  much as for `tfhe-rs`.
- **Keep the two IR definitions in lockstep** (Python ↔ Rust) via the conformance test +
  schema version — and keep the IR **backend-neutral** (`AGENTS.md` §5).

## Dependency Graph (what unblocks what)

```
P0 ──▶ P1 ──▶ P2 ──▶ P3 ──▶ P4 ──▶ P5 ──▶ P6 ──▶ P7 ──▶ P8 ──▶ P9 ──┬─▶ P10 ──▶ P11
                │             │      │      │                        │
                └─ golden test established and carried forward ─┘     └─▶ P12
                                     │
        (P5 quantization + P4 bit-width feed P6 ONNX lowering;
         P6 must exist before P7 faces; P8 broadens after P7 validates the waist)

P12 internals (spike-first, each stage gates the next):
    12.0 spike ──▶ 12.1 workspace + Backend trait ──▶ 12.2 CKKS backend
                                                    ──▶ 12.3 shared harness ──▶ 12.4 numbers

Paper track (docs/PAPER.md), after P11 and P12:
    P13 evidence audit ──▶ P14 TFHE spike + per-tensor width ──▶ P15 harness & protocol
        ──▶ P16 final runs + calibration ──▶ P17 results/discussion ──▶ P18 external review
        ──▶ P19 publication & artifact
    P17 setup + related work ── runs in parallel from P14 onward (no dependency on results)
    P18 feedback needing a library change ──▶ back through P14–P16 (rerun)
```

**P12 forks after P9 and runs ahead of P10–P11**, which are unstarted. It needs P9's
client/server split and key management, and P6–P7's committed models, but nothing from P10 or
P11. Note the feedback edge: **P10 (performance) inherits two backends to tune**, and P11's
release scope now includes documenting both.

**P13–P19 are sequential except P17's setup/related-work writing**, which starts alongside
P14 because it depends on no result. P15's bounds derivation must be committed before P16
touches the test set. P16 freezes the library commit that P19's artifact DOI points to.

## Definition of Done (the whole project)

- [ ] Load an ONNX model from any supported framework, composed of supported ops.
- [ ] Quantize it via the library (PTQ or QAT) with a measurable, documented accuracy gap.
- [ ] Run encrypted inference where the server only ever touches ciphertext.
- [ ] TFHE results match quantized-cleartext results exactly; CKKS results match within the
      declared bound, with the measured error reported.
- [ ] Adding a new use case requires no crypto-backend changes.
- [ ] Adding a new backend requires no IR, op-vocabulary, or eval-loop changes.
- [ ] Both backends run the same models under one harness, and the resulting scheme
      comparison — latency, accuracy, overhead — is published with its threats to validity.
- [ ] Installable via `pip`, documented, tested, benchmarked, and honestly scoped.
