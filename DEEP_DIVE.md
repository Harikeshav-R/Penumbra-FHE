# Penumbra-FHE: Comprehensive Architecture & Technical Deep Dive

> **Penumbra-FHE** is an open-source, production-grade library and experimental framework for **encrypted machine learning inference** on ONNX models over pluggable Fully Homomorphic Encryption (FHE) backends (**TFHE** and **CKKS**).
>
> It enables machine learning practitioners to export trained models from standard frameworks (PyTorch, scikit-learn, XGBoost) to ONNX, quantize them, and execute inference over encrypted inputs without writing cryptography code. Simultaneously, it serves as the experimental platform for a rigorous scientific study comparing the operational, memory, latency, and noise trade-offs of TFHE versus CKKS under a strictly controlled, shared intermediate representation.

---

## Table of Contents

1. [Executive Summary & Core Mission](#1-executive-summary--core-mission)
2. [Architectural Principles & The Narrow Waist](#2-architectural-principles--the-narrow-waist)
   - [The Three Layers](#the-three-layers)
   - [The Two Narrow Waists](#the-two-narrow-waists)
   - [Hard Invariants & Safety Gates](#hard-invariants--safety-gates)
3. [Technology Stack & Dependencies](#3-technology-stack--dependencies)
4. [End-to-End Execution Flow](#4-end-to-end-execution-flow)
5. [Layer 3: Python Frontend & Model Ingestion](#5-layer-3-python-frontend--model-ingestion)
   - [The ONNX Front Door (`onnx_loader.py`)](#the-onnx-front-door-onnx_loaderpy)
   - [Supported Operator Vocabulary (`op_registry.py`)](#supported-operator-vocabulary-op_registrypy)
   - [Quantization Engine (`quantization/`)](#quantization-engine-quantization)
   - [Automatic Requant Insertion & Radix Sizing (`compile.py`)](#automatic-requant-insertion--radix-sizing-compilepy)
   - [Bit-Width Budget Tracking (`bitwidth.py`)](#bit-width-budget-tracking-bitwidthpy)
   - [The Reference Integer Oracle (`reference.py`)](#the-reference-integer-oracle-referencepy)
   - [Tree Ensemble Adapter (`adapters/trees.py`)](#tree-ensemble-adapter-adapterstreespy)
   - [User API & PyO3 Bridge (`model.py`, `client.py`)](#user-api--pyo3-bridge-modelpy-clientpy)
6. [Layer 2: Backend-Neutral Rust Core (`penumbra-core`)](#6-layer-2-backend-neutral-rust-core-penumbra-core)
   - [The `Backend` Trait Contract (`backend.rs`)](#the-backend-trait-contract-backendrs)
   - [Intermediate Representation Schema (`ir.rs`)](#intermediate-representation-schema-irrs)
   - [Graph Evaluator & Topological Sort (`eval.rs`)](#graph-evaluator--topological-sort-evalrs)
   - [Semantics-Preserving Graph Fusion (`optimize.rs`)](#semantics-preserving-graph-fusion-optimizers)
   - [Bit-Width Verification Engine (`bitwidth.rs`)](#bit-width-verification-engine-bitwidthrs)
   - [Wire Serialization & Envelope Headers (`wire.rs`)](#wire-serialization--envelope-headers-wirers)
7. [Layer 1: TFHE Backend (`penumbra-tfhe`)](#7-layer-1-tfhe-backend-penumbra-tfhe)
   - [Cryptographic Principles: CGGI & Radix Representation](#cryptographic-principles-cggi--radix-representation)
   - [Cost Model: Programmable Bootstrapping (PBS) as LUT](#cost-model-programmable-bootstrapping-pbs-as-lut)
   - [Operator Implementations (`ops/`)](#operator-implementations-ops)
   - [Per-Tensor Radix Width Optimization (`width.rs`)](#per-tensor-radix-width-optimization-widthrs)
   - [Key Management & Serialization (`keys.rs`, `encrypt.rs`)](#key-management--serialization-keysrs-encryptrs)
8. [Layer 1: CKKS Backend (`penumbra-ckks`)](#8-layer-1-ckks-backend-penumbra-ckks)
   - [Cryptographic Principles: Leveled Homomorphic Encryption](#cryptographic-principles-leveled-homomorphic-encryption)
   - [SIMD Slot Packing & Parameters (`params.rs`)](#simd-slot-packing--parameters-paramsrs)
   - [Linear Algebra via Halevi-Shoup Diagonal Transforms (`matvec.rs`)](#linear-algebra-via-halevi-shoup-diagonal-transforms-matvecrs)
   - [Nonlinear Operators via Minimax Polynomials (`polymap.rs`)](#nonlinear-operators-via-minimax-polynomials-polymaprs)
   - [Declared Calibration Error Bounds (`bounds.rs`)](#declared-calibration-error-bounds-boundsrs)
   - [Preflight Depth Budgeting & Unsupported Ops](#preflight-depth-budgeting--unsupported-ops)
9. [Benchmarking Harness & Controlled Comparison Study (`penumbra-bench`)](#9-benchmarking-harness--controlled-comparison-study-penumbra-bench)
   - [Experimental Protocol & Hardware Pinning](#experimental-protocol--hardware-pinning)
   - [Measurement Methodology: Criterion, RSS Memory, Wire Sizes](#measurement-methodology-criterion-rss-memory-wire-sizes)
   - [Security Estimation (SageMath / Lattice-Estimator)](#security-estimation-sagemath--lattice-estimator)
   - [External Calibration Against Concrete-ML](#external-calibration-against-concrete-ml)
   - [Synthesized Experimental Results](#synthesized-experimental-results)
   - [Scientific Conclusions & Operational Trade-offs](#scientific-conclusions--operational-trade-offs)
10. [Repository Structure, Tooling & Workflows](#10-repository-structure-tooling--workflows)

---

## 1. Executive Summary & Core Mission

Fully Homomorphic Encryption (FHE) allows a server to evaluate arbitrary functions directly over encrypted data without learning anything about the client's inputs or predictions. However, adopting FHE in production machine learning has historically faced two prohibitive barriers:

1. **Extreme Engineering Complexity:** Developers typically have to hand-craft cryptographic circuits, schedule bootstrapping operations, manually compute fixed-point scaling factors, and manage noise budgets across polynomial rings.
2. **Confounded Scheme Comparisons:** The two primary FHE paradigms—**TFHE** (discrete, exact integer operations via Programmable Bootstrapping) and **CKKS** (approximate, vector-batched floating-point arithmetic via SIMD packing)—have rarely been compared on equal footing. Prior literature evaluated different model structures, disparate quantization policies, and non-overlapping compiler toolchains, obscuring whether performance differences stemmed from the underlying cryptography or compiler artifacts.

**Penumbra-FHE solves both problems:**
- **As an ML Library:** It exposes a standard, clean Python API. An ONNX model exported from PyTorch, scikit-learn, or XGBoost is loaded, calibrated, quantized, lowered into an optimized intermediate graph, and evaluated under FHE with zero cryptography code required from the user.
- **As a Research Benchmark:** It implements a **controlled measurement framework**. Both backends (`penumbra-tfhe` and `penumbra-ckks`) consume the **exact same quantized IR graph**, execute identical model architectures, and are validated against a **unified integer reference truth oracle**. This isolates quantization error from polynomial approximation noise and provides an apples-to-apples performance comparison.

### What Penumbra-FHE Is NOT
- **Not a general-purpose FHE compiler:** It does not trace arbitrary Python/C++ control flow, synthesize Boolean ASTs, or emit LLVM/MLIR circuits. It targets a fixed, closed vocabulary of ~8 core ML operators.
- **Not an LLM serving engine:** It is designed for small to medium-scale machine learning models (e.g. tabular classifiers, image classification CNNs, decision tree ensembles, and facial recognition embeddings) where latencies range from hundreds of milliseconds to several minutes per inference.
- **Not a dynamic circuit generator:** Machine learning layers are mapped directly to hand-tuned, hardware-accelerated cryptographic primitives.

---

## 2. Architectural Principles & The Narrow Waist

The defining design philosophy of Penumbra-FHE is the **three-tier architecture** separated by **two narrow waists**.

```
┌────────────────────────────────────────────────────────────────────────┐
│ Layer 3: MODEL ADAPTERS & INGESTION (Python / Host)                    │
│   • PyTorch CNNs        • scikit-learn Classifiers                     │
│   • Tabular MLPs        • XGBoost / Decision Tree Ensembles            │
│   • ONNX Front Door     • PTQ / QAT Quantization Engine                │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                         WAIST 1: The Stable IR
                         (Backend-Neutral JSON Graph,
                          Schema Version 0.10.0)
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│ Layer 2: CORE GRAPH ENGINE (penumbra-core / Rust)                      │
│   • IR Deserialization & Schema Validation                             │
│   • Stable Kahn Topological Ordering                                   │
│   • Semantics-Preserving Graph Fusion Pass (optimize.rs)               │
│   • Static Bit-Width Tracking & Radix Budget Checker                   │
│   • Generic Evaluation Loop (eval.rs) & Profiling                      │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                         WAIST 2: The `Backend` Trait
                         (penumbra-core::backend::Backend)
                                    │
┌───────────────────────────────────┴────────────────────────────────────┐
│ Layer 1: PLUGGABLE FHE BACKENDS (Rust)                                 │
│   ┌────────────────────────────────┐ ┌───────────────────────────────┐ │
│   │ penumbra-tfhe (tfhe-rs)        │ │ penumbra-ckks (poulpy-ckks)   │ │
│   │ • Exact small integers         │ │ • Leveled approximate reals   │ │
│   │ • Radix shortint representation│ │ • 256-slot SIMD tensor packing│ │
│   │ • LUT via Programmable Bootstr.│ │ • Minimax Remez polynomials   │ │
│   │ • Per-tensor radix trimming    │ │ • Halevi-Shoup diagonal mult  │ │
│   └────────────────────────────────┘ └───────────────────────────────┘ │
└────────────────────────────────────────────────────────────────────────┘
```

### The Three Layers

1. **Layer 3 (Python Frontend & Adapters):** Operates entirely host-side on cleartext data. It parses ONNX models, fuses batch normalization, computes quantization parameters (scales, zero-points, and lookup tables), tracks analytical bit-width growth, and serializes the network into the backend-neutral Intermediate Representation (IR).
2. **Layer 2 (Core Graph Engine — `penumbra-core`):** Written entirely in Rust. It contains **no cryptographic code and no scheme-specific branching**. It is responsible for parsing and validating the IR, checking static resource budgets, performing semantics-preserving graph optimizations, ordering nodes topologically, and dispatching execution to an abstract backend.
3. **Layer 1 (Pluggable Cryptographic Backends):** Implements concrete homomorphic encryption schemes. Each backend is a self-contained crate that implements the `Backend` trait, providing server-side evaluation primitives (addition, scalar multiplication, univariate nonlinear mapping) and client-side key generation, encryption, and decryption.

### The Two Narrow Waists

- **Waist 1 (The Stable IR):** A declarative JSON specification (`SCHEMA_VERSION = "0.10.0"`) defining model topology, integer weights, scalar biases, pooling configurations, and lookup tables. It decouples machine learning ingestion from execution: *adding a new model never touches the crypto layer, it only emits a standard IR graph.*
- **Waist 2 (The `Backend` Trait):** A unified Rust trait defining the evaluation primitives that ML operators call. It decouples the execution engine from the cryptographic implementation: *adding a new FHE scheme never touches the IR, the op vocabulary, or the graph evaluator.*

### Hard Invariants & Safety Gates

1. **The Golden Invariant (One Reference, Dual Comparators):**
   Encrypted outputs must match the cleartext quantized-integer reference forward pass (`python/penumbra/reference.py:evaluate_graph_int`).
   - For **TFHE**: The match must be **bit-for-bit exact**. Any discrepancy is treated as an implementation or quantization bug, never as cryptographic noise.
   - For **CKKS**: The discrepancy must fall strictly within a **pre-declared mathematical error bound** ($2.0 \times \text{p99}$ calculated over a calibration dataset).
2. **The Narrow-Waist Discipline:**
   - A new use case (e.g. face recognition or decision trees) only ever adds a Layer-3 adapter or ONNX file; it never touches Layer 1 or Layer 2.
   - A new cryptographic backend only ever adds a Layer-1 crate; it never introduces scheme-specific flags or branches into Layer 2 or Layer 3.
3. **Fail Loudly and Early:**
   Unsupported operators, incompatible bit-widths, or multiplicative depths exceeding parameter budgets are rejected at load/compilation time. The system lists **all** failing conditions in a single actionable error report rather than failing dynamically mid-inference.

---

## 3. Technology Stack & Dependencies

| Subsystem | Component / Tool | Version / Pin | Purpose & Rationale |
|---|---|---|---|
| **Python Toolchain** | Python | `>=3.10, <3.13` | Primary frontend runtime |
| | `uv` | Latest | Project standard for hermetic package and virtualenv management |
| | `maturin` | `~1.9` | High-performance build backend for PyO3 Rust extension modules |
| | `ruff` & `black` | `0.6+` / `24.8+` | Code formatting, import sorting, and linting |
| | `pytest` & `hypothesis` | `8+` / `6.100+` | Unit testing and property-based model generation |
| **ML & Quantization** | `onnx` | `>=1.16` | Model parsing, validation, and shape inference |
| | `numpy` | `>=1.26` | High-speed array manipulation and reference calibration |
| | `torch` (optional extra `ml`) | `>=2.2` (CPU pinned) | PyTorch model definition and QAT export |
| | `brevitas` (optional extra `ml`) | `>=0.10` | Quantization-aware training library |
| | `scikit-learn` (optional extra `ml`)| `>=1.3` | Reference tabular/linear models and `load_digits` dataset |
| | `onnxruntime` (optional extra `ml`)| `>=1.17` | Differential-fidelity oracle testing against raw ONNX |
| | `skl2onnx` & `xgboost` | `>=1.16` / `>=2.0` | Model exporters for decision trees and gradient boosting |
| **Rust Toolchain** | Rust Edition | `2021` (v1.83+ stable) | Systems programming language for core and TFHE |
| | Cargo Workspace | Resolver v2 | Multi-crate workspace management |
| **FHE Cryptography** | `tfhe` (`penumbra-tfhe`) | `1.6` (`shortint`, `integer`) | High-level integer FHE with Programmable Bootstrapping |
| | `poulpy-ckks` (`penumbra-ckks`) | `0.8.3` | Pure Rust leveled CKKS implementation |
| | `poulpy-cpu-arm` / `-avx` | `0.8.3` | Hardware-accelerated CPU HAL for Poulpy (NEON/AVX2) |
| **Serialization & IPC** | `serde` / `serde_json` | `1.0` | Serialization of IR graphs, reports, and configs |
| | `bincode` | `1.3` | Compact binary serialization of cryptographic keys and ciphertexts |
| | `pyo3` (`penumbra-py`) | `0.23` | High-efficiency Python bindings without GIL overhead |
| **Harness & Systems** | `rayon` | `1.10` | Multithreaded evaluation and parallel operator execution |
| | `criterion` (`penumbra-bench`)| `0.7` | Rigorous statistical latency benchmarking (95% CI) |
| | `libc` | `0.2` | Process-level memory monitoring (`getrusage(RUSAGE_SELF)`) |
| | `malb/lattice-estimator` | Commit `53da598` | SageMath lattice-security estimation |

---

## 4. End-to-End Execution Flow

The full lifecycle of an encrypted inference in Penumbra-FHE encompasses export, host-side compilation, cryptographic key generation, encryption, evaluation, and client-side decryption:

```
[ TRAIN & EXPORT ]
   PyTorch / Scikit-Learn / XGBoost
                 │
                 ▼
         model.onnx / AST
                 │
[ LAYER 3: INGESTION & COMPILATION ]
                 ▼
   fhe.load_onnx("model.onnx")
   ├── onnx_loader.py: Parse, infer shapes, fold BatchNorm/Bias
   ├── Model.quantize(calib_data, n_bits=4):
   │     ├── Calibration: Observe accumulator distributions (MinMax/Percentile)
   │     ├── PTQ: Compute int weights, bias, scales, and zero-points
   │     ├── Activation Fusion: Fuse ReLU into Requant, build LUTs
   │     ├── compile.py: Insert Requant nodes, minimize radix num_blocks
   │     └── reference.py: Verify integer graph against oracle
   └── Model.export("model.fhe") ──▶ Emits backend-neutral IR (JSON)
                 │
[ CLIENT-SIDE INITIALIZATION ]
                 ▼
   Key Generation & Encryption (client.py / Backend::keygen)
   ├── Client generates ClientKey (secret) and ServerKey (public evaluation)
   ├── Client encrypts input vector x ──▶ Encrypted Ciphertext Vector (CtVec)
   └── Client sends {CtVec, ServerKey, model.fhe} to Server
                 │
[ SERVER-SIDE EVALUATION (ZERO-KNOWLEDGE) ]
                 ▼
   penumbra-core::eval::evaluate_graph()
   ├── ir.rs: Validate schema_version ("0.10.0") & parse JSON
   ├── optimize.rs: Fuse adjacent single-block LUT nodes (Requant + Activation)
   ├── bitwidth.rs: Preflight check against backend resource budget
   ├── Kahn Topological Sort: Resolve node execution order
   └── Walk Graph Nodes:
         For each node (Linear, Conv2d, Requant, Activation, etc.):
             Dispatch to Backend (TfheBackend / CkksBackend)
             ├── TFHE: Plaintext matmul + PBS lookup table evaluation
             └── CKKS: SIMD diagonal matmul + Minimax polynomial approximation
                 │
[ CLIENT-SIDE RECEPTION ]
                 ▼
   Client receives output ciphertext vector
   └── Backend::decrypt_vec(ClientKey, CtVec) ──▶ Plaintext Integer/Float Output
```

---

## 5. Layer 3: Python Frontend & Model Ingestion

The Python frontend (`python/penumbra/`) serves as the model compiler and user interface. It is architected to eliminate all manual cryptographic math for the end user.

### The ONNX Front Door (`onnx_loader.py`)

`penumbra.load_onnx(path, input_bits=4)` ingests standard ONNX graphs:
1. **Validation & Opset Checking:** Enforces compatibility with ONNX opset ranges (Opset 13 to 21). Validates structural invariants via `onnx.checker.check_model`.
2. **Shape Inference & Constant Extraction:** Runs `onnx.shape_inference.infer_shapes` to resolve dynamic dimensions and parses all initializers into contiguous NumPy arrays.
3. **BatchNorm & Bias Folding:** Detects `Conv -> BatchNormalization` or `Gemm -> BatchNormalization` patterns and analytically folds scale, variance, mean, and bias into the parent layer's weights:
   $$W_{\text{folded}} = W \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}, \quad b_{\text{folded}} = \left(b - \mu\right) \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} + \beta$$
4. **Structural Lowering:** Strips trailing Softmax/ArgMax operators (logits are decrypted and argmaxed client-side). Lowers operators to intermediate `penumbra.layers` classes (`Conv2d`, `Linear`, `Pool`, `Activation`, `Add`, `Concat`, `Split`).
5. **Fail Loudly:** If an unsupported operator or unsupported attribute (e.g. dilated convolution or multi-head attention) is encountered, `UnsupportedModelError` compiles and reports **all** violations at once.

### Supported Operator Vocabulary (`op_registry.py`)

Penumbra restricts its supported vocabulary to ~8 core primitives:
- `Linear`: Dense matrix-vector multiplication ($y = Wx + b$).
- `Conv2d`: 2D spatial convolution ($N \times C \times H \times W$) with stride and padding.
- `Activation`: Arbitrary 1-input univariate nonlinear functions (ReLU, Sigmoid, Tanh, GELU, LeakyReLU, HardSwish, ELU).
- `Requant`: Rescaling wide accumulators to narrow activation bit-widths with fused rounding and clamping.
- `Pool`: Spatial Average Pooling and Max Pooling.
- `Compare` / `Argmax`: Scalar threshold comparisons and 2-class binary decision heads.
- `Add`: Elementwise residual additions ($y = a + b$).
- `Concat` / `Split`: Dimension-preserving tensor joining and contiguous slicing.

### Quantization Engine (`quantization/`)

Quantization is treated as an automated service, not a user burden (`PROJECT.md` §8).
- **Observers (`calibration.py`):** Passes unlabelled calibration samples through the float graph. Supports:
  - `MinMaxObserver`: Identifies exact maximum dynamic range without clipping.
  - `PercentileObserver`: Clips distribution tails (e.g. 99.9th percentile) to optimize scale for heavy-tailed activation distributions.
  - `MSEObserver`: Minimizes mean-squared error between float and quantized representations.
- **Post-Training Quantization (`ptq.py`):** Calculates symmetric integer scales:
  $$S = \frac{\max(|x|)}{2^{b-1} - 1}, \quad q = \text{clip}\left(\left\lfloor \frac{x}{S} + 0.5 \right\rfloor, -2^{b-1}, 2^{b-1}-1\right)$$
- **Requantization Calibration (`choose_requant_params`):** When computing layer cascades ($y = Wx$), the accumulator scale is $S_{\text{acc}} = S_w \cdot S_x$. To map this wide accumulator to the next layer's input scale $S_{\text{next}}$, the requantizer computes:
  $$\text{scale\_ratio} = \frac{S_{\text{acc}}}{S_{\text{next}}} \approx \frac{\text{mult}}{2^{\text{shift}}}$$
  The integer parameters $(\text{mult}, \text{shift}, \text{round\_bias})$ are chosen using rational approximation such that multiplier bit growth does not exceed the radix budget.
- **Lookup Table Generation (`lut.py`):** For discrete activations, precomputes full mapping tables $T[i]$ for all inputs $i \in [0, 2^{\text{in\_bits}}-1]$.

### Automatic Requant Insertion & Radix Sizing (`compile.py`)

After linear ops (`Conv2d` or `Linear`), accumulators expand to wide bit-widths (often 12–24 bits). If left uncompressed, subsequent layers would overflow.
- `compile.insert_requants` analyzes tensor consumers and automatically injects a `Requant` node between linear operators and subsequent consumers.
- **Activation Fusion:** If a `Linear` or `Conv2d` is followed by a ReLU `Activation`, the ReLU is fused directly into the `Requant`'s clamp operation (`clamp_lo = 0`), eliminating an entire lookup table operation. Non-ReLU activations are materialized as a signed Requant followed by an explicit `Activation` LUT.
- **Radix Optimization:** Searches for the global minimal `num_blocks` that accommodates both intermediate tensor bit-widths and internal Requant multiplication peaks.

### Bit-Width Budget Tracking (`bitwidth.py`)

Under TFHE, precision is bounded by the radix capacity:
$$\text{Capacity} = \text{num\_blocks} \times \text{MESSAGE\_BITS} \quad (\text{default: } 2 \text{ bits/block})$$
The bit-width tracker implements strict, scheme-neutral analytical propagation rules:
- **`Linear` / `Conv2d`:**
  $$\text{out\_bits} = \max\left(\text{in\_bits} + \text{weight\_bits} + \lceil \log_2(\text{fan\_in}) \rceil, \; \text{magnitude\_bits}(\text{bias})\right) + 2$$
- **`Activation`:** Constrained to `output_bits` (governed by the LUT domain).
- **`Requant`:** Constrained to `out_bits`.
- **`Pool(avg)`:** $\text{in\_bits} + \lceil \log_2(\text{kernel\_h} \times \text{kernel\_w}) \rceil$.
- **`Pool(max)`:** $\text{in\_bits}$.
- **`Add`:** $\max(\text{bits}_a, \text{bits}_b) + 1$.
- **`Compare` / `Argmax`:** $1$ bit.

### The Reference Integer Oracle (`reference.py`)

`evaluate_graph_int(graph, inputs)` executes the graph in pure, unbounded Python integers (`int`).
- It is the **ground truth oracle** for the entire project.
- Every fixture, every golden test in Rust, and every FHE execution is compared directly against this function.
- By guaranteeing that both the TFHE and CKKS pipelines target this exact function, the project ensures that mathematical accuracy comparisons remain completely unconfounded.

### Tree Ensemble Adapter (`adapters/trees.py`)

Penumbra introduces a novel 4-stage formulation that lowers Decision Trees, Random Forests, and XGBoost models into standard narrow-waist IR operators without requiring any ciphertext-ciphertext multiplications:
1. `split_cmp` (`Compare` Op): Evaluates all internal node decision predicates ($x_i > \text{threshold}$) homomorphically across all trees in parallel, yielding a binary indicator vector $\{0, 1\}$.
2. `leaf_score` (`Linear` Op): Multiplies the decision indicators by a path routing matrix. Each leaf path condition requires $k$ matching decisions; the linear layer computes an accumulator score where matching all path conditions achieves a target sum.
3. `leaf_sel` (`Compare` Op): Evaluates $\text{score} \ge k$, generating a one-hot indicator bit for the single active leaf in each tree.
4. `logits` (`Linear` Op): Multiplies the one-hot leaf indicator vector by the leaf regression values to produce the final ensemble class logits.

### User API & PyO3 Bridge (`model.py`, `client.py`)

- **High-Level API:** Exposes `Model.quantize()`, `Model.export()`, and `Model.predict_encrypted(x)`.
- **Session Modes:**
  - *Ephemeral (All-in-one):* Generates temporary keys in memory for quick script execution.
  - *Persistent KeySet:* Saves `client.key` (held strictly by the client) and `server.key` (deployed to the server) to disk, avoiding key generation costs on repeated inferences.
- **PyO3 Bindings (`crates/penumbra-py/`):** Exposes `_penumbra.run_encrypted`, releasing the Python Global Interpreter Lock (GIL) during cryptographic execution.

---

## 6. Layer 2: Backend-Neutral Rust Core (`penumbra-core`)

The `penumbra-core` crate forms the architectural heart of the system. It enforces that FHE cryptography is completely decoupled from graph evaluation.

### The `Backend` Trait Contract (`backend.rs`)

The `Backend` trait defines the operational boundary required to execute any neural network or tree model:

```rust
pub trait Backend: 'static + Send + Sync {
    type Ciphertext: Clone + Send + Sync;
    type ServerKey: Send + Sync;
    type ClientKey: Send + Sync;

    fn name(&self) -> &'static str;
    fn build_op(&self, spec: &OpSpec) -> Result<Box<dyn Op<Self>>, String>;
    fn build_op_with_bits(
        &self,
        spec: &OpSpec,
        input_bits: &[usize],
        output_bits: &[usize],
    ) -> Result<Box<dyn Op<Self>>, String>;
    fn check_graph_budget(&self, graph: &Graph) -> Result<(), String>;
    fn measured_counters(&self) -> Vec<(&'static str, u64)>;

    // Server-side evaluation primitives
    fn create_trivial_zero(&self, sk: &Self::ServerKey, num_blocks: usize) -> Self::Ciphertext;
    fn add(&self, sk: &Self::ServerKey, a: &Self::Ciphertext, b: &Self::Ciphertext) -> Self::Ciphertext;
    fn scalar_mul(&self, sk: &Self::ServerKey, a: &Self::Ciphertext, scalar: i64) -> Self::Ciphertext;
    fn scalar_add(&self, sk: &Self::ServerKey, a: &Self::Ciphertext, scalar: i64) -> Self::Ciphertext;
    fn scalar_ge(&self, sk: &Self::ServerKey, a: &Self::Ciphertext, threshold: i64) -> Self::Ciphertext;
    fn max(&self, sk: &Self::ServerKey, a: &Self::Ciphertext, b: &Self::Ciphertext) -> Self::Ciphertext;
    fn scalar_max(&self, sk: &Self::ServerKey, a: &Self::Ciphertext, scalar: i64) -> Self::Ciphertext;
    fn scalar_min(&self, sk: &Self::ServerKey, a: &Self::Ciphertext, scalar: i64) -> Self::Ciphertext;
    fn scalar_right_shift(&self, sk: &Self::ServerKey, a: &Self::Ciphertext, shift: u32) -> Self::Ciphertext;
    fn apply_lut(&self, sk: &Self::ServerKey, a: &Self::Ciphertext, lut: &[u64], num_blocks: usize) -> Self::Ciphertext;

    // Client-side key and boundary primitives
    fn keygen(&self, num_blocks: usize) -> (Self::ClientKey, Self::ServerKey);
    fn encrypt(&self, ck: &Self::ClientKey, input: &[i64]) -> Vec<Self::Ciphertext>;
    fn decrypt_label(&self, ck: &Self::ClientKey, out: &[Self::Ciphertext]) -> i64;
    fn decrypt_vec(&self, ck: &Self::ClientKey, out: &[Self::Ciphertext]) -> Vec<i64>;
    fn serialize_cts(&self, cts: &[Self::Ciphertext]) -> Result<Vec<u8>, String>;
    fn deserialize_cts(&self, bytes: &[u8]) -> Result<Vec<Self::Ciphertext>, String>;
    fn serialize_client_key(&self, ck: &Self::ClientKey, num_blocks: usize) -> Result<Vec<u8>, String>;
    fn serialize_server_key(&self, sk: &Self::ServerKey, num_blocks: usize) -> Result<Vec<u8>, String>;
}
```

### Intermediate Representation Schema (`ir.rs`)

The IR is defined by the root `Graph` struct:
```rust
pub const SCHEMA_VERSION: &str = "0.10.0";

pub struct Graph {
    pub schema_version: String,
    pub num_blocks: usize,
    pub input_bits: usize,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub nodes: Vec<Node>,
}

pub struct Node {
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub op: OpSpec,
}
```
`OpSpec` is an internally tagged enum supporting `Linear`, `Conv2d`, `Activation`, `Argmax`, `Compare`, `Requant`, `Pool`, `Add`, `Concat`, and `Split`.

### Graph Evaluator & Topological Sort (`eval.rs`)

- **Topological Sorting:** Employs a deterministic **Stable Kahn Algorithm**. If multiple nodes are simultaneously ready for evaluation, it preserves their original serial emission index. Cycles, undefined inputs, and duplicate outputs trigger loud, immediate errors.
- **Evaluation Loop (`evaluate_graph`):** Resolves named input tensors from an environment map, allocates ciphertext vectors, iterates over ordered nodes, and dispatches them via `Op::eval_n`.
- **Instrumentation (`evaluate_graph_profiled`):** Hooks into the evaluation loop to capture exact wall-clock build time, evaluation time, tensor dimensions, and hardware performance counters (e.g. PBS counts) per node.

### Semantics-Preserving Graph Fusion (`optimize.rs`)

Before execution, `optimize_graph` executes an iterative algebraic rewrite pass that simplifies adjacent single-block lookup-table nodes:
- **`Requant` + `Activation` Fusion:** Composes the rescale/clamp table with the activation function:
  $$T_{\text{fused}}[x] = \text{LUT}_{\text{act}}\left[\text{LUT}_{\text{requant}}[x]\right]$$
- **`Activation` + `Activation` Fusion:** Collapses chained univariate functions into a single table lookup.
- **`Requant` + `Requant` Fusion:** Composes successive rescalings.
- **Impact:** Each fused node eliminates an entire round of Programmable Bootstrapping in TFHE (saving ~15–30 ms per ciphertext element) and saves multiplicative depth under CKKS.

### Bit-Width Verification Engine (`bitwidth.rs`)

Provides the Rust implementation of `propagate_bit_widths` and `check_graph_bit_width_budget`. It traverses the graph, independently computes output precision at every edge, and validates that no intermediate accumulator exceeds the declared `num_blocks * 2` bits capacity.

### Wire Serialization & Envelope Headers (`wire.rs`)

Cryptographic payloads (keys and ciphertexts) are wrapped in tagged binary envelopes:
- Starts with a length-prefixed JSON header: `{"scheme": "tfhe", "num_blocks": 8, ...}`.
- Followed by the `bincode`-serialized cryptographic payload.
- Incompatible schemes (e.g. attempting to pass a CKKS ciphertext to a TFHE server key) produce clean, actionable error messages rather than unhandled deserialization panics.

---

## 7. Layer 1: TFHE Backend (`penumbra-tfhe`)

`penumbra-tfhe` realizes the `Backend` trait over `tfhe-rs` (v1.6).

### Cryptographic Principles: CGGI & Radix Representation

TFHE operates over the torus ($\mathbb{T} = \mathbb{R} / \mathbb{Z}$) using the Chillotti-Gama-Georgieva-Izabachène (CGGI) construction.
- **Shortint Blocks:** To represent integers larger than 2–4 bits, Penumbra uses **Radix Representation** (`SignedRadixCiphertext`). An integer is decomposed across $B$ independent shortint ciphertexts:
  $$X = \sum_{i=0}^{B-1} x_i \cdot 2^{i \cdot \text{MESSAGE\_BITS}}$$
- **Default Profile (`PARAM_MESSAGE_2_CARRY_2_KS_PBS`):**
  - **Message space:** 2 bits per block ($\{0, 1, 2, 3\}$).
  - **Carry space:** 2 bits per block (allows accumulation of up to 3 unbootstrapped additions before carry clearing).
  - **Security parameters:** LWE dimension $n = 918$, GLWE polynomial degree $N = 2048$, modulus $q = 2^{64}$. Yields **134.8 bits of classical security**.

### Cost Model: Programmable Bootstrapping (PBS) as LUT

In TFHE, arithmetic operations diverge sharply in cost:
- **Ciphertext + Ciphertext Addition:** Homomorphic addition of LWE ciphertexts. Extremely fast ($< 1$ microsecond). No bootstrap.
- **Ciphertext $\times$ Plaintext Scalar Multiplication:** Scalar multiplication of LWE vectors. Very fast ($< 5$ microseconds). No bootstrap.
- **Univariate Nonlinear Functions (PBS):** Evaluated via **Programmable Bootstrapping**. A lookup table polynomial $P(X)$ is encoded in a GLWE ciphertext and rotated homomorphically by the LWE phase during noise reduction.
  $$\text{Runtime Cost} \approx \mathcal{O}(\text{Total PBS Count})$$
  Evaluating a single PBS takes $\sim 5\text{--}15$ ms on modern hardware. Therefore, minimizing the number of bootstraps is the primary optimization goal for TFHE.

### Operator Implementations (`ops/`)

- **`Linear` (`ops/linear.rs`):** Computes $\sum W_{ij} \cdot x_j + b_i$. Because weights $W_{ij}$ and bias $b_i$ are cleartext integers, this requires zero bootstraps—only scalar multiplications and additions. Uses `rayon` to parallelize over output rows.
- **`Conv2d` (`ops/conv2d.rs`):** Slide plaintext kernels over encrypted input patches. Multiplications and accumulations are pure linear arithmetic ($0$ PBS).
- **`Activation` (`ops/activation.rs`):** Applies univariate LUT via `sk.apply_lookup_table()`. Costs 1 PBS per tensor element.
- **`Requant` (`ops/requant.rs`):** Rescales wide accumulators back to small bit-widths. Under per-tensor width optimization, Requant applies a univariate PBS lookup table that simultaneously executes clamping, rounding, scaling, and carry clearing in 1 PBS per element.
- **`Pool` (`ops/pool.rs`):** `Pool(avg)` sums in-bounds pixels via linear addition ($0$ PBS). `Pool(max)` evaluates a reduction tree using homomorphic `max` operations (each max costs PBS).
- **`Compare` / `Argmax` (`ops/compare.rs`, `ops/argmax.rs`):** Uses bivariate lookup tables or `scalar_ge` to produce binary decision bits.

### Per-Tensor Radix Width Optimization (`width.rs`)

Historically, all ciphertexts in an FHE graph were allocated to the maximum model-level capacity (e.g. 8 blocks = 16 bits). This incurred massive overhead, because evaluating a PBS on an 8-block ciphertext requires 8 block bootstraps, even if the value only occupies 2 bits.

Penumbra introduced **Per-Tensor Radix Sizing** (Decision D14, `width.rs`):
- Layer 2 tracks the exact analytical bit-width of every intermediate tensor.
- `build_op_with_bits` sizes each node's ciphertexts to the exact precision required by that layer.
- **Zero-Cost Trimming:** Trimming an 8-block ciphertext down to 2 blocks on the server is **free ($0$ PBS)**—it simply drops the upper shortint blocks.
- **Sign Extension:** Extending a small ciphertext to a wider accumulator costs at most 1 PBS.
- **Impact:** Achieved a **56.6% reduction in total PBS operations** and an overall **2.37x end-to-end speedup** across all benchmark models (Phase 14).

---

## 8. Layer 1: CKKS Backend (`penumbra-ckks`)

`penumbra-ckks` realizes the `Backend` trait over `poulpy-ckks` (v0.8.3) and pure-Rust CPU hardware acceleration (`poulpy-cpu-arm` / `poulpy-cpu-avx`).

### Cryptographic Principles: Leveled Homomorphic Encryption

Cheon-Kim-Kim-Song (CKKS) is a leveled homomorphic encryption scheme supporting approximate complex arithmetic over fixed-point vectors.
- **Ciphertext Structure:** An RLWE ciphertext $(c_0, c_1) \in \mathcal{R}_q^2$ where $\mathcal{R}_q = \mathbb{Z}_q[X]/(X^N + 1)$.
- **Multiplicative Depth & Levels:** Each multiplication between two ciphertexts (or ciphertext and plaintext) scales the ciphertext and consumes modulus bits. To prevent noise overflow, ciphertexts are **rescaled**, consuming one level. Unlike TFHE, which bootstraps dynamically, Penumbra's CKKS backend operates in the **leveled regime**: models must execute within a pre-allocated multiplicative depth budget without bootstrapping.

### SIMD Slot Packing & Parameters (`params.rs`)

CKKS packs vectors of numbers into the coefficients of a single polynomial using canonical embedding:
- **Default Parameter Set (`DEFAULT_PARAMS`):**
  - **Ring dimension:** $N = 16384$.
  - **Slots:** $N / 2 = 8192$ complex slots.
  - **Active Linear Transform Slots (`lt_slots`):** Fixed to **256 slots** (bounds the size of the Galois automorphism key set).
  - **Total Modulus:** $k = 360$ bits ($q = 2^{360}$).
  - **Scaling Factor:** $\Delta = 2^{30}$ ($\log_2(\Delta) = 30$ bits).
  - **Secret Distribution:** Uniform ternary ($s \in \{-1, 0, 1\}^N$, probability $2/3$). Yields **127.6 bits of classical security** (evaluated at the public evaluation key level).

### Linear Algebra via Halevi-Shoup Diagonal Transforms (`matvec.rs`)

Matrix-vector multiplication ($y = Wx + b$) in packed SIMD CKKS cannot be done with naive row-column dot products.
Penumbra implements the **Halevi-Shoup diagonal decomposition algorithm**:
1. Matrix $W$ is decomposed into a set of generalized diagonals:
   $$d_k(i) = W_{i, \, (i+k) \pmod M}$$
2. The input ciphertext is cyclically rotated by $k$ slots using Galois automorphisms:
   $$y = \sum_{k} d_k \odot \text{Rotate}(x, k) + b$$
3. Linear, Conv2d, and AvgPool layers are compiled into `PlainMatrix` structures and evaluated in **exactly 1 multiplicative level**, amortized across all 256 slots.

### Nonlinear Operators via Minimax Polynomials (`polymap.rs`)

CKKS cannot natively evaluate lookup tables or conditional branches ($x > 0$). Nonlinearities must be approximated by polynomials:
- **Minimax Polynomial Approximation:** Penumbra uses the **Remez Exchange Algorithm** (`precision_at_depth` in `poulpy-ckks`) to fit optimal minimax polynomials over bounded intervals $[-x_{\max}, x_{\max}]$ up to degree 15 (`max_poly_degree = 15`).
- **Baby-step Giant-step (BSGS) Evaluation:** Polynomials are evaluated using Paterson-Stockmeyer / BSGS to minimize multiplicative depth. A degree-15 polynomial is evaluated in depth 4.
- **Unbiased Midpoint Floor Correction:**
  The integer Requant operator floors values: $\text{clamp}(\lfloor (x \cdot \text{mult} + \text{bias}) / 2^{\text{shift}} \rfloor)$.
  Approximating the pre-floor value introduces a systematic positive residual bias equal to $\frac{1 - 2^{-\text{shift}}}{2} \approx +0.5 \text{ LSB}$. In deep networks, subsequent linear layers amplify this bias by their $\ell_1$ weight norm, causing massive drift. Penumbra corrects for this by fitting the polynomial to the **midpoint of each floor step**, rendering the approximation residual strictly zero-mean:
  $$\text{floor\_midpoint} = 0.5 \times \left(1.0 - \frac{1}{2^{\text{shift}}}\right)$$

### Declared Calibration Error Bounds (`bounds.rs`)

Because CKKS is approximate, correctness cannot be judged bit-for-bit. To prevent arbitrary tolerances, Penumbra enforces **Decision D7**:
- Per-model error bounds are computed over an independent calibration dataset prior to benchmark runs.
- The bound is fixed to exactly $\mathbf{2.0 \times \mathbf{p99}}$ of the absolute error distribution:
  $$\text{Declared Bound} = 2.0 \times \text{Quantile}_{0.99}\left(|y_{\text{ckks}} - y_{\text{ref}}|\right)$$
- If encrypted inference on test data exceeds the declared bound, the run is flagged as a failure.

### Preflight Depth Budgeting & Unsupported Ops

- **Multiplicative Depth Tracker:** `check_graph_depth_budget` walks the IR and verifies that the sum of levels consumed by linear layers (1 level each) and polynomial evaluations (3–4 levels each) does not exceed the available modulus capacity ($330$ bits).
- **Unsupported Ops:**
  - `Pool(max)` is rejected at load time: evaluating homomorphic maximum requires high-degree polynomial sign approximations that exceed the leveled depth budget.
  - Decision trees with deep branching (`phase8_trees`, `phase8_xgb`) are rejected because evaluating high-order step functions exceeds leveled CKKS depth.

---

## 9. Benchmarking Harness & Controlled Comparison Study (`penumbra-bench`)

The `penumbra-bench` crate is a rigorous experimental harness built to execute the comparative research study (Phases 12–19).

### Experimental Protocol & Hardware Pinning

- **Pinned Hardware:** Apple M3 Pro (11 CPU cores: 5 performance, 6 efficiency; 36 GB unified memory; macOS Darwin 25.6.0).
- **Concurrency Pinning:** Multi-threaded operations are pinned via `RAYON_NUM_THREADS=11`. CKKS executes single-threaded on the CPU NEON HAL (`FFT64Neon`).
- **Session Isolation:** Key generation and encryption are strictly decoupled from server evaluation.

### Measurement Methodology: Criterion, RSS Memory, Wire Sizes

1. **Criterion-Canonical Latency (`latency.rs`):** Measures evaluation latency using Criterion 0.7 across 10 flat samples, reporting median and 95% confidence intervals $[c_{\min}, c_{\max}]$.
2. **Peak Server Memory / RSS (`memory.rs`):** Evaluates server memory by spawning a dedicated, isolated child process via `libc::getrusage(RUSAGE_SELF)`. This completely isolates server runtime memory from client key generation, secret keys, and input encryption buffers.
3. **Payload Accounting (`protocol.rs`):** Measures wire serialization sizes for client keys, server evaluation keys, input ciphertexts, and output ciphertexts.
4. **PBS Breakdown (`metrics.rs`):** Partitions total TFHE bootstraps into:
   - *Logical Lookup PBS:* Inherent to the model (Requant, Activation, Compare).
   - *Residual Carry PBS:* Carry propagation and arithmetic management.

### Security Estimation (SageMath / Lattice-Estimator)

Both parameter profiles were evaluated against classical 128-bit security floors using `malb/lattice-estimator` (commit `53da598`) under SageMath 10.6 (evaluating MATZOV reduction cost model `RC.MATZOV` and GSA shape model `GSA` at $m=\infty$):
- **TFHE Classic Profile:** Dual hybrid attack requires $\approx \mathbf{2^{134.8}}$ operations ($\beta=360$). **134.8 bits security** (comfortably above the 128-bit standard).
- **CKKS Default Profile:** Evaluation key material requires $\approx \mathbf{2^{127.6}}$ operations ($\beta=327$). **127.6 bits security** (satisfies the 128-bit floor within rounding).

### External Calibration Against Concrete-ML

To calibrate Penumbra's TFHE performance against industry baselines, Native Concrete-ML 1.9.0 was executed on the identical M3 Pro host on the `phase6_onnx` architecture under an unrounded configuration ($p_{\text{error}}=2^{-40}$, 6-bit quantization):
- **Concrete-ML 1.9.0 Latency:** Median **146.97 s** per sample.
- **Penumbra-FHE Latency:** Criterion median **75.68 s** per sample (**1.94x faster** than Concrete-ML on identical hardware).

### Synthesized Experimental Results

The following table summarizes the headline empirical results from the frozen paper artifact (`results/phase16-paper-final.json` at commit `3833c94`):

| Workload / Model | Architecture & Task | TFHE Median Latency [95% CI] | CKKS Median Latency [95% CI] | Speedup Ratio (TFHE / CKKS) | TFHE Server RSS | CKKS Server RSS | RAM Ratio (CKKS / TFHE) | CKKS Max \|err\| (Bound) | CKKS Label Flips (%) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| `phase2_logreg` | 1-layer Logistic Reg (MNIST 8×8) | **0.3258 s** [0.324 .. 0.327] | 0.3404 s [0.340 .. 0.342] | **0.96x (TFHE wins)** | 276.4 MiB | 5146.8 MiB | **18.6x** | 0.498 (0.995) | 0.0% |
| `phase4_cnn` | Conv2d + AvgPool + Dense | 15.6253 s [15.46 .. 15.92] | **0.4932 s** [0.489 .. 0.501] | **31.68x** | 291.9 MiB | 5247.7 MiB | **18.0x** | 11.93 (16.84) | 4.30% |
| `phase5_digits` | 3-layer CNN (Digits 8×8) | 75.3691 s [75.03 .. 75.63] | **1.0833 s** [1.069 .. 1.097] | **69.57x** | 329.7 MiB | 4454.9 MiB | **13.5x** | 83.21 (150.17)| 3.89% |
| `phase5_qat` | Brevitas QAT 3-layer CNN | 68.5777 s [68.46 .. 68.73] | **0.9794 s** [0.965 .. 0.989] | **70.02x** | 325.2 MiB | 3942.0 MiB | **12.1x** | 17.49 (30.30) | 3.33% |
| `phase6_onnx` | ONNX Ingested CNN | 75.6790 s [75.29 .. 75.99] | **1.0824 s** [1.077 .. 1.094] | **69.92x** | 324.6 MiB | 4873.7 MiB | **15.0x** | 83.21 (151.04)| 3.89% |
| `phase6_sklearn` | Logistic Regression (Digits) | 12.1230 s [11.99 .. 12.22] | **0.3787 s** [0.377 .. 0.383] | **32.01x** | 351.4 MiB | 4326.4 MiB | **12.3x** | 0.0002 (0.0004)| 0.28% |
| `phase7_faces` | Face Verification (Embedding) | 123.0731 s [122.94 .. 123.29] | **2.0114 s** [2.003 .. 2.021] | **61.19x** | 497.8 MiB | 4119.3 MiB | **8.3x** | 110.97 (288.74)| 0.0% |
| `phase8_trees` | Decision Tree Ensemble (5 trees) | **4.6731 s** [4.613 .. 4.739] | *Unsupported (depth)* | — | 274.6 MiB | — | — | — | — |
| `phase8_branch` | Branching Skip-Connection CNN | 35.3862 s [35.12 .. 35.88] | **0.7333 s** [0.731 .. 0.737] | **48.26x** | 365.1 MiB | 4244.9 MiB | **11.6x** | 76.55 (137.35)| **80.28%** |
| `phase8_bn_cnn` | BatchNorm-folded CNN | 88.0627 s [87.90 .. 88.26] | **1.0035 s** [0.998 .. 1.012] | **87.76x** | 318.4 MiB | 4054.8 MiB | **12.7x** | 37.52 (60.96) | 4.17% |
| `phase8_gap_cnn`| Global AvgPool CNN | 162.9067 s [162.37 .. 163.07]| **1.7180 s** [1.702 .. 1.730] | **94.82x** | 330.2 MiB | 5255.8 MiB | **15.9x** | 263.40 (381.50)| 32.78% |
| `phase8_tanh` | Tanh Activation MLP | 28.1181 s [27.86 .. 28.46] | **0.6359 s** [0.631 .. 0.640] | **44.22x** | 361.9 MiB | 3948.5 MiB | **10.9x** | 42.38 (70.92) | 29.17% |
| `phase8_xgb` | XGBoost Ensemble (5 trees) | **4.8506 s** [4.796 .. 4.937] | *Unsupported (depth)* | — | 273.7 MiB | — | — | — | — |
| `phase11_tabular_mlp`| Tabular Breast Cancer MLP | 9.2257 s [9.166 .. 9.256] | **0.4185 s** [0.416 .. 0.420] | **22.04x** | 301.5 MiB | 4400.1 MiB | **14.6x** | 26.83 (57.69) | 0.88% |

### Scientific Conclusions & Operational Trade-offs

1. **The Classical Regime Inversion (Shallow vs Deep):**
   - For shallow, linear-dominated models (`phase2_logreg`), **TFHE is faster than CKKS** (0.326 s vs 0.340 s) while maintaining complete bit-for-bit exactness.
   - For multi-layer convolutional networks, **CKKS dominates latency**, evaluating **22x to 95x faster** than TFHE due to SIMD tensor packing.
2. **The Memory & Key Size Penalty of CKKS:**
   - **Evaluation Keys:** TFHE requires **114.8 MB** of server key material. CKKS requires **1,782.5 MB (1.74 GiB)** due to extensive Galois rotation and relinearization key matrices (**15.5x larger**).
   - **Server RAM:** TFHE maintains a lean server footprint of **270–500 MiB**. CKKS requires **4.1–5.3 GiB** of resident memory (**8x to 18x higher**).
3. **The Discrete Branching Frontier:**
   - Decision trees and gradient boosted models (`phase8_trees`, `phase8_xgb`) run robustly and quickly under TFHE (~4.7 s). Under leveled CKKS at standard 128-bit parameters, discrete thresholding cannot evaluate because the required multiplicative depth exceeds the parameter budget.
4. **Approximation Drift in Deep Architectures:**
   - While CKKS satisfies all declared error bounds, networks with sharp thresholds (`phase8_branch`) or deeper pipelines experience non-trivial label flip rates (up to 80% on branch networks and 32% on Global AvgPool networks) when compared against the true integer oracle. TFHE exhibits **0% label flip rate (100% exactness)** across all 420 spot-checked samples.

---

## 10. Repository Structure, Tooling & Workflows

### Directory Layout

```
Penumbra-FHE/
├── Cargo.toml                   # Root Cargo workspace manifest (v1.0.0, edition 2021)
├── pyproject.toml               # Python project configuration (uv + maturin)
├── AGENTS.md                    # Guidelines, rules, and hard invariants for AI agents
├── PROJECT.md                   # Vision, architectural specification, and design rationale
├── ROADMAP.md                   # Task-level execution roadmap (Phases 0–19)
├── docs/                        # Architectural documentation, specifications, and paper track
│   ├── PAPER.md                 # Master research paper plan & decisions (D1–D21)
│   ├── COMPARISON.md            # Controlled measurement argument and methodology
│   ├── BENCHMARKS.md            # Benchmark tables and experimental provenance
│   ├── BACKENDS.md              # Backend contract specification and parity rules
│   ├── QUANTIZATION.md          # Quantization engine specifications
│   ├── SUPPORTED-OPS.md         # Documented supported operator subset
│   ├── IR-SPEC.md               # Intermediate Representation schema documentation
│   └── NOTES-tfhe.md / -ckks.md # Detailed cryptographic notes and parameter rationales
├── crates/                      # Rust workspace crates
│   ├── penumbra-core/           # Layer 2: Backend trait, IR schema, evaluator, optimizer
│   ├── penumbra-tfhe/           # Layer 1: TFHE-rs backend, ops, per-tensor widths
│   ├── penumbra-ckks/           # Layer 1: Poulpy-CKKS backend, SIMD matvec, polymap
│   ├── penumbra-bench/          # Shared comparison harness, Criterion runner, metrics
│   └── penumbra-py/             # PyO3 extension bindings (penumbra._penumbra)
├── python/penumbra/             # Layer 3: Python library
│   ├── onnx_loader.py           # ONNX parser, shape inference, BatchNorm folding
│   ├── op_registry.py           # Canonical operator vocabulary
│   ├── ir.py                    # Python IR dataclasses and Kahn topological sort
│   ├── reference.py             # Quantized-integer truth oracle (evaluate_graph_int)
│   ├── model.py                 # User-facing Model class and high-level workflows
│   ├── compile.py               # Requant insertion and radix capacity minimizer
│   ├── bitwidth.py              # Analytical bit-width growth rules
│   ├── client.py                # PyO3 runtime driver and KeySet management
│   ├── layers.py                # Float layer builders
│   ├── adapters/trees.py        # Decision Tree & XGBoost lowering engine
│   └── quantization/            # Calibration observers, PTQ, QAT, and LUT generators
├── examples/                    # End-to-end model examples and export scripts
│   ├── mnist/                   # MNIST CNNs, Logistic Regression, QAT, Digits 8x8
│   ├── tabular/                 # Breast cancer tabular MLP
│   ├── trees/                   # Scikit-learn and XGBoost tree ensembles
│   ├── faces/                   # Facial recognition embedding classifier
│   └── security/                # Lattice-estimator security estimation scripts
├── results/                     # Immutable, committed benchmark and calibration artifacts
│   ├── phase16-paper-final.json # Frozen final paper benchmark dataset
│   ├── phase16-concrete-calibration.json # Concrete-ML calibration run
│   └── phase15-security-estimates.json   # Lattice estimator parameter outputs
├── tests/                       # Cross-language conformance and property tests
└── runtime/                     # Backward-compatibility facade crate
```

### Build & Verification Commands

All development workflows are standardized around `cargo` and `uv`:

```bash
# 1. Environment Setup (Python)
uv venv
source .venv/bin/activate
uv pip install -e ".[dev,ml]"

# 2. Rust Build & Tests
cargo build --release
cargo test --workspace

# 3. Python Tests & IR Conformance
pytest tests/

# 4. Linters & Style Checks (Strict zero-warning policy)
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
ruff check python/ tests/
black --check python/ tests/

# 5. Run Benchmarking Report (Criterion)
cargo run --release -p penumbra-bench --bin penumbra-bench-report -- \
  --results results/phase16-paper-final.json \
  --markdown-out docs/BENCHMARKS.md
```
