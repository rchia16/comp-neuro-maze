# What is energy?

Distinguish three quantities throughout the research:

1. **Predictive-coding objective** (e.g., variational free energy / squared prediction errors under an assumed model). A measure of fit/uncertainty under that model, not joules and not a reliable measure of task accuracy by itself.
2. **Algorithmic cost**: executed arithmetic, memory traffic, active modules and recurrent updates, including the encoder, router, refinement, state update, and stopping logic. Use architecture-specific operation counts and hardware-independent metrics first.
3. **Biological energy**: actual neural metabolic expenditure. Requires additional assumptions about neural firing, synaptic signaling, cellular activity and physiology. Do not equate FLOPs, iteration counts, EEG power, BOLD, or digital joules to neural ATP consumption.

## Primary comparison

For models under matched spatial representation quality (local range error initially, then map/pose error; navigation outcomes as a downstream test), report inference cost per frame/decision, per episode, and cumulative cost as a function of training exposure. Track the *actual* execution path; a soft gate evaluating every expert is not sparse execution. Count overhead for encoders, gates, memory, refinement, controller (when comparing navigation), parameter adaptation, and pretraining separately. Count multiplication and addition convention explicitly (e.g., one MAC = two FLOPs for a dense multiplication/accumulation). Do not count nominal maximum steps when early stopping reduces actual executed steps.

Use an explicit resource objective:

    J = expected spatial/task loss + lambda * C_inference + gamma * C_adaptation

Then report a sweep of lambda and gamma and a cost–accuracy Pareto front rather than choosing weights to favor a model. Validate accuracy independently. For exposure N, report:

    C_total(N) = C_pretrain + C_adapt(N) + sum(C_inference[t] for t=1..N)

Include an alternate amortized-pretraining accounting assumption if modules would already exist for other tasks. The break-even point is not guaranteed. Match accuracy using validation, then compare on held-out observations without changing stopping rules. Compare both costs at matched accuracy and accuracy at matched cost.

## Optional hardware-energy calibration

After a stable algorithmic benchmark, profile executed MACs/other ops and memory movement, runtime, and measured board/package energy on a fixed hardware/software configuration. If available, integrate measured watts over each repeated batch and subtract the separately measured idle baseline with a clear method; report gross and net values and uncertainty, warmups, synchronized timing, batch size, precision, thermal state, and hardware. NVML device energy (when supported) covers GPU, not CPU or whole system. Use hardware energy coefficients only if calibrated for the platform; otherwise report a dimensionless cost proxy and sensitivity analysis. This tests machine energy, not brain metabolism. A subsequent biophysical energy model can vary costs of spikes and synaptic events with empirical constraints rather than mapping dense floating-point operations to ATP.

The original Tschantz et al. work uses the number of inference updates and a free-energy threshold to quantify fast inference. Reproduce that outcome before introducing a compute penalty. Zhang et al. establishes an architectural inductive-bias comparison, not energy optimization or pretrained cortical recruitment. Neither reproduction requires an auditory interface. See `docs/references.md`.

## v0.3 implementation conventions

`resource_cost.py` accounts for executed dense multiply-accumulate
products per row, including the two transpose matrix products in each
predictive-coding update, recognition, stopper, adapters and routed
experts. A MAC is one multiply-accumulate (two conventional FLOPs).
The GRU counter includes its three input/recurrent affine gates. Iterative
updates and recurrent updates are separate. Unit tests cross-check the
ledger against actual linear forward hooks and manual update products.
Conditional execution runs only active rows. A bypass still pays router
cost; fixed routes pay no router computation.

Logical elements approximate reads/writes of dense weights, inputs, bias
and outputs once per row/layer. These are algorithmic access proxies, not
physical DRAM traffic; caches, batching and precision matter. Scalar
nonlinearities, trigonometry, elementwise arithmetic, indexing, softmax,
sampling and Python dispatch are not fully covered by dense MACs. The
optional CPU profiler records observed operator calls, profiler-estimated
FLOPs and net allocation bytes for an executed path. It does not measure
all FLOPs, memory traffic or energy. Evaluate unprofiled latency on the
same hardware; batched replay reports elapsed batch time per observation,
not single-decision latency. Navigation reports actual wall-clock time
per decision and separate planner expansions, grid accesses and particle
updates. Controller work is not converted into dense MACs.

Pretraining and adaptation log actual counted forward MACs, optimizer
updates, target examples, and approximate backward dense work (2x forward).
The estimate is not exact, especially with frozen weights, nonlinear
operations, recurrence and optimizers. Report all-epoch actual counted
work versus the selected-checkpoint budget separately. The adaptation
penalty selects checkpoint duration using validation error, inference
MACs and normalized learning-cost estimate. The inference penalty uses
an exact finite expectation of counted path MACs during training, while
the execution ledger measures the sampled path. Neither is joules.

`analyze_results.py` makes validation-only matched comparisons, Pareto
frontiers and break-even estimates based on selected training work;
learning costs include the generator/calibration, bank and adaptation.
A bank-sunk scenario is exported separately. Calculate break-even only
for positive per-decision savings and an accuracy match; report no match
or no finite saving otherwise. Cost accounting must be refined before
claims about total hardware or biological energetic efficiency.
