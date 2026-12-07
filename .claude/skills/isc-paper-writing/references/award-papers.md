<!--
Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Reading the ISC Hans Meuer Award papers, 2020–2025

ISC identifies the Hans Meuer Award as its overall research-paper award. Its retrospective lists two winners in 2020 and one in each subsequent year in this window. The seven papers below are the complete set for these six editions. The DOI identifies the proceedings paper. The full-text links identify the versions used for the reading, including an author manuscript for 2022. The editorial lessons are our interpretation of these works. Award selection alone cannot establish why a committee favored a paper, or whether a writing choice predicts acceptance. [ISC award history](https://isc-hpc.com/history/)

### 2020 · Load-Balancing Parallel Relational Algebra

Kumar and Gilray turn a broad scalability concern into two failure modes. At a given iteration, uneven keys can concentrate work on one process. Across iterations, the intermediate result can suddenly exhaust memory. Transitive closure on a tree and on a bow-tie graph makes the distinction visible before the reader meets the remedies. Figure 10 reverses edges in equal-depth trees, preserving the closure size, and toggles spatial rebalancing. Figure 11 instead asks whether the run completes its 20-iteration workload. Figure 12 varies a threshold to expose a communication tradeoff, and Figure 13 returns to application graphs. **Writing move:** define a failure precisely enough to construct an input that separates it from a neighboring failure. Give completion its own outcome when a timed baseline stops early. [Proceedings](https://doi.org/10.1007/978-3-030-50743-5_15) · [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7295339/)

### 2020 · Time Series Mining at Petascale Performance

Raoofy and colleagues use a small sensor example in Figure 1 to explain what a multidimensional matrix profile tells the user. The large problem arrives with meaningful units: dimensions and records. Sections 3–5 proceed from parallel algorithm to MPI implementation to performance model. Figures 8–9 separate setup and kernel costs under strong and weak scaling. In §6.5 the authors check 283 parameter combinations. The kernel model fits much better than the setup model, and comparison across MPI implementations implicates communicator creation. The headline 1.3 PFLOP/s is a projected kernel rate based on profiling. **Writing move:** use the small example to explain output semantics, the large experiment to test feasibility, and a prediction error to motivate a diagnostic experiment. Preserve the provenance of the headline number. [Proceedings](https://doi.org/10.1007/978-3-030-50743-5_6) · [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7295345/)

### 2021 · A Performance Analysis of Modern Parallel Programming Models Using a Compute-Bound Application

Poenaru, Lin, and McIntosh-Smith motivate their comparison by identifying a missing workload class in earlier portability studies. The molecular-docking mini-app miniBUDE supplies a compute-bound case grounded in application code and input. Section 3 and Tables 1–2 establish the hardware, compilers, tuning and supported combinations. Section 4 analyzes CPUs and GPUs before §5 asks what can travel between them. Figure 7 normalizes by the fastest tested implementation on each platform and leaves unsupported combinations blank. Different GPU platforms favor different models. Section 7 provides reproducibility material. **Writing move:** state why this workload changes what we can learn. Name the denominator, show coverage, and distinguish selecting a good implementation on each platform from using one portable choice. [Proceedings](https://doi.org/10.1007/978-3-030-78713-4_18) · [Authors' full text](https://uob-hpc.github.io/assets/ISC-Bristol-Hans-Meueur-award-2021.pdf)

### 2022 · Remote OpenMP Offloading

Patel and Doerfert present a programming-contract question through merge sort: can an offload-capable program address a remote device through the interface it already uses? In the author manuscript, §2 states both the contributions and the limits. Figure 4 traces local and remote runtime paths, showing exactly where the proxy and server enter. Section 6 uses native execution, local execution through the plugin, and remote execution to separate abstraction cost from transfer cost. Section 7 changes how replicated data reach devices to investigate a scaling loss. Multi-device scaling presupposes a program capable of distributing work across devices. **Writing move:** document what the caller must already do, then add a control that traverses the new software layer without crossing the network. Section and figure numbers here refer to the linked author version. [ISC award](https://isc-hpc.com/awards-2022.html) · [Proceedings chapter](https://doi.org/10.1007/978-3-031-07312-0_16) · [Authors' full text](https://drive.google.com/file/d/1yjmuDT8LQiG1tThhjPzyX4gLixXdhXZp/view)

### 2023 · Expression Isolation of Compiler-Induced Numerical Inconsistencies in Heterogeneous Code

Miao, Laguna, and Rubio-González open the technical argument with two quantities a scientist sees when changing compiler options: runtime and numerical error on the same NAS BT.S application (Table 1). Figure 1 explains the Ciel workflow, then Figure 2 and Algorithm 1 show how the search narrows to an expression. Section 4 asks two different questions. For heterogeneous programs, Ciel isolates 337 of 339 inconsistencies, 318 at expression level. For the comparison with pLiner, the authors use a domain both tools support and distinguish searches at comparable granularity from finer localization at additional cost. Section 4.3 explains input dependence and precision-related blind spots. **Writing move:** give each question its own unit of success. A search count measures diagnostic effort; a timing claim also needs time measurements. [Proceedings](https://doi.org/10.1007/978-3-031-32041-5_20) · [Authors' full text](https://web.cs.ucdavis.edu/~rubio/includes/isc23.pdf)

### 2024 · Evaluation of the Classical Hardware Requirements for Large-Scale Quantum Computations

Camps and colleagues narrow the design question to classical resources for online error decoding under a specified qubit technology and error-correction architecture. Figure 1 establishes the system boundary. Section IV builds the model from syndrome generation, the fault-tolerant circuit and decoder behavior. Figures 8–9 use CPU decoder timings to characterize the component. Figures 10–11 then place concrete applications in the modeled workload space and break down the resulting resource and latency requirements. For the P450 example, the model predicts a sustained classical decoding rate of about 1 PFLOP/s. Section VI revisits assumptions including the treatment of parallel T gates. **Writing move:** distinguish calibration measurements from system predictions in the text, axes and abstract. Show which application occupies which part of the model's domain. [Proceedings](https://doi.org/10.23919/ISC.2024.10528937) · [Full text](https://inspirehep.net/files/4c95b2e0e5c45576d996a4adc5f1de69)

### 2025 · Towards a Unified Architectural Representation in HPCQC: Extending sys-sage for Quantum Technologies

Mishra and colleagues start with information a compiler or scheduler needs. Fixed couplings and movable qubits give different meanings to a neighborhood. Sections II–III show how the component hierarchy, relations, and parsers make these properties available through one interface. Section IV uses calibration records spanning 54 days on a 20-qubit device to demonstrate how qubit rankings vary. Section VI and Figure 7 answer a different question by timing parsing, updates and queries on synthetic meshes of up to 25,600 qubits. Section V describes prospective consumers. The abstract states a capability, while the evaluation quantifies its cost. **Writing move:** demonstrate a meaningful query with real data, measure representation overhead at scale, and reserve downstream scheduling gains for a scheduler experiment. [Proceedings](https://doi.org/10.23919/ISC.2025.11017506) · [Full text](https://inspirehep.net/files/5e8894d3bc20a1488a9a7ff929c4254a)

## What transfers across these papers

| Editorial choice | Compare | Decision for a new manuscript |
|---|---|---|
| How should the introduction establish the gap? | The relational-algebra paper constructs two inputs; miniBUDE identifies an underexamined workload; Ciel gives a compiler user a concrete dilemma. | Choose an example that changes what a reader would predict, implement, or measure. |
| Where should related work go? | The resource-model paper positions earlier analyses in §II; sys-sage waits until §VII, after demonstrating the representation and its cost. | Explain whichever prior assumption the reader needs before stating novelty. Preserve the author's section order when it already serves that purpose. |
| What earns a strong result sentence? | The time-series paper projects a kernel rate; the 2024 model sizes future hardware; the 2025 paper demonstrates a query and measures its overhead separately. | Name the source of the result and match the verb to it. The strongest defensible abstract need not contain a speedup. |
| How can a limitation advance the argument? | MPI setup departs from a scaling model; the OpenMP paper varies data replication; Ciel accounts for failed localizations. | Use an exception to distinguish two explanations, narrow the supported claim, or identify a decisive next test. |
