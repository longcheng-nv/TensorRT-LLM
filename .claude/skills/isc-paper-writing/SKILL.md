---
name: isc-paper-writing
description: Draft, restructure, or review an ISC High Performance research paper. Use when the author needs help framing an HPC problem, connecting a technical contribution to evidence, designing the evaluation narrative, or revising an abstract, introduction, or discussion.
---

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

# Writing an ISC research paper

Start with the author's research question and the strongest evidence they actually have. If they request a review, return findings with manuscript locations. If they request an outline, name the question and the figure, table, proof, or example that answers it in each section. For a rewrite, work in the supplied structure and language. Preserve numerical results, citations, equations, disclosures, and distinctions between implementations.

## Frame the problem

Find the reader who has to make a decision. What operation are they trying to run, under what constraint, and where does the current approach break down? Look for an input, trace, code fragment, or pair of configurations on which two plausible explanations make different predictions. Bring it into the introduction early. For instance, a skewed join can strand work on one rank or produce too much intermediate data in a single iteration. The two symptoms call for different remedies even though both can look like poor scaling.

Turn the proposed remedy into a testable claim. State what changes, what stays fixed, what should become observable, and where the effect might disappear. Use prior work to establish the closest existing capability and the assumption your case challenges. Give background before the design when the reader needs it to understand the obstacle. A later related-work section can position the evaluated solution.

## Organize around the kind of contribution

Choose the row closest to the author's main question. A paper may need two rows when its claims require different evidence.

| Research question | Sequence that makes the argument inspectable | Evidence to ask for |
|---|---|---|
| Why does an algorithm stall or fail at scale? | Reproduce a failure on a small input, isolate the resource or imbalance, then map each design change back to that failure. | A stress case that distinguishes explanations, a mechanism control, and a representative workload. Break setup out of steady-state time when it matters. |
| Does a runtime abstraction preserve behavior across a new boundary? | State the application contract. Trace one operation through the original and extended paths. Identify which costs come from the abstraction and which come from crossing the boundary. | Direct local, local through the new layer, and remote measurements where feasible. State what the application must already support. |
| Is performance portable across implementations or machines? | Explain why this workload exercises the disputed bottleneck. Specify matched work and legal tuning, then examine where the ranking changes. | Raw performance alongside the normalization, coverage of supported configurations, and the cost of choosing one setting across platforms. Distinguish per-platform tuning from a shared configuration. |
| How reliably does a tool identify a cause? | Show one symptom and how the tool reduces its search space. Separate diagnostic coverage from the cost of comparison with another tool. | A way to verify the diagnosis, denominators for each question, equivalent diagnostic granularity, and unresolved cases. Count searches and elapsed time separately. |
| What resources would a future system need? | Draw the system boundary. Distinguish assumed inputs, measured components, and derived outputs before composing the model. | Component calibration, a check on the model, sensitivity to consequential assumptions, and the operating range of each prediction. |
| What does a new representation enable? | Name the consumer's query. Trace a real input through the representation and API to an answer. Then measure the cost of providing it. | A real use case for expressiveness and a separate workload for scaling. A proposed downstream optimization needs its own end-to-end test. |

For the provenance and limits of these choices, consult the [seven annotated award papers](references/award-papers.md). Use the cited section or figure when an author wants a concrete model for a passage.

## Write the sections so the reader can check the claim

- **Abstract.** Lead with the technical obstacle. Name the idea in terms of what it does. Give the most discriminating result and the conditions needed to interpret it. An interface paper can close on a newly answerable query. A modeling paper should identify the prediction and its assumptions even when reporting a number.
- **Introduction and contributions.** Arrange contributions in dependency order. Pair each with what it establishes. A taxonomy earns space when it predicts distinct interventions. A model earns space when it predicts an observable or sizes a resource. A list of components alone leaves the contribution unclear.
- **Method and figures.** Walk one input through the design wherever ownership, data movement, semantics, or control flow changes. For an equation, define the inputs and units, identify which terms were measured, and explain what the output lets the reader decide. Use a workflow or pseudocode for an algorithm, a path diagram for an interface, or a boundary diagram for a model.
- **Evaluation.** Open each subsection with a question that the experiment can settle. Give the baseline, invariant work or accuracy, hardware, metric, aggregation, and scope needed for that comparison. Place an exception next to the trend it qualifies. A caption should identify the comparison and what is held fixed. Use the paragraph to explain a crossover, anomaly, or consequence the plot alone cannot establish.
- **Discussion and conclusion.** Distinguish an observed effect, a proposed explanation, and a prediction. Name the parameter or missing comparison that could change the conclusion. End with what a practitioner can decide within the evaluated regime.

## Revise one claim at a time

Read the abstract's strongest sentence against the actual figure, table, or argument. Check its unit of analysis, denominator, baseline, and scope. Verify which implementation produced each paired value before assigning a speedup. Use verbs such as *measure*, *derive*, *estimate*, or *hypothesize* according to how the result was obtained.

Edit a results paragraph around the observation that needs explaining. If kernel time follows a scaling model while job time departs from it, open with that divergence. Name the remaining cost in units the reader can interpret. Introduce the next experiment through the question it resolves, such as whether changing only the MPI library changes setup time. Use the authors as the subject of an experimental choice and the measured component as the subject of its observed behavior. This gives the paragraph a reason to progress beyond a list of figure values.

For example, suppose an illustrative solver takes 30 s before a change and 29 s after it on 64 ranks. Its factorization phase falls from 18 s to 12 s. Report the 1.50× phase speedup and the 1.03× whole-solve speedup with their respective denominators. If the draft attributes the gap to communication, ask for a timing breakdown that measures communication and accounts for overlap. Until then, the timings support the two speedups and leave the cause open.

If evidence is missing, give the strongest supported wording and, when requested, the smallest comparison that could distinguish the remaining explanations. Use the historical corpus to choose an argument. Verify formatting, anonymity, and submission rules against the target year's call whenever those are part of the task.
