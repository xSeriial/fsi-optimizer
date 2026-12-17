# fsi-optimizer

A 2D part optimization tool to minimize flow resistance using coupled cfd/fem simulations and an agentic optimizer.

## Personal Goal

The main purpose and goal of this project is to familiarize myself with SOTA agentic AI usage.

Some parts of the project are coded with AI others, like the MCP server, are intentionally coded without.

Since the tool is being developed mainly for educational purposes, it is fully written in python.
IF desired the tool might be runtime optimized later on for bigger domains, GPU usage and runtime in general using C++.

## Product Goal / MVP

The MVP should run a 2D CFD simulation with a user defined part inside the domain.
The CFD simulation is implemented using Lattice-Boltzmann-methods (LBM) and the Immersed-Boundary-Method (IBM).
The forces are then applied inside the FEM solver.
(If elasticity is desired later on, a two sided coupling will be implemented.)
The flow resitance parameters like lift and drag coefficients are then optimized under the user-given material and geometry constraints inside a agentic loop.

The loop runs only for a small amount of iterations inside this test environment, due to computational limitations.

## Benchmarks

Reference results (JSON and PNG; the large `.npz` field dumps are git-ignored) are stored in `benchmarks/`. The runner and the benchmark tests read `data/benchmarks` by default; point them at the stored results with:

```
FSI_BENCHMARK_DIR=benchmarks poetry run pytest tests/benchmarks
```
