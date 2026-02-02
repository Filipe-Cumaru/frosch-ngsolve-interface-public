# FROSch - NGSolve interface

## Installation guide

### Prerequisites

To install the FROSch-NGSolve interface, ensure the following packages are available:

- **CMake** version 3.25.1 or newer;
- A compatible **C++ compiler** such as GCC, clang or Intel;
- **Python** version 3.11 or newer;
- **MPI** for parallel support;
- [**METIS**](https://github.com/KarypisLab/METIS);
- [**Trilinos**](https://github.com/trilinos/Trilinos/tree/master) with **FROSch** and shared libraries enabled;
- [**NGSolve**](https://ngsolve.org/).

Make sure to add the path to the NGSolve's Python packages to the `PYTHONPATH` environment variable. In addition, also add the path to the Trilinos' shared libraries to the `LD_LIBRARY_PATH` variable.

### Build instructions

Follow these steps to configure, build and install the project.

1. From the base directory, go to `pyinterface` and create a new build directory:
```bash
cd pyinterface
mkdir build && cd build
```
2. Configure the project using CMake:
```bash
cmake ..
```
3. Build and install:
```bash
make install
```

## Running an example

Examples illustrating how FROSch may be used with NGSolve to solve different problems are available in `pyinterface/examples`.

To run an example do:
```bash
cd pyinterface/examples
mpirun -n [number of processes] python3 [name of the example].py
```

> NGSolve uses the MPI rank 0 to generate and distribute the mesh. Once this is done, rank 0 does not participate in the solution of the system of equations. Therefore, the actual number of subdomains used by the Schwarz preconditioner is `number of processes - 1`.
