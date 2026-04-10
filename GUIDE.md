# Parallel k-NN Search

This guide covers setting up, compiling, testing, and running the Parallel k-NN (k-Nearest Neighbors) Search code.

## 1. Prerequisites

To compile and run this repository, you must have the following dependencies installed on your system:

### For Windows Users

Because this project relies heavily on POSIX threads (`pthreads`) and OpenCILK (which is primarily optimized for Unix-like systems), the **highly recommended approach for Windows is using WSL 2** (Windows Subsystem for Linux).

1. **Install WSL 2 (Ubuntu):** Open PowerShell as Administrator and run:

   ```powershell
   wsl --install
   ```

2. Restart your computer if prompted, and open your new "Ubuntu" terminal.
3. From inside the Ubuntu terminal, follow the Linux instructions below.

*(Alternative: Native Windows via MSYS2)*
If you must compile natively on Windows without WSL, install [MSYS2](https://www.msys2.org/) and run the following in the UCRT64 or MinGW64 terminal:

```bash
pacman -S mingw-w64-x86_64-gcc mingw-w64-x86_64-openblas mingw-w64-x86_64-hdf5 mingw-w64-x86_64-make
```

*Note: OpenCILK is difficult to configure natively on Windows without WSL.*

### For Linux / WSL Users

- **GCC / G++**: Minimum version supporting C++17 (preferably `g++` 9 or later).
- **OpenBLAS**: For optimized matrix multiplication (`cblas_dgemm`).
  - Ubuntu/WSL: `sudo apt-get install libopenblas-dev`
- **HDF5 (C++ API)**: For reading and writing `.h5` datasets.
  - Ubuntu/WSL: `sudo apt-get install libhdf5-cpp-103 libhdf5-dev`
- **OpenMP**: Natively supported by GCC.
- **OpenCILK**: Download from the official [OpenCILK repository](https://www.opencilk.org/) and set up your compiler environment to point to `clang++` provided by OpenCILK.
- **Pthreads**: Natively available on POSIX-compliant systems (Linux/MacOS).

## 2. Dataset Setup

This code tests against large-scale vectors such as the MNIST and SIFT datasets, formatted in `.h5` (HDF5).

### Where to Download

You can find these standard High-Dimensional Approximate Nearest Neighbor validation datasets at:

- **[ANN-Benchmarks GitHub / Site](https://github.com/erikbern/ann-benchmarks)**
  - Direct links to `.hdf5` versions:
    - [mnist-784-euclidean.hdf5](http://ann-benchmarks.com/mnist-784-euclidean.hdf5)
    - [sift-128-euclidean.hdf5](http://ann-benchmarks.com/sift-128-euclidean.hdf5)

### How to Prepare

1. Create a `test/` directory at the root level of this repository.

   ```bash
   mkdir test
   ```

2. Download the datasets into `test/` and optionally rename them for convenience (e.g. `mnist.h5`, `sift.h5`).

## 3. Compilation

You can compile each version using their respective `Makefile`.

### V0 (Sequential)

```bash
cd V0
make
```

### V1 OpenMP

```bash
cd V1/OpenMP
make
```

### V1 PTHREADS

```bash
cd V1/PTHREADS
make
```

**V1 OpenCILK**
Ensure your `CXX` points to the OpenCILK compiler (e.g., `/opt/opencilk/bin/clang++`).

```bash
cd V1/OpenCILK
make
```

## 4. Running the Code

Run the resulting binary (normally named `V0`, `V1OMP`, `V1PTH`, or `V1CILK`).

Example for OpenMP:

```bash
./V1OMP
```

**Prompts & Inputs:**

1. **Option Menu:** Choose `1` to import an `.h5` file, `2` to generate random matrices, or `3` to run a small hardcoded dataset.
2. **Neighbors (k):** E.g., `100`.
3. **Filename:** For Option 1, type the filename exactly as it exists in the `test/` directory (e.g., `mnist.h5`). Note: The paths might expect `test/...` so just type the filename if it is properly resolved, or you may need to adjust the path string depending on which sub-directory you launch from.

## 5. Analyzing the Results

Once the program finishes, it outputs:

1. **Execution Time:** Printed to the console in seconds.
2. **Results File:** An output file (`results.h5`, `omp-results.h5`, etc.) containing the IDs of your neighbors and their distances.

If you encounter **Out-of-Memory (OOM)** errors on million-scale datasets (like SIFT), carefully monitor your system’s RAM. Multi-threading amplifies memory use linearly depending on how many threads allocate large buffers simultaneously. To prevent nested thread explosions, ensure you limit OpenBLAS threading:

```bash
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
./V1OMP
```
