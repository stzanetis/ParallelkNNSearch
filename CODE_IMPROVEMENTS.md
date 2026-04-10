# Recent Code Improvements

This document tracks the recent fixes and optimizations applied across all versions (`V0`, `V1OMP`, `V1PTH`, and `V1CILK`) of the Parallel k-NN Search code.

## General Fixes (Applied to All Versions)

* **Large Dataset Integer Overflows**: The flattened matrices and coefficient arrays (`CQT`, `CFlat`, `QFlat`) frequently calculate their size as `c_points * q_points` or `c_points * d`. On large scale datasets, multiplying two `int` variables could overflow hardware 32-bit limits, causing crashes or corruption. I added an explicit `(size_t)` cast in these dimension multiplications to prevent overflow:

  ```cpp
  vector<double> CQT((size_t)c_points * q_points);
  vector<double> CFlat((size_t)c_points * d), QFlat((size_t)q_points * d);
  ```

* **Corrected `quickSelect` Precision**: Refactored lambda sort functions across `V1CILK.cpp` and `V1PTH.cpp` to correctly parse `const pair<int, double>&` instead of incorrectly enforcing `float` types during the comparison step, which prevented compilation or precision errors.
* **Math Logic Safety**: Ensured `#include <cmath>` was explicitly defined where math operations (`min`, etc.) depend on it (specifically in `V0`).

## Version-Specific Improvements

### V1: OpenMP (`V1OMP.cpp`)

* **Eliminated Redundant Baseline Computations**:
  In the previous implementation, the baseline dataset operations (calculating the sum of squared distances for the corpus `C`, storing it in `CSquared`, and flattening the corpus matrix into `CFlat`) were being continuously recalculated on *every single query chunk* inside `calculateDistances`.
  I extracted the building of `CFlat` and `CSquared` up into the top-level block of `knnSearchParallel` underneath a parallel compiler directive (`#pragma omp parallel for`). Now, this expensive step is done *once* when the program starts, drastically improving execution speed across millions of incoming queries.
* **Updated Function Signatures**: Because `CFlat` and `CSquared` are externalized, `knnSearch` and `calculateDistances` now receive these constant pre-computed vectors by reference to execute `cblas_dgemm` matrix math.

### V1: PTHREADS (`V1PTH.cpp`)

* **Thread Out-Of-Bounds Guard**: Inside the chunk distribution method `threadSplitQ`, a thread could theoretically be allocated beyond the boundaries of available query items (`q_points`) if `num_subQs` resulted in rounding limits depending on the thread count constraint. I added an early termination safety check:

  ```cpp
  if (start_idx >= data->q_points) return nullptr;
  ```

  This immediately aborts empty/overflow threads, preventing segmentation faults during array assignments.
