# CUDA Lab Evaluation 2 — Theme 9: Sparse Matrix-Vector Multiplication (CSR)

## Aim
Implement sparse matrix-vector multiplication (`y = A * x`) on the GPU in Compressed Sparse Row (CSR) format, verify against a CPU reference, and study how irregular memory access and row-length skew affect performance across **Scalar CSR**, **Vector CSR** (warp-per-row with `__shfl_down_sync`), and **cuSPARSE** (`cusparseSpMV`).

## Files
- `spmv_csr.cu`: Complete CUDA C++ implementation (4×4 verification demo, 6 benchmark CSR matrices with varying row lengths & skewness, CPU check, CUDA event timing, GB/s & GFLOP/s metrics, `results.csv` export).
- `generate_ppt.py`: Builds the 5-checkpoint PowerPoint (`SpMV_CSR_Theme9.pptx`). Uses `[Pending]` placeholders when `results.csv` is absent, and automatically populates live numbers and a throughput chart once `results.csv` is present.
- `Theme9_SpMV_CSR_Colab.ipynb`: Self-contained Google Colab notebook (select **T4 GPU** runtime and run all cells to compile, benchmark, plot, and download the populated `SpMV_CSR_Theme9.pptx` + `results.csv`).
- `SpMV_CSR_Theme9.pptx`: Pre-generated 5-checkpoint slide deck (ready with diagrams; populate Slide 2 & Slide 4 after running on GPU).
- `Makefile` & `build.bat`: Build helpers for Linux/Colab and Windows (with CUDA Toolkit + MSVC).

## Quick Start (Google Colab — Recommended if `nvcc` is not installed locally)
1. Upload `Theme9_SpMV_CSR_Colab.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Set **Runtime → Change runtime type → T4 GPU**.
3. Run all cells (`Runtime → Run all`).
4. Download `SpMV_CSR_Theme9.pptx` and `results.csv`.
   *(If you drop `results.csv` into `a:\PGC2` locally and run `python generate_ppt.py`, it will also update your local PPTX.)*

## Quick Start (Local Linux / Windows PC with CUDA Toolkit)
- **Linux**:
  ```bash
  make run
  python3 generate_ppt.py
  ```
- **Windows** (from x64 Native Tools Command Prompt for VS, with CUDA Toolkit installed):
  ```cmd
  build.bat
  python generate_ppt.py
  ```

## Test Matrices Included
| Matrix | Size | Avg NNZ/Row | Purpose |
|---|---|---|---|
| `Short_8` | 16384×16384 | 8.0 | High sparsity, short rows (< warp size 32) |
| `Medium_32` | 16384×16384 | 32.0 | Crossover point (~1 warp per row) |
| `Long_128` | 16384×16384 | 128.0 | Long rows (4 warp iterations/row) |
| `VeryLong_512` | 8192×8192 | 512.0 | Very long rows (16 warp iterations/row) |
| `DenseLike_1024` | 8192×8192 | 1024.0 | Lower sparsity (32 warp iterations/row) |
| `Skewed_Hub` | 16384×16384 | 35.9 (4 & 2048) | Severe load imbalance (graph-like hub rows) |

## Checkpoint Slide Mapping (`SpMV_CSR_Theme9.pptx`)
1. **CP 1 — Sparse formats**: Why store only non-zeros + 4×4 CSR example (`values`, `col_idx`, `row_ptr`).
2. **CP 2 — Scalar CSR kernel**: One thread per row diagram, kernel code, per-matrix timings.
3. **CP 3 — Vector CSR kernel**: One warp per row with `__shfl_down_sync` diagram, kernel code, cuSPARSE baseline, memory coalescing improvements.
4. **CP 4 — Results table**: Matrix size, NNZ, Time (ms), GB/s, GFLOP/s (`2 × NNZ / time`), and throughput chart.
5. **CP 5 — Analysis**: Uncoalesced access, row load imbalance, short vs long row kernel choice, and industry relevance (Graph Analytics / PageRank, FEM/CFD, DLRM).
