# GPU Programming Fundamentals

Exercises and implementations from **Programming Massively Parallel Processors (4th Edition)**, chapters up to 6. Covers CUDA kernel design, memory management, and optimization techniques including tiled algorithms and thread coarsening.

## Compilation

```bash
nvcc -ccbin g++-12 <cuda_file_name>.cu -o <output_name>.o
```
