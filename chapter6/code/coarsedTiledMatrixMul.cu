#define TILE_SIZE 4
#define COARSE_FACTOR 2

#include <iostream>



__global__ void tiledMatrixMulKernel(float *M, float *N, float *P, int size) {

  // Matrix multiplication kernel for square matrixes
  // each thread computes one element of the resulting matrix
  // but the thread in the block cooperate to load globale mem in shared mem
  
  // Assumption of squared matrix, square block size and square tile size equivalent to block size 

  // this is the row and column of the output matrix element the thread is computing 
  int row = blockIdx.y * TILE_SIZE + threadIdx.y;
  int start_col = blockIdx.x * TILE_SIZE * COARSE_FACTOR + threadIdx.x;

  __shared__ float Ms [TILE_SIZE][TILE_SIZE];
  __shared__ float Ns [TILE_SIZE][TILE_SIZE];

  float P_vals [COARSE_FACTOR];
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    P_vals[c] = 0.0f;
  }

  if ((row < size) && (start_col < size)) {

    for (int tile_idx = 0; tile_idx < size/TILE_SIZE; ++tile_idx) {
      
      Ms[threadIdx.y][threadIdx.x] = M[row*size + tile_idx * TILE_SIZE + threadIdx.x]; // coalesced access
      
      for (int c = 0; c < COARSE_FACTOR; ++c) {

          int col_idx = start_col + c * TILE_SIZE;

          Ns[threadIdx.y][threadIdx.x] = N[col_idx + (tile_idx*TILE_SIZE + threadIdx.y) * size]; // coalesced access

          __syncthreads();

          for (int i = 0; i < TILE_SIZE; ++i)
            P_vals[c] += Ms[ threadIdx.y ][i] * Ns[i][threadIdx.x];

          __syncthreads();
      }
    }
    for (int c = 0; c < COARSE_FACTOR; ++c) {
      P[row * size + start_col + c * TILE_SIZE] = P_vals[c];
    }
  }
}

// [1,2,3, [1,2,3
//  4,5,6,  4,5,6
//  7,8,9]  7,8,9]

// [30, 36, 42
//  66, 81, 96,
//  102,126,250]

void print_matrix(float* M, int size){
  // Print result
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < size; ++j) {
      std::cout << M[i * size + j] << " ";
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;
  std::cout << std::endl;
}
 

int main() {
  const int size = 16;
  const int bytes = size * size * sizeof(float);

  // Allocate and initialize host matrices
  float* h_M = new float[size * size];
  float* h_N = new float[size * size];
  float* h_P = new float[size * size];
  for (int i = 0; i < size * size; ++i) {
    h_M[i] = static_cast<float>(i + 1); // 1,2,3,...
    h_N[i] = static_cast<float>(i + 1);
  }

  float *d_M, *d_N, *d_P;
  cudaMalloc(&d_M, bytes);
  cudaMalloc(&d_N, bytes);
  cudaMalloc(&d_P, bytes);

  cudaMemcpy(d_M, h_M, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_N, h_N, bytes, cudaMemcpyHostToDevice);

  dim3 threadsPerBlock(4, 4);
  dim3 numBlocks((size + 3) / (4*COARSE_FACTOR), (size + 3) / 4);
  tiledMatrixMulKernel<<<numBlocks, threadsPerBlock>>>(d_M, d_N, d_P, size);
  cudaMemcpy(h_P, d_P, bytes, cudaMemcpyDeviceToHost);
  print_matrix(h_P, size);

  cudaFree(d_M);
  cudaFree(d_N);
  cudaFree(d_P);

  delete[] h_M;
  delete[] h_N;
  delete[] h_P;


  return 0;
}