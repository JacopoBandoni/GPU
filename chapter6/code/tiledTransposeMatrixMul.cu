#define TILE_SIZE 4
#include <iostream>

__global__ void tiledMatrixMulKernel(float *M, float *N, float *P, int size) {

  // matrix N in column major mem layout
  // Matrix multiplication kernel for square matrixes
  // each thread computes one element of the resulting matrix
  // but the thread in the block cooperate to load globale mem in shared mem
  
  // Assumption of squared matrix, square block size and square tile size equivalent to block size 

  // this is the row and column of the output matrix element the thread is computing 
  int output_row = blockIdx.y * TILE_SIZE + threadIdx.y;
  int output_col = blockIdx.x * TILE_SIZE + threadIdx.x;

  __shared__ float Ms [TILE_SIZE][TILE_SIZE];
  __shared__ float Ns [TILE_SIZE][TILE_SIZE];

  if ((output_row < size) && (output_col < size)) {
    float p_val = 0;

    for (int tile_idx = 0; tile_idx < size/TILE_SIZE; ++tile_idx) {
      
      Ms[threadIdx.y][threadIdx.x] = M[output_row*size + tile_idx * TILE_SIZE + threadIdx.x]; // coalesced access
      
      int col_idx = blockIdx.x * TILE_SIZE + threadIdx.y;
      Ns[threadIdx.x][threadIdx.y] = N[col_idx*size + tile_idx * TILE_SIZE + threadIdx.x]; // coalesced access

      __syncthreads();

      for (int i = 0; i < TILE_SIZE; ++i)
        p_val += Ms[ threadIdx.y ][i] * Ns[i][threadIdx.x];
    
      __syncthreads();
    }
    P[output_row * size + output_col] = p_val;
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

void transposeMatrix(float* M, int size){
    float aux = 0.0f;
    for (int i = 0; i < size; ++i){
        for (int j = i+1; j < size; ++j){
            aux = M[i * size + j];
            M[i * size + j] = M[j * size + i];
            M[j * size + i] = aux;
        }
    }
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

  print_matrix(h_M, size);
  transposeMatrix(h_N, size);
  print_matrix(h_N, size);

  float *d_M, *d_N, *d_P;
  cudaMalloc(&d_M, bytes);
  cudaMalloc(&d_N, bytes);
  cudaMalloc(&d_P, bytes);

  cudaMemcpy(d_M, h_M, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_N, h_N, bytes, cudaMemcpyHostToDevice);

  dim3 threadsPerBlock(4, 4);
  dim3 numBlocks((size + 3) / 4, (size + 3) / 4);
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