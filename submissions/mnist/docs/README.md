# MNIST Submission

This project implements an encrypted LeNet-5 inference pipeline for the MNIST benchmark using the FHEON framework.

## Model architecture

The workload uses a LeNet-5-style CNN adapted for fully homomorphic encrypted inference:

- `conv1`: 5x5, 1 -> 6
- ReLU
- average pooling
- `conv2`: 5x5, 6 -> 16
- ReLU
- average pooling
- `fc1`: 256 -> 120
- ReLU
- `fc2`: 120 -> 84
- ReLU
- `fc3`: 84 -> 10

This is implemented using FHEON diagonal primitives and optimized for encrypted execution over the MNIST dataset.

## Structure

- `src/` — model logic and benchmark executables
- `fheon/` — FHEON controller implementations
- `include/` — headers and configuration
- `weights/lenet5/` — trained model weights
- `build/` — generated CMake artifacts

## Build

```bash
cd submissions/mnist
cmake -S . -B build
cmake --build build
```

## Benchmark flow

1. key generation
2. model preprocessing
3. input preprocessing
4. input encryption
5. encrypted inference
6. decryption
7. postprocessing

## Security

The security level is set by `toyMode` in `include/lenet5_fheon.h`: `false` (the default) for 128 bits, `true` for toy parameters.

### CKKS Parameters, 128 bits
- **Ciphertexts depth**: 28 (leveled, no bootstrapping)
- **Scale / first modulus**: 25 / 52 bits, 8 key-switching digits
- **log Q / log QP**: 731 / 851 (`HEORG24_128` allows log QP <= 868 at this ring dimension)
- **Ring dimension**: 32768
- **Number of Slots**: 16384
- **Secret key distribution**: `UNIFORM_TERNARY`. The circuit is leveled, so every operation uses the uniform ternary secret key covered by the `HEORG24_128` tables.

### Toy parameters (`toyMode = true`)

Ring dimension 8192 (4096 slots) with one bootstrapping before the `fc2` ReLU, so the secret key distribution is `HYBRID_TERNARY`: the same uniform ternary secret key, with a sparse secret only for the modulus raise of the bootstrapping. Not secure: for testing only.

## Notes

This submission is designed to work with the repository's ML-inference harness and follows the standard MNIST benchmark pipeline.
