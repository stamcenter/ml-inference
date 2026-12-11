# FHE Benchmarking Suite — ML Inference: FHEON LeNet-5 submission

A submission for the [HomomorphicEncryption.org](https://www.HomomorphicEncryption.org)
`ml-inference` benchmark (`--dataset mnist`), built on [FHEON](https://fheon.pqcsecure.org/) and
[OpenFHE](https://github.com/openfheorg/openfhe-development) (CKKS). The submission lives under
[`submissions/mnist/`](submissions/mnist/).

The model is a LeNet-5 convolutional network, `conv1 → pool → conv2 → pool → fc1 → fc2 → fc3` with
degree-27 Chebyshev ReLUs, evaluated with the FHEON diagonal primitives in a leveled circuit
(no bootstrapping) at 128-bit security (`HEORG24_128`).

- Design, parameters and security:
  [submissions/mnist/docs/README.md](submissions/mnist/docs/README.md)
- Upstream harness documentation:
  [fhe-benchmarking/ml-inference](https://github.com/fhe-benchmarking/ml-inference)

## Running the submission

```console
python -m venv bmenv
source ./bmenv/bin/activate
pip install -r requirements.txt

python3 harness/run_submission.py <size> --dataset mnist --model lenet5 --num_runs 3
```

`<size>` is 0 (single), 1 (small), 2 (medium) or 3 (large). The harness builds OpenFHE
(`scripts/get_openfhe.sh`), LibTorch and the submission on the first run.

## Benchmark results

Measured on CPU, running `python3 harness/run_submission.py <size> --dataset mnist --model lenet5 --num_runs 3`.
The values are the averages of the three runs under [`measurements/mnist/`](measurements/mnist/).

| | size 0 (1) | size 1 (100) | size 2 (1000) |
| --- | --- | --- | --- |
| Harness `Key Generation` | 4.65 s | 4.57 s | 4.83 s |
| Harness `Encrypted model preprocessing` | 0.009 s | 0.009 s | 0.009 s |
| Harness `Input encryption` | 0.13 s | 4.09 s | 41.13 s |
| Harness `Encrypted computation` | 16.97 s | 561.10 s | 5555.86 s |
| └─ per image | **16.97 s** | **5.61 s** | **5.56 s** |
| Harness `Result decryption` | 0.32 s | 1.44 s | 16.03 s |
| Public + evaluation keys | 7.4G | 7.4G | 7.4G |
| Encrypted input | 14.5M | 1.4G | 14.2G |
| Encrypted results | 1.5M | 150.2M | 1.5G |
| **Accuracy** | n/a | **1.00** | **0.993** |
| Harness plaintext model | n/a | 0.97 | 0.974 |

`Encrypted computation` is the number the benchmark scores; the per-image row divides it by the
number of images.

## License

The repository is Apache-2.0; see [LICENSE.md](LICENSE.md).
