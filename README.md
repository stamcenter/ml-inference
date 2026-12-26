# FHE Benchmarking Suite — ML Inference: FHEON MLP submission

A submission for the [HomomorphicEncryption.org](https://www.HomomorphicEncryption.org)
`ml-inference` benchmark (`--dataset mnist`), built on [FHEON](https://fheon.pqcsecure.org/) and
[OpenFHE](https://github.com/openfheorg/openfhe-development) (CKKS). The submission lives under
[`submissions/mnist/`](submissions/mnist/).

The model is a three-layer MLP, `fc1(784→128) → ReLU → fc2(128→64) → ReLU → fc3(64→10)` with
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

python3 harness/run_submission.py <size> --dataset mnist --model mlp --num_runs 3
```

`<size>` is 0 (single), 1 (small), 2 (medium) or 3 (large). The harness builds OpenFHE
(`scripts/get_openfhe.sh`), LibTorch and the submission on the first run.

## Benchmark results

Measured on CPU, running `python3 harness/run_submission.py <size> --dataset mnist --model mlp --num_runs 3`.
The values are the averages of the three runs under [`measurements/mnist/`](measurements/mnist/).

| | size 0 (1) | size 1 (100) | size 2 (1000) | size 3 (10000) |
| --- | --- | --- | --- | --- |
| Harness `Key Generation` | 0.82 s | 0.74 s | 0.78 s | 0.75 s |
| Harness `Encrypted model preprocessing` | 0.018 s | 0.003 s | 0.005 s | 0.009 s |
| Harness `Input encryption` | 0.03 s | 1.09 s | 10.62 s | 186.77 s |
| Harness `Encrypted computation` | 1.29 s | 64.50 s | 638.81 s | 6491.46 s |
| └─ per image | **1.29 s** | **0.64 s** | **0.64 s** | **0.65 s** |
| Harness `Result decryption` | 0.02 s | 0.46 s | 4.43 s | 54.37 s |
| Public + evaluation keys | 707.9M | 707.9M | 707.9M | 707.9M |
| Encrypted input | 3.8M | 375.3M | 3.7G | 36.7G |
| Encrypted results | 769.8K | 75.2M | 751.8M | 7.3G |
| **Accuracy** | n/a | **0.98** | **0.975** | **0.9826** |
| Harness plaintext model | n/a | 0.97 | 0.974 | 0.9792 |

`Encrypted computation` is the number the benchmark scores; the per-image row divides it by the
number of images.

## License

The repository is Apache-2.0; see [LICENSE.md](LICENSE.md).
