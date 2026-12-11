// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "encryption_utils.h"
#include "mlp_fheon.h"
#include "params.h"
#include "utils.h"
#include <chrono>

#ifndef WEIGHTS_DIR
#define WEIGHTS_DIR "./submissions/mnist/weights/mlp/"
#endif

using namespace lbcrypto;

/** reads the trained weights from the CSV files of weightsDir (fc1_weight.csv, fc1_bias.csv, ..., fc3_bias.csv) */
static MLPWeights load_mlp_weights(const std::string &weightsDir) {
    MLPWeights weights;
    weights.fc1Weight = load_fc_weights(weightsDir + "fc1_weight.csv", channels[1], channels[0]);
    weights.fc1Bias = load_bias(weightsDir + "fc1_bias.csv");
    weights.fc2Weight = load_fc_weights(weightsDir + "fc2_weight.csv", channels[2], channels[1]);
    weights.fc2Bias = load_bias(weightsDir + "fc2_bias.csv");
    weights.fc3Weight = load_fc_weights(weightsDir + "fc3_weight.csv", channels[3], channels[2]);
    weights.fc3Bias = load_bias(weightsDir + "fc3_bias.csv");
    return weights;
}

int main(int argc, char *argv[]) {

    if (argc < 2 || !std::isdigit(argv[1][0])) {
        std::cout << "Usage: " << argv[0] << " instance-size \n";
        std::cout << "  Instance-size: 0-SINGLE, 1-SMALL, 2-MEDIUM, 3-LARGE\n";
        return 0;
    }
    mlp_init_fheon();
    auto size = static_cast<InstanceSize>(std::stoi(argv[1]));
    InstanceParams prms(size);

    // public context and evaluation keys of the client (no secret key)
    std::cout << "         [server] Loading keys" << std::endl;
    CryptoContext<DCRTPoly> context;
    FHEONHEController fheonHEController(context);
    FHEONHEController::HEConfig keysConfig;
    keysConfig.keysFolder = prms.pubkeydir().string();
    fheonHEController.load_context(keysConfig, true);
    context = fheonHEController.getContext();
    ANNController fheonANNController(context);
    fheonHEController.load_rotation_keys(mlpKeyFile);
    /** the trained weights, read from the CSV files of the weights folder */
    MLP mlp(fheonHEController, fheonANNController, load_mlp_weights(WEIGHTS_DIR));

    fs::create_directories(prms.ctxtdowndir());
    std::cout << "         [server] Run encrypted MNIST inference" << std::endl;
    Ctext ctxt;
    // Progress is printed every few ciphertexts, depending on the instance size (single, small, medium, large).
    const size_t progress_intervals[] = {1, 10, 50, 500};
    const size_t progress_interval = progress_intervals[int(size)];
    for (size_t i = 0; i < prms.getBatchSize(); ++i) {
        auto input_ctxt_path = prms.ctxtupdir() / ("cipher_input_" + std::to_string(i) + ".bin");
        if (!Serial::DeserializeFromFile(input_ctxt_path, ctxt, SerType::BINARY)) {
            throw std::runtime_error("Failed to get ciphertexts from " + input_ctxt_path.string());
        }
        auto start = std::chrono::high_resolution_clock::now();
        auto ctxtResult = mlp.infer(ctxt);
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        if ((i + 1) % progress_interval == 0 || i + 1 == prms.getBatchSize()) {
            std::cout << "         [server] Processed " << (i + 1) << "/" << prms.getBatchSize()
                      << " ciphertexts, last one took " << duration.count() / 1000.0 << " seconds" << std::endl;
        }
        auto result_ctxt_path = prms.ctxtdowndir() / ("cipher_result_" + std::to_string(i) + ".bin");
        Serial::SerializeToFile(result_ctxt_path, ctxtResult, SerType::BINARY);
    }
    return 0;
}
