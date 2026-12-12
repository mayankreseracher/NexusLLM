// KV-CAR (arXiv:2512.06727, manifest id 18, Bucket 1):
// Proving test for linear autoencoder KV compression & reconstruction (Sec. 3).

#include "paged_cache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace nexus;

int main() {
    std::cout << "[Test] KV-CAR (arXiv:2512.06727, id 18) Autoencoder...\n";

    const size_t head_dim = 8;
    const size_t latent_dim = 2;
    std::vector<float> w_enc(latent_dim * head_dim, 0.0f);
    std::vector<float> w_dec(head_dim * latent_dim, 0.0f);
    w_enc[0 * head_dim + 0] = 1.0f;
    w_enc[1 * head_dim + 1] = 1.0f;
    w_dec[0 * latent_dim + 0] = 1.0f;
    w_dec[1 * latent_dim + 1] = 1.0f;

    std::vector<float> kv = {2.5f, -1.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // 1. Default-off check
    {
        KVCARConfig off_cfg;
        assert(kvcar_encode(kv, w_enc, head_dim, off_cfg).empty());
    }

    // 2. Enabled: 8 -> 2 -> 8 exact subspace reconstruction
    KVCARConfig cfg;
    cfg.enabled = true;
    cfg.latent_dim = latent_dim;

    auto z = kvcar_encode(kv, w_enc, head_dim, cfg);
    assert(z.size() == latent_dim);
    auto rec = kvcar_decode(z, w_dec, head_dim, cfg);
    assert(rec.size() == head_dim);
    assert(std::fabs(rec[0] - 2.5f) < 1e-5f && std::fabs(rec[1] + 1.5f) < 1e-5f);

    std::cout << "[PASS] KV-CAR (arXiv:2512.06727, id 18) passed!\n";
    return 0;
}
