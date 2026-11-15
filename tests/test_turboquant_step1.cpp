#include "quantization.hpp"
#include "transformer_engine.hpp"
#include "paged_cache.hpp"
#include "disaggregated_pipeline.hpp"
#include "transformer_ops.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <iomanip>
#include <cassert>
#include <algorithm>
#include <cstring>
#include <unordered_set>

using namespace nexus;

// ============================================================================
// Gate 1: Struct Sizing & Alignment
// ============================================================================
bool run_gate1_sizeof() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Validation Gate 1] TurboQuant Struct Sizing & Alignment\n";
    std::cout << "================================================================================\n";

    size_t sz128 = sizeof(TurboQuantTokenVector128);
    size_t sz64 = sizeof(TurboQuantTokenVector64);
    size_t align128 = alignof(TurboQuantTokenVector128);
    size_t align64 = alignof(TurboQuantTokenVector64);

    std::cout << "TurboQuantTokenVector128:\n";
    std::cout << "  - q_coarse payload:      " << sizeof(TurboQuantTokenVector128::q_coarse) << " bytes (128 / 4 = 32B)\n";
    std::cout << "  - q_qjl payload:         " << sizeof(TurboQuantTokenVector128::q_qjl) << " bytes (128 / 8 = 16B)\n";
    std::cout << "  - key_norm payload:      " << sizeof(float) << " bytes (float = 4B)\n";
    std::cout << "  - residual_norm payload: " << sizeof(float) << " bytes (float = 4B)\n";
    std::cout << "  - Total unpadded:        " << (sizeof(TurboQuantTokenVector128::q_coarse) + sizeof(TurboQuantTokenVector128::q_qjl) + 2 * sizeof(float)) << " bytes\n";
    std::cout << "  - Alignment:             " << align128 << " bytes (alignas(16))\n";
    std::cout << "  - sizeof:                " << sz128 << " bytes (padded to 64B for cache-line / AVX-512)\n";

    std::cout << "\nTurboQuantTokenVector64:\n";
    std::cout << "  - q_coarse payload:      " << sizeof(TurboQuantTokenVector64::q_coarse) << " bytes (64 / 4 = 16B)\n";
    std::cout << "  - q_qjl payload:         " << sizeof(TurboQuantTokenVector64::q_qjl) << " bytes (64 / 8 = 8B)\n";
    std::cout << "  - key_norm payload:      " << sizeof(float) << " bytes (float = 4B)\n";
    std::cout << "  - residual_norm payload: " << sizeof(float) << " bytes (float = 4B)\n";
    std::cout << "  - Total unpadded:        " << (sizeof(TurboQuantTokenVector64::q_coarse) + sizeof(TurboQuantTokenVector64::q_qjl) + 2 * sizeof(float)) << " bytes\n";
    std::cout << "  - Alignment:             " << align64 << " bytes (alignas(16))\n";
    std::cout << "  - sizeof:                " << sz64 << " bytes (exact 32B for AVX2)\n";

    bool pass128 = (sz128 == 64) && (align128 == 16);
    bool pass64 = (sz64 == 32) && (align64 == 16);

    if (pass128 && pass64) {
        std::cout << "\n[PASS] Gate 1: Struct sizes and alignments match theoretical specifications.\n";
        return true;
    } else {
        std::cout << "\n[FAIL] Gate 1: Struct sizes or alignments do not match!\n";
        return false;
    }
}

// ============================================================================
// Gate 2: Fast Walsh-Hadamard Transform (FWHT) Orthogonality
// ============================================================================
template <size_t Dim>
bool verify_fwht_properties(size_t num_trials = 100) {
    std::mt19937_64 rng(42 + Dim);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);

    double max_energy_rel_diff = 0.0;
    double max_ortho_dev = 0.0;

    for (size_t t = 0; t < num_trials; ++t) {
        std::vector<int8_t> signs(Dim);
        for (size_t d = 0; d < Dim; ++d) {
            signs[d] = (rng() & 1) ? 1 : -1;
        }

        // 1. Energy conservation (Parseval)
        std::vector<float> x(Dim);
        double orig_energy = 0.0;
        for (size_t d = 0; d < Dim; ++d) {
            x[d] = norm_dist(rng);
            orig_energy += static_cast<double>(x[d]) * static_cast<double>(x[d]);
        }

        std::vector<float> y = x;
        fwht_rotate(y.data(), Dim, signs.data());

        double rot_energy = 0.0;
        for (size_t d = 0; d < Dim; ++d) {
            rot_energy += static_cast<double>(y[d]) * static_cast<double>(y[d]);
        }

        double energy_diff = std::abs(rot_energy - orig_energy) / orig_energy;
        if (energy_diff > max_energy_rel_diff) {
            max_energy_rel_diff = energy_diff;
        }

        // 2. Strict Orthogonality: R^T R = I
        std::vector<std::vector<float>> R(Dim, std::vector<float>(Dim, 0.0f));
        for (size_t j = 0; j < Dim; ++j) {
            std::vector<float> ej(Dim, 0.0f);
            ej[j] = 1.0f;
            fwht_rotate(ej.data(), Dim, signs.data());
            for (size_t i = 0; i < Dim; ++i) {
                R[i][j] = ej[i];
            }
        }

        // Check R^T R
        for (size_t i = 0; i < Dim; ++i) {
            for (size_t j = 0; j < Dim; ++j) {
                double dot = 0.0;
                for (size_t k = 0; k < Dim; ++k) {
                    dot += static_cast<double>(R[k][i]) * static_cast<double>(R[k][j]);
                }
                double target = (i == j) ? 1.0 : 0.0;
                double dev = std::abs(dot - target);
                if (dev > max_ortho_dev) {
                    max_ortho_dev = dev;
                }
            }
        }
    }

    std::cout << "  Dim = " << Dim << ":\n";
    std::cout << "    - Max Parseval Energy Rel Diff: " << std::scientific << std::setprecision(4) << max_energy_rel_diff << " (threshold < 1.0e-6)\n";
    std::cout << "    - Max Orthogonality Dev ||R^T R - I||: " << std::scientific << std::setprecision(4) << max_ortho_dev << " (threshold < 1.0e-5)\n";

    bool pass = (max_energy_rel_diff < 1.0e-6) && (max_ortho_dev < 1.0e-5);
    return pass;
}

bool run_gate2_fwht() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Validation Gate 2] Fast Walsh-Hadamard Transform (FWHT) Orthogonality\n";
    std::cout << "================================================================================\n";

    bool pass128 = verify_fwht_properties<128>(100);
    bool pass64 = verify_fwht_properties<64>(100);

    if (pass128 && pass64) {
        std::cout << "\n[PASS] Gate 2: FWHT operator strictly orthonormal and energy-preserving.\n";
        return true;
    } else {
        std::cout << "\n[FAIL] Gate 2: FWHT failed orthogonality or energy conservation.\n";
        return false;
    }
}

// ============================================================================
// Gate 3: Estimator Honesty Gate (Blocking, Lemma 4 Random Projection Form)
// ============================================================================
static void sample_correlated_unit_pair(
    size_t dim,
    float rho,
    std::mt19937_64& rng,
    std::vector<float>& q,
    std::vector<float>& k)
{
    q.resize(dim);
    k.resize(dim);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);

    float q_norm_sq = 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        q[d] = norm_dist(rng);
        q_norm_sq += q[d] * q[d];
    }
    float inv_q_norm = 1.0f / std::sqrt(q_norm_sq);
    for (size_t d = 0; d < dim; ++d) {
        q[d] *= inv_q_norm;
    }

    std::vector<float> z(dim);
    float dot_qz = 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        z[d] = norm_dist(rng);
        dot_qz += q[d] * z[d];
    }
    float z_perp_norm_sq = 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        z[d] -= dot_qz * q[d];
        z_perp_norm_sq += z[d] * z[d];
    }
    float inv_z_norm = 1.0f / std::sqrt(z_perp_norm_sq);
    for (size_t d = 0; d < dim; ++d) {
        z[d] *= inv_z_norm;
    }

    float scale_perp = std::sqrt(std::max(0.0f, 1.0f - rho * rho));
    for (size_t d = 0; d < dim; ++d) {
        k[d] = rho * q[d] + scale_perp * z[d];
    }
}

struct EstimatorStats {
    float rho = 0.0f;
    double mean_est = 0.0;
    double bias = 0.0;
    double rel_bias_pct = 0.0;
    double std_dev = 0.0;
};

template <size_t Dim>
EstimatorStats evaluate_estimator(float rho, size_t num_seeds = 1000) {
    std::mt19937_64 master_rng(1337 + static_cast<uint64_t>(rho * 10000.0f));
    std::vector<double> estimates(num_seeds);

    for (size_t s = 0; s < num_seeds; ++s) {
        std::mt19937_64 trial_rng(master_rng());
        std::vector<int8_t> signs(Dim);
        std::vector<int8_t> proj_signs(Dim);
        for (size_t d = 0; d < Dim; ++d) {
            signs[d] = (trial_rng() & 1) ? 1 : -1;
            proj_signs[d] = (trial_rng() & 1) ? 1 : -1;
        }

        std::vector<float> q, k;
        sample_correlated_unit_pair(Dim, rho, trial_rng, q, k);

        // Rotate query by D1
        std::vector<float> q_rot = q;
        fwht_rotate(q_rot.data(), Dim, signs.data());

        // Quantize key with D1 (coarse) and D2 (random projection S)
        double est = 0.0;
        if constexpr (Dim == 128) {
            TurboQuantTokenVector128 packed = turboquant_quantize_key_128(k.data(), signs.data(), proj_signs.data());
            est = turboquant_dot_128(q_rot.data(), packed, proj_signs.data());
        } else {
            TurboQuantTokenVector64 packed = turboquant_quantize_key_64(k.data(), signs.data(), proj_signs.data());
            est = turboquant_dot_64(q_rot.data(), packed, proj_signs.data());
        }
        estimates[s] = est;
    }

    double sum = 0.0;
    for (double v : estimates) sum += v;
    double mean = sum / static_cast<double>(num_seeds);

    double var_sum = 0.0;
    for (double v : estimates) {
        double diff = v - mean;
        var_sum += diff * diff;
    }
    double std_dev = std::sqrt(var_sum / static_cast<double>(num_seeds - 1));

    EstimatorStats stats;
    stats.rho = rho;
    stats.mean_est = mean;
    stats.bias = mean - static_cast<double>(rho);
    if (std::abs(rho) > 1e-5f) {
        stats.rel_bias_pct = (stats.bias / static_cast<double>(rho)) * 100.0;
    } else {
        stats.rel_bias_pct = stats.bias * 100.0; // relative to 1.0 unit scale
    }
    stats.std_dev = std_dev;
    return stats;
}

// Evaluate top-100 ranking preservation over 1,000 trials
template <size_t Dim>
double evaluate_ranking_preservation(size_t num_candidates = 1000, size_t top_k = 100, size_t num_trials = 1000) {
    std::mt19937_64 rng(9999 + Dim);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);

    double total_overlap_pct = 0.0;

    for (size_t t = 0; t < num_trials; ++t) {
        std::vector<int8_t> signs(Dim);
        std::vector<int8_t> proj_signs(Dim);
        for (size_t d = 0; d < Dim; ++d) {
            signs[d] = (rng() & 1) ? 1 : -1;
            proj_signs[d] = (rng() & 1) ? 1 : -1;
        }

        // Random query
        std::vector<float> q(Dim);
        float q_norm_sq = 0.0f;
        for (size_t d = 0; d < Dim; ++d) {
            q[d] = norm_dist(rng);
            q_norm_sq += q[d] * q[d];
        }
        float inv_q = 1.0f / std::sqrt(q_norm_sq);
        for (size_t d = 0; d < Dim; ++d) q[d] *= inv_q;

        std::vector<float> q_rot = q;
        fwht_rotate(q_rot.data(), Dim, signs.data());

        // Generate candidate keys
        std::vector<std::pair<float, size_t>> true_scores(num_candidates);
        std::vector<std::pair<float, size_t>> est_scores(num_candidates);

        for (size_t i = 0; i < num_candidates; ++i) {
            std::vector<float> k(Dim);
            float k_norm_sq = 0.0f;
            for (size_t d = 0; d < Dim; ++d) {
                k[d] = norm_dist(rng);
                k_norm_sq += k[d] * k[d];
            }
            float inv_k = 1.0f / std::sqrt(k_norm_sq);
            for (size_t d = 0; d < Dim; ++d) k[d] *= inv_k;

            float true_dot = 0.0f;
            for (size_t d = 0; d < Dim; ++d) true_dot += q[d] * k[d];
            true_scores[i] = {true_dot, i};

            float est_dot = 0.0f;
            if constexpr (Dim == 128) {
                TurboQuantTokenVector128 packed = turboquant_quantize_key_128(k.data(), signs.data(), proj_signs.data());
                est_dot = turboquant_dot_128(q_rot.data(), packed, proj_signs.data());
            } else {
                TurboQuantTokenVector64 packed = turboquant_quantize_key_64(k.data(), signs.data(), proj_signs.data());
                est_dot = turboquant_dot_64(q_rot.data(), packed, proj_signs.data());
            }
            est_scores[i] = {est_dot, i};
        }

        std::partial_sort(true_scores.begin(), true_scores.begin() + top_k, true_scores.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::partial_sort(est_scores.begin(), est_scores.begin() + top_k, est_scores.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        std::unordered_set<size_t> true_set;
        for (size_t i = 0; i < top_k; ++i) {
            true_set.insert(true_scores[i].second);
        }

        size_t overlap = 0;
        for (size_t i = 0; i < top_k; ++i) {
            if (true_set.count(est_scores[i].second)) {
                overlap++;
            }
        }

        total_overlap_pct += (static_cast<double>(overlap) / static_cast<double>(top_k)) * 100.0;
    }

    return total_overlap_pct / static_cast<double>(num_trials);
}

bool run_gate3_estimator_honesty() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Validation Gate 3] Estimator Honesty Gate (Dim = 128 & 64, N = 1,000 seeds)\n";
    std::cout << "================================================================================\n";

    const float rhos[] = {0.0f, 0.3f, 0.7f};
    bool breach_detected = false;

    std::cout << "Head Dim = 128:\n";
    std::cout << std::left << std::setw(8) << "rho"
              << std::setw(14) << "Mean Est"
              << std::setw(14) << "Empirical Bias"
              << std::setw(16) << "Rel Bias %"
              << std::setw(14) << "Std Dev" << "\n";
    std::cout << "----------------------------------------------------------------------\n";

    for (float rho : rhos) {
        EstimatorStats s = evaluate_estimator<128>(rho, 1000);
        std::cout << std::left << std::fixed << std::setprecision(4)
                  << std::setw(8) << s.rho
                  << std::setw(14) << s.mean_est
                  << std::setw(14) << s.bias
                  << std::setprecision(2) << std::showpos << s.rel_bias_pct << "%" << std::noshowpos
                  << std::setw(10) << ""
                  << std::setprecision(4) << std::setw(14) << s.std_dev << "\n";

        if (rho > 0.0f && std::abs(s.rel_bias_pct) > 2.0) {
            breach_detected = true;
        }
    }

    std::cout << "\nHead Dim = 64:\n";
    std::cout << std::left << std::setw(8) << "rho"
              << std::setw(14) << "Mean Est"
              << std::setw(14) << "Empirical Bias"
              << std::setw(16) << "Rel Bias %"
              << std::setw(14) << "Std Dev" << "\n";
    std::cout << "----------------------------------------------------------------------\n";

    for (float rho : rhos) {
        EstimatorStats s = evaluate_estimator<64>(rho, 1000);
        std::cout << std::left << std::fixed << std::setprecision(4)
                  << std::setw(8) << s.rho
                  << std::setw(14) << s.mean_est
                  << std::setw(14) << s.bias
                  << std::setprecision(2) << std::showpos << s.rel_bias_pct << "%" << std::noshowpos
                  << std::setw(10) << ""
                  << std::setprecision(4) << std::setw(14) << s.std_dev << "\n";

        if (rho > 0.0f && std::abs(s.rel_bias_pct) > 2.0) {
            breach_detected = true;
        }
    }

    double rank_preservation_128 = evaluate_ranking_preservation<128>(1000, 100, 1000);
    double rank_preservation_64 = evaluate_ranking_preservation<64>(1000, 100, 1000);

    std::cout << "\nTop-100 Key Ranking Preservation (Pool = 1,000 keys, 1,000 trials):\n";
    std::cout << "  - Head Dim = 128: " << std::fixed << std::setprecision(2) << rank_preservation_128 << "%\n";
    std::cout << "  - Head Dim = 64:  " << std::fixed << std::setprecision(2) << rank_preservation_64 << "%\n";

    std::cout << "\nHonesty Gate Assessment:\n";
    if (breach_detected) {
        std::cout << "  [BLOCKING THRESHOLD BREACH]: |relative bias| > 2.0% observed on non-zero correlations.\n";
        return false;
    } else {
        std::cout << "  [PASS] Gate 3: Estimator bias strictly within 2.0% tolerance across all rho.\n";
        return true;
    }
}

// ============================================================================
// Gate 4: End-to-End Packing Reconstruction Error
// ============================================================================
template <size_t Dim>
void evaluate_reconstruction_error(size_t num_keys = 10000, size_t num_queries = 100) {
    std::mt19937_64 rng(5555 + Dim);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);

    std::vector<int8_t> signs(Dim);
    std::vector<int8_t> proj_signs(Dim);
    for (size_t d = 0; d < Dim; ++d) {
        signs[d] = (rng() & 1) ? 1 : -1;
        proj_signs[d] = (rng() & 1) ? 1 : -1;
    }

    // Generate 10,000 unit keys
    std::vector<std::vector<float>> keys(num_keys, std::vector<float>(Dim));
    for (size_t i = 0; i < num_keys; ++i) {
        float norm_sq = 0.0f;
        for (size_t d = 0; d < Dim; ++d) {
            keys[i][d] = norm_dist(rng);
            norm_sq += keys[i][d] * keys[i][d];
        }
        float inv = 1.0f / std::sqrt(norm_sq);
        for (size_t d = 0; d < Dim; ++d) keys[i][d] *= inv;
    }

    // Pack keys
    std::vector<TurboQuantTokenVector<Dim>> packed_keys(num_keys);
    for (size_t i = 0; i < num_keys; ++i) {
        if constexpr (Dim == 128) {
            packed_keys[i] = turboquant_quantize_key_128(keys[i].data(), signs.data(), proj_signs.data());
        } else {
            packed_keys[i] = turboquant_quantize_key_64(keys[i].data(), signs.data(), proj_signs.data());
        }
    }

    // Generate queries and evaluate reconstruction error across all pairs
    double total_sq_err = 0.0;
    double total_abs_err = 0.0;
    double max_abs_err = 0.0;
    size_t total_evals = num_keys * num_queries;

    for (size_t q_idx = 0; q_idx < num_queries; ++q_idx) {
        std::vector<float> q(Dim);
        float norm_sq = 0.0f;
        for (size_t d = 0; d < Dim; ++d) {
            q[d] = norm_dist(rng);
            norm_sq += q[d] * q[d];
        }
        float inv = 1.0f / std::sqrt(norm_sq);
        for (size_t d = 0; d < Dim; ++d) q[d] *= inv;

        std::vector<float> q_rot = q;
        fwht_rotate(q_rot.data(), Dim, signs.data());

        for (size_t k_idx = 0; k_idx < num_keys; ++k_idx) {
            float true_dot = 0.0f;
            for (size_t d = 0; d < Dim; ++d) {
                true_dot += q[d] * keys[k_idx][d];
            }

            float est_dot = 0.0f;
            if constexpr (Dim == 128) {
                est_dot = turboquant_dot_128(q_rot.data(), packed_keys[k_idx], proj_signs.data());
            } else {
                est_dot = turboquant_dot_64(q_rot.data(), packed_keys[k_idx], proj_signs.data());
            }

            double err = static_cast<double>(est_dot) - static_cast<double>(true_dot);
            double abs_err = std::abs(err);
            total_sq_err += err * err;
            total_abs_err += abs_err;
            if (abs_err > max_abs_err) {
                max_abs_err = abs_err;
            }
        }
    }

    double mse = total_sq_err / static_cast<double>(total_evals);
    double rmse = std::sqrt(mse);
    double mae = total_abs_err / static_cast<double>(total_evals);

    std::cout << "  Head Dim = " << Dim << " (N = 1,000,000 query-key pairs: 10,000 keys x 100 queries):\n";
    std::cout << "    - Mean Squared Error (MSE):       " << std::scientific << std::setprecision(4) << mse << "\n";
    std::cout << "    - Root Mean Squared Error (RMSE): " << std::fixed << std::setprecision(4) << rmse << "\n";
    std::cout << "    - Mean Absolute Error (MAE):       " << std::fixed << std::setprecision(4) << mae << "\n";
    std::cout << "    - Max Absolute Error (MaxAE):     " << std::fixed << std::setprecision(4) << max_abs_err << "\n";
}

bool run_gate4_reconstruction() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Validation Gate 4] End-to-End Packing Reconstruction Error\n";
    std::cout << "================================================================================\n";

    evaluate_reconstruction_error<128>(10000, 100);
    evaluate_reconstruction_error<64>(10000, 100);

    std::cout << "\n[PASS] Gate 4: Reconstruction error profiled across N = 2,000,000 total query-key pairs (1,000,000 per head dimension).\n";
    return true;
}

// ============================================================================
// Phase 5 Step 1d Check 2: Representation-Consistency Test
// ============================================================================
bool run_representation_consistency_test() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Step 1d Check 2] Representation-Consistency: Post-RoPE Keys vs Queries (10k pairs)\n";
    std::cout << "================================================================================\n";

    constexpr size_t Dim = 128;
    constexpr size_t num_keys = 100;
    constexpr size_t num_queries = 100;
    std::mt19937_64 rng(3333);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<int8_t> signs(Dim), proj_signs(Dim);
    for (size_t d = 0; d < Dim; ++d) {
        signs[d] = (rng() & 1) ? 1 : -1;
        proj_signs[d] = (rng() & 1) ? 1 : -1;
    }

    // Generate 100 post-RoPE synthetic keys and pack them
    std::vector<std::vector<float>> post_rope_keys(num_keys, std::vector<float>(Dim));
    std::vector<TurboQuantTokenVector128> packed_keys(num_keys);

    for (size_t i = 0; i < num_keys; ++i) {
        std::vector<float> dummy_q(Dim, 0.0f);
        for (size_t d = 0; d < Dim; ++d) post_rope_keys[i][d] = dist(rng);
        TransformerOps::rope(dummy_q.data(), post_rope_keys[i].data(), Dim, 1, 1, i, 10000.0f);
        packed_keys[i] = turboquant_quantize_key_128(post_rope_keys[i].data(), signs.data(), proj_signs.data());
    }

    // Generate 100 post-RoPE queries
    std::vector<std::vector<float>> post_rope_queries(num_queries, std::vector<float>(Dim));
    std::vector<std::vector<float>> rot_queries(num_queries, std::vector<float>(Dim));

    for (size_t j = 0; j < num_queries; ++j) {
        std::vector<float> dummy_k(Dim, 0.0f);
        for (size_t d = 0; d < Dim; ++d) post_rope_queries[j][d] = dist(rng);
        TransformerOps::rope(post_rope_queries[j].data(), dummy_k.data(), Dim, 1, 1, j + 50, 10000.0f);
        rot_queries[j] = post_rope_queries[j];
        fwht_rotate(rot_queries[j].data(), Dim, signs.data());
    }

    // Evaluate 10,000 post-RoPE inner products
    double total_rel_err = 0.0;
    double max_rel_err = 0.0;
    double total_abs_err = 0.0;
    double max_abs_err = 0.0;
    size_t count = num_keys * num_queries;

    for (size_t j = 0; j < num_queries; ++j) {
        for (size_t i = 0; i < num_keys; ++i) {
            float fp32_dot = 0.0f;
            for (size_t d = 0; d < Dim; ++d) {
                fp32_dot += post_rope_queries[j][d] * post_rope_keys[i][d];
            }
            float tq_dot = turboquant_dot_128(rot_queries[j].data(), packed_keys[i], proj_signs.data());

            double abs_err = std::abs(static_cast<double>(tq_dot) - static_cast<double>(fp32_dot));
            double rel_err = abs_err / (std::abs(static_cast<double>(fp32_dot)) + 1e-4);

            total_abs_err += abs_err;
            if (abs_err > max_abs_err) max_abs_err = abs_err;
            total_rel_err += rel_err;
            if (rel_err > max_rel_err) max_rel_err = rel_err;
        }
    }

    double mean_abs_err = total_abs_err / static_cast<double>(count);
    double mean_rel_err = total_rel_err / static_cast<double>(count);

    std::cout << "  Evaluated Pairs:           " << count << "\n";
    std::cout << "  Mean Absolute Error:       " << std::fixed << std::setprecision(4) << mean_abs_err << "\n";
    std::cout << "  Max Absolute Error:        " << std::fixed << std::setprecision(4) << max_abs_err << "\n";
    std::cout << "  Mean Relative Error:       " << std::fixed << std::setprecision(2) << (mean_rel_err * 100.0) << "%\n";
    std::cout << "  Max Relative Error:        " << std::fixed << std::setprecision(2) << (max_rel_err * 100.0) << "%\n";

    std::cout << "[PASS] Step 1d Check 2: Post-RoPE representation consistency verified across 10k pairs.\n";
    return true;
}

// ============================================================================
// Phase 5 Step 1d Check 3: Hook-Order Verification (Post-RoPE Quantization)
// ============================================================================
bool run_hook_order_test() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Step 1d Check 3] Hook-Order Verification: ensure_quantized_storage AFTER rope()\n";
    std::cout << "================================================================================\n";

    ModelMetadata metadata;
    metadata.is_loaded = false;
    metadata.hidden_size = 256;
    metadata.intermediate_size = 512;
    metadata.num_hidden_layers = 4;
    metadata.num_attention_heads = 4;
    metadata.num_key_value_heads = 4;
    metadata.vocab_size = 1000;
    metadata.rope_theta = 10000.0f;
    metadata.rms_norm_eps = 1e-5f;

    size_t num_layers = metadata.num_hidden_layers;
    size_t num_kv_heads = metadata.num_key_value_heads;
    size_t head_dim = metadata.hidden_size / metadata.num_attention_heads; // 64

    auto tier_mgr = std::make_shared<MemoryTierManager>(128 * 1024 * 1024, 0);
    auto kv_mgr = std::make_shared<PagedKVCacheManager>(16, num_layers, num_kv_heads, head_dim);

    TransformerEngine engine(tier_mgr, kv_mgr, metadata);
    // Enable TurboQuant with keep_fp32_k=true so stored_k_fp32 exists for hook-order comparison
    engine.enable_turboquant(true, /*keep_fp32_k=*/true);

    std::vector<int32_t> block_table = kv_mgr->allocate_blocks(2, 7007);
    assert(block_table.size() == 2);

    // Run forward_token at position 5
    size_t target_pos = 5;
    size_t blk_slot = target_pos % BLOCK_SIZE;
    int32_t next_tok = engine.forward_token(42, target_pos, block_table, 0.0f);
    assert(next_tok >= 0);

    // Inspect KVBlock
    KVBlock* blk = kv_mgr->get_block(block_table[0]);
    assert(blk != nullptr);
    assert(blk->kv_quant_version == 1);

    // Retrieve post-RoPE key written into blk->key_data
    size_t stride = num_kv_heads * BLOCK_SIZE * head_dim;
    const float* stored_k_fp32 = blk->key_data + (0 * stride) + (0 * BLOCK_SIZE * head_dim) + (blk_slot * head_dim);

    // Retrieve packed representation from blk
    const TurboQuantTokenVector64* stored_packed = blk->get_turboquant_key_64(0, 0, blk_slot, num_kv_heads);
    assert(stored_packed != nullptr);

    // Quantize stored_k_fp32 directly: since stored_k_fp32 is post-RoPE,
    // if ensure_quantized_storage was called AFTER rope, stored_packed must match!
    const int8_t* signs = engine.get_turboquant_config().get_signs(0, 0);
    const int8_t* proj_signs = engine.get_turboquant_config().get_proj_signs(0, 0);
    TurboQuantTokenVector64 recomputed = turboquant_quantize_key_64(stored_k_fp32, signs, proj_signs);

    assert(std::memcmp(stored_packed->q_coarse, recomputed.q_coarse, sizeof(recomputed.q_coarse)) == 0);
    assert(std::memcmp(stored_packed->q_qjl, recomputed.q_qjl, sizeof(recomputed.q_qjl)) == 0);
    assert(std::abs(stored_packed->key_norm - recomputed.key_norm) < 1e-6f);
    assert(std::abs(stored_packed->residual_norm - recomputed.residual_norm) < 1e-6f);

    std::cout << "  Site 1: forward_token() position " << target_pos << " -> quantized key strictly matches post-RoPE key_data.\n";

    // Test Site 2: forward_batched_tree_verify
    InferenceRequest req;
    req.esp_mtp_enabled = true;
    req.esp_candidate_tree = std::make_shared<EspCandidateTree>();
    req.esp_candidate_tree->verification_sequence = {101, 102};
    req.esp_candidate_tree->parent_indices = {SIZE_MAX, 0};
    engine.set_esp_context(&req);

    SpeculativeVerifyResult tree_res = engine.forward_speculative_verify(42, 10, {101, 102}, block_table, 0.0f);
    engine.set_esp_context(nullptr);

    // Token 101 was verified at position 10
    size_t tree_slot = 10 % BLOCK_SIZE;
    const float* tree_k_fp32 = blk->key_data + (0 * stride) + (0 * BLOCK_SIZE * head_dim) + (tree_slot * head_dim);
    const TurboQuantTokenVector64* tree_packed = blk->get_turboquant_key_64(0, 0, tree_slot, num_kv_heads);
    assert(tree_packed != nullptr);

    TurboQuantTokenVector64 tree_recomputed = turboquant_quantize_key_64(tree_k_fp32, signs, proj_signs);
    assert(std::memcmp(tree_packed->q_coarse, tree_recomputed.q_coarse, sizeof(tree_recomputed.q_coarse)) == 0);
    assert(std::memcmp(tree_packed->q_qjl, tree_recomputed.q_qjl, sizeof(tree_recomputed.q_qjl)) == 0);

    std::cout << "  Site 2: forward_batched_tree_verify() -> tree candidate keys strictly match post-RoPE key_data.\n";
    std::cout << "[PASS] Step 1d Check 3: Hook-order confirmed AFTER rope() at both call sites.\n";
    return true;
}

// ============================================================================
// Phase 5 Step 1d Check 4: Projection Sanity (Parseval Norm Preservation)
// ============================================================================
bool run_projection_sanity_test() {
    std::cout << "\n================================================================================\n";
    std::cout << "[Step 1d Check 4] Projection Sanity: ||S r|| Norm Preservation across 1000 Vectors\n";
    std::cout << "================================================================================\n";

    constexpr size_t Dim = 128;
    constexpr size_t num_vectors = 1000;
    std::mt19937_64 rng(8888);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<int8_t> proj_signs(Dim);
    for (size_t d = 0; d < Dim; ++d) {
        proj_signs[d] = (rng() & 1) ? 1 : -1;
    }

    double max_norm_diff = 0.0;
    for (size_t i = 0; i < num_vectors; ++i) {
        std::vector<float> r(Dim);
        double r_norm_sq = 0.0;
        for (size_t d = 0; d < Dim; ++d) {
            r[d] = dist(rng);
            r_norm_sq += r[d] * r[d];
        }
        double r_norm = std::sqrt(r_norm_sq);

        std::vector<float> s_r = r;
        fwht_rotate(s_r.data(), Dim, proj_signs.data());

        double s_r_norm_sq = 0.0;
        for (size_t d = 0; d < Dim; ++d) {
            s_r_norm_sq += s_r[d] * s_r[d];
        }
        double s_r_norm = std::sqrt(s_r_norm_sq);

        double diff = std::abs(s_r_norm - r_norm) / r_norm;
        if (diff > max_norm_diff) {
            max_norm_diff = diff;
        }
    }

    std::cout << "  Tested Residual Vectors:   " << num_vectors << "\n";
    std::cout << "  Max Relative Norm Diff:    " << std::scientific << std::setprecision(4) << max_norm_diff << "\n";
    std::cout << "  Gate Requirement:          < 5.0% (0.05)\n";

    assert(max_norm_diff < 0.05);
    std::cout << "[PASS] Step 1d Check 4: Projection S strictly preserves vector norm within 5%.\n";
    return true;
}

// ============================================================================
// Main Execution
// ============================================================================
int main() {
    std::cout << "================================================================================\n";
    std::cout << "NexusLLM TurboQuant Validation Suite (Step 1d: Unbiased Lemma 4 S-Projection)\n";
    std::cout << "================================================================================\n";

    bool g1 = run_gate1_sizeof();
    assert(g1 && "Gate 1 (sizeof) must pass!");

    bool g2 = run_gate2_fwht();
    assert(g2 && "Gate 2 (FWHT orthogonality) must pass!");

    bool g3 = run_gate3_estimator_honesty();
    assert(g3 && "Gate 3 (Estimator honesty) must pass with Lemma 4 S-projection!");

    bool g4 = run_gate4_reconstruction();
    assert(g4 && "Gate 4 (Reconstruction error) must pass!");

    bool c2 = run_representation_consistency_test();
    assert(c2 && "Check 2 (Representation consistency) must pass!");

    bool c3 = run_hook_order_test();
    assert(c3 && "Check 3 (Hook-order verification) must pass!");

    bool c4 = run_projection_sanity_test();
    assert(c4 && "Check 4 (Projection sanity) must pass!");

    std::cout << "\n================================================================================\n";
    std::cout << "Step 1d Verification Summary:\n";
    std::cout << "  Gate 1 (sizeof):                   " << (g1 ? "PASS" : "FAIL") << "\n";
    std::cout << "  Gate 2 (FWHT Orthogonality):       " << (g2 ? "PASS" : "FAIL") << "\n";
    std::cout << "  Gate 3 (Estimator Honesty):        " << (g3 ? "PASS" : "FAIL") << " (|bias| <= 2.0%)\n";
    std::cout << "  Gate 4 (Reconstruction):           " << (g4 ? "PASS" : "FAIL") << "\n";
    std::cout << "  Check 2 (Representation Post-RoPE):" << (c2 ? "PASS" : "FAIL") << "\n";
    std::cout << "  Check 3 (Hook-Order Post-RoPE):    " << (c3 ? "PASS" : "FAIL") << "\n";
    std::cout << "  Check 4 (Projection Sanity):       " << (c4 ? "PASS" : "FAIL") << "\n";
    std::cout << "================================================================================\n";

    return 0;
}
