#!/usr/bin/env python3
"""Programmatic verification of all quantitative claims in the Transformer KB.

Verifies exact parameter counts, matrix counts, percentages, weight/training/KV-Cache
memory footprints, Softmax temperature examples, and H100 Roofline numbers for
GPT-3 175B and LLaMA-3 8B using Python 3 stdlib only.
"""

from __future__ import annotations

import math
import sys

KIB = 1024
MIB = 1024**2
GIB = 1024**3
GB = 10**9
TB = 10**12


def assert_close(actual: float, expected: float, tol: float, label: str) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: expected {expected} (±{tol}), got {actual}")


def verify_gpt3_175b() -> None:
    V = 50_257
    T_max = 2_048
    L = 96
    d = 12_288
    H = 96
    d_head = 128
    d_ff = 49_152

    assert H * d_head == d
    assert d_ff == 4 * d

    # 3Blue1Brown 8-category breakdown
    w_e = V * d
    w_q = L * H * d_head * d
    w_k = L * H * d_head * d
    w_v = L * H * d_head * d  # value down
    w_o = L * H * d_head * d  # value up / output
    w_up = L * d * d_ff
    w_down = L * d_ff * d
    w_u = V * d

    assert w_e == 617_558_016
    assert w_q == 14_495_514_624
    assert w_k == 14_495_514_624
    assert w_v == 14_495_514_624
    assert w_o == 14_495_514_624
    assert w_up == 57_982_058_496
    assert w_down == 57_982_058_496
    assert w_u == 617_558_016

    attn_total = w_q + w_k + w_v + w_o
    mlp_total = w_up + w_down
    rule_12ld2 = 12 * L * d * d
    total_3b1b = w_e + attn_total + mlp_total + w_u

    assert attn_total == 57_982_058_496
    assert mlp_total == 115_964_116_992
    assert attn_total + mlp_total == rule_12ld2 == 173_946_175_488
    assert total_3b1b == 175_181_291_520

    # Percentages in 06-parameter-and-memory-ledger.md
    assert_close(w_e / total_3b1b * 100, 0.35, 0.01, "GPT-3 W_E %")
    assert_close(w_q / total_3b1b * 100, 8.27, 0.01, "GPT-3 W_Q %")
    assert_close(attn_total / total_3b1b * 100, 33.10, 0.01, "GPT-3 Attn %")
    assert_close(w_up / total_3b1b * 100, 33.10, 0.01, "GPT-3 W_up %")
    assert_close(mlp_total / total_3b1b * 100, 66.20, 0.01, "GPT-3 MLP %")
    assert_close((w_e + w_u) / total_3b1b * 100, 0.71, 0.01, "GPT-3 W_E+W_U %")

    # 3Blue1Brown matrix count: 27,938
    matrices_3b1b = 1 + (L * H) * 3 + L + L * 2 + 1
    assert matrices_3b1b == 27_938

    # Naive unfactorized W_VO per head check (03-self-attention-and-mha.md)
    naive_vo = L * H * d * d
    assert_close(naive_vo / 1e12, 1.39, 0.01, "Naive unfactorized W_VO (T)")

    # Auxiliary params: pos embedding, LayerNorm, linear biases
    w_pos = T_max * d
    w_ln = (2 * L + 1) * 2 * d
    w_bias = L * (3 * d + d + d_ff + d)
    aux_total = w_pos + w_ln + w_bias

    assert w_pos == 25_165_824
    assert w_ln == 4_743_168
    assert w_bias == 10_616_832
    assert aux_total == 40_525_824
    assert_close(aux_total / total_3b1b * 100, 0.023, 0.001, "GPT-3 aux %")

    untied_full = total_3b1b + aux_total
    tied_full = total_3b1b - w_u + aux_total
    assert untied_full == 175_221_817_344
    assert tied_full == 174_604_259_328

    # Weight memory (based on 175,181,291,520)
    assert_close(total_3b1b * 4 / GB, 700.73, 0.01, "GPT-3 FP32 GB")
    assert_close(total_3b1b * 4 / GIB, 652.60, 0.01, "GPT-3 FP32 GiB")
    assert_close(total_3b1b * 2 / GB, 350.36, 0.01, "GPT-3 BF16 GB")
    assert_close(total_3b1b * 2 / GIB, 326.30, 0.01, "GPT-3 BF16 GiB")
    assert_close(total_3b1b * 1 / GB, 175.18, 0.01, "GPT-3 FP8 GB")
    assert_close(total_3b1b * 1 / GIB, 163.15, 0.01, "GPT-3 FP8 GiB")
    assert_close(total_3b1b * 0.5 / GB, 87.59, 0.01, "GPT-3 INT4 GB")
    assert_close(total_3b1b * 0.5 / GIB, 81.58, 0.01, "GPT-3 INT4 GiB")

    # Mixed precision AdamW training memory (16 B/param)
    assert_close(total_3b1b * 16 / TB, 2.80, 0.01, "GPT-3 Train TB")
    assert_close(total_3b1b * 16 / GIB, 2610.4, 0.1, "GPT-3 Train GiB")

    # KV Cache (BF16/FP16 = 2 bytes)
    kv_per_tok = 2 * L * H * d_head * 2
    assert kv_per_tok == 4_718_592
    assert kv_per_tok / MIB == 4.5
    assert (kv_per_tok * 2_048) / GIB == 9.0
    assert (kv_per_tok * 8_192) / GIB == 36.0
    assert (kv_per_tok * 131_072) / GIB == 576.0
    assert (kv_per_tok * 64 * 2_048) / GIB == 576.0

    print(
        f"[OK] GPT-3 175B verified: 3B1B={total_3b1b:,} ({matrices_3b1b:,} matrices), "
        f"tied_full={tied_full:,}, KV={kv_per_tok / MIB:.2f} MiB/tok"
    )


def verify_llama3_8b() -> None:
    V = 128_256
    L = 32
    d = 4_096
    H_q = 32
    H_kv = 8
    d_head = 128
    d_ff = 14_336

    assert H_q * d_head == d
    assert d_ff == 3.5 * d

    w_e = V * d
    w_q = L * d * (H_q * d_head)
    w_k = L * d * (H_kv * d_head)
    w_v = L * d * (H_kv * d_head)
    w_o = L * (H_q * d_head) * d
    attn_total = w_q + w_k + w_v + w_o

    w_gate = L * d * d_ff
    w_up = L * d * d_ff
    w_down = L * d_ff * d
    mlp_total = w_gate + w_up + w_down

    w_norm = (2 * L + 1) * d
    w_lm_head = V * d
    total = w_e + attn_total + mlp_total + w_norm + w_lm_head

    assert w_e == 525_336_576
    assert w_q == 536_870_912
    assert w_k == 134_217_728
    assert w_v == 134_217_728
    assert w_o == 536_870_912
    assert attn_total == 1_342_177_280
    assert w_gate == w_up == w_down == 1_879_048_192
    assert mlp_total == 5_637_144_576
    assert w_norm == 266_240
    assert w_lm_head == 525_336_576
    assert total == 8_030_261_248

    # HuggingFace parameter tensor count: embed(1) + 32*(4 attn + 3 mlp + 2 norm) + final_norm(1) + lm_head(1)
    hf_tensor_count = 1 + L * (4 + 3 + 2) + 1 + 1
    assert hf_tensor_count == 291

    # Percentages
    assert_close(w_e / total * 100, 6.54, 0.01, "LLaMA-3 W_E %")
    assert_close(w_q / total * 100, 6.69, 0.01, "LLaMA-3 W_Q %")
    assert_close(w_k / total * 100, 1.67, 0.01, "LLaMA-3 W_K %")
    assert_close(attn_total / total * 100, 16.71, 0.01, "LLaMA-3 Attn %")
    assert_close(w_gate / total * 100, 23.40, 0.01, "LLaMA-3 W_gate %")
    assert_close(mlp_total / total * 100, 70.20, 0.01, "LLaMA-3 MLP %")
    assert_close(w_norm / total * 100, 0.0033, 0.0001, "LLaMA-3 Norm %")
    assert_close((w_e + w_lm_head) / total * 100, 13.08, 0.01, "LLaMA-3 Emb+Head %")

    # Weight memory
    assert_close(total * 4 / GB, 32.12, 0.01, "LLaMA-3 FP32 GB")
    assert_close(total * 4 / GIB, 29.91, 0.01, "LLaMA-3 FP32 GiB")
    assert_close(total * 2 / GB, 16.06, 0.01, "LLaMA-3 BF16 GB")
    assert_close(total * 2 / GIB, 14.96, 0.01, "LLaMA-3 BF16 GiB")
    assert_close(total * 1 / GB, 8.03, 0.01, "LLaMA-3 FP8 GB")
    assert_close(total * 1 / GIB, 7.48, 0.01, "LLaMA-3 FP8 GiB")
    assert_close(total * 0.5 / GB, 4.02, 0.01, "LLaMA-3 INT4 GB")
    assert_close(total * 0.5 / GIB, 3.74, 0.01, "LLaMA-3 INT4 GiB")

    # Mixed precision AdamW training memory (16 B/param)
    assert_close(total * 16 / GB, 128.48, 0.01, "LLaMA-3 Train GB")
    assert_close(total * 16 / GIB, 119.66, 0.01, "LLaMA-3 Train GiB")

    # KV Cache (BF16 = 2 bytes)
    kv_per_tok = 2 * L * H_kv * d_head * 2
    kv_mha_per_tok = 2 * L * H_q * d_head * 2
    assert kv_per_tok == 131_072
    assert kv_per_tok / KIB == 128.0
    assert kv_mha_per_tok / KIB == 512.0
    assert kv_mha_per_tok // kv_per_tok == 4
    assert (kv_per_tok * 2_048) / MIB == 256.0
    assert (kv_per_tok * 8_192) / GIB == 1.0
    assert (kv_per_tok * 131_072) / GIB == 16.0
    assert (kv_per_tok * 64 * 2_048) / GIB == 16.0

    # Training logits tensor memory example in 05-logits-softmax-and-decoding.md
    logits_bf16_gb = 4 * 8_192 * V * 2 / GB
    logits_fp32_gb = 4 * 8_192 * V * 4 / GB
    assert_close(logits_bf16_gb, 8.40, 0.01, "Training Logits BF16 GB")
    assert_close(logits_fp32_gb, 16.81, 0.01, "Training Logits FP32 GB")

    # H100 SXM BF16 Roofline & Decode latency numbers in 07-infra-bridge
    h100_tflops = 989.0
    h100_bw_tb_s = 3.35
    ridge_point = h100_tflops / h100_bw_tb_s
    assert_close(ridge_point, 295.22, 0.5, "H100 BF16 Ridge Point")

    weight_gb = total * 2 / GB
    kv_128k_gb = (kv_per_tok * 131_072) / GB
    assert_close(kv_128k_gb, 17.18, 0.01, "LLaMA-3 128K KV GB")

    bw_gb_s = h100_bw_tb_s * 1_000.0
    t_weights_ms = (weight_gb / bw_gb_s) * 1_000.0
    tps_weights = 1_000.0 / t_weights_ms
    assert_close(t_weights_ms, 4.79, 0.01, "LLaMA-3 B=1 weights-only latency ms")
    assert_close(tps_weights, 208.6, 0.2, "LLaMA-3 B=1 weights-only tok/s")

    total_128k_gb = weight_gb + kv_128k_gb
    assert_close(total_128k_gb, 33.24, 0.01, "LLaMA-3 weights + 128K KV GB")
    t_128k_ms = (total_128k_gb / bw_gb_s) * 1_000.0
    tps_128k = 1_000.0 / t_128k_ms
    assert_close(t_128k_ms, 9.92, 0.01, "LLaMA-3 B=1 128K latency ms")
    assert_close(tps_128k, 100.8, 0.2, "LLaMA-3 B=1 128K tok/s")

    print(
        f"[OK] LLaMA-3 8B verified: total={total:,} ({total / 1e9:.3f}B), "
        f"KV={kv_per_tok / KIB:.0f} KiB/tok, H100 ridge={ridge_point:.1f} FLOPs/B"
    )


def verify_softmax_temperature() -> None:
    logits = [4.0, 2.0, 1.0]

    def safe_softmax(zs: list[float], temp: float) -> list[float]:
        scaled = [z / temp for z in zs]
        m = max(scaled)
        exps = [math.exp(s - m) for s in scaled]
        denom = sum(exps)
        return [e / denom for e in exps]

    expected = {
        0.5: [0.9796, 0.0180, 0.0024],
        1.0: [0.8438, 0.1142, 0.0420],
        2.0: [0.6285, 0.2312, 0.1402],
    }

    for temp, exp_probs in expected.items():
        actual = safe_softmax(logits, temp)
        for idx, (a, e) in enumerate(zip(actual, exp_probs)):
            assert_close(a, e, 0.0001, f"Softmax T={temp} p[{idx}]")

    # Overflow thresholds mentioned in 05-logits-softmax-and-decoding.md
    assert math.exp(11.1) > 65_504.0  # FP16 max finite value
    assert math.exp(88.8) > 3.4028235e38  # FP32 max finite value

    print("[OK] Softmax & temperature worked examples verified (T=0.5, 1.0, 2.0)")


def main() -> int:
    verify_gpt3_175b()
    verify_llama3_8b()
    verify_softmax_temperature()
    print("ALL TRANSFORMER MATH VERIFICATIONS PASSED (0 errors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
