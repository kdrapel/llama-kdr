#pragma once

#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GGML_FITQ_HD __host__ __device__
#else
#define GGML_FITQ_HD
#endif

enum ggml_fitq_code {
    GGML_FITQ_CODE_FQ0P5  = 0,
    GGML_FITQ_CODE_FQ0P75 = 1,
    GGML_FITQ_CODE_FQ1    = 2,
    GGML_FITQ_CODE_FQ1P25 = 3,
    GGML_FITQ_CODE_FQ1P5  = 4,
    GGML_FITQ_CODE_FQ1P75 = 5,
    GGML_FITQ_CODE_FQ2    = 6,
    GGML_FITQ_CODE_FQ2P5  = 7,
    GGML_FITQ_CODE_FQ3    = 8,
    GGML_FITQ_CODE_FQ3P5  = 9,
    GGML_FITQ_CODE_FQ4    = 10,
    GGML_FITQ_CODE_FQ4P5  = 11,
    GGML_FITQ_CODE_FQ5    = 12,
    GGML_FITQ_CODE_FQ5P5  = 13,
    GGML_FITQ_CODE_FQ6    = 14,
    GGML_FITQ_CODE_COUNT  = 15,
};

struct ggml_fitq_code_info {
    int mode_id; // 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN
    int V;
    int L;
    int kS_c;
    int f_bits;
    int sc;
    int delta;
    int W;
    float centre;
};

static inline int ggml_fitq_code_from_name(const char * name) {
    if (strcmp(name, "fq0p5")  == 0) return GGML_FITQ_CODE_FQ0P5;
    if (strcmp(name, "fq0p75") == 0) return GGML_FITQ_CODE_FQ0P75;
    if (strcmp(name, "fq1")    == 0) return GGML_FITQ_CODE_FQ1;
    if (strcmp(name, "fq1p25") == 0) return GGML_FITQ_CODE_FQ1P25;
    if (strcmp(name, "fq1p5")  == 0) return GGML_FITQ_CODE_FQ1P5;
    if (strcmp(name, "fq1p75") == 0) return GGML_FITQ_CODE_FQ1P75;
    if (strcmp(name, "fq2")    == 0) return GGML_FITQ_CODE_FQ2;
    if (strcmp(name, "fq2p5")  == 0) return GGML_FITQ_CODE_FQ2P5;
    if (strcmp(name, "fq3")    == 0) return GGML_FITQ_CODE_FQ3;
    if (strcmp(name, "fq3p5")  == 0) return GGML_FITQ_CODE_FQ3P5;
    if (strcmp(name, "fq4")    == 0) return GGML_FITQ_CODE_FQ4;
    if (strcmp(name, "fq4p5")  == 0) return GGML_FITQ_CODE_FQ4P5;
    if (strcmp(name, "fq5")    == 0) return GGML_FITQ_CODE_FQ5;
    if (strcmp(name, "fq5p5")  == 0) return GGML_FITQ_CODE_FQ5P5;
    if (strcmp(name, "fq6")    == 0) return GGML_FITQ_CODE_FQ6;
    return -1;
}

GGML_FITQ_HD static inline struct ggml_fitq_code_info ggml_fitq_get_code_info(int code_id) {
    const struct ggml_fitq_code_info table[GGML_FITQ_CODE_COUNT] = {
        { 19, 16, 32,  8, 0, 1, 0,  4,   1.5f }, // fq0p5
        { 17, 16, 32, 12, 0, 1, 0,  6,   1.0f }, // fq0p75
        { 16,  8, 32,  8, 0, 1, 0,  8,   7.5f }, // fq1
        {  1,  8, 32, 10, 0, 1, 0, 10,  15.0f }, // fq1p25
        {  1,  8, 32, 12, 0, 1, 0, 12,  15.0f }, // fq1p5
        {  1,  4, 32,  7, 0, 1, 0, 14,  15.0f }, // fq1p75
        {  2,  4, 32,  8, 0, 1, 0, 16,  22.5f }, // fq2
        {  2,  4, 32, 10, 0, 1, 0, 20,  22.5f }, // fq2p5
        {  1,  4, 32,  8, 1, 1, 8, 24,  19.0f }, // fq3
        {  1,  4, 24,  6, 2, 1, 4, 28,  21.0f }, // fq3p5
        {  2,  4, 32,  8, 2, 1, 4, 32,  28.5f }, // fq4
        {  2,  4, 32, 10, 2, 1, 4, 36,  28.5f }, // fq4p5
        {  2,  4, 32,  8, 3, 4, 7, 40, 114.5f }, // fq5
        {  2,  4, 24,  6, 4, 3, 4, 44,  97.5f }, // fq5p5
        {  3,  4, 32,  8, 4, 3, 4, 48, 120.0f }, // fq6
    };
    return table[code_id];
}

GGML_FITQ_HD static inline int ggml_fitq_get_bit_msb(const uint32_t * w, int bit_pos) {
    return (int)((w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u);
}

// normative FITQ 2.0 decoder for a full 16x16 tile (256 weights, row-major)
GGML_FITQ_HD static inline void ggml_fitq_decode_tile_256(int code_id, const uint32_t * w, uint8_t out_q[256]) {
    const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };
    const struct ggml_fitq_code_info c = ggml_fitq_get_code_info(code_id);

    const int n_steps = 256 / c.V;
    const int wc = (n_steps * c.kS_c + 31) / 32;
    const int B  = n_steps * c.kS_c;

    uint32_t fw[64];
    for (int i = 0; i < 64; i++) {
        fw[i] = 0u;
    }

    if (c.f_bits > 0) {
        const uint32_t * pw = w + wc;
        if (c.f_bits == 1) {
            const int ng = n_steps / 8;
            for (int g = 0; g < ng; g++) {
                const uint32_t u = pw[g];
                for (int s = 0; s < 8; s++) {
                    fw[8 * g + s] = (u >> s) & 0x01010101u;
                }
            }
        } else if (c.f_bits == 2) {
            for (int g = 0; g < n_steps / 4; g++) {
                const uint32_t u = pw[g];
                for (int s = 0; s < 4; s++) {
                    fw[4 * g + s] = (u >> (2 * s)) & 0x03030303u;
                }
            }
        } else if (c.f_bits == 3) {
            const int ng = n_steps / 8;
            for (int g = 0; g < ng; g++) {
                const uint32_t u0 = pw[3 * g + 0];
                const uint32_t u1 = pw[3 * g + 1];
                const uint32_t u2 = pw[3 * g + 2];
                fw[8 * g + 0] = u0 & 0x07070707u;
                fw[8 * g + 1] = (u0 >> 3) & 0x07070707u;
                fw[8 * g + 2] = u1 & 0x07070707u;
                fw[8 * g + 3] = (u1 >> 3) & 0x07070707u;
                fw[8 * g + 4] = u2 & 0x07070707u;
                fw[8 * g + 5] = (u2 >> 3) & 0x07070707u;
                fw[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fw[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
        } else if (c.f_bits == 4) {
            for (int g = 0; g < n_steps / 2; g++) {
                const uint32_t u = pw[g];
                fw[2 * g + 0] = u & 0x0F0F0F0Fu;
                fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0Fu;
            }
        }
    }

    for (int t = 0; t < n_steps; t++) {
        const int end_bit = (t + 1) * c.kS_c;
        uint32_t st = 0u;
        for (int i = 0; i < c.L; i++) {
            int pos = (end_bit - c.L + i) % B;
            if (pos < 0) pos += B;
            st = (st << 1) | (uint32_t)ggml_fitq_get_bit_msb(w, pos);
        }
        const int ph = t & 3;
        const uint32_t A  = st * K0[ph];
        const uint32_t Bw = st * K1[ph];
        const int nq = c.V / 4;
        for (int q = 0; q < nq; q++) {
            uint32_t cw = 0u;
            if (c.mode_id == 1) {
                const uint32_t X = (q == 0) ? A : Bw;
                cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
            } else if (c.mode_id == 2) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
            } else if (c.mode_id == 3) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
            } else if (c.mode_id == 16) {
                cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
            } else if (c.mode_id == 17) {
                const uint32_t S = A - ((A >> 1) & 0x55555555u);
                cw = (S >> (2 * q)) & 0x03030303u;
            } else if (c.mode_id == 19) {
                cw = (A >> (2 * q)) & 0x03030303u;
            }
            for (int e = 0; e < 4; e++) {
                const int v = 4 * q + e;
                const uint32_t cv = (cw >> (8 * e)) & 0xFFu;
                const uint32_t fv = (c.f_bits > 0 && v < 4) ? ((fw[t] >> (8 * v)) & 0xFFu) : 0u;
                out_q[t * c.V + v] = (uint8_t)((uint32_t)c.sc * cv + (uint32_t)c.delta * fv);
            }
        }
    }
}
