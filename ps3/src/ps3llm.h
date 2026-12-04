/* ps3llm - SmolLM2-135M inference engine for ppc64 (Cell/OtherOS Linux)
 * Weights: .mload Q8_0 per-row blocks (int8 + fp16 scales), fp32 activations.
 * All file formats are little-endian; helpers below byteswap on BE hosts. */
#ifndef PS3LLM_H
#define PS3LLM_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define Q8 1
#define F32 2
#define F16 3

typedef struct {
    uint32_t id;
    uint64_t off;      /* file offset */
    uint32_t rows, cols, type, stride;
    char name[48];
} Tensor;

typedef struct {
    int H, I, L, NH, NKV, HD, V, ctx;
    int n_tensors;
    Tensor *tensors;
    uint8_t *base;     /* mmap base */
    size_t size;
    float *kv_k, *kv_v;          /* [L][NKV][ctx][HD] */
    float *x, *q, *k, *v, *attn_out, *ffn_in, *gate, *up, *logits;
    float *scores;              /* [ctx] */
    float *res;                 /* residual stream [H] */
} Model;

static inline uint16_t rd_u16le(const uint8_t *p) {
    return (uint16_t)(p[0] | (p[1] << 8));
}
static inline uint32_t rd_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t rd_u64le(const uint8_t *p) {
    return (uint64_t)rd_u32le(p) | ((uint64_t)rd_u32le(p + 4) << 32);
}
static inline float rd_f32le(const uint8_t *p) {
    uint32_t u = rd_u32le(p);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* IEEE fp16 -> fp32 */
static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;
    uint32_t out;
    if (exp == 0) {
        if (man == 0) { out = sign; }
        else {
            exp = 1;
            while (!(man & 0x400)) { man <<= 1; exp--; }
            man &= 0x3FF;
            out = sign | ((exp + 112) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000 | (man << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f; memcpy(&f, &out, 4); return f;
}

int model_load(Model *m, const char *path);
int model_init(Model *m);
void model_forward(Model *m, int token, int pos);
int model_argmax(const float *v, int n);

#endif
