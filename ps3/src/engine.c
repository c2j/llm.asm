/* engine.c - model loading & forward pass */
#include "ps3llm.h"

static float **norm_w;   /* [2L+1] cached fp32 norm vectors */

/* Q8_0 matvec: y[o] = sum_i dequant(w[o][i]) * x[i]
 * Row layout: [K int8][K/32 fp16 scales][pad to stride] */
static void matvec_q8(const Model *m, const Tensor *t, const float *x, float *y) {
    int K = (int)t->cols;
    int nb = K / 32;
    const uint8_t *base = m->base + t->off;
    for (int o = 0; o < (int)t->rows; o++) {
        const uint8_t *row = base + (size_t)o * t->stride;
        const int8_t *q = (const int8_t *)row;
        const uint8_t *sp = row + K;
        float acc = 0.f;
        for (int b = 0; b < nb; b++) {
            float s = fp16_to_f32(rd_u16le(sp + b * 2));
            const int8_t *qb = q + b * 32;
            const float *xb = x + b * 32;
            float d = 0.f;
            for (int j = 0; j < 32; j++)
                d += (float)qb[j] * xb[j];
            acc += s * d;
        }
        y[o] = acc;
    }
}

/* embedding lookup: dequantize Q8 row -> fp32[K] */
static void embed_row(const Model *m, const Tensor *t, int id, float *out) {
    int K = (int)t->cols;
    int nb = K / 32;
    const uint8_t *row = m->base + t->off + (size_t)id * t->stride;
    const int8_t *q = (const int8_t *)row;
    const uint8_t *sp = row + K;
    for (int b = 0; b < nb; b++) {
        float s = fp16_to_f32(rd_u16le(sp + b * 2));
        for (int j = 0; j < 32; j++)
            out[b * 32 + j] = (float)q[b * 32 + j] * s;
    }
}

/* F32 tensor -> fp32 array (LE -> host) */
static float *tensor_f32(const Model *m, const Tensor *t) {
    size_t n = (size_t)t->rows * t->cols;
    float *out = malloc(n * 4);
    const uint8_t *p = m->base + t->off;
    uint32_t *o32 = (uint32_t *)out;
    for (size_t i = 0; i < n; i++) o32[i] = rd_u32le(p + i * 4);
    return out;
}

static void rmsnorm(const float *x, const float *w, float *out, int n, float eps) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

/* Llama non-interleaved RoPE: pairs (i, i+half), half = HD/2.
 * cos/sin tables precomputed for all ctx positions x HD/2 freqs. */
static float *rope_cos_t, *rope_sin_t;  /* [ctx * HD/2] */
static void rope_init(int ctx, int half, float theta) {
    rope_cos_t = malloc((size_t)ctx * half * 4);
    rope_sin_t = malloc((size_t)ctx * half * 4);
    for (int p = 0; p < ctx; p++)
        for (int i = 0; i < half; i++) {
            float f = (float)p * powf(theta, -2.f * i / (2.f * half));
            rope_cos_t[p * half + i] = cosf(f);
            rope_sin_t[p * half + i] = sinf(f);
        }
}
static void rope(float *v, int pos, int half) {
    const float *ct = rope_cos_t + (size_t)pos * half;
    const float *st = rope_sin_t + (size_t)pos * half;
    for (int i = 0; i < half; i++) {
        float x1 = v[i], x2 = v[i + half];
        v[i]        = x1 * ct[i] - x2 * st[i];
        v[i + half] = x2 * ct[i] + x1 * st[i];
    }
}

static const Tensor *T(const Model *m, int idx) { return &m->tensors[idx]; }

int model_load(Model *m, const char *path) {
    memset(m, 0, sizeof(*m));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return -1; }
    struct stat st;
    if (fstat(fd, &st)) return -1;
    m->size = st.st_size;
    m->base = mmap(NULL, m->size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m->base == MAP_FAILED) { perror("mmap"); return -1; }
    close(fd);
    const uint8_t *h = m->base;
    if (memcmp(h, "PS3M", 4)) { fprintf(stderr, "bad magic\n"); return -1; }
    m->H = rd_u32le(h + 8);    m->I = rd_u32le(h + 12);
    m->L = rd_u32le(h + 16);   m->NH = rd_u32le(h + 20);
    m->NKV = rd_u32le(h + 24); m->HD = rd_u32le(h + 28);
    m->V = rd_u32le(h + 32);   m->ctx = rd_u32le(h + 36);
    m->n_tensors = rd_u32le(h + 40);
    m->tensors = calloc(m->n_tensors, sizeof(Tensor));
    const uint8_t *dir = h + 256;
    for (int i = 0; i < m->n_tensors; i++) {
        const uint8_t *e = dir + i * 80;
        Tensor *t = &m->tensors[i];
        t->id = rd_u32le(e);
        t->off = rd_u64le(e + 4);
        t->rows = rd_u32le(e + 12);
        t->cols = rd_u32le(e + 16);
        t->type = rd_u32le(e + 20);
        t->stride = rd_u32le(e + 24);
        memcpy(t->name, e + 32, 47);
    }
    size_t kv_elems = (size_t)m->L * m->NKV * m->ctx * m->HD;
    m->kv_k = calloc(kv_elems, 4);
    m->kv_v = calloc(kv_elems, 4);
    if (!m->kv_k || !m->kv_v) { fprintf(stderr, "kv alloc fail\n"); return -1; }
    m->x = malloc(m->H * 4);
    m->q = malloc(m->NH * m->HD * 4);
    m->k = malloc(m->NKV * m->HD * 4);
    m->v = malloc(m->NKV * m->HD * 4);
    m->attn_out = malloc(m->NH * m->HD * 4);
    m->ffn_in = malloc(m->H * 4);
    m->gate = malloc(m->I * 4);
    m->up = malloc(m->I * 4);
    m->logits = malloc(m->V * 4);
    m->scores = malloc(m->ctx * 4);
    m->res = malloc(m->H * 4);
    if (!m->x || !m->q || !m->k || !m->v || !m->attn_out ||
        !m->ffn_in || !m->gate || !m->up || !m->logits || !m->scores || !m->res) {
        fprintf(stderr, "buf alloc fail\n"); return -1;
    }
    return 0;
}

int model_init(Model *m) {
    norm_w = calloc(m->L * 2 + 1, sizeof(float *));
    for (int l = 0; l < m->L; l++) {
        norm_w[l * 2]     = tensor_f32(m, T(m, 1 + l * 9 + 0));
        norm_w[l * 2 + 1] = tensor_f32(m, T(m, 1 + l * 9 + 5));
    }
    norm_w[m->L * 2] = tensor_f32(m, T(m, 1 + m->L * 9));
    rope_init(m->ctx, m->HD / 2, 100000.f);
    return 0;
}

void model_forward(Model *m, int token, int pos) {
    const Tensor *emb = T(m, 0);
    embed_row(m, emb, token, m->x);

    float *res = m->res;
    memcpy(res, m->x, m->H * 4);

    const int gqa = m->NH / m->NKV;
    const float qscale = 1.f / sqrtf((float)m->HD);
    const size_t kv_layer = (size_t)m->NKV * m->ctx * m->HD;

    for (int l = 0; l < m->L; l++) {
        const Tensor *tq  = T(m, 1 + l * 9 + 1);
        const Tensor *tk  = T(m, 1 + l * 9 + 2);
        const Tensor *tv  = T(m, 1 + l * 9 + 3);
        const Tensor *to  = T(m, 1 + l * 9 + 4);
        const Tensor *tg  = T(m, 1 + l * 9 + 6);
        const Tensor *tu  = T(m, 1 + l * 9 + 7);
        const Tensor *td  = T(m, 1 + l * 9 + 8);

        rmsnorm(res, norm_w[l * 2], m->x, m->H, 1e-5f);
        matvec_q8(m, tq, m->x, m->q);
        matvec_q8(m, tk, m->x, m->k);
        matvec_q8(m, tv, m->x, m->v);

        for (int h = 0; h < m->NH; h++)
            rope(m->q + h * m->HD, pos, m->HD / 2);
        for (int h = 0; h < m->NKV; h++)
            rope(m->k + h * m->HD, pos, m->HD / 2);

        float *kbase = m->kv_k + (size_t)l * kv_layer;
        float *vbase = m->kv_v + (size_t)l * kv_layer;
        for (int h = 0; h < m->NKV; h++) {
            memcpy(kbase + ((size_t)h * m->ctx + pos) * m->HD,
                   m->k + h * m->HD, m->HD * 4);
            memcpy(vbase + ((size_t)h * m->ctx + pos) * m->HD,
                   m->v + h * m->HD, m->HD * 4);
        }

        for (int h = 0; h < m->NH; h++) {
            int kh = h / gqa;
            const float *qh = m->q + h * m->HD;
            const float *kc = kbase + ((size_t)kh * m->ctx) * m->HD;
            const float *vc = vbase + ((size_t)kh * m->ctx) * m->HD;
            float *sc = m->scores;
            float mx = -1e30f;
            for (int j = 0; j <= pos; j++) {
                const float *kj = kc + (size_t)j * m->HD;
                float d = 0.f;
                for (int di = 0; di < m->HD; di++) d += qh[di] * kj[di];
                sc[j] = d * qscale;
                if (sc[j] > mx) mx = sc[j];
            }
            float sum = 0.f;
            for (int j = 0; j <= pos; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
            float inv = 1.f / sum;
            float *out = m->attn_out + h * m->HD;
            memset(out, 0, m->HD * 4);
            for (int j = 0; j <= pos; j++) {
                float p = sc[j] * inv;
                const float *vj = vc + (size_t)j * m->HD;
                for (int di = 0; di < m->HD; di++) out[di] += p * vj[di];
            }
        }

        matvec_q8(m, to, m->attn_out, m->ffn_in);
        for (int i = 0; i < m->H; i++) res[i] += m->ffn_in[i];

        rmsnorm(res, norm_w[l * 2 + 1], m->x, m->H, 1e-5f);
        matvec_q8(m, tg, m->x, m->gate);
        matvec_q8(m, tu, m->x, m->up);
        for (int i = 0; i < m->I; i++) {
            float g = m->gate[i];
            m->gate[i] = g / (1.f + expf(-g)) * m->up[i];
        }
        matvec_q8(m, td, m->gate, m->ffn_in);
        for (int i = 0; i < m->H; i++) res[i] += m->ffn_in[i];
    }

    rmsnorm(res, norm_w[m->L * 2], m->x, m->H, 1e-5f);
    matvec_q8(m, emb, m->x, m->logits);
}

int model_argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}
