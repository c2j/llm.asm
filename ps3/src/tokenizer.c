/* Byte-level BPE tokenizer — see tokenizer.h */
#include "tokenizer.h"

static uint32_t fnv(const uint8_t *p, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}

/* ---- vocab hash ---- */

static int vocab_lookup(Tokenizer *t, const uint8_t *p, int n) {
    uint32_t h = fnv(p, n) & t->ht_mask;
    while (t->ht[h] >= 0) {
        int id = t->ht[h];
        if (t->len[id] == n && !memcmp(t->blob + t->off[id], p, n))
            return id;
        h = (h + 1) & t->ht_mask;
    }
    return -1;
}

static void vocab_insert(Tokenizer *t, int id, const uint8_t *p, int n) {
    uint32_t h = fnv(p, n) & t->ht_mask;
    while (t->ht[h] >= 0) h = (h + 1) & t->ht_mask;
    t->ht[h] = id;
}

/* ---- merge hash: key=(a<<32)|b -> val=(rank<<32)|c ---- */
static int64_t merge_get(Tokenizer *t, int a, int b) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t h = (uint32_t)(key ^ (key >> 32)) & t->mr_mask;
    while (t->mr_key[h] != -1) {
        if (t->mr_key[h] == (int64_t)key) return t->mr_val[h];
        h = (h + 1) & t->mr_mask;
    }
    return -1;
}
static void merge_put(Tokenizer *t, int a, int b, int64_t val) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t h = (uint32_t)(key ^ (key >> 32)) & t->mr_mask;
    while (t->mr_key[h] != -1) h = (h + 1) & t->mr_mask;
    t->mr_key[h] = (int64_t)key;
    t->mr_val[h] = val;
}

int tok_load(Tokenizer *t, const char *path) {
    memset(t, 0, sizeof(*t));
    FILE *f = fopen(path, "rb");
    if (!f) { perror("tok open"); return -1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc(sz);
    if (fread(buf, 1, sz, f) != (size_t)sz) return -1;
    fclose(f);

    if (memcmp(buf, "TKM1", 4)) { fprintf(stderr, "bad tok magic\n"); return -1; }
    const uint8_t *p = buf + 4;
    t->n_vocab  = rd_u32le(p); p += 4;
    int n_merges = rd_u32le(p); p += 4;
    t->n_special = rd_u32le(p); p += 4;

    /* vocab */
    t->off = malloc(t->n_vocab * 4);
    t->len = malloc(t->n_vocab * 2);
    size_t blobcap = 1 << 21;
    t->blob = malloc(blobcap);
    size_t boff = 0;
    for (int i = 0; i < t->n_vocab; i++) {
        int n = rd_u16le(p); p += 2;
        t->off[i] = boff; t->len[i] = n;
        memcpy(t->blob + boff, p, n);
        boff += n; p += n;
    }
    /* merges */
    t->mr_size = 1; while (t->mr_size < n_merges * 2) t->mr_size <<= 1;
    t->mr_mask = t->mr_size - 1;
    t->mr_key = malloc(t->mr_size * 8);
    t->mr_val = malloc(t->mr_size * 8);
    memset(t->mr_key, 0xFF, t->mr_size * 8);
    /* first pass needs vocab hash built */
    t->ht_size = 1; while (t->ht_size < t->n_vocab * 2) t->ht_size <<= 1;
    t->ht_mask = t->ht_size - 1;
    t->ht = malloc(t->ht_size * 4);
    memset(t->ht, 0xFF, t->ht_size * 4);
    for (int i = 0; i < t->n_vocab; i++)
        vocab_insert(t, i, t->blob + t->off[i], t->len[i]);

    for (int r = 0; r < n_merges; r++) {
        int rank = rd_u32le(p); p += 4;
        int la = rd_u16le(p); p += 2;
        int lb = rd_u16le(p); p += 2;
        const uint8_t *ba = p; p += la;
        const uint8_t *bb = p; p += lb;
        int ia = vocab_lookup(t, ba, la);
        int ib = vocab_lookup(t, bb, lb);
        if (ia < 0 || ib < 0) continue;
        /* merged token bytes = ba+bb -> id c */
        uint8_t tmp[512];
        if (la + lb > 500) continue;
        memcpy(tmp, ba, la); memcpy(tmp + la, bb, lb);
        int ic = vocab_lookup(t, tmp, la + lb);
        if (ic < 0) continue;
        merge_put(t, ia, ib, ((int64_t)rank << 32) | (uint32_t)ic);
    }

    /* specials */
    t->sp_off = malloc(t->n_special * 4);
    t->sp_len = malloc(t->n_special * 2);
    t->sp_id = malloc(t->n_special * 4);
    t->sp_blob = malloc(1 << 16);
    size_t soff = 0;
    for (int i = 0; i < t->n_special; i++) {
        t->sp_id[i] = (int32_t)rd_u32le(p); p += 4;
        int n = rd_u16le(p); p += 2;
        t->sp_off[i] = soff; t->sp_len[i] = n;
        memcpy(t->sp_blob + soff, p, n);
        soff += n; p += n;
    }

    /* byte -> token id for all 256 single bytes */
    for (int b = 0; b < 256; b++) {
        uint8_t c = (uint8_t)b;
        t->byte_tok[b] = vocab_lookup(t, &c, 1);
    }
    free(buf);
    return 0;
}

/* ---- pretokenizer: approximate GPT2 byte-level regex ---- */
static int bclass(uint8_t b) {
    if (b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f')
        return 0; /* space */
    if ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')) return 1; /* letter */
    if (b >= '0' && b <= '9') return 2; /* digit */
    return 3; /* other */
}

/* BPE-merge one pretoken (raw bytes) -> ids appended to out */
static int bpe_pretok(Tokenizer *t, const uint8_t *s, int n,
                      int32_t *out, int max_ids) {
    /* symbols as ids */
    int *sym = malloc(n * sizeof(int));
    int ns = 0;
    for (int i = 0; i < n; i++) {
        int id = t->byte_tok[s[i]];
        if (id < 0) { free(sym); return -1; }
        sym[ns++] = id;
    }
    /* iterative merge: find min-rank adjacent pair */
    for (;;) {
        int best_pos = -1;
        int64_t best = -1;
        for (int i = 0; i + 1 < ns; i++) {
            int64_t v = merge_get(t, sym[i], sym[i + 1]);
            if (v >= 0) {
                int64_t rank = v >> 32;
                if (best < 0 || rank < best) { best = rank; best_pos = i; }
            }
        }
        if (best_pos < 0) break;
        int64_t v = merge_get(t, sym[best_pos], sym[best_pos + 1]);
        int c = (int)(v & 0xFFFFFFFF);
        memmove(sym + best_pos + 1, sym + best_pos + 2, (ns - best_pos - 2) * sizeof(int));
        sym[best_pos] = c;
        ns--;
    }
    if (ns > max_ids) ns = max_ids;
    memcpy(out, sym, ns * 4);
    free(sym);
    return ns;
}

/* returns special id if text+i begins with a special token, else -1 */
static int match_special(Tokenizer *t, const char *text, size_t n, size_t i) {
    for (int s = 0; s < t->n_special; s++) {
        int sl = t->sp_len[s];
        if (i + sl <= n && !memcmp(text + i, t->sp_blob + t->sp_off[s], sl))
            return t->sp_id[s];
    }
    return -1;
}

int tok_encode(Tokenizer *t, const char *text, size_t n,
               int32_t *out_ids, int max_ids) {
    int nout = 0;
    size_t i = 0;
    while (i < n && nout < max_ids) {
        int sid = match_special(t, text, n, i);
        if (sid >= 0) {
            /* advance past special */
            for (int s = 0; s < t->n_special; s++)
                if (t->sp_id[s] == sid && i + t->sp_len[s] <= n &&
                    !memcmp(text + i, t->sp_blob + t->sp_off[s], t->sp_len[s])) {
                    i += t->sp_len[s];
                    break;
                }
            out_ids[nout++] = sid;
            continue;
        }

        uint8_t b0 = (uint8_t)text[i];
        int cls = bclass(b0);
        if (cls == 0) {
            /* whitespace run; if followed by word, last space joins the word */
            size_t j = i;
            while (j < n && bclass((uint8_t)text[j]) == 0) j++;
            if (j < n && match_special(t, text, n, j) >= 0) {
                /* whitespace before a special token: emit spaces alone so the
                 * special is matched at top of loop */
                int r = bpe_pretok(t, (const uint8_t *)text + i, (int)(j - i),
                                   out_ids + nout, max_ids - nout);
                if (r > 0) nout += r;
                i = j;
            } else if (j < n && nout < max_ids) {
                /* emit spaces except last as own pretoken */
                if (j - i > 1) {
                    int r = bpe_pretok(t, (const uint8_t *)text + i, (int)(j - i - 1),
                                       out_ids + nout, max_ids - nout);
                    if (r > 0) nout += r;
                }
                /* word pretoken starts at last space */
                size_t ws = j - 1;
                int wcls = bclass((uint8_t)text[j]);
                size_t k = j;
                while (k < n && bclass((uint8_t)text[k]) == wcls) k++;
                int r = bpe_pretok(t, (const uint8_t *)text + ws, (int)(k - ws),
                                   out_ids + nout, max_ids - nout);
                if (r > 0) nout += r;
                i = k;
            } else {
                int r = bpe_pretok(t, (const uint8_t *)text + i, (int)(j - i),
                                   out_ids + nout, max_ids - nout);
                if (r > 0) nout += r;
                i = j;
            }
            continue;
        }
        /* non-space: run of same class */
        size_t j = i;
        while (j < n && bclass((uint8_t)text[j]) == cls) j++;
        int r = bpe_pretok(t, (const uint8_t *)text + i, (int)(j - i),
                           out_ids + nout, max_ids - nout);
        if (r > 0) nout += r;
        i = j;
    }
    return nout;
}

int tok_decode(Tokenizer *t, int id, uint8_t *out, int max) {
    if (id < 0 || id >= t->n_vocab) return 0;
    int n = t->len[id];
    if (n > max) n = max;
    memcpy(out, t->blob + t->off[id], n);
    return n;
}

void tok_free(Tokenizer *t) {
    free(t->blob); free(t->off); free(t->len); free(t->ht);
    free(t->mr_key); free(t->mr_val);
    free(t->sp_blob); free(t->sp_off); free(t->sp_len); free(t->sp_id);
}
