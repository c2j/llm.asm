/* Byte-level BPE tokenizer for tok.bin (see tools/export_tok.py) */
#ifndef PS3TOK_H
#define PS3TOK_H
#include "ps3llm.h"

typedef struct {
    uint8_t *blob;          /* all vocab token bytes concatenated */
    uint32_t *off;          /* per-token offset into blob */
    uint16_t *len;
    int n_vocab;
    /* open-addressing hash: token bytes -> id */
    int ht_size, ht_mask;
    int32_t *ht;            /* token id or -1 */
    /* merge rank: (idA,idB) -> packed(rank<<20 | idC); -1 empty */
    int mr_size, mr_mask;
    int64_t *mr;            /* key = (int64)a<<32|b -> val; use two arrays */
    int64_t *mr_key;
    int64_t *mr_val;
    /* specials for encode-time matching */
    uint8_t *sp_blob;
    uint32_t *sp_off;
    uint16_t *sp_len;
    int32_t *sp_id;
    int n_special;
    int byte_tok[256];
} Tokenizer;

int tok_load(Tokenizer *t, const char *path);
int tok_encode(Tokenizer *t, const char *text, size_t n,
               int32_t *out_ids, int max_ids);
int tok_decode(Tokenizer *t, int id, uint8_t *out, int max);
void tok_free(Tokenizer *t);

#endif
