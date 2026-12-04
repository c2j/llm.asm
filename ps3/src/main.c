/* ps3llm - interactive REPL for PS3 (ppc64, ArchPower Linux) */
#include "ps3llm.h"
#include "tokenizer.h"
#include <time.h>

static const char *CHAT_PREFIX =
    "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, "
    "trained by Hugging Face<|im_end|>\n"
    "<|im_start|>user\n";
static const char *CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n";

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void print_tokens(Tokenizer *tok, int id) {
    uint8_t buf[64];
    int n = tok_decode(tok, id, buf, sizeof(buf));
    fwrite(buf, 1, n, stdout);
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *mload = argc > 1 ? argv[1] : "smollm2-135m.mload";
    const char *tokf  = argc > 2 ? argv[2] : "smollm2-135m.tok";
    int max_gen = argc > 3 ? atoi(argv[3]) : 128;

    Model m;
    if (model_load(&m, mload)) return 1;
    printf("[ps3llm] model: H=%d L=%d NH=%d NKV=%d HD=%d V=%d ctx=%d\n",
           m.H, m.L, m.NH, m.NKV, m.HD, m.V, m.ctx);
    model_init(&m);

    Tokenizer tok;
    if (tok_load(&tok, tokf)) return 1;
    printf("[ps3llm] vocab=%d merges loaded, %d specials\n",
           tok.n_vocab, tok.n_special);

    int32_t *ids = malloc((m.ctx + 16) * 4);
    char *line = malloc(1 << 16);

    /* banner */
    printf("\n=== ps3llm: SmolLM2-135M on PS3 (ppc64) ===\n");
    printf("commands: /bench /clear /quit | type + Enter to chat\n\n");

    while (1) {
        printf("you> ");
        fflush(stdout);
        if (!fgets(line, 1 << 16, stdin)) break;
        size_t ln = strlen(line);
        while (ln && (line[ln-1] == '\n' || line[ln-1] == '\r')) line[--ln] = 0;
        if (!ln) continue;
        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
        if (!strcmp(line, "/clear")) { printf("(cleared)\n"); continue; }

        /* build prompt: prefix + user + suffix */
        char *prompt = malloc(ln + strlen(CHAT_PREFIX) + strlen(CHAT_SUFFIX) + 1);
        strcpy(prompt, CHAT_PREFIX);
        strcat(prompt, line);
        strcat(prompt, CHAT_SUFFIX);

        int n_prompt = tok_encode(&tok, prompt, strlen(prompt), ids, m.ctx - 8);
        free(prompt);
        if (n_prompt <= 0) { printf("(tokenize failed)\n"); continue; }
        if (n_prompt + max_gen > m.ctx) {
            printf("(prompt too long: %d > ctx)\n", n_prompt); continue;
        }

        /* prefill */
        double t0 = now_sec();
        for (int i = 0; i < n_prompt; i++)
            model_forward(&m, ids[i], i);
        double t1 = now_sec();
        printf("[prefill %d tok in %.2fs]\n", n_prompt, t1 - t0);

        /* decode */
        int pos = n_prompt;
        int next = model_argmax(m.logits, m.V);
        double td0 = now_sec();
        int gen = 0;
        while (gen < max_gen && pos < m.ctx) {
            if (next == 2 || next == 0) break;   /* <|im_end|> or <unk> */
            ids[pos++] = next;
            print_tokens(&tok, next);
            gen++;
            if (gen >= max_gen || pos >= m.ctx) break;
            model_forward(&m, next, pos - 1);
            next = model_argmax(m.logits, m.V);
        }
        double td1 = now_sec();
        printf("\n[decode %d tok in %.2fs = %.2f tok/s]\n",
               gen, td1 - td0, gen / (td1 - td0 + 1e-9));
        printf("smol> ");
    }
    return 0;
}
