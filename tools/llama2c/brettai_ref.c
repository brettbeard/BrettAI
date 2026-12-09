/*
 * brettai_ref.c: a thin reference harness around Karpathy's llama2.c run.c.
 *
 * WHY THIS EXISTS
 *   run.exe prints a story, but to verify BrettAI "token for token" we need the token IDs,
 *   and to debug a mismatch we need the intermediate activations. This file #includes run.c
 *   unchanged except for the dump hooks added by dump.patch (all behind #ifdef BRETTAI_DUMP),
 *   and adds a few commands that print JSON instead of prose:
 *
 *     brettai_ref encode   <model> <tokenizer> <prompt>
 *         -> {"prompt": ..., "tokens": [...]}           run.c's encode(), with BOS, as generate() uses it
 *
 *     brettai_ref generate <model> <tokenizer> <prompt> <steps> <temperature> <topp> <seed> [dumpFile] [dumpMaxPos]
 *         -> {"tokens": [...], "text": "..."}            run.c's generate() loop, recorded instead of printed
 *
 *     brettai_ref rng <seed> <count>
 *         -> {"seed": ..., "u32": [...], "f32": [...]}   run.c's xorshift random_u32 / random_f32
 *
 * A prompt argument starting with '@' is read from that file instead (UTF-8, used as-is). This avoids Windows
 * converting non-ASCII command-line arguments to the ANSI code page.
 *
 * The generate loop below is a line-by-line copy of run.c's generate(), with printf replaced by
 * recording. Everything else (forward, encode, decode, sample) is run.c's own code.
 *
 * Build: see build.ps1 in this folder.
 */

#include <stdio.h>

/* ---- activation dump hook (called from inside forward() via dump.patch) ---- */
static FILE* g_dump_file = NULL;
static int g_dump_max_pos = 4;

/* Line format (shared with BrettAI's --dump-activations and compare_activations.py):
 *   name <TAB> layer <TAB> pos <TAB> count <TAB> v0 v1 v2 ...
 * %.9g prints a float with enough digits to round-trip exactly. */
static void brettai_dump(const char* name, int layer, int pos, float* values, int count) {
    if (g_dump_file == NULL || pos >= g_dump_max_pos) { return; }
    fprintf(g_dump_file, "%s\t%d\t%d\t%d\t", name, layer, pos, count);
    for (int i = 0; i < count; i++) {
        fprintf(g_dump_file, i == 0 ? "%.9g" : " %.9g", values[i]);
    }
    fprintf(g_dump_file, "\n");
}
#define BRETTAI_DUMP 1
#define BRETTAI_DUMP_HOOK(name, layer, pos, values, count) brettai_dump(name, layer, pos, values, count)

/* TESTING removes run.c's main() so we can provide our own. */
#define TESTING 1
#include "run.c"

/* ---- tiny JSON helpers ---- */
static void json_string(FILE* f, const char* s) {
    fputc('"', f);
    for (const unsigned char* c = (const unsigned char*)s; *c; c++) {
        if (*c == '"' || *c == '\\') { fputc('\\', f); fputc(*c, f); }
        else if (*c == '\n') { fputs("\\n", f); }
        else if (*c == '\r') { fputs("\\r", f); }
        else if (*c == '\t') { fputs("\\t", f); }
        else if (*c < 0x20) { fprintf(f, "\\u%04x", *c); }
        else { fputc(*c, f); } /* bytes >= 0x80 pass through: UTF-8 stays UTF-8 */
    }
    fputc('"', f);
}

static void json_int_array(FILE* f, const int* values, int count) {
    fputc('[', f);
    for (int i = 0; i < count; i++) { fprintf(f, i == 0 ? "%d" : ", %d", values[i]); }
    fputc(']', f);
}

/* Same filter as run.c's safe_printf(), but appending to a buffer. */
static void safe_append(char* out, size_t* out_len, const char* piece) {
    if (piece == NULL || piece[0] == '\0') { return; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) { return; }
    }
    size_t n = strlen(piece);
    memcpy(out + *out_len, piece, n);
    *out_len += n;
    out[*out_len] = '\0';
}

/* "@path" -> contents of the file; anything else -> the argument itself. */
static char* read_prompt_arg(char* arg) {
    if (arg[0] != '@') { return arg; }
    FILE* f = fopen(arg + 1, "rb");
    if (f == NULL) { fprintf(stderr, "cannot open prompt file %s\n", arg + 1); exit(EXIT_FAILURE); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* text = (char*)calloc((size_t)n + 1, 1);
    if (n > 0 && fread(text, (size_t)n, 1, f) != 1) { fprintf(stderr, "cannot read prompt file\n"); exit(EXIT_FAILURE); }
    fclose(f);
    return text;
}

static int cmd_encode(char* model, char* tokenizer_path, char* prompt) {
    Transformer transformer;
    build_transformer(&transformer, model);
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);

    int* tokens = (int*)malloc((strlen(prompt) + 3) * sizeof(int));
    int n = 0;
    encode(&tokenizer, prompt, 1, 0, tokens, &n); /* bos=1, eos=0: exactly what generate() does */

    printf("{\"prompt\": "); json_string(stdout, prompt);
    printf(", \"tokens\": "); json_int_array(stdout, tokens, n);
    printf("}\n");
    free(tokens);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}

static int cmd_generate(char* model, char* tokenizer_path, char* prompt, int steps,
                        float temperature, float topp, unsigned long long seed) {
    Transformer transformer;
    build_transformer(&transformer, model);
    /* same clamping as run.c main() */
    if (steps == 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len;
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);
    Sampler sampler;
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, seed);

    /* ---- copy of run.c generate(), recording instead of printing ---- */
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc((strlen(prompt) + 3) * sizeof(int));
    encode(&tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);

    int* all_tokens = (int*)malloc((steps + 1) * sizeof(int)); /* every token fed in, plus the last sampled */
    int n_all = 0;
    char* text = (char*)calloc((size_t)steps * 64 + 1, 1);
    size_t text_len = 0;

    int next;
    int token = prompt_tokens[0];
    int pos = 0;
    all_tokens[n_all++] = token;
    while (pos < steps) {
        float* logits = forward(&transformer, token, pos);
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            next = sample(&sampler, logits);
        }
        pos++;
        if (next == 1) { break; }
        char* piece = decode(&tokenizer, token, next);
        safe_append(text, &text_len, piece);
        all_tokens[n_all++] = next;
        token = next;
    }
    /* ---- end of copy ---- */

    printf("{\"model\": "); json_string(stdout, model);
    printf(", \"prompt\": "); json_string(stdout, prompt);
    printf(", \"steps\": %d, \"temperature\": %g, \"topp\": %g, \"seed\": %llu", steps, temperature, topp, seed);
    printf(", \"prompt_tokens\": "); json_int_array(stdout, prompt_tokens, num_prompt_tokens);
    printf(", \"tokens\": "); json_int_array(stdout, all_tokens, n_all);
    printf(", \"text\": "); json_string(stdout, text);
    printf("}\n");

    free(text); free(all_tokens); free(prompt_tokens);
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}

static int cmd_rng(unsigned long long seed, int count) {
    unsigned long long state = seed;
    printf("{\"seed\": %llu, \"u32\": [", seed);
    for (int i = 0; i < count; i++) { printf(i == 0 ? "%u" : ", %u", random_u32(&state)); }
    state = seed;
    printf("], \"f32\": [");
    for (int i = 0; i < count; i++) { printf(i == 0 ? "%.9g" : ", %.9g", random_f32(&state)); }
    printf("]}\n");
    return 0;
}

int main(int argc, char* argv[]) {
    if (argc >= 5 && strcmp(argv[1], "encode") == 0) {
        return cmd_encode(argv[2], argv[3], read_prompt_arg(argv[4]));
    }
    if (argc >= 9 && strcmp(argv[1], "generate") == 0) {
        if (argc >= 10) {
            g_dump_file = fopen(argv[9], "w");
            if (g_dump_file == NULL) { fprintf(stderr, "cannot open dump file %s\n", argv[9]); return 1; }
        }
        if (argc >= 11) { g_dump_max_pos = atoi(argv[10]); }
        int rc = cmd_generate(argv[2], argv[3], read_prompt_arg(argv[4]), atoi(argv[5]),
                              (float)atof(argv[6]), (float)atof(argv[7]), strtoull(argv[8], NULL, 10));
        if (g_dump_file != NULL) { fclose(g_dump_file); }
        return rc;
    }
    if (argc >= 4 && strcmp(argv[1], "rng") == 0) {
        return cmd_rng(strtoull(argv[2], NULL, 10), atoi(argv[3]));
    }
    fprintf(stderr,
        "usage:\n"
        "  brettai_ref encode   <model> <tokenizer> <prompt>\n"
        "  brettai_ref generate <model> <tokenizer> <prompt> <steps> <temperature> <topp> <seed> [dumpFile] [dumpMaxPos]\n"
        "  brettai_ref rng      <seed> <count>\n");
    return 1;
}
