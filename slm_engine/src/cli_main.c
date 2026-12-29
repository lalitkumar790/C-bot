#define _POSIX_C_SOURCE 199309L

#include "tlm_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void run_eval_file(TlmPackage *pkg, const char *path, int show_errors) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Failed to open eval file: %s\n", path);
        return;
    }

    char line[512];
    char pred[256];
    size_t gen_ids[32];
    size_t ok = 0, tot = 0, total_steps = 0;
    size_t shown = 0;

    double t0 = now_sec();
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        const char *inp = line;
        const char *expected = tab + 1;

        size_t steps = 0;
        size_t ng = tlm_generate_greedy(pkg, inp, gen_ids, 20, &steps);
        total_steps += steps;
        tlm_format_tokens(pkg, gen_ids, ng, pred, sizeof(pred));

        if (strcmp(pred, expected) == 0) {
            ok++;
        } else if (show_errors && shown < 8) {
            printf("  [MISS] \"%s\"\n         expected: %s\n         got     : %s\n", inp, expected, pred);
            shown++;
        }
        tot++;
    }
    double dt = now_sec() - t0;
    fclose(f);

    double ms_cmd = (tot > 0) ? (dt * 1000.0 / (double)tot) : 0.0;
    double tok_s = (dt > 0.0) ? ((double)total_steps / dt) : 0.0;
    printf("EVAL %-18s : %3zu/%-3zu (%5.1f%% exact-match) | %.3f ms/cmd | %.0f tok/s (host -O3)\n",
           path, ok, tot, tot ? (100.0 * (double)ok / (double)tot) : 0.0, ms_cmd, tok_s);
}

static void cli_stream_tok(const char *tok, int is_first, void *ctx) {
    const TlmPackage *pkg = (const TlmPackage *)ctx;
    if (pkg && pkg->is_subword) {
        fputs(tok, stdout);
        fflush(stdout);
        return;
    }
    int is_punct = (tok[0] != '\0' && tok[1] == '\0' &&
                    (tok[0] == '.' || tok[0] == ',' || tok[0] == '!' || tok[0] == '?'));
    if (!is_first && !is_punct) putchar(' ');
    fputs(tok, stdout);
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage:\n"
                "  %s <model.tlm> \"<command>\"                    Single command inference\n"
                "  %s <model.tlm> --story [\"<prompt>\"] [temp]    Sampled story generation\n"
                "  %s <model.tlm> --reply <mode> \"<text>\" [temp] Mode reply (flirty/cheeky/warm)\n"
                "  %s <model.tlm> --mood <tag> \"<text>\" [temp]   Mood-tagged subword reply/story\n"
                "  %s <model.tlm> --eval <file>                  Exact-match evaluation\n"
                "  %s <model.tlm> --repl                         Interactive mode\n",
                argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    const char *model_path = argv[1];
    TlmPackage pkg;
    if (tlm_load_file(&pkg, model_path, 1, 1, 0, 16 * 1024) != 0) {
        fprintf(stderr, "Error: failed to load .tlm model: %s\n", model_path);
        return 1;
    }

    TlmBudget b = tlm_calc_budget(&pkg.model.cfg);
    printf("Loaded %s | %s | tok=%s | file=%.2f KB | runtime SRAM=%.1f KB (KV=%.1f KB, tile=16 KB)\n",
           model_path,
           ternary_format_name(pkg.model.cfg.weight_fmt),
           pkg.is_subword ? "subword(0-UNK)" : "word",
           pkg.file_size_bytes / 1024.0,
           b.total_sram_bytes / 1024.0,
           b.kv_bytes_active / 1024.0);

    if (argc >= 5 && strcmp(argv[2], "--reply") == 0) {
        char full_prompt[256];
        snprintf(full_prompt, sizeof(full_prompt), "mode=%s %s", argv[3], argv[4]);
        float temp = (argc >= 6) ? (float)atof(argv[5]) : 0.75f;
        uint32_t rng = (uint32_t)time(NULL) ^ 0x51A7F00DU;
        size_t steps = 0;
        printf("[%s] ", argv[3]);
        double t0 = now_sec();
        size_t ng = tlm_generate_reply_sampled(&pkg, full_prompt, temp, 5, &rng, NULL, 28, &steps, cli_stream_tok, &pkg);
        double ms = (now_sec() - t0) * 1000.0;
        printf("\n  [%zu tokens in %.2f ms | %.0f tok/s (host -O3)]\n",
               ng, ms, ms > 0.0 ? (steps * 1000.0 / ms) : 0.0);
    } else if (argc >= 5 && strcmp(argv[2], "--mood") == 0) {
        char full_prompt[256];
        snprintf(full_prompt, sizeof(full_prompt), "<%s> %s", argv[3], argv[4]);
        float temp = (argc >= 6) ? (float)atof(argv[5]) : 0.75f;
        uint32_t rng = (uint32_t)time(NULL) ^ 0x51A7F00DU;
        size_t steps = 0;
        printf("[%s] ", argv[3]);
        double t0 = now_sec();
        size_t ng = tlm_generate_reply_sampled(&pkg, full_prompt, temp, 24, &rng, NULL, pkg.model.cfg.max_seq_len, &steps, cli_stream_tok, &pkg);
        double ms = (now_sec() - t0) * 1000.0;
        printf("\n  [%zu tokens in %.2f ms | %.0f tok/s (host -O3)]\n",
               ng, ms, ms > 0.0 ? (steps * 1000.0 / ms) : 0.0);
    } else if (argc >= 3 && strcmp(argv[2], "--story") == 0) {
        const char *prompt = (argc >= 4) ? argv[3] : "";
        float temp = (argc >= 5) ? (float)atof(argv[4]) : 0.8f;
        uint32_t rng = (uint32_t)time(NULL) ^ 0xA5A51234U;
        size_t steps = 0;
        if (prompt[0] != '\0') fputs(prompt, stdout);
        double t0 = now_sec();
        size_t ng = tlm_generate_sampled(&pkg, prompt, temp, pkg.is_subword ? 24 : 16, &rng, NULL, pkg.model.cfg.max_seq_len, &steps, cli_stream_tok, &pkg);
        double ms = (now_sec() - t0) * 1000.0;
        printf("\n  [%zu tokens in %.2f ms | %.0f tok/s (host -O3)]\n",
               ng, ms, ms > 0.0 ? (steps * 1000.0 / ms) : 0.0);
    } else if (argc >= 4 && strcmp(argv[2], "--eval") == 0) {
        int show_err = (argc >= 5 && strcmp(argv[4], "--show-errors") == 0);
        run_eval_file(&pkg, argv[3], show_err);
    } else if (argc >= 3 && strcmp(argv[2], "--repl") == 0) {
        char line[256];
        char out[256];
        size_t ids[32];
        printf("Type a command (Ctrl+D to quit):\n");
        while (printf("> ") >= 0 && fflush(stdout) == 0 && fgets(line, sizeof(line), stdin)) {
            size_t len = strlen(line);
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
            if (len == 0) continue;
            size_t steps = 0;
            double t0 = now_sec();
            size_t ng = tlm_generate_greedy(&pkg, line, ids, 20, &steps);
            double ms = (now_sec() - t0) * 1000.0;
            tlm_format_tokens(&pkg, ids, ng, out, sizeof(out));
            printf("  %s   (%.3f ms, %zu steps)\n", out, ms, steps);
        }
    } else if (argc >= 3) {
        char out[256];
        size_t ids[32];
        size_t steps = 0;
        double t0 = now_sec();
        size_t ng = tlm_generate_greedy(&pkg, argv[2], ids, 20, &steps);
        double ms = (now_sec() - t0) * 1000.0;
        tlm_format_tokens(&pkg, ids, ng, out, sizeof(out));
        printf("Prompt : %s\nAction : %s\nStats  : %.3f ms, %zu forward steps\n",
               argv[2], out, ms, steps);
    } else {
        printf("Hint: pass a prompt, `--story`, `--eval data/test_gen.txt`, or `--repl`.\n");
    }

    tlm_package_free(&pkg);
    return 0;
}
