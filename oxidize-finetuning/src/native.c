/* C11 front end for Oxidize's native dense next-token trainer. */
#define _POSIX_C_SOURCE 200809L
#include "oxidize/autotune.h"
#include "oxidize/cli_commands.h"
#include "oxidize/parallel.h"

#include <errno.h>
#include <omp.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;
extern void openblas_set_num_threads(int threads);
int oxidize_training_cli(int argc, char **argv);

static void help(void) {
    puts("oxidize-finetuning | native C | dense OXTR checkpoints\n"
         "  audit --dataset FILE.jsonl [--threads N] [--json]\n"
         "  train --tokens FILE --out FILE [--init FILE | --resume FILE]\n"
         "        [--eval-tokens FILE --best-out FILE] [--epochs N | --steps N]\n"
         "  waves --wave FILE [--wave FILE ...] --eval-tokens FILE --out-dir NEW_DIR\n"
         "        [--init FILE] [--epochs N | --steps N]  (default one epoch per wave)\n"
         "  Training options  --batch N --seq N --n-layer N --n-head N --n-embd N\n"
         "                    --vocab-size N --lr F --wd F --eval-every N --save-every N\n"
         "                    --threads N (defaults to physical cores or environment)\n"
         "  Use the same BPE vocabulary for all token files. Evaluation selects\n"
         "  the lowest-loss checkpoint, including the weights entering each wave.");
}

static int audit(int argc, char **argv) {
    OcCliContext ctx = {.ft_strategy = "audit"};
    long workers = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) ctx.output_format = OC_CLI_OUTPUT_JSON;
        else if (!strcmp(argv[i], "--dataset") && i + 1 < argc) ctx.dataset_path = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            char *end;
            workers = strtol(argv[++i], &end, 10);
            if (*end || workers < 1 || workers > OC_PARALLEL_MAX_THREADS) return 2;
        } else return 2;
    }
    if (!ctx.dataset_path || oc_parallel_set_threads((size_t)workers) != OC_OK) return 2;
    OcError e = oc_cli_run_finetune(&ctx);
    oc_parallel_shutdown();
    return e == OC_OK ? 0 : 1;
}

static int training_option(const char *key) {
    static const char *const options[] = {
        "--batch", "--seq", "--n-layer", "--n-head", "--n-embd", "--lr", "--wd",
        "--steps", "--epochs", "--save-every", "--eval-every", "--eval-tokens", "--vocab-size", "--threads"
    };
    for (size_t i = 0; i < sizeof(options) / sizeof(*options); i++)
        if (!strcmp(key, options[i])) return 1;
    return 0;
}

/* Each child owns its model, optimizer and BLAS threads. A failed wave stops
 * the run and leaves the prior winner and last atomic checkpoint intact. */
static int train(int argc, char **argv, int waves) {
    char *inputs[128], *dir = NULL, *init = NULL;
    char *common[64] = {argv[0], "train"};
    int n = 2, count = 0, have_eval = 0, have_limit = 0, have_data = 0, have_output = 0;
    long threads = 0;
    for (int i = 2; i < argc; i++) {
        char *key = argv[i];
        if (!waves && !strcmp(key, "--overfit")) continue;
        if (i + 1 == argc || !strncmp(argv[i + 1], "--", 2) || !argv[i + 1][0]) return 2;
        char *val = argv[++i];
        if (waves && !strcmp(key, "--wave")) {
            if (count == 128) return 2;
            inputs[count++] = val;
            continue;
        }
        for (int j = 2; j < i - 1; j++) if (!strcmp(argv[j], key)) return 2;
        if (waves && !strcmp(key, "--out-dir")) dir = val;
        else if (!strcmp(key, "--init")) init = val;
        else if (training_option(key)) {
            if (!strcmp(key, "--threads")) {
                char *end;
                threads = strtol(val, &end, 10);
                if (*end || threads < 1 || threads > OC_PARALLEL_MAX_THREADS) return 2;
            }
            if (!strcmp(key, "--eval-tokens")) have_eval = 1;
            if (!strcmp(key, "--epochs") || !strcmp(key, "--steps")) have_limit++;
            if (n + 2 >= 48) return 2;
            common[n++] = key;
            common[n++] = val;
        } else if (!waves && !strcmp(key, "--tokens")) have_data = 1;
        else if (!waves && !strcmp(key, "--out")) have_output = 1;
        else if (waves || (strcmp(key, "--resume") && strcmp(key, "--best-out"))) return 2;
    }
    if (have_limit > 1) return 2;
    if (!waves) {
        if (!have_data || !have_output) return 2;
        if (!threads && !getenv("OMP_NUM_THREADS") && !getenv("OPENBLAS_NUM_THREADS")) {
            OcCpuInfo cpu;
            if (oc_autotune_detect_cpu(&cpu) == OC_OK) {
                threads = cpu.physical_cores;
                if (threads > omp_get_num_procs()) threads = omp_get_num_procs();
            }
        }
        if (threads) {
            omp_set_num_threads((int)threads);
            openblas_set_num_threads((int)threads);
        }
        return oxidize_training_cli(argc, argv);
    }
    if (!count || !dir || !have_eval) return 2;
    if (!have_limit) { common[n++] = "--epochs"; common[n++] = "1"; }
    if (mkdir(dir, 0700)) { perror("create new wave directory"); return 1; }
    char winners[2][1024], latest[1024];
    for (int i = 0; i < count; i++) {
        char *best = winners[i % 2];
        if (snprintf(best, sizeof(winners[0]), "%s/wave-%03d-best.bin", dir, i + 1) >= (int)sizeof(winners[0]) ||
            snprintf(latest, sizeof(latest), "%s/wave-%03d-last.bin", dir, i + 1) >= (int)sizeof(latest)) return 2;
        int k = n;
        common[k++] = "--tokens"; common[k++] = inputs[i];
        common[k++] = "--out"; common[k++] = latest;
        common[k++] = "--best-out"; common[k++] = best;
        if (init) { common[k++] = "--init"; common[k++] = init; }
        common[k] = NULL;
        fprintf(stderr, "wave %d/%d\n", i + 1, count);
        pid_t pid;
        int err = posix_spawnp(&pid, argv[0], NULL, NULL, common, environ);
        if (err) { fprintf(stderr, "start wave: %s\n", strerror(err)); return 1; }
        int status;
        while (waitpid(pid, &status, 0) < 0)
            if (errno != EINTR) { perror("wait for wave"); return 1; }
        if (!WIFEXITED(status) || WEXITSTATUS(status)) return 1;
        init = best;
    }
    fprintf(stderr, "selected %s\n", init);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2 || !strcmp(argv[1], "--help") || !strcmp(argv[1], "help")) {
        help();
        return argc < 2 ? 2 : 0;
    }
    int rc = 2;
    if (!strcmp(argv[1], "audit")) rc = audit(argc, argv);
    else if (!strcmp(argv[1], "train")) rc = train(argc, argv, 0);
    else if (!strcmp(argv[1], "waves")) rc = train(argc, argv, 1);
    if (rc == 2) { fputs("Invalid arguments.\n", stderr); help(); }
    return rc;
}
