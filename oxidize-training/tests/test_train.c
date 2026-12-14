/* Exercise the public trainer CLI on a tiny, deterministic next-token problem. */
#define _XOPEN_SOURCE 700
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "test_train:%d: %s failed\n", __LINE__, #expr); exit(1); \
} } while (0)

static void tokens(const char *path, uint32_t n, int offset) {
    FILE *f = fopen(path, "wb");
    CHECK(f && fwrite(&n, sizeof(n), 1, f) == 1);
    for (uint32_t i = 0; i < n; i++) {
        uint16_t token = (uint16_t)('a' + (i + offset) % 5);
        CHECK(fwrite(&token, sizeof(token), 1, f) == 1);
    }
    CHECK(fclose(f) == 0);
}

static void run(int line, int expected, char *const argv[]) {
    pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        if (!freopen("train.log", "w", stderr)) _exit(126);
        execv(argv[0], argv);
        _exit(127);
    }
    int status;
    CHECK(waitpid(pid, &status, 0) == pid);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != expected) {
        fprintf(stderr, "test_train:%d: expected exit %d, wait status %d\n", line, expected, status);
        FILE *log = fopen("train.log", "r");
        if (log) {
            int c;
            while ((c = fgetc(log)) != EOF) fputc(c, stderr);
            fclose(log);
        }
        exit(1);
    }
}

static void compare_checkpoints(const char *reference, const char *other) {
    FILE *a = fopen(reference, "rb"), *b = fopen(other, "rb");
    CHECK(a && b);
    int c;
    size_t bytes = 0;
    while ((c = fgetc(a)) != EOF) {
        CHECK(c == fgetc(b));
        bytes++;
    }
    CHECK(bytes > 72 && fgetc(b) == EOF && !ferror(a) && !ferror(b));
    fclose(a);
    fclose(b);
}

static void check_log(int expect_eval) {
    FILE *f = fopen("train.log", "r");
    CHECK(f);
    char line[512];
    int evals = 0, summary = 0;
    while (fgets(line, sizeof(line), f)) {
        int step, targets;
        double loss;
        if (sscanf(line, "eval step=%d targets=%d loss=%lf", &step, &targets, &loss) == 3) {
            CHECK(step == 3 * evals && targets == 18 && isfinite(loss) && loss > 0);
            evals++;
        }
        if (sscanf(line, "trained steps=%d targets=%d", &step, &targets) == 2) {
            CHECK(step == 6 && targets == 68);
            summary++;
        }
    }
    CHECK(!ferror(f) && summary == 1 && evals == (expect_eval ? 3 : 0));
    fclose(f);
}

#define TRAIN(status, ...) run(__LINE__, status, (char *[]){trainer, "train", __VA_ARGS__, NULL})
#define SHAPE "--batch", "2", "--seq", "8", "--n-head", "2", "--n-embd", "16", "--n-layer", "1"

int main(int argc, char **argv) {
    CHECK(argc == 2 || (argc == 3 && !strcmp(argv[2], "--native")));
    char *trainer = realpath(argv[1], NULL);
    char dir[] = "/tmp/oxidize-train-XXXXXX";
    CHECK(trainer && mkdtemp(dir) && chdir(dir) == 0);
    tokens("train", 35, 0);
    tokens("same", 35, 0);
    tokens("changed", 35, 1);
    tokens("eval", 19, 2);
    TRAIN(0, "--tokens", "train", "--out", "full", SHAPE, "--steps", "6");
    TRAIN(0, "--tokens", "train", "--out", "checked", SHAPE, "--steps", "6",
          "--eval-tokens", "eval", "--eval-every", "3");
    check_log(1);
    compare_checkpoints("full", "checked");
    /* 34 targets per epoch, so each third batch has only two valid targets. */
    TRAIN(0, "--tokens", "train", "--out", "epochs", SHAPE, "--epochs", "2");
    check_log(0);
    compare_checkpoints("full", "epochs");
    TRAIN(0, "--tokens", "train", "--out", "split", SHAPE, "--steps", "2");
    TRAIN(0, "--tokens", "train", "--out", "resumed", "--resume", "split", "--steps", "6");
    compare_checkpoints("full", "resumed");

    TRAIN(1, "--tokens", "train", "--out", "./train", SHAPE, "--steps", "1");
    TRAIN(1, "--tokens", "train", "--out", "./eval", SHAPE, "--steps", "1", "--eval-tokens", "eval");
    TRAIN(1, "--tokens", "train", "--out", "bad", SHAPE, "--steps", "1", "--eval-tokens", "eval",
          "--best-out", "./bad");
    TRAIN(1, "--tokens", "train", "--out", "bad", SHAPE, "--steps", "1", "--vocab-size", "97");
    TRAIN(0, "--tokens", "train", "--out", "continued", "--init", "full", "--epochs", "1");
    CHECK(unlink("continued") == 0);
    if (argc == 3) {
        char *waves[] = {trainer, "waves", "--wave", "train", "--wave", "changed", "--eval-tokens", "eval",
                         "--out-dir", "run", SHAPE, "--epochs", "2", "--eval-every", "3", NULL};
        run(__LINE__, 0, waves);
        compare_checkpoints("full", "run/wave-001-last.bin");
        TRAIN(0, "--tokens", "changed", "--out", "manual", "--init", "run/wave-001-best.bin", "--epochs", "2");
        compare_checkpoints("manual", "run/wave-002-last.bin");
        CHECK(unlink("manual") == 0);
        run(__LINE__, 1, waves); /* no overwriting a previous run */
        CHECK(unlink("run/wave-001-last.bin") == 0 && unlink("run/wave-001-best.bin") == 0);
        CHECK(unlink("run/wave-002-last.bin") == 0 && unlink("run/wave-002-best.bin") == 0);
        CHECK(rmdir("run") == 0);
    }
    TRAIN(1, "--tokens", "changed", "--out", "bad", "--resume", "split", "--steps", "6");
    TRAIN(1, "--tokens", "train", "--out", "bad", SHAPE, "--steps", "1", "--eval-tokens", "same");
    CHECK(truncate("split", 64) == 0);
    TRAIN(1, "--tokens", "train", "--out", "bad", "--resume", "split", "--steps", "6");
    TRAIN(1, "--tokens", "train", "--out", "bad", "--steps", "1", "--n-head", "0");
    TRAIN(1, "--tokens", "train", "--out", "bad", "--steps", "1", "--seq", "1025");
    TRAIN(1, "--tokens", "train", "--out", "bad", SHAPE, "--steps", "0");
    CHECK(access("bad", F_OK) != 0);

    const char *files[] = {"train", "same", "changed", "eval", "full", "checked", "epochs",
                           "split", "resumed", "train.log"};
    for (size_t i = 0; i < sizeof(files) / sizeof(*files); i++) CHECK(unlink(files[i]) == 0);
    CHECK(chdir("/") == 0 && rmdir(dir) == 0);
    free(trainer);
    puts("training loop tests passed");
    return 0;
}
