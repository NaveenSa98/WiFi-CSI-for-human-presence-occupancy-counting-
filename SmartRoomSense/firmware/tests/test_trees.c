/*
 * test_trees.c - PC check (gcc) that the exported C models reproduce the original Python models.
 *
 *   gcc -std=c99 -O2 -Wall -Wextra -I<component>/include test_trees.c <component>/sr_trees.c \
 *       <component>/sr_model_data.c -lm -o test_trees
 *   test_trees <vectors>/presence.csv <vectors>/count.csv
 *
 * The CSV files come from `python -m src.deploy.export_model --vectors <vectors>`; their expected
 * values are the ORIGINAL LightGBM / scikit-learn outputs. Exit code 0 = every check passed.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sr_model_data.h"
#include "sr_trees.h"

#define TOLERANCE 1e-6      /* same as TOLERANCE in src/deploy/export_model.py */
#define MAX_LINE 4096
#define MAX_COLS 64

/* Split one CSV line into at most max doubles. Features are written with 9 significant digits of a
 * float32, so casting the parsed double back to float gives exactly the original float32. */
static int parse_line(char *line, double *out, int max)
{
    int n = 0;
    for (char *tok = strtok(line, ",\r\n"); tok != NULL && n < max; tok = strtok(NULL, ",\r\n")) {
        char *end = NULL;
        out[n++] = strtod(tok, &end);
        if (end == tok) {
            return -1;
        }
    }
    return n;
}

/* Compare the presence model with presence.csv; return the number of failures (-1 if unreadable). */
static long check_presence(const char *path)
{
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        return -1;
    }
    char line[MAX_LINE];
    double cols[MAX_COLS];
    float x[SR_PRESENCE_N_FEATURES];
    long rows = 0, failures = 0;
    double max_diff = 0.0;
    const int want = SR_PRESENCE_N_FEATURES + 1;

    if (fgets(line, sizeof line, f) == NULL) {          /* header */
        fclose(f);
        return -1;
    }
    while (fgets(line, sizeof line, f) != NULL) {
        if (parse_line(line, cols, MAX_COLS) != want) {
            fprintf(stderr, "presence: bad line %ld\n", rows + 2);
            ++failures;
            continue;
        }
        for (int i = 0; i < SR_PRESENCE_N_FEATURES; ++i) {
            x[i] = (float)cols[i];
        }
        double p = 0.0;
        double expected = cols[SR_PRESENCE_N_FEATURES];
        if (sr_lgbm_predict(&sr_presence_model, x, &p) != SR_OK) {
            ++failures;
        } else {
            double diff = fabs(p - expected);
            if (diff > max_diff) {
                max_diff = diff;
            }
            if (diff > TOLERANCE || (p >= SR_PRESENCE_THRESHOLD) != (expected >= SR_PRESENCE_THRESHOLD)) {
                ++failures;
            }
        }
        ++rows;
    }
    fclose(f);
    printf("presence: %ld rows, max |dp| %.2e, failures %ld\n", rows, max_diff, failures);
    return rows > 0 ? failures : -1;
}

/* Compare the count model with count.csv; return the number of failures (-1 if unreadable). */
static long check_count(const char *path)
{
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        return -1;
    }
    char line[MAX_LINE];
    double cols[MAX_COLS];
    float x[SR_COUNT_N_FEATURES];
    double proba[SR_COUNT_N_CLASSES];
    long rows = 0, failures = 0;
    double max_diff = 0.0;
    const int want = SR_COUNT_N_FEATURES + SR_COUNT_N_CLASSES + 1;

    if (fgets(line, sizeof line, f) == NULL) {
        fclose(f);
        return -1;
    }
    while (fgets(line, sizeof line, f) != NULL) {
        if (parse_line(line, cols, MAX_COLS) != want) {
            fprintf(stderr, "count: bad line %ld\n", rows + 2);
            ++failures;
            continue;
        }
        for (int i = 0; i < SR_COUNT_N_FEATURES; ++i) {
            x[i] = (float)cols[i];
        }
        int32_t best = -1;
        if (sr_rf_predict(&sr_count_model, x, proba, &best) != SR_OK) {
            ++failures;
        } else {
            int bad = (best != (int32_t)cols[want - 1]);
            for (int c = 0; c < SR_COUNT_N_CLASSES; ++c) {
                double diff = fabs(proba[c] - cols[SR_COUNT_N_FEATURES + c]);
                if (diff > max_diff) {
                    max_diff = diff;
                }
                bad |= (diff > TOLERANCE);
            }
            failures += bad;
        }
        ++rows;
    }
    fclose(f);
    printf("count:    %ld rows, max |dp| %.2e, failures %ld\n", rows, max_diff, failures);
    return rows > 0 ? failures : -1;
}

/* The error paths: NaN input, wrong model kind, NULL pointers, and a corrupted node table. */
static long check_errors(void)
{
    long failures = 0;
    float x[SR_PRESENCE_N_FEATURES] = {0};
    double p = 0.0, proba[SR_COUNT_N_CLASSES];
    int32_t best = 0;

    failures += sr_forest_check(&sr_presence_model) != SR_OK;
    failures += sr_forest_check(&sr_count_model) != SR_OK;
    failures += sr_forest_check(NULL) != SR_ERR_ARG;
    failures += sr_lgbm_predict(&sr_count_model, x, &p) != SR_ERR_ARG;          /* wrong kind */
    failures += sr_rf_predict(&sr_presence_model, x, proba, &best) != SR_ERR_ARG;
    failures += sr_lgbm_predict(&sr_presence_model, NULL, &p) != SR_ERR_ARG;
    x[3] = NAN;
    failures += sr_lgbm_predict(&sr_presence_model, x, &p) != SR_ERR_INPUT;
    x[3] = INFINITY;
    failures += sr_lgbm_predict(&sr_presence_model, x, &p) != SR_ERR_INPUT;

    /* A split pointing back to itself would loop forever; the check must refuse it. */
    sr_node_t nodes[3] = {{0, 0, 2, 0.5f}, {SR_LEAF, 0, 0, 0.0f}, {SR_LEAF, 1, 0, 0.0f}};
    const int32_t roots[1] = {0};
    const float leaves[2] = {0.1f, 0.2f};
    sr_forest_t bad = {SR_LGBM_BINARY, 1, 1, 3, 2, 1, 1.0f, roots, nodes, leaves};
    failures += sr_forest_check(&bad) != SR_ERR_MODEL;
    nodes[0].left = 1;                                   /* now valid */
    failures += sr_forest_check(&bad) != SR_OK;
    nodes[2].left = 5;                                   /* leaf row out of range */
    failures += sr_forest_check(&bad) != SR_ERR_MODEL;

    printf("errors:   failures %ld\n", failures);
    return failures;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s presence.csv count.csv\n", argv[0]);
        return 2;
    }
    printf("model %s\n", SR_MODEL_ID);
    long presence = check_presence(argv[1]);
    long count = check_count(argv[2]);
    long errors = check_errors();
    int ok = (presence == 0 && count == 0 && errors == 0);
    printf("%s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
