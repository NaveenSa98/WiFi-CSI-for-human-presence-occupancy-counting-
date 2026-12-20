/*
 * test_selftest.c - run the board's start-up self-test (smartroom_node/main/node_selftest.c) on the PC.
 * Built and run by tests/test_selftest.py. Prints one result line; exit code 0 = pass, 1 = fail,
 * 2 = setup error.
 */
#include <stdio.h>

#include "node_selftest.h"

static sr_pipeline_t g_pipe;          /* large: static, as on the board */
static sr_features_ws_t g_ws;

int main(void)
{
    sr_predictor_t predictor;
    if (sr_predictor_init(&predictor) != SR_OK) {
        fprintf(stderr, "predictor init failed\n");
        return 2;
    }
    node_selftest_result_t result;
    const int passed = node_selftest_run(&g_pipe, &g_ws, &predictor, &result);
    printf("%s cases=%d windows=%d failures=%d max_feature_diff=%.3g max_p_diff=%.3g first_failure=%s\n",
           passed ? "PASS" : "FAIL", (int)result.cases, (int)result.windows, (int)result.failures,
           result.max_feature_diff, result.max_p_diff, result.first_failure);
    return passed ? 0 : 1;
}
