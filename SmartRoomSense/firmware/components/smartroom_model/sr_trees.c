/*
 * sr_trees.c - walk the exported tree models. See sr_trees.h for the layout.
 * Comparisons are float32 (as on the board); leaf values are summed in double, which costs
 * a few hundred software double additions per window - negligible at one window every 2.5 s.
 */
#include "sr_trees.h"

#include <math.h>
#include <stddef.h>

#define SR_MAX_OUTPUTS 8   /* largest number of classes sr_rf_predict accepts */

/* Follow one tree from `root` to its leaf for features x; return the leaf's row in leaf_values. */
static int32_t leaf_row(const sr_forest_t *m, int32_t root, const float *x)
{
    const sr_node_t *node = &m->nodes[root];
    while (node->feature != SR_LEAF) {
        node = &m->nodes[(x[node->feature] <= node->threshold) ? node->left : node->right];
    }
    return node->left;
}

/* SR_OK if all n values are finite, else SR_ERR_INPUT. */
static int check_input(const float *x, int32_t n)
{
    for (int32_t i = 0; i < n; ++i) {
        if (!isfinite(x[i])) {
            return SR_ERR_INPUT;
        }
    }
    return SR_OK;
}

int sr_forest_check(const sr_forest_t *m)
{
    if (m == NULL || m->roots == NULL || m->nodes == NULL || m->leaf_values == NULL) {
        return SR_ERR_ARG;
    }
    if (m->n_features <= 0 || m->n_trees <= 0 || m->n_nodes <= 0 || m->n_leaves <= 0) {
        return SR_ERR_MODEL;
    }
    if (m->kind == SR_LGBM_BINARY) {
        if (m->n_outputs != 1 || !(m->sigmoid_scale > 0.0f) || !isfinite(m->sigmoid_scale)) {
            return SR_ERR_MODEL;
        }
    } else if (m->kind == SR_RF_MEAN) {
        if (m->n_outputs < 2 || m->n_outputs > SR_MAX_OUTPUTS) {
            return SR_ERR_MODEL;
        }
    } else {
        return SR_ERR_MODEL;
    }
    for (int32_t t = 0; t < m->n_trees; ++t) {
        if (m->roots[t] < 0 || m->roots[t] >= m->n_nodes) {
            return SR_ERR_MODEL;
        }
    }
    for (int32_t i = 0; i < m->n_nodes; ++i) {
        const sr_node_t *n = &m->nodes[i];
        if (n->feature == SR_LEAF) {
            if (n->left < 0 || n->left >= m->n_leaves) {
                return SR_ERR_MODEL;
            }
        } else if (n->feature < 0 || n->feature >= m->n_features || !isfinite(n->threshold)
                   || n->left <= i || n->left >= m->n_nodes || n->right <= i || n->right >= m->n_nodes) {
            return SR_ERR_MODEL;           /* children after the parent => every walk terminates */
        }
    }
    for (int32_t k = 0; k < m->n_leaves * m->n_outputs; ++k) {
        if (!isfinite(m->leaf_values[k])) {
            return SR_ERR_MODEL;
        }
    }
    return SR_OK;
}

int sr_lgbm_predict(const sr_forest_t *m, const float *x, double *p_out)
{
    if (m == NULL || x == NULL || p_out == NULL || m->kind != SR_LGBM_BINARY) {
        return SR_ERR_ARG;
    }
    int rc = check_input(x, m->n_features);
    if (rc != SR_OK) {
        return rc;
    }
    double raw = 0.0;
    for (int32_t t = 0; t < m->n_trees; ++t) {
        raw += (double)m->leaf_values[leaf_row(m, m->roots[t], x)];
    }
    *p_out = 1.0 / (1.0 + exp(-(double)m->sigmoid_scale * raw));
    return SR_OK;
}

int sr_rf_predict(const sr_forest_t *m, const float *x, double *proba_out, int32_t *best_out)
{
    if (m == NULL || x == NULL || best_out == NULL || m->kind != SR_RF_MEAN
        || m->n_outputs < 2 || m->n_outputs > SR_MAX_OUTPUTS) {
        return SR_ERR_ARG;
    }
    int rc = check_input(x, m->n_features);
    if (rc != SR_OK) {
        return rc;
    }
    double sum[SR_MAX_OUTPUTS] = {0.0};
    for (int32_t t = 0; t < m->n_trees; ++t) {
        const float *leaf = &m->leaf_values[(size_t)leaf_row(m, m->roots[t], x) * (size_t)m->n_outputs];
        for (int32_t c = 0; c < m->n_outputs; ++c) {
            sum[c] += (double)leaf[c];
        }
    }
    int32_t best = 0;
    for (int32_t c = 0; c < m->n_outputs; ++c) {
        double p = sum[c] / (double)m->n_trees;
        if (proba_out != NULL) {
            proba_out[c] = p;
        }
        if (p > sum[best] / (double)m->n_trees) {   /* strictly greater: first class wins a tie */
            best = c;
        }
    }
    *best_out = best;
    return SR_OK;
}
