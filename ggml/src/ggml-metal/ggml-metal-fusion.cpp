#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width, be contiguous rows, and the fused outputs must stay F32
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    GGML_ASSERT(fusion->ops.size() >= 2);

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        // the fused MUL/ADD must read the previous node as src0
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        // the weight/bias must have the same row width as the norm input
        if (nodes[j]->src[1]->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(nodes[j]->src[1])) {
            return false;
        }

        if (nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout
// (and, in FULL mode, live in the same Metal buffer)
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (mode == GGML_METAL_FUSION_FULL) {
            if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1])) {
                return false;
            }
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

// SOFT_MAX or SIGMOID (+ optional bias) + ARGSORT + GET_ROWS (plus optional norm/scale) for MoE routing.
// This is a multi-output elision chain: the fused kernel writes both the selected
// expert ids and the gathered/normalized routing weights.
static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sigmoid = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sigmoid_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sigmoid_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sigmoid_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sigmoid_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sigmoid_bias_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sigmoid_bias_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sigmoid_bias_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const std::vector<ggml_op> & ops_all = fusion->ops_all;
    const int n_ops = (int) fusion->ops.size();

    const bool is_sigmoid = ops_all[0] == GGML_OP_UNARY;
    const bool with_bias  = ops_all.size() >= 6 && ops_all[2] == GGML_OP_ADD;
    const int  bias_off   = with_bias ? 1 : 0;
    const int  n_base     = 3 + bias_off;

    const bool with_norm  = n_ops >= n_base + 3;
    const bool with_scale = n_ops == n_base + 1 || n_ops == n_base + 4;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * gate           = gf->nodes[raw_start];
    const ggml_tensor * probs_reshaped = gf->nodes[raw_start + 1];
    const ggml_tensor * bias_add       = with_bias ? gf->nodes[raw_start + 2] : nullptr;
    const ggml_tensor * argsort        = gf->nodes[raw_start + 2 + bias_off];
    const ggml_tensor * ids            = gf->nodes[raw_start + 3 + bias_off];
    const ggml_tensor * get_rows       = gf->nodes[raw_start + 4 + bias_off];
    const ggml_tensor * out            = gf->nodes[raw_end];
    const ggml_tensor * logits         = gate->src[0];
    const ggml_tensor * bias           = with_bias ? bias_add->src[1] : nullptr;

    if (is_sigmoid) {
        if (ggml_get_unary_op(gate) != GGML_UNARY_OP_SIGMOID || gate->src[1] != nullptr) {
            return false;
        }
    } else {
        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) gate->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) gate->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || gate->src[1] || gate->src[2]) {
            return false;
        }
    }

    if (ggml_get_op_params_i32(argsort, 0) != GGML_SORT_ORDER_DESC) {
        return false;
    }

    if (logits->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert ||
        ids->view_offs != 0) {
        return false;
    }

    if (with_bias) {
        if (!bias || bias_add->src[0] != gate || bias_add->type != GGML_TYPE_F32 ||
            bias->type != GGML_TYPE_F32 || bias->ne[0] != n_expert ||
            bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1 ||
            !ggml_is_contiguous(bias)) {
            return false;
        }
    }

    const ggml_tensor * sel_probs = with_bias ? bias_add : gate;
    if (probs_reshaped->src[0] != gate || argsort->src[0] != sel_probs ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + 5 + bias_off];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + 6 + bias_off];
        const ggml_tensor * clamp            = gf->nodes[raw_start + 7 + bias_off];
        const ggml_tensor * div              = gf->nodes[raw_start + 8 + bias_off];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + 9 + bias_off];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            clamp->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != clamp ||
            out_reshaped->src[0] != div) {
            return false;
        }

        const float clamp_max = ggml_get_op_params_f32(clamp, 1);
        if (!std::isinf(clamp_max) || clamp_max <= 0.0f) {
            return false;
        }

        if (with_scale) {
            const ggml_tensor * scale_node = gf->nodes[raw_start + 10 + bias_off];
            if (scale_node->src[0] != out_reshaped || ggml_get_op_params_f32(scale_node, 1) != 0.0f) {
                return false;
            }
        }
    } else if (with_scale) {
        const ggml_tensor * scale_node = gf->nodes[raw_start + 5 + bias_off];
        if (scale_node->src[0] != get_rows || ggml_get_op_params_f32(scale_node, 1) != 0.0f) {
            return false;
        }
    }

    const int outputs[2] = { raw_start + 3 + bias_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data || (with_bias && !bias->data)) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 16

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * scale_s;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const int  raw_count    = (int) ops_all.size();
    const bool with_scale_s = raw_count >= 5 && ops_all[0] == GGML_OP_MUL && ops_all[1] == GGML_OP_MUL;
    const int  mul_w_off    = with_scale_s ? 1 : 0;

    // [MUL(scale_s),] MUL(weights), then one VIEW per expert, then one ADD per additional expert
    const int n_expert_used = (raw_count - mul_w_off) / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used + mul_w_off) {
        return false;
    }

    const ggml_tensor * mul0 = gf->nodes[node_idx];
    if (mul0->op != GGML_OP_MUL || mul0->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * mul_w = gf->nodes[node_idx + mul_w_off];
    if (mul_w->op != GGML_OP_MUL || mul_w->type != GGML_TYPE_F32) {
        return false;
    }
    if (with_scale_s && mul_w->src[0] != mul0) {
        return false;
    }

    int n_views = 0;
    while (node_idx + mul_w_off + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + mul_w_off + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = mul_w_off + n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul0->src[0];
    const ggml_tensor * scale_s = with_scale_s ? mul0->src[1] : nullptr;
    const ggml_tensor * weights = mul_w->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    if (with_scale_s) {
        if (!scale_s || scale_s->type != GGML_TYPE_F32 ||
            scale_s->ne[0] != 1 || scale_s->ne[1] != n_expert_used ||
            scale_s->ne[2] != n_tokens || scale_s->ne[3] != 1 ||
            !ggml_is_contiguous(scale_s)) {
            return false;
        }
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + mul_w_off + i];
        if (view->view_src != mul_w || view->src[0] != mul_w ||
            view->view_offs != (size_t) (i - 1) * mul_w->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul_w->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + mul_w_off + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + mul_w_off + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + mul_w_off + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->scale_s    = scale_s;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    const int expected_ops = (int) match.experts->ne[1] + (match.scale_s ? 1 : 0);
    if ((int) fusion->ops.size() != expected_ops) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data ||
            (match.scale_s && !match.scale_s->data)) {
            return false;
        }

        // the fused kernel reads experts, weights (and optional scale_s) while writing dst
        if (ggml_metal_fusion_overlap(match.dst, match.experts) ||
            ggml_metal_fusion_overlap(match.dst, match.weights) ||
            (match.scale_s && ggml_metal_fusion_overlap(match.dst, match.scale_s))) {
            return false;
        }
    }

    return true;
}

// build_amax_src1_f16: ABS -> POOL_1D(MAX) -> SCALE -> LOG -> SCALE -> CEIL -> CLAMP -> SCALE -> EXP -> DIV.
// Multi-output chain: emits both scale_s (EXP, node 8) and res (DIV, node 9).
static const std::vector<ggml_op> ops_amax_scale_f16 = {
    GGML_OP_UNARY, GGML_OP_POOL_1D, GGML_OP_SCALE, GGML_OP_LOG, GGML_OP_SCALE,
    GGML_OP_UNARY, GGML_OP_CLAMP,   GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_DIV
};

static bool ggml_metal_fusion_check_amax_scale_f16(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() == 10);

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 9];
    if (raw_end - raw_start + 1 != 10) {
        return false;
    }

    int raw_idxs[10];
    for (int i = 0; i < 10; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i] != nodes[i]) {
            return false;
        }
    }

    const ggml_tensor * ab  = nodes[0];
    const ggml_tensor * pl  = nodes[1];
    const ggml_tensor * sc0 = nodes[2];
    const ggml_tensor * lg  = nodes[3];
    const ggml_tensor * sc1 = nodes[4];
    const ggml_tensor * cl  = nodes[5];
    const ggml_tensor * clp = nodes[6];
    const ggml_tensor * sc2 = nodes[7];
    const ggml_tensor * ex  = nodes[8];
    const ggml_tensor * dv  = nodes[9];
    const ggml_tensor * cur = ab->src[0];

    if (!cur || cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] <= 0) {
        return false;
    }

    if (ggml_get_unary_op(ab) != GGML_UNARY_OP_ABS ||
        ggml_get_unary_op(cl) != GGML_UNARY_OP_CEIL ||
        ggml_get_unary_op(ex) != GGML_UNARY_OP_EXP) {
        return false;
    }

    const int32_t * popts = pl->op_params;
    if ((ggml_op_pool) popts[0] != GGML_OP_POOL_MAX ||
        popts[1] != cur->ne[0] || popts[2] != cur->ne[0] || popts[3] != 0 ||
        pl->ne[0] != 1) {
        return false;
    }

    if (pl->src[0] != ab || sc0->src[0] != pl || lg->src[0] != sc0 ||
        sc1->src[0] != lg || cl->src[0] != sc1 || clp->src[0] != cl ||
        sc2->src[0] != clp || ex->src[0] != sc2 ||
        dv->src[0] != cur || dv->src[1] != ex) {
        return false;
    }

    if (ggml_get_op_params_f32(sc0, 1) != 0.0f ||
        ggml_get_op_params_f32(sc1, 1) != 0.0f ||
        ggml_get_op_params_f32(sc2, 1) != 0.0f) {
        return false;
    }

    // the kernel maps an all-zero (or NaN) row straight to clamp_min, which only
    // matches log(m*scale0)*scale1 when both scales are positive
    if (!(ggml_get_op_params_f32(sc0, 0) > 0.0f) || !(ggml_get_op_params_f32(sc1, 0) > 0.0f)) {
        return false;
    }

    if (ex->type != GGML_TYPE_F32 || dv->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(ex) || !ggml_is_contiguous(dv) ||
        !ggml_are_same_shape(dv, cur) ||
        ex->ne[0] != 1 || ex->ne[1] != cur->ne[1] || ex->ne[2] != cur->ne[2] || ex->ne[3] != cur->ne[3]) {
        return false;
    }

    const int outputs[2] = { raw_start + 8, raw_start + 9 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 10, ops_amax_scale_f16.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!cur->data || !ex->data || !dv->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(ex, cur) || ggml_metal_fusion_overlap(ex, dv)) {
            return false;
        }
    }

    return true;
}

static const std::vector<ggml_op> ops_swiglu_amax_scale_f16 = {
    GGML_OP_GLU,
    GGML_OP_UNARY, GGML_OP_POOL_1D, GGML_OP_SCALE, GGML_OP_LOG, GGML_OP_SCALE,
    GGML_OP_UNARY, GGML_OP_CLAMP,   GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_DIV
};

static bool ggml_metal_fusion_check_swiglu_amax_scale_f16(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() == 11);

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 10];
    if (raw_end - raw_start + 1 != 11) {
        return false;
    }

    int raw_idxs[11];
    for (int i = 0; i < 11; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i] != nodes[i]) {
            return false;
        }
    }

    const ggml_tensor * glu = nodes[0];
    const ggml_tensor * ab  = nodes[1];
    const ggml_tensor * pl  = nodes[2];
    const ggml_tensor * sc0 = nodes[3];
    const ggml_tensor * lg  = nodes[4];
    const ggml_tensor * sc1 = nodes[5];
    const ggml_tensor * cl  = nodes[6];
    const ggml_tensor * clp = nodes[7];
    const ggml_tensor * sc2 = nodes[8];
    const ggml_tensor * ex  = nodes[9];
    const ggml_tensor * dv  = nodes[10];

    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || !glu->src[0] || !glu->src[1]) {
        return false;
    }

    const ggml_tensor * g = glu->src[0];
    const ggml_tensor * u = glu->src[1];
    if (g->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(u) || !ggml_is_contiguous(glu) ||
        !ggml_are_same_shape(g, u) || !ggml_are_same_shape(glu, g) || g->ne[0] <= 0) {
        return false;
    }

    if (ab->src[0] != glu ||
        ggml_get_unary_op(ab) != GGML_UNARY_OP_ABS ||
        ggml_get_unary_op(cl) != GGML_UNARY_OP_CEIL ||
        ggml_get_unary_op(ex) != GGML_UNARY_OP_EXP) {
        return false;
    }

    const int32_t * popts = pl->op_params;
    if ((ggml_op_pool) popts[0] != GGML_OP_POOL_MAX ||
        popts[1] != glu->ne[0] || popts[2] != glu->ne[0] || popts[3] != 0 ||
        pl->ne[0] != 1) {
        return false;
    }

    if (pl->src[0] != ab || sc0->src[0] != pl || lg->src[0] != sc0 ||
        sc1->src[0] != lg || cl->src[0] != sc1 || clp->src[0] != cl ||
        sc2->src[0] != clp || ex->src[0] != sc2 ||
        dv->src[0] != glu || dv->src[1] != ex) {
        return false;
    }

    if (ggml_get_op_params_f32(sc0, 1) != 0.0f ||
        ggml_get_op_params_f32(sc1, 1) != 0.0f ||
        ggml_get_op_params_f32(sc2, 1) != 0.0f) {
        return false;
    }

    // the kernel maps an all-zero (or NaN) row straight to clamp_min, which only
    // matches log(m*scale0)*scale1 when both scales are positive
    if (!(ggml_get_op_params_f32(sc0, 0) > 0.0f) || !(ggml_get_op_params_f32(sc1, 0) > 0.0f)) {
        return false;
    }

    if (ex->type != GGML_TYPE_F32 || dv->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(ex) || !ggml_is_contiguous(dv) ||
        !ggml_are_same_shape(dv, glu) ||
        ex->ne[0] != 1 || ex->ne[1] != glu->ne[1] || ex->ne[2] != glu->ne[2] || ex->ne[3] != glu->ne[3]) {
        return false;
    }

    const int outputs[2] = { raw_start + 9, raw_start + 10 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 11, ops_swiglu_amax_scale_f16.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!g->data || !u->data || !ex->data || !dv->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(ex, g) || ggml_metal_fusion_overlap(ex, u) || ggml_metal_fusion_overlap(ex, dv)) {
            return false;
        }
        if ((dv->data != g->data && ggml_metal_fusion_overlap(dv, g)) ||
            (dv->data != u->data && ggml_metal_fusion_overlap(dv, u))) {
            return false;
        }
    }

    return true;
}

static const std::vector<ggml_op> ops_add_rms_norm_mul  = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_add2_rms_norm_mul = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };

static bool ggml_metal_fusion_check_add_rms_norm_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n_ops = (int) fusion->ops.size();
    GGML_ASSERT(n_ops == 3 || n_ops == 4);
    const int n_add = n_ops - 2;

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + n_ops - 1];
    if (raw_end - raw_start + 1 != n_ops) {
        return false;
    }

    int raw_idxs[4];
    for (int i = 0; i < n_ops; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i] != nodes[i]) {
            return false;
        }
    }

    const ggml_tensor * add1 = nodes[0];
    const ggml_tensor * add2 = (n_add == 2) ? nodes[1] : nodes[0];
    const ggml_tensor * norm = nodes[n_add];
    const ggml_tensor * mul  = nodes[n_add + 1];

    const ggml_tensor * a = add1->src[0];
    const ggml_tensor * b = add1->src[1];
    const ggml_tensor * c = nullptr;
    if (!a || !b) {
        return false;
    }
    if (n_add == 2) {
        if (add2->src[0] == add1 && add2->src[1] != add1) {
            c = add2->src[1];
        } else if (add2->src[1] == add1 && add2->src[0] != add1) {
            c = add2->src[0];
        } else {
            return false;
        }
        if (!c) {
            return false;
        }
    }

    if (norm->src[0] != add2 || mul->src[0] != norm || !mul->src[1]) {
        return false;
    }
    const ggml_tensor * w = mul->src[1];

    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        (c && c->type != GGML_TYPE_F32) ||
        add1->type != GGML_TYPE_F32 || add2->type != GGML_TYPE_F32 ||
        norm->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }

    if (add2->ne[0] <= 0 || add2->ne[0] % 4 != 0) {
        return false;
    }

    if (!ggml_are_same_shape(a, add2) || !ggml_are_same_shape(b, add2) ||
        (c && !ggml_are_same_shape(c, add2)) ||
        !ggml_are_same_shape(norm, add2) || !ggml_are_same_shape(mul, add2)) {
        return false;
    }

    if (w->ne[0] != add2->ne[0] ||
        add2->ne[1] % w->ne[1] != 0 || add2->ne[2] % w->ne[2] != 0 || add2->ne[3] % w->ne[3] != 0) {
        return false;
    }

    if (!ggml_is_contiguous_rows(a) || !ggml_is_contiguous_rows(b) ||
        (c && !ggml_is_contiguous_rows(c)) ||
        !ggml_is_contiguous_rows(add2) || !ggml_is_contiguous_rows(w) || !ggml_is_contiguous_rows(mul)) {
        return false;
    }

    const int outputs[2] = { raw_start + n_add - 1, raw_start + n_add + 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_ops, fusion->ops.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!a->data || !b->data || (c && !c->data) || !w->data || !add2->data || !mul->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(add2, w) || ggml_metal_fusion_overlap(mul, w) || ggml_metal_fusion_overlap(add2, mul)) {
            return false;
        }
        const auto same_layout = [](const ggml_tensor * p, const ggml_tensor * q) {
            return p->data == q->data && p->nb[1] == q->nb[1] && p->nb[2] == q->nb[2] && p->nb[3] == q->nb[3];
        };
        const ggml_tensor * ins[3] = { a, b, c };
        for (int i = 0; i < (c ? 3 : 2); ++i) {
            if (!same_layout(add2, ins[i]) && ggml_metal_fusion_overlap(add2, ins[i])) {
                return false;
            }
            // mul is only written in Pass 2 after threadgroup_barrier() using ya (dst_add),
            // so exact same-layout reuse of an input row is race-free across threadgroups.
            if (!same_layout(mul, ins[i]) && ggml_metal_fusion_overlap(mul, ins[i])) {
                return false;
            }
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// friend.cpp: [ADD] RMS_NORM MUL MUL MUL_MAT / [RMS_NORM MUL] GLU [CONT] MUL MUL_MAT ending in a
// Hadamard-hinted MUL_MAT that consumes the chain (through views). Structural mode only: this
// entry exists so ggml_graph_optimize keeps the chain adjacent; the Metal encoders do the full
// match (ggml_metal_op_can_fuse_norm_fwht / _glu_fwht), so FULL mode always declines.
static bool ggml_metal_fusion_check_hadamard_input(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    if (mode == GGML_METAL_FUSION_FULL) {
        return false;
    }

    const int n = (int) fusion->ops.size();
    const ggml_tensor * mm = nodes[n - 1];
    if (mm->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }

    const auto skip = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE)) {
            t = t->src[0];
        }
        return t;
    };

    // each node feeds the next one (through views), as src0 or src1
    for (int j = 1; j < n; j++) {
        const ggml_tensor * a = skip(nodes[j]->src[0]);
        const ggml_tensor * b = skip(nodes[j]->src[1]);
        if (a != nodes[j - 1] && b != nodes[j - 1]) {
            return false;
        }
    }

    return true;
}

// friend.cpp: CONCAT -> CPY(view of it) + SSM_CONV(it) -> SILU, the decode conv step. Packing
// hint only (see ggml_metal_op_can_fuse_ssm_conv_step); FULL mode declines, and the SSM_CONV +
// SILU tail then still gets upstream's GGML_METAL_FUSION_SSM_CONV_SILU when the step kernel
// does not apply.
static bool ggml_metal_fusion_check_conv_step(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    if (mode == GGML_METAL_FUSION_FULL) {
        return false;
    }
    const ggml_tensor * cat = nodes[0];
    const ggml_tensor * cpy = nodes[1];
    return cpy->src[0] && cpy->src[0]->view_src == cat && nodes[2]->src[0] == cat && nodes[3]->src[0] == nodes[2];
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };

static std::vector<ggml_op> make_ops_moe_reduce(int n_expert_used, bool with_scale_s) {
    std::vector<ggml_op> ops;
    if (with_scale_s) {
        ops.push_back(GGML_OP_MUL);
    }
    ops.push_back(GGML_OP_MUL);
    for (int i = 0; i < n_expert_used; ++i) {
        ops.push_back(GGML_OP_VIEW);
    }
    for (int i = 1; i < n_expert_used; ++i) {
        ops.push_back(GGML_OP_ADD);
    }
    return ops;
}

static const std::vector<ggml_op> ops_mul_mat_add = { GGML_OP_MUL_MAT, GGML_OP_ADD };

// friend.cpp: Hadamard-input chains and the decode conv step (packing hints, see the checks above)
static const std::vector<ggml_op> ops_conv_step        = { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_hi_add_norm      = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_hi_norm          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_hi_glu           = { GGML_OP_GLU, GGML_OP_MUL, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_hi_glu_perm      = { GGML_OP_GLU, GGML_OP_CONT, GGML_OP_MUL, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_hi_norm_glu      = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_GLU, GGML_OP_MUL, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_hi_norm_glu_perm = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_GLU, GGML_OP_CONT, GGML_OP_MUL, GGML_OP_MUL_MAT };

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,       ops_norm_mul,               {},     false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD,   ops_norm_mul_add,           {},     false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,     ops_norm_scale,             {},     false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,       ops_rms_norm_mul,           {},     false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD,   ops_rms_norm_mul_add,       {},     false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,     ops_rms_norm_scale,         {},     false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_ADD_CHAIN,      ops_add_2,                  {},     false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN,      ops_add_3,                  {},     false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN,      ops_add_4,                  {},     false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN,      ops_add_5,                  {},     false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN,      ops_add_6,                  {},     false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN,      ops_add_7,                  {},     false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_SNAKE,          ops_snake,                  {},     false, ggml_metal_fusion_check_snake },
    { GGML_METAL_FUSION_GDN_CACHE,      ops_gdn_cache,              {},     true,  ggml_metal_fusion_check_gdn_cache },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe,                        {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_scale,                  {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_norm,                   {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_norm_scale,             {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_sigmoid,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_sigmoid_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_sigmoid_norm,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_sigmoid_norm_scale,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_sigmoid_bias,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_sigmoid_bias_scale,     {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_sigmoid_bias_norm,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE,       ops_topk_moe_sigmoid_bias_norm_scale,{2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_AMAX_SCALE_F16,        ops_amax_scale_f16,                  {8}, true, ggml_metal_fusion_check_amax_scale_f16 },
    { GGML_METAL_FUSION_SWIGLU_AMAX_SCALE_F16, ops_swiglu_amax_scale_f16,           {9}, true, ggml_metal_fusion_check_swiglu_amax_scale_f16 },
    { GGML_METAL_FUSION_ADD_RMS_NORM_MUL,      ops_add_rms_norm_mul,                {0}, true, ggml_metal_fusion_check_add_rms_norm_mul },
    { GGML_METAL_FUSION_ADD_RMS_NORM_MUL,      ops_add2_rms_norm_mul,               {1}, true, ggml_metal_fusion_check_add_rms_norm_mul },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 2, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 3, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 4, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 5, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 6, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 7, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 8, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 9, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce(10, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce(12, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce(16, false),      {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 2, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 3, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 4, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 5, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 6, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 7, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 8, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce( 9, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce(10, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce(12, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE,     make_ops_moe_reduce(16, true),       {},  true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_SSM_CONV_SILU,  ops_ssm_conv_silu,          {},     false, ggml_metal_fusion_check_ssm_conv_silu },
    { GGML_METAL_FUSION_MUL_MAT_ADD,    ops_mul_mat_add,            {},     false, ggml_metal_fusion_check_mul_mat_add },
    // friend.cpp: packing hints only; their checks decline in FULL mode
    { GGML_METAL_FUSION_HADAMARD_INPUT, ops_conv_step,              {},     true,  ggml_metal_fusion_check_conv_step },
    { GGML_METAL_FUSION_HADAMARD_INPUT, ops_hi_add_norm,            {},     true,  ggml_metal_fusion_check_hadamard_input },
    { GGML_METAL_FUSION_HADAMARD_INPUT, ops_hi_norm,                {},     true,  ggml_metal_fusion_check_hadamard_input },
    { GGML_METAL_FUSION_HADAMARD_INPUT, ops_hi_glu,                 {},     true,  ggml_metal_fusion_check_hadamard_input },
    { GGML_METAL_FUSION_HADAMARD_INPUT, ops_hi_glu_perm,            {},     true,  ggml_metal_fusion_check_hadamard_input },
    { GGML_METAL_FUSION_HADAMARD_INPUT, ops_hi_norm_glu,            {},     true,  ggml_metal_fusion_check_hadamard_input },
    { GGML_METAL_FUSION_HADAMARD_INPUT, ops_hi_norm_glu_perm,       {},     true,  ggml_metal_fusion_check_hadamard_input },
};

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        const ggml_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if ((int) fusion.ops_all.size() <= best_raw) {
                continue;
            }
            if (ggml_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all)) {
                best = &fusion;
                best_raw = (int) fusion.ops_all.size();
            }
        }

        if (best) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
            i += best_raw - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion || total + len > GGML_METAL_FUSION_MAX) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);
}
