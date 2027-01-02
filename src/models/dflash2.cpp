#include "models.h"

#include "llama-impl.h"

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    if (is_fitq) {
        fitq_selector_prev   = load_fitq_linear(LLM_TENSOR_DFLASH_SELECTOR_PREV,   -1, "selector_predecessor.weight", rank, n_vocab);
        fitq_selector_next   = load_fitq_linear(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   -1, "selector_successor.weight",   rank, n_vocab);
        fitq_selector_hidden = load_fitq_linear(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, -1, "selector_hidden.weight",      n_embd, rank);
    } else {
        dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
        dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
        dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);
    }

    load_tensors_dflash2_conv();

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    if (is_fitq) {
        fitq_layers.resize(n_layer);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const std::string p = "blk." + std::to_string(i) + ".";

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        if (is_fitq) {
            fitq_layers[i].attn_conv_proj = load_fitq_linear(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, i, p + "attn_conv_proj.weight", n_embd, projected);
            fitq_layers[i].ffn_conv_proj  = load_fitq_linear(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  i, p + "ffn_conv_proj.weight",  n_embd, projected);
        } else {
            layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
            layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
        }
    }
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeff_all = ggml_view_4d(ctx0, coeffs, 1, n_groups, kernel_size, n_tokens,
            coeffs->nb[0], coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        // Each token stores all taps. Read the selected tap with the token stride.
        ggml_tensor * weight = ggml_view_2d(ctx0, weight_all, hidden_size, n_tokens,
                weight_all->nb[3], tap * weight_all->nb[2]);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * tokens,
        ggml_tensor * pre_candidates = nullptr,
        ggml_tensor * pre_unary      = nullptr,
        bool          skip_anchor    = false) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    ggml_tensor * candidates = pre_candidates;
    ggml_tensor * unary      = pre_unary;
    if (!candidates || !unary) {
        GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
        candidates = ggml_top_k(ctx0, res->t_logits, top_k);
        ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
        unary = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    }
    const auto & df = static_cast<const llama_model_dflash &>(model);
    ggml_tensor * gate = df.is_fitq
        ? llama_model_dflash::build_fitq_mm(ctx0, df.fitq_selector_hidden, res->t_embd)
        : g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);

    // Everything below indexes [.., tokens_per_block, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    const int64_t cand_tpb  = skip_anchor ? (tokens_per_block - 1) : tokens_per_block;
    const int64_t cand_off  = skip_anchor ? 1 : 0;
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, cand_tpb,         n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, cand_tpb,         n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], (beg_pos - cand_off) * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], (beg_pos - cand_off) * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * cand_flat = ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks);
        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                df.is_fitq ? llama_model_dflash::build_fitq_get_rows(ctx0, df.fitq_selector_next, cand_flat)
                           : ggml_get_rows(ctx0, model.dflash_selector_next, cand_flat),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                df.is_fitq ? llama_model_dflash::build_fitq_get_rows(ctx0, df.fitq_selector_prev, pred_ids)
                           : ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, gate_bcast);
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, unary_bcast);
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], (1 - cand_off) * cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.has_embd() || ubatch.embd_row) {
        build_inject();
        return;
    }

    const bool is_block = is_draft_block(*this);

    ggml_tensor * inp_tokens  = build_inp_tokens();
    ggml_tensor * inp_out_ids = is_block ? nullptr : build_inp_out_ids();
    ggml_tensor * cur         = build_layers(inp_tokens, inp_out_ids);

    const char * env_lmq = getenv("GGML_FITQ_DRAFT_LMQ");
    const bool use_lmq = (env_lmq == nullptr || atoi(env_lmq) != 0);
    if (use_lmq && is_block && ubatch.n_seqs_unq == 1 && n_tokens > 1 && n_tokens <= 17 && !model.output && !model.d2t) {
        const llama_model * model_other = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
        const auto * mg = (model_other && model_other->arch == LLM_ARCH_MUSE_GLIMMER)
            ? static_cast<const llama_model_muse_glimmer *>(model_other) : nullptr;
        const auto & df = static_cast<const llama_model_dflash &>(model);
        if (mg && mg->is_fitq && mg->fitq_output.streams && mg->fitq_output.rot_out == 1 &&
                (df.is_fitq && df.fitq_selector_hidden.streams)) {
            const auto & lin = mg->fitq_output;
            const int64_t m_pred = n_tokens - 1;
            const int64_t n_vocab = (int64_t) model.vocab.n_tokens();
            const int32_t top_k = (int32_t) hparams.dflash_selector_top_k;

            // skip anchor row 0; build_dflash2_selector never reads row 0 logits
            ggml_tensor * cur_pred = ggml_cont_2d(ctx0,
                    ggml_view_2d(ctx0, cur, n_embd, m_pred, cur->nb[1], cur->nb[1]),
                    n_embd, m_pred);
            if (lin.rot_in > 1) {
                const int32_t mode = (lin.rot_in == 128 && lin.in_signs != nullptr && ggml_fitq_get_code_info(lin.code_id).V == 4) ? 2 : 0;
                cur_pred = ggml_fitq_hadamard(ctx0, cur_pred, lin.in_signs, lin.rot_in, mode);
            }
            const float l_scale = hparams.f_logit_scale != 0.0f ? hparams.f_logit_scale : 1.0f;
            const float cap = (!hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f)
                ? hparams.f_final_logit_softcapping : 0.0f;
            ggml_tensor * topk = ggml_fitq_mul_mat_topk(
                    ctx0, lin.streams, lin.s_row, cur_pred,
                    lin.code_id, lin.unit, top_k, (int32_t) n_vocab, l_scale, cap);
            ggml_tensor * unary = ggml_cont_2d(ctx0,
                    ggml_view_2d(ctx0, topk, top_k, m_pred, topk->nb[2], 0), top_k, m_pred);
            ggml_tensor * cand_f = ggml_cont_2d(ctx0,
                    ggml_view_2d(ctx0, topk, top_k, m_pred, topk->nb[2], topk->nb[1]), top_k, m_pred);
            ggml_tensor * candidates = ggml_cast(ctx0, cand_f, GGML_TYPE_I32);

            // leave res->t_logits null so decode does not copy a full-vocab slice from topk
            build_dflash2_selector(*this, model, inp_tokens, candidates, unary, true);
            return;
        }
    }

    build_logits(cur);

    if (is_block) {
        build_dflash2_selector(*this, model, inp_tokens);
    }
}
