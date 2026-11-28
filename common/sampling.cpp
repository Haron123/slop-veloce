#include "sampling.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include "../src/llama-ext.h" // llama_get_logits_topk_ith

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <random>
#include <cstring>
#include <unordered_map>
#include <vector>

#if defined(__SSE2__)
#include <immintrin.h>
#endif

// true if any of p[0..15] > thr
static inline bool any_gt16(const float * p, float thr) {
#if defined(__SSE2__)
    const __m128 t = _mm_set1_ps(thr);
    __m128 m = _mm_cmpgt_ps(_mm_loadu_ps(p), t);
    m = _mm_or_ps(m, _mm_cmpgt_ps(_mm_loadu_ps(p + 4), t));
    m = _mm_or_ps(m, _mm_cmpgt_ps(_mm_loadu_ps(p + 8), t));
    m = _mm_or_ps(m, _mm_cmpgt_ps(_mm_loadu_ps(p + 12), t));
    return _mm_movemask_ps(m) != 0;
#else
    bool any = false;
    for (int j = 0; j < 16; ++j) {
        any |= p[j] > thr;
    }
    return any;
#endif
}

// index of the first largest logit
static llama_token argmax_logits(const float * logits, int n) {
    llama_token best = 0;
    int i = 1;
    for (; i + 16 <= n; i += 16) {
        if (!any_gt16(logits + i, logits[best])) {
            continue;
        }
        for (int j = i; j < i + 16; ++j) {
            if (logits[j] > logits[best]) {
                best = j;
            }
        }
    }
    for (; i < n; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // the chain reduces to the argmax (see common_sampler_init): sampling skips the n_vocab candidate array
    bool greedy = false;

    // > 0: top-k with this k is the first sampler of the chain that changes anything, select the k best logits in
    // one pass instead of copying and sorting the whole vocab (set_logits_topk)
    int32_t topk_fast = 0;

    // the same two fast paths for a sampler that also has a grammar and/or a reasoning budget (an agent client's lazy
    // tool grammar): taken per token while the budget passes the logits through (not forcing) and the grammar is not
    // applied before the chain; a grammar that applies then checks the sampled token as the full path does, and a
    // rejected token is resampled exactly as there (LLAMA_SAMPLER_FAST_LAZY=0: off)
    bool    greedy_lz    = false;
    int32_t topk_fast_lz = 0;

    // speculative sampling: the verifier's own uniforms (accept tests and residual draws)
    std::mt19937 rs_rng;

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    void set_logits(struct llama_context * ctx, int idx) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    // the k largest logits sorted descending, as the chain's top-k would leave them (ties may order differently)
    void set_logits_topk(const float * logits, int n_vocab, int k) {
        static const auto comp = [](const llama_token_data & a, const llama_token_data & b) {
            return a.logit > b.logit;
        };
        k = std::min(k, n_vocab);
        cur.resize(k);
        for (int i = 0; i < k; ++i) {
            cur[i] = llama_token_data{i, logits[i], 0.0f};
        }
        std::make_heap(cur.begin(), cur.end(), comp); // front = smallest kept logit
        float thr = cur[0].logit;
        for (int i = k; i < n_vocab; i += 16) {
            const int ie = std::min(i + 16, n_vocab);
            if (ie - i == 16 && !any_gt16(logits + i, thr)) {
                continue;
            }
            for (int j = i; j < ie; ++j) {
                if (logits[j] > thr) {
                    std::pop_heap(cur.begin(), cur.end(), comp);
                    cur.back() = llama_token_data{j, logits[j], 0.0f};
                    std::push_heap(cur.begin(), cur.end(), comp);
                    thr = cur[0].logit;
                }
            }
        }
        std::sort_heap(cur.begin(), cur.end(), comp);
        cur_p = { cur.data(), cur.size(), -1, true };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        GGML_ABORT("llguidance (cmake -DLLAMA_LLGUIDANCE=ON) is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    GGML_ASSERT(false && "unknown trigger type");
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    bool has_logit_bias = false;
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
            has_logit_bias = true;
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // default: sample from distribution
            samplers.push_back(llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
    };

    // greedy with every sampler of the chain either off or keeping the most likely token (top-k/p, min-p, top-n-sigma,
    // temperature 0): the chain picks the argmax of the logits (ties aside), which is cheaper to take directly
    bool chain_ok = params.mirostat == 0;
    for (const auto & cnstr : params.samplers) {
        chain_ok = chain_ok && cnstr != COMMON_SAMPLER_TYPE_INFILL && cnstr != COMMON_SAMPLER_TYPE_ADAPTIVE_P;
    }
    const bool no_penalties = params.penalty_last_n == 0 ||
        (params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f);
    result->greedy = chain_ok && params.temp <= 0.0f && params.dynatemp_range == 0.0f && grmr == nullptr && rbudget == nullptr &&
        !has_logit_bias && params.n_probs == 0 && !params.backend_sampling && no_penalties && params.dry_multiplier == 0.0f &&
        params.xtc_probability <= 0.0f && params.typ_p >= 1.0f;

    int32_t topk_first = 0; // top-k is the first sampler of the chain that changes anything
    if (chain_ok && !has_logit_bias && params.n_probs == 0 && !params.backend_sampling && params.top_k > 0 && params.top_k <= 256) {
        for (const auto & cnstr : params.samplers) {
            if (cnstr == COMMON_SAMPLER_TYPE_TOP_K) {
                topk_first = params.top_k;
                break;
            }
            const bool noop = (cnstr == COMMON_SAMPLER_TYPE_PENALTIES && no_penalties) ||
                              (cnstr == COMMON_SAMPLER_TYPE_DRY && params.dry_multiplier == 0.0f) ||
                              (cnstr == COMMON_SAMPLER_TYPE_TOP_N_SIGMA && params.top_n_sigma <= 0.0f);
            if (!noop) {
                break;
            }
        }
    }
    if (!result->greedy && grmr == nullptr && rbudget == nullptr) {
        result->topk_fast = topk_first;
    }

    static const bool fast_lazy = [] { const char * e = getenv("LLAMA_SAMPLER_FAST_LAZY"); return !e || atoi(e) != 0; }();
    if (fast_lazy && (grmr != nullptr || rbudget != nullptr)) {
        result->greedy_lz = chain_ok && params.temp <= 0.0f && params.dynatemp_range == 0.0f && !has_logit_bias &&
            params.n_probs == 0 && !params.backend_sampling && no_penalties && params.dry_multiplier == 0.0f &&
            params.xtc_probability <= 0.0f && params.typ_p >= 1.0f;
        if (!result->greedy_lz) {
            result->topk_fast_lz = topk_first;
        }
    }

    // a fixed seed keeps runs reproducible; the default seed draws a random one, like the chain's dist sampler
    result->rs_rng.seed(params.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : params.seed ^ 0x5bd1e995u);

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    return new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .greedy  = */ gsmpl->greedy,
        /* .topk_fast = */ gsmpl->topk_fast,
        /* .greedy_lz = */ gsmpl->greedy_lz,
        /* .topk_fast_lz = */ gsmpl->topk_fast_lz,
        /* .rs_rng = */ gsmpl->rs_rng,
    };
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->greedy     = src->greedy;
    dst->topk_fast  = src->topk_fast;
    dst->greedy_lz    = src->greedy_lz;
    dst->topk_fast_lz = src->topk_fast_lz;
    dst->rs_rng       = src->rs_rng;
    dst->t_total_us = src->t_total_us;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

int32_t common_sampler_logits_topk_need(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return 0;
    }
    // greedy_lz / topk_fast_lz read the device top-k too; a rejected token or a forcing budget needs the full row, which
    // the context then copies from the device on demand (llama_get_logits_ith; LLAMA_SAMPLER_LAZY_ROWS=0: keep the
    // full rows on the host for them)
    static const bool lazy_rows = [] { const char * e = getenv("LLAMA_SAMPLER_LAZY_ROWS"); return !e || atoi(e) != 0; }();
    if (gsmpl->greedy || (lazy_rows && gsmpl->greedy_lz)) {
        return 1;
    }
    return gsmpl->topk_fast > 0 ? gsmpl->topk_fast : (lazy_rows ? gsmpl->topk_fast_lz : 0);
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // a grammar / reasoning budget that leave this token's logits alone (greedy_lz, topk_fast_lz): the fast paths below,
    // then the grammar check of the full path (finish_lz)
    bool lz = false;
    if (!gsmpl->greedy && gsmpl->topk_fast == 0 && (gsmpl->greedy_lz || gsmpl->topk_fast_lz > 0)) {
        const bool rb_pass = rbudget == nullptr || common_reasoning_budget_get_state(rbudget) != REASONING_BUDGET_FORCING;
        lz = rb_pass && !(grammar_first && grammar_should_apply(gsmpl));
    }
    const bool    greedy    = gsmpl->greedy || (lz && gsmpl->greedy_lz);
    const int32_t topk_fast = gsmpl->topk_fast > 0 ? gsmpl->topk_fast : (lz ? gsmpl->topk_fast_lz : 0);
    // the full path after its chain: a grammar that applies checks the token; a rejected one is resampled with the
    // grammar before the chain (the same steps and RNG draws as the full path)
    auto finish_lz = [&](llama_token tok) -> llama_token {
        if (!lz || !grammar_should_apply(gsmpl)) {
            return tok;
        }
        llama_token_data       single_token_data       = { tok, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };
        llama_sampler_apply(grmr, &single_token_data_array);
        if (single_token_data_array.data[0].logit != -INFINITY) {
            return tok;
        }
        gsmpl->set_logits(ctx, idx);
        llama_sampler_apply(rbudget, &cur_p);
        llama_sampler_apply(grmr,    &cur_p);
        llama_sampler_apply(chain,   &cur_p);
        GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");
        return cur_p.data[cur_p.selected].id;
    };

    // device-side top-k (llama_set_logits_topk): the greedy and top-k fast paths only need the k largest logits
    if (greedy || topk_fast > 0) {
        const int32_t want = greedy ? 1 : topk_fast;
        thread_local std::vector<int32_t> tk_ids;
        thread_local std::vector<float>   tk_vals;
        tk_ids.resize(want);
        tk_vals.resize(want);
        if (!llama_get_sampled_logits_ith(ctx, idx) && !llama_get_sampled_probs_ith(ctx, idx) &&
                llama_get_logits_topk_ith(ctx, idx, tk_ids.data(), tk_vals.data(), want) == want) {
            if (greedy) {
                gsmpl->cur.resize(1);
                gsmpl->cur[0] = llama_token_data{tk_ids[0], tk_vals[0], 1.0f};
                cur_p = { gsmpl->cur.data(), 1, 0, false };
                return finish_lz(tk_ids[0]);
            }
            gsmpl->cur.resize(want);
            for (int32_t q = 0; q < want; ++q) {
                gsmpl->cur[q] = llama_token_data{tk_ids[q], tk_vals[q], 0.0f};
            }
            cur_p = { gsmpl->cur.data(), (size_t) want, -1, true };
            llama_sampler_apply(chain, &cur_p);
            return finish_lz(cur_p.data[cur_p.selected].id);
        }
    }

    if (greedy) {
        const float * logits = llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(logits != nullptr);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        const llama_token best = argmax_logits(logits, n_vocab);
        gsmpl->cur.resize(1);
        gsmpl->cur[0] = llama_token_data{best, logits[best], 1.0f};
        cur_p = { gsmpl->cur.data(), 1, 0, false };
        return finish_lz(best);
    }

    if (topk_fast > 0 && !llama_get_sampled_logits_ith(ctx, idx) && !llama_get_sampled_probs_ith(ctx, idx)) {
        const float * logits = llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(logits != nullptr);
        gsmpl->set_logits_topk(logits, llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))), topk_fast);
        llama_sampler_apply(chain, &cur_p);
        return finish_lz(cur_p.data[cur_p.selected].id);
    }

    gsmpl->set_logits(ctx, idx);

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    gsmpl->set_logits(ctx, idx);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

bool common_sampler_rs_ok(const struct common_sampler * gsmpl) {
    static const bool on = [] { const char * e = getenv("LLAMA_SPEC_RS"); return !e || atoi(e) != 0; }();
    return on && gsmpl != nullptr && !gsmpl->greedy && !gsmpl->greedy_lz && gsmpl->params.temp > 0.0f &&
        (gsmpl->topk_fast > 0 || gsmpl->topk_fast_lz > 0);
}

// the target's sampling distribution at idx through the top-k fast path: cur_p = the candidates left by the chain with
// their probabilities (the dist sampler normalizes them); false when the fast path cannot serve this position
static bool rs_target_dist(struct common_sampler * gsmpl, struct llama_context * ctx, int idx) {
    int32_t k = gsmpl->topk_fast;
    if (k == 0 && gsmpl->topk_fast_lz > 0) {
        const bool rb_pass = gsmpl->rbudget == nullptr || common_reasoning_budget_get_state(gsmpl->rbudget) != REASONING_BUDGET_FORCING;
        if (rb_pass && !grammar_should_apply(gsmpl)) {
            k = gsmpl->topk_fast_lz;
        }
    }
    if (k == 0 || llama_get_sampled_logits_ith(ctx, idx) || llama_get_sampled_probs_ith(ctx, idx)) {
        return false;
    }
    thread_local std::vector<int32_t> tk_ids;
    thread_local std::vector<float>   tk_vals;
    tk_ids.resize(k);
    tk_vals.resize(k);
    if (llama_get_logits_topk_ith(ctx, idx, tk_ids.data(), tk_vals.data(), k) == k) {
        gsmpl->cur.resize(k);
        for (int32_t q = 0; q < k; ++q) {
            gsmpl->cur[q] = llama_token_data{tk_ids[q], tk_vals[q], 0.0f};
        }
        gsmpl->cur_p = { gsmpl->cur.data(), (size_t) k, -1, true };
    } else {
        const float * logits = llama_get_logits_ith(ctx, idx);
        if (logits == nullptr) {
            return false;
        }
        gsmpl->set_logits_topk(logits, llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))), k);
    }
    llama_sampler_apply(gsmpl->chain, &gsmpl->cur_p);
    return gsmpl->cur_p.size > 0 && gsmpl->cur_p.selected >= 0;
}

std::vector<llama_token> common_sampler_sample_and_accept_n_rs(struct common_sampler * gsmpl, struct llama_context * ctx,
        const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<common_draft_q> & dq, bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    std::uniform_real_distribution<double> uni(0.0, 1.0);

    for (size_t i = 0; i < draft.size(); i++) {
        if (is_replay) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }
        const common_draft_q * q = i < dq.size() && dq[i].n > 0 ? &dq[i] : nullptr;
        if (q == nullptr || !rs_target_dist(gsmpl, ctx, idxs[i])) {
            // exact match (a greedy draft, or a position the fast path cannot serve)
            const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], false);
            common_sampler_accept(gsmpl, id, true);
            result.push_back(id);
            if (draft[i] != id) {
                return result;
            }
            continue;
        }
        const llama_token_data_array & cur_p = gsmpl->cur_p;
        auto q_of = [&](llama_token t) -> double {
            for (int k = 0; k < q->n; ++k) {
                if (q->ids[k] == t) {
                    return q->p[k];
                }
            }
            return 0.0;
        };
        double p_d = 0.0;
        for (size_t c = 0; c < cur_p.size; ++c) {
            if (cur_p.data[c].id == draft[i]) {
                p_d = cur_p.data[c].p;
                break;
            }
        }
        const double q_d = q_of(draft[i]);
        if (q_d > 0.0 && uni(gsmpl->rs_rng) * q_d < p_d) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }
        // rejected: a token of the residual max(0, p - q), renormalized
        double z = 0.0;
        for (size_t c = 0; c < cur_p.size; ++c) {
            z += std::max(0.0, (double) cur_p.data[c].p - q_of(cur_p.data[c].id));
        }
        llama_token id = cur_p.data[cur_p.selected].id; // z == 0 only by rounding (p == q): the chain's own draw
        if (z > 0.0) {
            const double u = uni(gsmpl->rs_rng) * z;
            double run = 0.0;
            for (size_t c = 0; c < cur_p.size; ++c) {
                const double r = std::max(0.0, (double) cur_p.data[c].p - q_of(cur_p.data[c].id));
                if (r <= 0.0) {
                    continue;
                }
                id = cur_p.data[c].id;
                run += r;
                if (run >= u) {
                    break;
                }
            }
        }
        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[draft.size()], false);
    common_sampler_accept(gsmpl, id, true);
    result.push_back(id);

    return result;
}

static bool spec_stats_on() { static const bool on = getenv("LLAMA_SPEC_STATS") != nullptr; return on; }
struct spec_q_entry { int n = 0; int32_t ids[16]; float lg[16]; };
static float spec_tr_min_p = 0.05f, spec_tr_top_p = 0.95f;
static spec_q_entry g_spec_q[8];
void common_spec_stats_set_q(int pos, const int32_t * ids, const float * logits, int n) {
    if (!spec_stats_on() || pos < 0 || pos >= 8) {
        return;
    }
    n = std::min(n, 16);
    g_spec_q[pos].n = n;
    for (int k = 0; k < n; ++k) { g_spec_q[pos].ids[k] = ids[k]; g_spec_q[pos].lg[k] = logits[k]; }
}
static void spec_stats_add(const llama_token_data_array & cur_p, int pos, llama_token draft_tok, float temp) {
    static double s_greedy = 0, s_rs[3] = {0, 0, 0}, s_tr = 0; static long n = 0;
    const spec_q_entry & q = g_spec_q[pos];
    if (q.n == 0) {
        return;
    }
    // target p over its candidates (after the chain: dist set p)
    double p_d = 0.0;
    for (size_t i = 0; i < cur_p.size; ++i) {
        if (cur_p.data[i].id == draft_tok) { p_d = cur_p.data[i].p; }
    }
    s_greedy += p_d;
    // q = softmax(drafter logits / Td) over its top candidates, Td in {temp, 0.7 temp, 1.3 temp}
    const float tds[3] = { temp, 0.7f*temp, 1.3f*temp };
    for (int v = 0; v < 3; ++v) {
        const float td = std::max(tds[v], 1e-3f);
        double z = 0; double qv[16];
        for (int k = 0; k < q.n; ++k) { qv[k] = exp((q.lg[k] - q.lg[0])/td); z += qv[k]; }
        double acc = 0;
        for (int k = 0; k < q.n; ++k) {
            const double qk = qv[k]/z;
            double pk = 0;
            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == q.ids[k]) { pk = cur_p.data[i].p; break; }
            }
            acc += std::min(pk, qk);
        }
        s_rs[v] += acc;
    }
    {
        // q at T truncated like the target chain: min-p (relative to its max) and top-p over its own distribution
        const float td = std::max(temp, 1e-3f);
        double qv[16]; double z = 0;
        for (int k = 0; k < q.n; ++k) { qv[k] = exp((q.lg[k] - q.lg[0])/td); z += qv[k]; }
        int keep = q.n; double cum = 0;
        for (int k = 0; k < q.n; ++k) {
            if (qv[k]/qv[0] < spec_tr_min_p) { keep = k; break; }
            cum += qv[k]/z;
            if (cum >= spec_tr_top_p) { keep = k + 1; break; }
        }
        double z2 = 0; for (int k = 0; k < keep; ++k) z2 += qv[k];
        double acc = 0;
        for (int k = 0; k < keep; ++k) {
            double pk = 0;
            for (size_t i = 0; i < cur_p.size; ++i) { if (cur_p.data[i].id == q.ids[k]) { pk = cur_p.data[i].p; break; } }
            acc += std::min(pk, qv[k]/z2);
        }
        s_tr += acc;
    }
    n++;
    if (n % 500 == 0) {
        fprintf(stderr, "spec stats: %ld positions: greedy draft accept %.3f, rejection sampling %.3f (Td = T) %.3f (0.7 T) %.3f (1.3 T) %.3f (q truncated)\n",
                n, s_greedy/n, s_rs[0]/n, s_rs[1]/n, s_rs[2]/n, s_tr/n);
    }
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        if (spec_stats_on() && gsmpl->cur_p.size > 1) {
            spec_tr_min_p = gsmpl->params.min_p; spec_tr_top_p = gsmpl->params.top_p;
            spec_stats_add(gsmpl->cur_p, (int) i, draft[i], gsmpl->params.temp);
        }

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        if (draft[i] != id) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}
