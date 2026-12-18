//This is Concedo's shitty adapter for adding python bindings for llama

//Considerations:
//Don't want to use pybind11 due to dependencies on MSVCC
//ZERO or MINIMAL changes as possible to main.cpp - do not move their function declarations here!
//Leave main.cpp UNTOUCHED, We want to be able to update the repo and pull any changes automatically.
//No dynamic memory allocation! Setup structs with FIXED (known) shapes and sizes for ALL output fields
//Python will ALWAYS provide the memory, we just write to it.

#include <cmath>
#include <time.h>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include "kcpp_src/model_adapter.h"
#include "otherarch.h"
#include "llama.h"
#include <vector>
#include <sstream>
#include <map>
#include <cstdint>
#include <string>
#include <cctype>
#include <cstdlib>
#include <cfloat>
#include <locale>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <array>
#include <condition_variable>
#include <deque>
#include <limits>
#include <memory>
#include <thread>

#include "utils.h"
#include "webp_image.h"
#include "llmutils.h"
#include "kcpp_src/kcpp_backend.h"

#include "llama_v2.cpp"
#include "llama_v3.cpp"
#include "gptj_v1.cpp"
#include "gptj_v2.cpp"
#include "gptj_v3.cpp"
#include "gpt2_v1.cpp"
#include "gpt2_v2.cpp"
#include "gpt2_v3.cpp"
#include "rwkv_v2.cpp"
#include "rwkv_v3.cpp"
#include "neox_v2.cpp"
#include "neox_v3.cpp"
#include "mpt_v3.cpp"

#include "tools/mtmd/mtmd.h"
#include "tools/mtmd/mtmd-helper.h"
#include "common/speculative.h"
#include "common/chat.h"
#include "common/log.h"
#include "common/reasoning-budget.h"
#include "llama-grammar.h"
#include "vendor/stb/stb_image.h"
#include "otherarch/sdcpp/thirdparty/stb_image_resize.h"
#include "common/common.h"
#include "common/fit.h"
#include "common/ngram-map.h"
#include "ggml-rpc.h"
#include "llama-impl.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "friend/adapters.hpp"
#include "friend/prompt_cache.hpp"
#include "friend/steering.hpp"
#include "friend/spec_tuner.hpp"
#include "friend/suffix_draft.hpp"
#include "friend/serving_metrics.hpp"
#include "friend/kv_blocks.hpp"
#include "friend/paged_kv.hpp"
#include "llama-vocab.h"
#include "nlohmann/json.hpp"

//const
const int extra_context_handle_fragmentation = 128;
const int MEDIA_TOKEN_IDENTIFIER_A = -998; //alternate between both, changing when image changes
const int MEDIA_TOKEN_IDENTIFIER_B = -999;

//shared
std::string executable_path = "";
std::string lora_filename = "";
std::string mmproj_filename = "";
std::string draftmodel_filename = "";
int speculative_chunk_amt = 4; //do it in chunks of this many tokens
std::atomic<bool> generation_finished;
bool audio_multimodal_supported = false;
bool vision_multimodal_supported = false;
float last_process_time = 0;
float last_eval_time = 0;
int last_token_count = 0;
int last_input_count = 0;
int last_seed = -1;
int total_gens = 0;
int last_draft_success = 0;
int last_draft_failed = 0;
stop_reason last_stop_reason = stop_reason::INVALID;
std::vector<std::string> generated_tokens;
static int continuous_batching_slots = 0;
// friend.cpp: extra llama sequence ids per batch context, after the request slots, that
// /api/extra/score uses to evaluate continuations side by side (see friend_score_eval)
static const int FRIEND_SCORE_SEQS = 8;
static int64_t batch_kv_token_budget = 0;
static common_context_seq_rm_type batch_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
static int32_t batch_swa_size = 0;

static int friend_prefill_tokens = 0;
static int friend_ngram_draft = 0;
static int friend_suffix_draft = 0;
static int friend_schedule_tokens = 0;
static int friend_max_queued_requests = 0;
static float friend_kv_watermark = 0.0f;
static int friend_max_lora_profiles = 0;
static bool friend_disaggregated_prefill = false;

llama_grammar *  grammar = nullptr; //currently used grammar
llama_grammar_parser parsed_grammar;
static std::string current_grammar = "";

//return val: 0=fail, 1=(original ggml, alpaca), 2=(ggmf), 3=(ggjt)
static FileFormat file_format = FileFormat::BADFORMAT;
static FileFormatExtraMeta file_format_meta;

static gpt_vocab vocab;
static int32_t n_vocab = 0;

static gptj_v1_model gptj_ctx_v1;
static gptj_v2_model gptj_ctx_v2;
static gptj_model gptj_ctx_v3;

static gpt2_v1_model gpt2_ctx_v1;
static gpt2_v2_model gpt2_ctx_v2;
static gpt2_model gpt2_ctx_v3;

static gpt_neox_v2_model neox_ctx_v2;
static gpt_neox_model neox_ctx_v3;

static mpt_model mpt_ctx_v3;

static rwkv_v2_context * rwkv_ctx_v2 = nullptr;
static rwkv_context * rwkv_ctx_v3 = nullptr;

static llama_v2_context * llama_ctx_v2 = nullptr;
static llama_v3_context * llama_ctx_v3 = nullptr;
static llama_context * llama_ctx_v4 = nullptr;
static bool friend_init_batch_lanes(llama_model * model, llama_context_params params, int count);
static void friend_register_head_pools();
static bool friend_bind_default_profile_to_lanes();
static llama_context * draft_ctx = nullptr; //will remain null if speculative is unused
static common_speculative * draft_spec = nullptr; // llama.cpp speculative state for draft model / MTP drafting
static bool draft_is_mtp = false; // true for MTP/DFLASH/DSPARK paths that verify multiple target logits
static common_speculative_type draft_spec_type_active = COMMON_SPECULATIVE_TYPE_NONE;
// friend.cpp: true for a standalone arch=dspark drafter (not DSpark-in-DFlash). It
// conditions on target-layer features captured per position, which must stay in
// sync with the target KV across koboldcpp's prompt reuse -- see kcpp_dspark_rewind and the
// prompt-reuse sync before the prefill in gpttype_generate.
static bool draft_is_dspark_standalone = false;
static int kcpp_dspark_rewind(int n_keep);
static bool mtp_uses_spec_checkpoint = false;
static common_prompt_checkpoint mtp_spec_ckpt;
static llama_context * guidance_ctx = nullptr; //for classifier free guidance, will be null if unused

static mtmd_context * mtmd_ctx = nullptr; //for multimodal media
static std::vector<media_object> media_objects;
static std::vector<int> last_media_mem; //for storing dummy tokens that will be consumed by mtmd
static std::vector<int> media_object_token_counts; //per media object dummy token counts for inline placeholders
static std::string media_composite_image_signature = ""; //for identifying when the media changes, we need to invalidate the cache
static int current_media_identifier = MEDIA_TOKEN_IDENTIFIER_A;
static int vision_max_res = 2048;
static bool use_mrope = false;

// friend.cpp: encoder-side multimodal cache.  llama KV reuse cannot avoid the
// expensive image/audio encoder, so retain a small number of deep-copied mtmd
// chunks keyed by bytes plus encoder/preprocessing identity.  The limit is by
// media object count because mtmd owns opaque backend buffers whose byte size is
// not exposed through its public API.
struct multimodal_cache_entry {
    std::string key;
    std::vector<media_chunk> chunks;
    std::vector<int> chunk_start_seq;
    std::vector<int> chunk_end_seq;
    int token_count = 0;
    size_t encoded_bytes = 0;
    uint64_t last_used = 0;
};
static std::vector<multimodal_cache_entry> multimodal_cache;
static uint64_t multimodal_cache_tick = 0;
static uint64_t multimodal_cache_hits = 0;
static uint64_t multimodal_cache_misses = 0;
static uint64_t multimodal_cache_evictions = 0;
static size_t multimodal_cache_bytes = 0;
static std::mutex multimodal_cache_mutex;
static constexpr size_t MULTIMODAL_CACHE_LIMIT = 8;

static void free_media_chunks(std::vector<media_chunk> & chunks)
{
    for(auto & chunk : chunks) {
        if(chunk.mtmd_chunk) {
            mtmd_input_chunk_free(static_cast<mtmd_input_chunk *>(chunk.mtmd_chunk));
            chunk.mtmd_chunk = nullptr;
        }
    }
    chunks.clear();
}


static bool copy_media_chunks(const std::vector<media_chunk> & source, std::vector<media_chunk> & destination)
{
    destination.clear();
    destination.reserve(source.size());
    for(const auto & chunk : source) {
        media_chunk copy = chunk;
        copy.mtmd_chunk = chunk.mtmd_chunk
            ? mtmd_input_chunk_copy(static_cast<const mtmd_input_chunk *>(chunk.mtmd_chunk)) : nullptr;
        if(chunk.mtmd_chunk && !copy.mtmd_chunk) {
            free_media_chunks(destination);
            return false;
        }
        destination.push_back(copy);
    }
    return true;
}

static std::string multimodal_cache_key(const std::string & data, bool audio)
{
    const std::string identity = "mtmd-v1|" + std::to_string(reinterpret_cast<uintptr_t>(mtmd_ctx)) +
        "|max=" + std::to_string(vision_max_res) + "|audio=" + (audio ? "1" : "0") + "|" + data;
    return friend_cache::hash_hex(identity);
}

static void clear_multimodal_cache()
{
    std::lock_guard<std::mutex> lock(multimodal_cache_mutex);
    for(auto & entry : multimodal_cache) free_media_chunks(entry.chunks);
    multimodal_cache.clear();
    multimodal_cache_bytes = 0;
    multimodal_cache_tick = 0;
}

static multimodal_cache_entry * find_multimodal_cache(const std::string & key)
{
    for(auto & entry : multimodal_cache) {
        if(entry.key == key) {
            entry.last_used = ++multimodal_cache_tick;
            ++multimodal_cache_hits;
            return &entry;
        }
    }
    ++multimodal_cache_misses;
    return nullptr;
}

static void store_multimodal_cache(const std::string & key, const media_object & object, int token_count)
{
    multimodal_cache_entry entry;
    entry.key = key;
    entry.chunk_start_seq = object.chunk_start_seq;
    entry.chunk_end_seq = object.chunk_end_seq;
    entry.token_count = token_count;
    entry.last_used = ++multimodal_cache_tick;
    if(!copy_media_chunks(object.mediachunks, entry.chunks)) return;
    for(const auto & chunk : entry.chunks)
        if(chunk.encoded_embd) entry.encoded_bytes += chunk.encoded_embd->size() * sizeof(float);
    for(auto & old : multimodal_cache) {
        if(old.key == key) {
            multimodal_cache_bytes -= std::min(multimodal_cache_bytes, old.encoded_bytes);
            free_media_chunks(old.chunks);
            old = std::move(entry);
            multimodal_cache_bytes += old.encoded_bytes;
            return;
        }
    }
    if(multimodal_cache.size() >= MULTIMODAL_CACHE_LIMIT) {
        auto victim = std::min_element(multimodal_cache.begin(), multimodal_cache.end(),
            [](const auto & a, const auto & b) { return a.last_used < b.last_used; });
        multimodal_cache_bytes -= std::min(multimodal_cache_bytes, victim->encoded_bytes);
        free_media_chunks(victim->chunks);
        *victim = std::move(entry);
        multimodal_cache_bytes += victim->encoded_bytes;
        ++multimodal_cache_evictions;
    } else {
        multimodal_cache_bytes += entry.encoded_bytes;
        multimodal_cache.push_back(std::move(entry));
    }
}

static kcpp_params * kcpp_data = nullptr;
static int max_context_limit_at_load = 0;
static int n_past = 0;
static int debugmode = 0; //-1 = hide all, 0 = normal, 1 = showall
static bool is_quiet = false;
static std::vector<gpt_vocab::id> last_n_tokens;
static std::vector<gpt_vocab::id> current_context_tokens;
static std::vector<float> loaded_latest_logits; //do not use normally, this is only required when loading state happens and we need to override logits
static std::string loaded_latest_logits_head_key = ""; //friend.cpp: head that produced loaded_latest_logits

// friend.cpp: adapter profile state for the single-user (seq 0) path.
// friend_ctx_kv_key is the LoRA+cvec identity the *live* seq-0 KV was computed under;
// a request with a different identity must not reuse it.
static friend_adapters::profile friend_active_profile;
static std::string friend_ctx_kv_key = "";
// friend.cpp: steer_from (see friend_adapters::kv_scope). Only positions [0, limit) of the
// live seq-0 KV are computed under friend_ctx_kv_key; past it they carry this request's
// steering dose. SIZE_MAX between requests: friend_steer_tail_guard truncates the live
// KV back to the limit when a steer_from request ends, so no later request, idle snapshot
// or cache capture ever sees steered positions under the base key.
static size_t friend_ctx_kv_limit = SIZE_MAX;
static friend_adapters::kv_scope friend_active_scope; // this request's KV scope
static size_t friend_stale_logits_at = SIZE_MAX;      // KV length whose context logits are stale
static std::string friend_pending_pin;                // cache_pin deferred until the tail is cut
static std::string friend_logits_head_key = ""; // head that produced the context's current logits

// friend.cpp: tiered prompt cache (friend/prompt_cache.hpp) for the seq-0 path
static bool friend_cache_on = false;        // store configured and fast-forward available
static bool friend_cache_recurrent = false; // model state can't be truncated: only full-prefix reuse
static size_t friend_cache_capture_tokens = 512; // snapshot after prefilling at least this many new tokens
// friend.cpp: adaptive speculative draft length (friend/spec_tuner.hpp)
static friend_spec::tuner friend_tuner;
static bool friend_draft_adaptive = true;
static int friend_idle_ms = 300; // friend.cpp: idle-time snapshot delay (see friend_idle_worker), 0 disables
static int friend_round_k = 0; // draft length chosen for the current round
static std::string friend_cvec_dir = "";        // where built steering vectors are saved
static int friend_n_past_after_ff = 0;            // n_past right after cache restore + fast-forward
static std::vector<int> friend_checkpoints;       // absolute positions to snapshot at during this prefill (recurrent)

// Every context that runs on the main model and therefore must see the same adapters:
// the main context, the CFG guidance context and an MTP draft context (which shares the
// main model). A draft context on a *separate* draft model is deliberately excluded --
// the target's LoRAs/vectors don't fit it.
static std::vector<llama_context *> friend_model_contexts()
{
    std::vector<llama_context *> ctxs;
    if(!llama_ctx_v4)
    {
        return ctxs;
    }
    ctxs.push_back(llama_ctx_v4);
    const llama_model * main_model = llama_get_model(llama_ctx_v4);
    if(guidance_ctx && llama_get_model(guidance_ctx) == main_model)
    {
        ctxs.push_back(guidance_ctx);
    }
    if(draft_ctx && llama_get_model(draft_ctx) == main_model)
    {
        ctxs.push_back(draft_ctx);
    }
    return ctxs;
}
static size_t mem_per_token = 0;
static std::vector<float> logits;
static std::vector<int> smartcontext;
static float adaptive_p_weighted_sum = 0; //adaptive p sampling state vars
static float adaptive_p_total_weight = 0;
static std::vector<std::string> stop_sequence;
static std::vector<int> special_stop_sequence; //for stop sequences that don't have a string representation
static std::vector<std::string> banned_tokens;
static std::vector<int> banned_token_ids;
static std::vector<int> toolcall_prevented_ids; //temp ban these id for the first 3 tokens generated, to prevent empty replies
static std::vector<std::string> banned_phrases;
static std::unordered_multimap<gpt_vocab::id, std::vector<gpt_vocab::id>> dry_sequence_breakers; // Multi-mapping from first token of sequence to tail of sequence (tail is empty for a single token)
static std::vector<int> dry_repeat_count; // Indexed as last_n_tokens
static std::unordered_map<gpt_vocab::id, int> dry_max_token_repeat;
static std::vector<TopPicksData> top_picks_history;
static std::mutex top_picks_history_mtx;
static int remaining_tokens = 0;
static std::atomic<bool> early_abort = false;
static std::mutex concat_output_mtx;
static std::string concat_output = "";
static std::string concat_output_reader_copy_res = ""; //for gen response
static std::vector<logit_bias> logit_biases;
static bool add_bos_token = true; // if set to false, mmproj handling breaks. dont disable unless you know what you're doing
static bool load_guidance = false; //whether to enable cfg for negative prompts
static bool check_slowness = false; //will display a suggestion to use highpriority if slow
static bool showed_rnn_warning = false;
static bool highpriority = false;
static int rnn_reusable_slot_idx = -1;
static int rnn_lifeboat_slot_idx = -1;
static bool rnn_lifeboat_hard_reserved = false;
static std::string overridden_jinja_template = ""; //if set, overrides jinja template

static int delayed_generated_tokens_limit = 0;
std::deque<std::string> delayed_generated_tokens; //for use with antislop sampling
static std::map<int,std::vector<int>> antislop_banned_token_ids; //first is the npast position, second is the array of banned ids at that index

static int savestate_limit = 0;
static std::vector<savestate_data> savestates;
static const int smartcache_rnn_lifeboat_min_prompt_tokens = 2048;
static const int smartcache_rnn_lifeboat_percent = 65;
static const int smartcache_rnn_lifeboat_extra_slot_min_user_slots = 4;

extern bool kcpp_permit_any_repack;
extern bool kcpp_pipeline_parallelism;
extern bool OldBPETokenizerMode;
extern int kcpp_extra_swa_padding;

inline bool IsNanCheck(float f)
{
    const unsigned int u = *(unsigned int*)&f;
    return (u&0x7F800000) == 0x7F800000 && (u&0x7FFFFF);    // Both NaN and qNan.
}

inline bool LogitsDuplicated(std::vector<float> & arr1, std::vector<float> & arr2)
{
    int compareQty = 5;
    if(arr1.size() < compareQty || arr2.size() < compareQty || arr1.size()!=arr2.size())
    {
        printf("\nError: Logit array sizes are bad!\n");
        return false;
    }
    for(int i=0;i<compareQty;++i)
    {
        if(arr1[i]!=arr2[i])
        {
            return false;
        }
    }
    return true;
}

static inline void log_callback_off(ggml_log_level level, const char* text, void*) {
    return;
}

static ggml_log_callback kcpp_original_log_callback = nullptr;
static void * kcpp_original_log_user_data = nullptr;

static void kcpp_log_callback(ggml_log_level level, const char * text, void *) {
    // The scheduler reports every reallocation at INFO level. Keep this
    // diagnostic available in verbose mode without flooding normal output.
    if (level == GGML_LOG_LEVEL_INFO && text &&
        strncmp(text, "sched_graph_realloc: graph reallocation:",
                sizeof("sched_graph_realloc: graph reallocation:") - 1) == 0 &&
        (debugmode != 1 || is_quiet)) {
        return;
    }
    kcpp_original_log_callback(level, text, kcpp_original_log_user_data);
}

static inline void kcpp_flush_log_output()
{
    common_log_flush(common_log_main());
    fflush(stdout);
    fflush(stderr);
}

static common_speculative_type speculative_draft_type_from_model(const llama_model * model)
{
    if(model == nullptr)
    {
        return COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE;
    }

    if(model->arch == LLM_ARCH_DFLASH)
    {
        return model->dspark_markov_w1 != nullptr ? COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
    }

    // friend.cpp: standalone DSpark drafters (PrismML arch=dspark) previously fell
    // through to draft-simple, which rejects their tokenizer-less vocab.
    if(model->arch == LLM_ARCH_DSPARK)
    {
        return COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
    }

    if(model->hparams.n_layer_nextn > 0)
    {
        return COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
    }

    return COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE;
}

static bool speculative_draft_type_verifies_all_logits(common_speculative_type type)
{
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP
        || type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH
        || type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
}

static bool speculative_draft_type_needs_preprocess_kv_rollback(common_speculative_type type)
{
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH
        || type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
}

// friend.cpp: block_size is the standalone dspark drafter's baked block length (0
// otherwise). That impl always decodes -- and requests logits for -- a full block
// per call regardless of the draft amount, so the output buffer must hold it.
static void speculative_apply_block_draft_output_limits(llama_context_params & ctx_params, common_speculative_type type, uint32_t block_size = 0)
{
    if(type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && type != COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        return;
    }

    const uint32_t per_seq = std::max<uint32_t>({1u, (uint32_t)(speculative_chunk_amt + 1), block_size});
    ctx_params.n_outputs_max = std::max<uint32_t>(ctx_params.n_outputs_max, per_seq);
    ctx_params.n_outputs_max_per_seq = std::max<uint32_t>(ctx_params.n_outputs_max_per_seq, per_seq);
}

static inline void string_trim_whitespace(std::string & s) {
    auto nul = std::find(s.begin(), s.end(), '\0'); //remove everything after the first NUL
    if (nul != s.end()) {
        s.erase(nul, s.end());
    }
    if (s.empty()) return;
    // trim leading whitespace
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](unsigned char ch) { return !std::isspace(ch); }));
    // trim trailing whitespace
    s.erase(std::find_if(s.rbegin(), s.rend(), [](unsigned char ch) { return !std::isspace(ch); }).base(), s.end());
}

static std::string FileFormatTokenizeID(int id, FileFormat file_format, bool return_special = false)
{
    if(id<0)
    {
        return ""; //placeholder IDs cannot be tokenized!
    }
    if (file_format == FileFormat::GGML || file_format == FileFormat::GGHF || file_format == FileFormat::GGJT || file_format == FileFormat::GGJT_2)
    {
        return std::string(llama_v2_token_to_str(llama_ctx_v2, id));
    }
    else if (file_format == FileFormat::GGJT_3)
    {
        return std::string(llama_v3_token_to_str(llama_ctx_v3, id));
    }
    else if(file_format == FileFormat::GGUF_GENERIC)
    {
        return std::string(common_token_to_piece(llama_ctx_v4, id, return_special));
    }
    else
    {
        return vocab.id_to_token[id];
    }
}

static void TokenizeString(const std::string & str_to_tokenize, std::vector<int> & output_tokens, FileFormat file_format, bool add_bos)
{
    if (file_format == FileFormat::GGML || file_format == FileFormat::GGHF || file_format == FileFormat::GGJT || file_format == FileFormat::GGJT_2  || file_format == FileFormat::GGJT_3 || file_format == FileFormat::GGUF_GENERIC)
    {
        if(file_format == FileFormat::GGHF || file_format == FileFormat::GGJT || file_format == FileFormat::GGJT_2 )
        {
            output_tokens = ::llama_v2_tokenize(llama_ctx_v2, str_to_tokenize, add_bos);
        }
        else if (file_format == FileFormat::GGML)
        {
            output_tokens = ::legacy_llama_v2_tokenize(llama_ctx_v2, str_to_tokenize, add_bos);
        }
        else if (file_format == FileFormat::GGJT_3)
        {
            output_tokens = ::llama_v3_tokenize(llama_ctx_v3, str_to_tokenize, add_bos);
        }
        else
        {
            output_tokens = ::common_tokenize(llama_ctx_v4, str_to_tokenize, add_bos, true);
            if(add_bos)
            {
                const llama_vocab * tmpvocab = llama_model_get_vocab(llama_get_model(llama_ctx_v4));
                llama_token bostoadd = llama_vocab_bos(tmpvocab);
                if(bostoadd != LLAMA_TOKEN_NULL) //if bos does not exist, do not add it
                {
                    if(output_tokens.size()==0)
                    {
                        output_tokens.push_back(bostoadd);
                    }
                    else
                    {
                        if(output_tokens[0]!=bostoadd)
                        {
                            output_tokens.insert(output_tokens.begin(), 1, bostoadd);
                        }
                    }
                }
            }
        }
    }
    else
    {
        // tokenize the prompt
        output_tokens = ::gpt_tokenize(vocab, str_to_tokenize);
    }
}
static int GetEosID(FileFormat file_format, int32_t n_vocab)
{
    unsigned int eosID = 0;

    if(file_format == FileFormat::GGML || file_format == FileFormat::GGHF || file_format == FileFormat::GGJT || file_format == FileFormat::GGJT_2 || file_format == FileFormat::GGJT_3 || file_format == FileFormat::GGUF_GENERIC)
    {
        if(file_format == FileFormat::GGUF_GENERIC)
        {
            const llama_vocab * tmpvocab = llama_model_get_vocab(llama_get_model(llama_ctx_v4));
            eosID = llama_vocab_eos(tmpvocab);
        }
        else if(file_format == FileFormat::GGJT_3)
        {
            eosID = llama_v3_token_eos();
        }
        else
        {
            eosID = llama_v3_token_eos();
        }
    }
    else
    {
        if (file_format == FileFormat::GPT2_1 ||
        file_format == FileFormat::GPT2_2 ||
        file_format == FileFormat::GPT2_3 ||
        file_format == FileFormat::GPT2_4 ||
        file_format == FileFormat::GPTJ_1 ||
        file_format == FileFormat::GPTJ_2 ||
        file_format == FileFormat::GPTJ_3 ||
        file_format == FileFormat::GPTJ_4 ||
        file_format == FileFormat::GPTJ_5)
        {
            eosID = 50256;
            if (n_vocab <= eosID)
            {
                //special case, starcoder models use ID 0 for EOS
                eosID = 0;
            }
        }

        if (file_format == FileFormat::RWKV_1 ||
            file_format == FileFormat::RWKV_2 ||
            file_format == FileFormat::NEOX_1 ||
            file_format == FileFormat::NEOX_2 ||
            file_format == FileFormat::NEOX_3 ||
            file_format == FileFormat::NEOX_4 ||
            file_format == FileFormat::NEOX_5 ||
            file_format == FileFormat::NEOX_6 ||
            file_format == FileFormat::NEOX_7 ||
            file_format == FileFormat::MPT_1)
        {
            eosID = 0;
        }
    }
    return eosID;
}

static std::vector<int> GetEogIDs(FileFormat file_format, int32_t n_vocab)
{
    std::vector<int> alleogs;
    int eos = GetEosID(file_format, n_vocab);
    if(file_format == FileFormat::GGUF_GENERIC)
    {
        const llama_vocab * tmpvocab = llama_model_get_vocab(llama_get_model(llama_ctx_v4));
        int eot = llama_vocab_eot(tmpvocab);
        std::set<int> eogs = tmpvocab->get_eogs();
        if (eot >= 0) {
            eogs.insert(eot);
        }
        if (eos >= 0) {
            eogs.insert(eos);
        }
        alleogs = std::vector<int>(eogs.begin(), eogs.end());
    } else {
        if (eos >= 0) {
            alleogs.push_back(eos);
        }
    }
    return alleogs;
}

static float LowestLogit(const std::vector<float> & logits)
{
    int topid = std::min_element(logits.begin(), logits.end()) - logits.begin();
    float v = logits[topid];
    return (v < 0 ? (v-8) : 0);
}
static float LowestLogit(const float *logits, size_t size)
{
    if (size == 0) {
        // Handle the case of an empty array
        return 0.0;
    }
    int topid = std::min_element(logits, logits + size) - logits;
    float v = logits[topid];
    return (v < 0 ? (v-8) : 0);
}

static std::string RemoveBell(const std::string & input) //removes the bell character
{
    std::string word2;
    std::remove_copy(input.begin(), input.end(), std::back_inserter(word2), '\a');
    return word2;
}

static std::string get_tok_vec_str(std::vector<int> &embd)
{
    std::string tmp = "";
    for (auto id : embd)
    {
        tmp += "'" + FileFormatTokenizeID(id, file_format, true) + " (" + std::to_string(id) + ")', ";
    }
    ::utreplace(tmp, "\n", "\\n");
    return tmp;
}
static void print_tok_vec_str(std::vector<int> &vec)
{
    printf("\n[%s]\n", get_tok_vec_str(vec).c_str());
}

bool allExtendedUnicode(const std::string& str) {
    if(str.size()==0)
    {
        return false;
    }
    for (unsigned char c : str) {
        if (c <= 127) {
            return false;
        }
    }
    return true;
}

std::string get_fitted_params_str(const llama_model_params & mparams, const llama_context_params & cparams)
{
    std::ostringstream out;
    out << "-c "    << cparams.n_ctx;
    out << " -ngl " << mparams.n_gpu_layers;
    size_t nd = llama_max_devices();
    while (nd > 1 && mparams.tensor_split[nd - 1] == 0.0f) {
        nd--;
    }
    if (nd > 1) {
        for (size_t id = 0; id < nd; id++) {
            if (id == 0) {
                out << " -ts ";
            }
            if (id > 0) {
                out << ",";
            }
            out << mparams.tensor_split[id];
        }
    }
    const size_t ntbo = llama_max_tensor_buft_overrides();
    for (size_t itbo = 0; itbo < ntbo && mparams.tensor_buft_overrides[itbo].pattern != nullptr; itbo++) {
        if (itbo == 0) {
            out << " -ot ";
        }
        if (itbo > 0) {
            out << ",";
        }
        out << mparams.tensor_buft_overrides[itbo].pattern << "=" << ggml_backend_buft_name(mparams.tensor_buft_overrides[itbo].buft);
    }
    return out.str();
}

static bool has_tensor_split(const float* ratios, int num_ratios, ggml_backend_t backend = nullptr)
{
    const int ratios_count = std::min(num_ratios, tensor_split_max);
    for (int i = 0; i < ratios_count; ++i) {
        if (ratios[i] != 0.0f) {
            return true;
        }
    }
    return false;
}

static size_t estimate_draft_autofit_tax_mb(
    const std::string & main_model_filename,
    const std::string & spec_model_filename,
    const llama_model_params & base_model_params,
    const llama_context_params & base_ctx_params,
    const float * draft_gpusplit,
    int draft_gpulayers,
    bool use_mtp)
{
    const bool has_draft_model = spec_model_filename != "";
    if(!has_draft_model && !use_mtp)
    {
        return 0;
    }

    llama_model_params draft_model_params = llama_model_default_params();
    llama_context_params draft_ctx_params = llama_context_default_params();

    draft_model_params.load_mode = base_model_params.load_mode;
    draft_model_params.lazy_mode = base_model_params.lazy_mode;
    draft_model_params.n_gpu_layers = has_draft_model ? draft_gpulayers : 0;
    draft_model_params.devices = base_model_params.devices;
    draft_model_params.main_gpu = base_model_params.main_gpu;
    draft_model_params.split_mode = llama_split_mode::LLAMA_SPLIT_MODE_LAYER;
    draft_model_params.load_mtp = true;

    draft_ctx_params.n_ctx = base_ctx_params.n_ctx;
    draft_ctx_params.offload_kqv = base_ctx_params.offload_kqv;
    draft_ctx_params.kv_unified = base_ctx_params.kv_unified;
    draft_ctx_params.n_batch = base_ctx_params.n_batch;
    draft_ctx_params.n_ubatch = base_ctx_params.n_ubatch;
    draft_ctx_params.n_threads = base_ctx_params.n_threads;
    draft_ctx_params.n_threads_batch = base_ctx_params.n_threads_batch;
    draft_ctx_params.flash_attn_type = base_ctx_params.flash_attn_type;
    draft_ctx_params.type_k = base_ctx_params.type_k;
    draft_ctx_params.type_v = base_ctx_params.type_v;
    draft_ctx_params.swa_full = base_ctx_params.swa_full;
    draft_ctx_params.n_rs_seq = 0;

    if(has_tensor_split(draft_gpusplit, tensor_split_max)) {
        draft_model_params.tensor_split = draft_gpusplit;
    }

    const char * estimate_model_path = has_draft_model ? spec_model_filename.c_str() : main_model_filename.c_str();
    bool measure_model_bytes = true;
    common_speculative_type draft_spec_type_estimate = !has_draft_model && use_mtp ? COMMON_SPECULATIVE_TYPE_DRAFT_MTP : COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE;
    uint32_t draft_block_size_estimate = 0;

    //mute logs for the fitting stuff first
    auto oldverbosity = common_log_get_verbosity_thold();
    ggml_log_callback currlogger;
    void * curruserdat;
    llama_log_get(&currlogger, &curruserdat);
    llama_log_set(log_callback_off, nullptr);
    common_log_set_verbosity_thold(GGML_LOG_LEVEL_NONE);
    bool logs_muted = true;

    if(has_draft_model)
    {
        llama_model_params draft_probe_params = draft_model_params;
        draft_probe_params.no_alloc = true;
        draft_probe_params.load_mode = LLAMA_LOAD_MODE_NONE;

        llama_model * draft_probe = llama_model_load_from_file(spec_model_filename.c_str(), draft_probe_params);
        if(draft_probe != nullptr)
        {
            draft_spec_type_estimate = speculative_draft_type_from_model(draft_probe);
            if(draft_probe->arch == LLM_ARCH_DSPARK) //friend.cpp: size the fit estimate like the real drafter context
            {
                draft_block_size_estimate = draft_probe->hparams.dspark_block_size;
            }
            llama_model_free(draft_probe);
        }
    }

    llama_model * ctx_other_model = nullptr;
    llama_context * ctx_other = nullptr;
    auto free_ctx_other = [&]() {
        if(ctx_other != nullptr)
        {
            llama_free(ctx_other);
            ctx_other = nullptr;
        }
        if(ctx_other_model != nullptr)
        {
            llama_model_free(ctx_other_model);
            ctx_other_model = nullptr;
        }

        if(logs_muted)
        {
            logs_muted = false;
            llama_log_set(currlogger, curruserdat);
            common_log_set_verbosity_thold(oldverbosity);
        }
    };

    if(has_draft_model)
    {
        llama_model_params ctx_other_model_params = base_model_params;
        ctx_other_model_params.no_alloc = true;
        ctx_other_model_params.load_mode = LLAMA_LOAD_MODE_NONE;

        ctx_other_model = llama_model_load_from_file(main_model_filename.c_str(), ctx_other_model_params);
        if(ctx_other_model != nullptr)
        {
            ctx_other = llama_init_from_model(ctx_other_model, base_ctx_params);
            if(ctx_other != nullptr)
            {
                draft_ctx_params.ctx_other = ctx_other;
            }
            else
            {
                llama_model_free(ctx_other_model);
                ctx_other_model = nullptr;
            }
        }
    }

    if(draft_spec_type_estimate == COMMON_SPECULATIVE_TYPE_DRAFT_MTP)
    {
        draft_ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        draft_ctx_params.n_seq_max = base_ctx_params.n_seq_max;
        draft_ctx_params.n_rs_seq = speculative_chunk_amt;
        draft_ctx_params.n_outputs_max = std::max<uint32_t>(1, base_ctx_params.n_seq_max); //match the real MTP draft context so the autofit tax doesn't over-reserve the draft compute buffer at n_batch*n_vocab (~2GB on large-vocab models like Gemma)
        measure_model_bytes = has_draft_model;
    }
    speculative_apply_block_draft_output_limits(draft_ctx_params, draft_spec_type_estimate, draft_block_size_estimate);

    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0;
    uint32_t hp_n_ctx_train = 0;
    uint32_t hp_n_expert = 0;
    common_device_memory_data_vec dmd;
    try
    {
        dmd = common_get_device_memory_data(
            estimate_model_path,
            &draft_model_params,
            &draft_ctx_params,
            devs,
            hp_ngl,
            hp_n_ctx_train,
            hp_n_expert,
            GGML_LOG_LEVEL_ERROR);
    }
    catch(...)
    {
        free_ctx_other();
        throw;
    }
    free_ctx_other();

    size_t total_bytes = 0;
    for(size_t i = 0; i < devs.size() && i < dmd.size(); ++i)
    {
        total_bytes += (measure_model_bytes ? dmd[i].model : 0) + dmd[i].context + dmd[i].compute;
    }
    return (total_bytes + 1024*1024 - 1) / (1024*1024);
}

// Find tokens that completely contain `str`, either as a single token, or as a sequence of tokens.
// It's important to use a hash map for head tokens because some models have many of them.
// For example, the Llama 3 tokenizer has 6570 tokens containing the period ('.') character.
// Single tokens are allowed to extend past `str` at the front and back. This is to allow, for
// instance, the token '.\n' to be a head for both '.' and '\n'. However if a head token
// begins a multi-token sequence, the head can only extend past `str` at the beginning. The
// tail tokens are generated by tokenizing the remainder.
// If max_tail_len is >= 0, the maximum token length of a tail sequence is clamped to this value.
static void GetOverlappingTokenSequences(const std::string& str, std::unordered_multimap<gpt_vocab::id, std::vector<gpt_vocab::id>>& token_sequences, int max_tail_len = -1) {
    bool isAllExtendedUnicode = allExtendedUnicode(str);
    for(int v=0;v<n_vocab;++v)
    {
        std::string word = FileFormatTokenizeID(v, file_format, true);
        if (word.find(str) != std::string::npos)
        {
            // The string is entirely contained within this single token.
            // Ensure that token_sequences only contains one key-value-pair with an empty value.
            auto its = token_sequences.equal_range(v);
            bool empty = false;
            for (auto it = its.first; it != its.second; ++it) {
                if (it->second.empty()) {
                    empty = true;
                    break;
                }
            }
            if (!empty) {
                token_sequences.emplace(v, std::vector<gpt_vocab::id>());
            }
        } else {
            // Check whether a prefix of the string overlaps with a suffix of the token.
            // Just do a naive O(N^2) search, since the worst case is limited by the
            // maximum character length of a token in the vocabulary.
            size_t word_len = word.size(), str_len = str.size();
            size_t pos = -1;
            while ((pos = word.find(str[0], pos + 1)) != std::string::npos) {
                bool match = true;
                size_t i;
                for (i = 1; i < str_len && i + pos < word_len; ++i) {
                    if (word[pos + i] != str[i]) {
                        match = false;
                        break;
                    }
                }
                if (match && !isAllExtendedUnicode) {
                    // We matched to the end of the string. Since `str` is not contained in `word`,
                    // there must be trailing letters in `str`.
                    std::vector<gpt_vocab::id> tokenization;
                    TokenizeString(str.substr(i), tokenization, file_format, false);
                    if (max_tail_len >= 0 && tokenization.size() > max_tail_len) {
                        tokenization.resize(max_tail_len);
                    }

                    // Ensure we don't already have a duplicate matching tokenization.
                    auto its = token_sequences.equal_range(v);
                    bool found = false;
                    for (auto it = its.first; it != its.second; ++it) {
                        if (tokenization == it->second) {
                            found = true;
                            break;
                        }
                    }
                    if (!found)
                    {
                        token_sequences.emplace(v, tokenization);
                    }
                }
            }
        }
    }
}

// Function to convert a UTF-8 encoded string to lowercase
static std::string toLowerCase(const std::string& str) {
    std::string result;
    std::locale loc;

    for (char ch : str) {
        result += std::tolower(ch, loc); // Use locale-aware tolower
    }

    return result;
}


bool ContextRewind(std::vector<int> &embd, std::vector<int> &current_context_tokens, int &n_past, std::vector<int> &last_n_tokens, const int amount_rewind)
{
    if(amount_rewind<=0 || current_context_tokens.size()==0)
    {
        return true; //do nothing
    }
    if(embd.size()>1)
    {
        printf("\nWARNING: Don't use context rewind when in batch processing phase!\n");
        return false;
    }
    bool is_recurrent = false;
    if(file_format==FileFormat::GGUF_GENERIC)
    {
        const llama_model * mdl = llama_get_model(llama_ctx_v4);
        if(llama_model_is_recurrent(mdl) || llama_model_is_hybrid(mdl))
        {
            is_recurrent = true;
        }
    }
    if(file_format == FileFormat::RWKV_1 || file_format==FileFormat::RWKV_2 || is_recurrent)
    {
        if(!showed_rnn_warning)
        {
            showed_rnn_warning = true;
            printf("\n!!!\nWARNING: RNN models do not support context rewind! Anti-Slop sampler will not work!\n!!!\n");
        }
        return false;
    }

    if (amount_rewind >= last_n_tokens.size())
    {
        last_n_tokens.clear();
    }
    else
    {
        last_n_tokens.resize(last_n_tokens.size() - amount_rewind);
    }

    {
        std::lock_guard<std::mutex> lock(top_picks_history_mtx);
        if(amount_rewind >= top_picks_history.size())
        {
            top_picks_history.clear();
        }
        else
        {
            top_picks_history.resize(top_picks_history.size() - amount_rewind);
        }
    }

    if (amount_rewind >= current_context_tokens.size())
    {
        current_context_tokens.clear();
    }
    else
    {
        current_context_tokens.resize(current_context_tokens.size() - amount_rewind);
    }

    if (amount_rewind >= n_past)
    {
        n_past = 0;
    }
    else
    {
        n_past -= amount_rewind;
    }

    if (file_format == FileFormat::GGUF_GENERIC)
    {
        llama_memory_seq_rm(llama_get_memory(llama_ctx_v4), 0, n_past, -1);
        if(draft_ctx)
        {
            llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, n_past, -1);
        }
        kcpp_dspark_rewind(n_past); //friend.cpp
    }

    embd.clear();
    if(current_context_tokens.size()>0)
    {
        embd.push_back(current_context_tokens[current_context_tokens.size()-1]);
    }
    return true;
}

const char * kcpp_print_system_info(void) {
    ggml_cpu_init(); // some ARM features are detected at runtime

    static std::string s;

    s  = "";
    s += "AVX = "         + std::to_string(ggml_cpu_has_avx())         + " | ";
    s += "AVX_VNNI = "    + std::to_string(ggml_cpu_has_avx_vnni())    + " | ";
    s += "AVX2 = "        + std::to_string(ggml_cpu_has_avx2())        + " | ";
    s += "AVX512 = "      + std::to_string(ggml_cpu_has_avx512())      + " | ";
    s += "AVX512_VBMI = " + std::to_string(ggml_cpu_has_avx512_vbmi()) + " | ";
    s += "AVX512_VNNI = " + std::to_string(ggml_cpu_has_avx512_vnni()) + " | ";
    s += "AVX512_BF16 = " + std::to_string(ggml_cpu_has_avx512_bf16()) + " | ";
    s += "AMX_INT8 = "    + std::to_string(ggml_cpu_has_amx_int8())    + " | ";
    s += "FMA = "         + std::to_string(ggml_cpu_has_fma())         + " | ";
    s += "NEON = "        + std::to_string(ggml_cpu_has_neon())        + " | ";
    s += "SVE = "         + std::to_string(ggml_cpu_has_sve())         + " | ";
    s += "ARM_FMA = "     + std::to_string(ggml_cpu_has_arm_fma())     + " | ";
    s += "F16C = "        + std::to_string(ggml_cpu_has_f16c())        + " | ";
    s += "FP16_VA = "     + std::to_string(ggml_cpu_has_fp16_va())     + " | ";
    s += "RISCV_VECT = "  + std::to_string(ggml_cpu_has_riscv_v())     + " | ";
    s += "WASM_SIMD = "   + std::to_string(ggml_cpu_has_wasm_simd())   + " | ";
    s += "SSE3 = "        + std::to_string(ggml_cpu_has_sse3())        + " | ";
    s += "SSSE3 = "       + std::to_string(ggml_cpu_has_ssse3())       + " | ";
    s += "VSX = "         + std::to_string(ggml_cpu_has_vsx())         + " | ";
    s += "MATMUL_INT8 = " + std::to_string(ggml_cpu_has_matmul_int8()) + " | ";
    s += "LLAMAFILE = "   + std::to_string(ggml_cpu_has_llamafile())   + " | ";

    return s.c_str();
}

static bool speculative_state_setup(llama_context * main_ctx, const llama_context_params & draft_ctx_params, int draft_gpulayers, common_speculative_type type)
{
    friend_tuner.reset(speculative_chunk_amt); //friend.cpp: fresh cost/acceptance estimates per draft setup
    friend_tuner.debug = getenv("FRIEND_DEBUG_SPEC") != nullptr;

    common_params_speculative spec_params;
    spec_params.types = { type };
    spec_params.draft.ctx_tgt = main_ctx;
    spec_params.draft.ctx_dft = draft_ctx;
    spec_params.draft.n_max = speculative_chunk_amt;
    spec_params.draft.n_min = 0;
    spec_params.draft.p_min = 0.0f;
    spec_params.draft.backend_sampling = true;
    spec_params.draft.n_gpu_layers = draft_gpulayers;
    spec_params.draft.cache_type_k = draft_ctx_params.type_k;
    spec_params.draft.cache_type_v = draft_ctx_params.type_v;

    try
    {
        draft_spec = common_speculative_init(spec_params, 1);
    }
    catch(const std::exception & e)
    {
        common_log_flush(common_log_main());
        printf("Error: failed to initialize speculative decoding state: %s\n", e.what());
        llama_free(draft_ctx);
        draft_ctx = nullptr;
        draft_is_mtp = false;
        draft_spec_type_active = COMMON_SPECULATIVE_TYPE_NONE;
        return false;
    }

    if(draft_spec == nullptr)
    {
        common_log_flush(common_log_main());
        printf("Error: failed to initialize speculative decoding state.\n");
        llama_free(draft_ctx);
        draft_ctx = nullptr;
        draft_is_mtp = false;
        draft_spec_type_active = COMMON_SPECULATIVE_TYPE_NONE;
        return false;
    }
    draft_spec_type_active = type;
    return true;
}

static void mtp_decoding_setup(llama_model * main_model, llama_context * main_ctx, const llama_context_params & base_ctx_params)
{
    if(main_model == nullptr || main_model->hparams.n_layer_nextn <= 0)
    {
        printf("Warning: --usemtp was enabled, but this model does not expose built-in MTP layers. MTP will not be used.\n");
        draft_is_mtp = false;
        return;
    }

    llama_context_params mtp_ctx_params = base_ctx_params;
    // Match upstream: only the target context owns an expert cache.
    mtp_ctx_params.moe_cache_size = 0;
    mtp_ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    mtp_ctx_params.ctx_other = main_ctx;
    mtp_ctx_params.n_rs_seq = 0;
    mtp_ctx_params.n_outputs_max = std::max<uint32_t>(1, mtp_ctx_params.n_seq_max);

    printf("\nAttempting to create built-in MTP context from the main model.\n");
    draft_ctx = llama_init_from_model(main_model, mtp_ctx_params);
    if(draft_ctx == nullptr)
    {
        printf("Error: failed to create built-in MTP context. MTP will not be used!\n");
        draft_is_mtp = false;
        return;
    }

    draft_is_mtp = true;
    speculative_state_setup(main_ctx, mtp_ctx_params, -1, COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
}

// friend.cpp: a standalone dspark drafter conditions on the outputs of several
// target layers (its GGUF's dspark.target_layers), captured for every target
// position. Engage that capture on the target context and prove the target graph
// can actually produce it: only some architectures build the capture tensor
// (qwen35 at the time of writing), and on the rest every target decode would fail
// with -1 mid-generation. A one-token probe decode fails fast here instead.
static bool kcpp_dspark_enable_capture(llama_context * main_ctx, const llama_model * draftmodel)
{
    const auto & hp = draftmodel->hparams;
    std::vector<int32_t> layer_ids;
    for(uint32_t i = 0; i < hp.n_dspark_target_layers; ++i)
    {
        layer_ids.push_back((int32_t) hp.dspark_target_layers[i]);
    }
    if(layer_ids.empty())
    {
        printf("Error: DSpark draft model lists no target layers to capture.\n");
        return false;
    }
    try
    {
        llama_set_capture_layers(main_ctx, layer_ids.data(), layer_ids.size());
    }
    catch(const std::exception & e)
    {
        printf("Error: DSpark target layers do not fit the main model (%s).\n", e.what());
        llama_set_capture_layers(main_ctx, nullptr, 0);
        return false;
    }

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(main_ctx));
    llama_token probe_tok = llama_vocab_bos(vocab);
    if(probe_tok < 0)
    {
        probe_tok = 0;
    }
    llama_batch probe = llama_batch_init(1, 0, 1);
    probe.n_tokens = 1;
    probe.token[0] = probe_tok;
    probe.pos[0] = 0;
    probe.n_seq_id[0] = 1;
    probe.seq_id[0][0] = 0;
    probe.logits[0] = true;
    const int32_t rc = llama_decode(main_ctx, probe);
    const bool captured = rc == 0 && llama_get_embeddings_capture_ith(main_ctx, 0) != nullptr;
    llama_batch_free(probe);
    llama_memory_clear(llama_get_memory(main_ctx), true);
    if(!captured)
    {
        printf("Error: this main model's architecture (%s) cannot provide the per-layer hidden states a DSpark drafter needs.\n",
            llm_arch_name(llama_get_model(main_ctx)->arch));
        llama_set_capture_layers(main_ctx, nullptr, 0);
        return false;
    }
    return true;
}

// friend.cpp: keep the dspark drafter's captured features in step with the target
// KV. Call wherever the target KV is truncated to n_keep (0 = cleared). Returns the
// end of the prefix the drafter can condition on, or -1 if not a standalone dspark.
static int kcpp_dspark_rewind(int n_keep)
{
    if(!draft_is_dspark_standalone || draft_spec == nullptr)
    {
        return -1;
    }
    return common_speculative_friend_rewind(draft_spec, 0, n_keep);
}

//loads a model for speculative decoding.
static void speculative_decoding_setup(std::string spec_model_filename, llama_context * main_ctx, const llama_model_params & base_model_params, const llama_context_params & base_ctx_params, int base_n_vocab, const float * draft_gpusplit, int draft_gpulayers)
{
    llama_model_params draft_model_params = llama_model_default_params();
    llama_context_params draft_ctx_params = llama_context_default_params();

    draft_model_params.load_mode = base_model_params.load_mode;
    draft_model_params.lazy_mode = base_model_params.lazy_mode;
    draft_model_params.n_gpu_layers = draft_gpulayers; //layers offload the speculative model.
    draft_model_params.devices = base_model_params.devices;
    draft_model_params.load_mtp = true;
    draft_ctx_params.n_ctx = base_ctx_params.n_ctx;
    draft_ctx_params.offload_kqv = base_ctx_params.offload_kqv;
    draft_model_params.main_gpu = base_model_params.main_gpu;
    draft_model_params.split_mode = llama_split_mode::LLAMA_SPLIT_MODE_LAYER;
    draft_ctx_params.kv_unified = base_ctx_params.kv_unified;

    if(has_tensor_split(draft_gpusplit, tensor_split_max)) {
        printf("\nApplying Draft GPU Split...\n");
        draft_model_params.tensor_split = draft_gpusplit;
    }
    draft_ctx_params.n_batch = base_ctx_params.n_batch;
    draft_ctx_params.n_ubatch = base_ctx_params.n_ubatch;
    draft_ctx_params.n_threads = base_ctx_params.n_threads;
    draft_ctx_params.n_threads_batch =  base_ctx_params.n_threads_batch;
    draft_ctx_params.flash_attn_type = base_ctx_params.flash_attn_type;
    draft_ctx_params.type_k = base_ctx_params.type_k;
    draft_ctx_params.type_v = base_ctx_params.type_v;
    draft_ctx_params.swa_full = base_ctx_params.swa_full;

    llama_model * draftmodel = nullptr;
    // friend.cpp: LLAMA_DSPARK_SHARED_HEAD=1 (same opt-in as PrismML's llama.cpp) lets a
    // standalone dspark drafter borrow the target's LM head instead of loading its own
    // n_vocab x n_embd copy. Other architectures ignore dspark_head_source. The target
    // head must be unscaled and dimension-matched; if not, the load throws and we retry
    // with the drafter's own head.
    const char * dspark_shared_head = std::getenv("LLAMA_DSPARK_SHARED_HEAD");
    if(dspark_shared_head && std::string(dspark_shared_head) == "1")
    {
        llama_model_params shared_params = draft_model_params;
        shared_params.dspark_head_source = llama_get_model(main_ctx);
        draftmodel = llama_model_load_from_file(spec_model_filename.c_str(), shared_params);
        if(draftmodel == nullptr)
        {
            printf("Warning: could not share the main model's LM head with the draft model, loading its own.\n");
        }
    }
    if(draftmodel == nullptr)
    {
        draftmodel = llama_model_load_from_file(spec_model_filename.c_str(), draft_model_params);
    }
    if(draftmodel == nullptr)
    {
        printf("Error: failed to load speculative decoding draft model '%s'\n", spec_model_filename.c_str());
        printf("Speculative Decoding will not be used!\n");
        draft_is_mtp = false;
        return;
    }
    const common_speculative_type draft_spec_type = speculative_draft_type_from_model(draftmodel);
    draft_is_mtp = speculative_draft_type_verifies_all_logits(draft_spec_type);
    if(draft_spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP)
    {
        printf("Detected MTP draft head, using llama.cpp MTP speculative decoding.\n");
        draft_ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        draft_ctx_params.ctx_other = main_ctx;
        draft_ctx_params.n_rs_seq = speculative_chunk_amt;
        draft_ctx_params.n_outputs_max = base_ctx_params.n_seq_max; //draft-mtp generates tokens autoregressively (1 output per sequence per decode, looped up to n_max); cap outputs at n_seq instead of letting it default to n_batch, which sized the draft sampling buffer at n_batch*n_vocab (~2GB on large-vocab models like Gemma)
    }
    else if(draft_spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK && draftmodel->arch == LLM_ARCH_DSPARK)
    {
        // friend.cpp: standalone dspark (arch=dspark). Its impl decodes context chunks
        // plus a full block per call, so outputs >= block_size and a ubatch that can
        // hold at least one context row next to the block.
        const uint32_t block_size = draftmodel->hparams.dspark_block_size;
        printf("Detected standalone DSpark draft model (block size %u), using llama.cpp DSpark speculative decoding.\n", block_size);
        speculative_apply_block_draft_output_limits(draft_ctx_params, draft_spec_type, block_size);
        if(std::min(draft_ctx_params.n_batch, draft_ctx_params.n_ubatch) <= block_size)
        {
            printf("Error: batch size (%u) must exceed the DSpark block size (%u). Speculative decoding will not be used!\n",
                std::min(draft_ctx_params.n_batch, draft_ctx_params.n_ubatch), block_size);
            llama_model_free(draftmodel);
            draft_is_mtp = false;
            return;
        }
        if(!kcpp_dspark_enable_capture(main_ctx, draftmodel))
        {
            printf("Speculative Decoding will not be used!\n");
            llama_model_free(draftmodel);
            draft_is_mtp = false;
            return;
        }
        if(llama_model_is_hybrid(llama_get_model(main_ctx)) && llama_n_rs_seq(main_ctx) < (uint32_t) speculative_chunk_amt)
        {
            // the post-verify partial seq_rm would silently no-op and bake rejected
            // draft tokens into the recurrent state -- wrong output, so refuse
            printf("Error: hybrid main model has %u recurrent rollback slots but drafts of %d need rolling back. Speculative decoding will not be used!\n",
                llama_n_rs_seq(main_ctx), speculative_chunk_amt);
            llama_set_capture_layers(main_ctx, nullptr, 0);
            llama_model_free(draftmodel);
            draft_is_mtp = false;
            return;
        }
    }
    else if(draft_spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        printf("Detected DSpark draft model, using llama.cpp DSpark speculative decoding.\n");
        draft_ctx_params.ctx_other = main_ctx;
        speculative_apply_block_draft_output_limits(draft_ctx_params, draft_spec_type);
    }
    else if(draft_spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        printf("Detected DFlash draft model, using llama.cpp DFlash speculative decoding.\n");
        draft_ctx_params.ctx_other = main_ctx;
        speculative_apply_block_draft_output_limits(draft_ctx_params, draft_spec_type);
    }
    draft_ctx = llama_init_from_model(draftmodel, draft_ctx_params);
    if(draft_ctx == NULL)
    {
        printf("Error: failed to load speculative decoding draft model '%s'\n", spec_model_filename.c_str());
        printf("Speculative Decoding will not be used!\n");
        draft_is_mtp = false;
    }
    else
    {
        const llama_vocab * tmpvocab = llama_model_get_vocab(draftmodel);
        int draftvocab = llama_vocab_n_tokens(tmpvocab);
        llama_dspark_meta dspark_meta;
        if(draftmodel->arch == LLM_ARCH_DSPARK && llama_model_dspark_get_meta(draftmodel, &dspark_meta))
        {
            //friend.cpp: dspark ships no tokenizer (it uses the target's); its width is token_embd's row count
            draftvocab = (int) dspark_meta.n_vocab;
        }
        if(!draft_is_mtp && (llama_model_is_recurrent(draftmodel) || llama_model_is_hybrid(draftmodel)))
        {
            printf("Error: Speculative decoding cannot be used with Recurrent draft models!\n");
            llama_free(draft_ctx);
            draft_ctx = nullptr;
        }
        else if(draftvocab!=base_n_vocab)
        {
            if(debugmode==1)
            {
                printf("WARNING: Draft model vocab of (%d) does not match base vocab of (%d).\n",draftvocab,base_n_vocab);
            }
            else
            {
                int diff = abs(draftvocab-base_n_vocab);
                if(diff <= 256)
                {
                    //allow small differences to work
                    printf("WARNING: Draft model vocab of (%d) does not match base vocab of (%d).\nSpeculative decoding may malfunction!\n",draftvocab,base_n_vocab);
                } else {
                    printf("Error: Draft model vocab of (%d) is too different from base vocab of (%d). Speculative decoding cannot be used!\n",draftvocab,base_n_vocab);
                    printf("If you REALLY want to override this, run in --debugmode and this restriction will be disabled. However, you might encounter unwanted results!\n");
                    llama_free(draft_ctx);
                    draft_ctx = nullptr;
                    draft_is_mtp = false;
                }

            }
        }

        if(draft_ctx && draft_is_mtp)
        {
            speculative_state_setup(main_ctx, draft_ctx_params, draft_gpulayers, draft_spec_type);
            draft_is_dspark_standalone = (draft_spec != nullptr && draftmodel->arch == LLM_ARCH_DSPARK);
        }
        else if(draft_ctx)
        {
            speculative_state_setup(main_ctx, draft_ctx_params, draft_gpulayers, COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        }
    }
    if(draftmodel->arch == LLM_ARCH_DSPARK && !draft_is_dspark_standalone)
    {
        llama_set_capture_layers(main_ctx, nullptr, 0); //friend.cpp: drafter failed to come up, stop paying for the capture
    }
}

static int32_t kcpp_decode_main_and_spec(llama_context * main_ctx, llama_batch batch)
{
    const int32_t decode_status = llama_decode(main_ctx, batch);
    if(decode_status == 0 && draft_spec)
    {
        // friend.cpp: standalone dspark is excluded: its process() rewinds its drafter KV
        // *and* its staged features together when a batch starts before their end;
        // trimming only the KV here would desync the two.
        if(draft_ctx && !draft_is_dspark_standalone && batch.n_tokens > 0 && batch.n_seq_id[0] > 0 &&
            (llama_get_ctx_other(draft_ctx) != main_ctx || speculative_draft_type_needs_preprocess_kv_rollback(draft_spec_type_active)))
        {
            llama_memory_seq_rm(llama_get_memory(draft_ctx), batch.seq_id[0][0], batch.pos[0], -1);
        }
        // Callers provide text batches with explicit positions, sequence IDs and logits flags.
        GGML_ASSERT(batch.token && !batch.embd);
        common_batch spec_batch;
        for(int32_t i = 0; i < batch.n_tokens; ++i)
        {
            const int32_t idx = spec_batch.add(batch.token[i], batch.pos[i], batch.seq_id[i][0], batch.logits[i] != 0);
            for(int32_t s = 1; s < batch.n_seq_id[i]; ++s)
            {
                spec_batch.add_seq(idx, batch.seq_id[i][s]);
            }
        }
        if(!common_speculative_process(draft_spec, spec_batch))
        {
            kcpp_flush_log_output();
            printf("\nERROR: Speculative state update failed!\n");
            fflush(stdout);
            return -1;
        }
    }
    return decode_status;
}

static speculative_draft_result speculative_decoding_eval_chunk(llama_context * main_ctx, const llama_tokens & embd, const int & n_past)
{
    speculative_draft_result results;
    results.draft_success = false;
    if(embd.size()!=1 || draft_spec==nullptr)
    {
        printf("\nERROR: Speculative decoding applied to invalid batch!\n");
        return results;
    }

    std::vector<llama_token> drafted_ids;
    llama_tokens prompt_tokens;
    // friend.cpp: the adaptive tuner picks this round's draft length (see friend_round_k)
    const int n_draft_cap = friend_draft_adaptive ? std::max(1, friend_round_k) : speculative_chunk_amt;
    const int n_draft_max = std::min(n_draft_cap, std::max(0, remaining_tokens - 1));
    const auto t_draft0 = std::chrono::steady_clock::now();
    if(n_draft_max <= 0)
    {
        return results;
    }

    auto & dp = common_speculative_get_draft_params(draft_spec, 0);
    dp.drafting = true;
    dp.n_max = n_draft_max;
    dp.pos0 = n_past;
    dp.id_last = embd[0];
    dp.prompt = &prompt_tokens;
    dp.result = &drafted_ids;

    common_speculative_draft(draft_spec);
    results.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_draft0).count();
    if(drafted_ids.empty() && draft_is_dspark_standalone)
    {
        // friend.cpp: dspark declines to draft when its features don't cover the
        // prefix (e.g. after a multimodal batch it cannot capture). Rather than fail
        // the generation, verify just the pending token -- a plain decode that still
        // stages its features -- and report a zero-length draft.
        std::vector<llama_token> single = { embd[0] };
        kcpp_embd_batch batch = kcpp_embd_batch(single, n_past, use_mrope, true);
        if(kcpp_decode_main_and_spec(main_ctx, batch.batch) != 0)
        {
            return results;
        }
        if(mtp_uses_spec_checkpoint)
        {
            mtp_spec_ckpt.clear(); //nothing to roll back this round; don't leave a stale checkpoint armed
        }
        results.verify_tokens = single;
        results.verify_n_past = n_past;
        results.drafted_amount = 0;
        results.actual_logits.push_back(llama_get_logits_ith(main_ctx, 0));
        results.draft_success = true;
        return results;
    }
    if(drafted_ids.empty())
    {
        kcpp_flush_log_output();
        printf("\nERROR: Draft model produced no draft tokens!\n");
        fflush(stdout);
        return results;
    }

    std::vector<llama_token> real_embd;
    real_embd.reserve(drafted_ids.size() + 1);
    real_embd.push_back(embd[0]);
    for(size_t i = 0; i < drafted_ids.size(); ++i)
    {
        real_embd.push_back(drafted_ids[i]);
    }

    results.verify_tokens.assign(real_embd.begin(), real_embd.end());
    results.verify_n_past = n_past;

    if(mtp_uses_spec_checkpoint)
    {
        mtp_spec_ckpt.clear();
        mtp_spec_ckpt.update_pos(n_past,
            llama_memory_seq_pos_min(llama_get_memory(main_ctx), 0),
            llama_memory_seq_pos_max(llama_get_memory(main_ctx), 0));
        mtp_spec_ckpt.update_tgt(main_ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if(draft_ctx)
        {
            mtp_spec_ckpt.update_dft(draft_ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }
    }

    kcpp_embd_batch batch = kcpp_embd_batch(real_embd, n_past, use_mrope, true);
    const auto t_verify0 = std::chrono::steady_clock::now();
    const int32_t decode_status = kcpp_decode_main_and_spec(main_ctx, batch.batch);
    llama_synchronize(main_ctx); // friend.cpp: time the real compute, not an async launch
    results.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_verify0).count();
    if(decode_status != 0)
    {
        kcpp_flush_log_output();
        printf("\nERROR: Speculative verification failed! (code:%d)\n", decode_status);
        fflush(stdout);
        return results;
    }

    results.drafted_amount = drafted_ids.size();
    for(size_t i = 0; i < drafted_ids.size(); ++i)
    {
        results.draftids.push_back(drafted_ids[i]);
    }
    for(size_t i = 0; i < real_embd.size(); ++i)
    {
        results.actual_logits.push_back(llama_get_logits_ith(main_ctx, (int32_t)i));
    }
    results.draft_success = true;
    return results;
}

// KCPP SAMPLING FUNCTIONS
void sample_softmax(llama_token_data_array * cur_p, bool do_sort=true) {
    if(!(cur_p->size > 0))
    {
        throw std::runtime_error("No valid candidates during sampling. Current request aborted!");
    }
    GGML_ASSERT(cur_p->size > 0);
    // Sort the logits in descending order
    if (!cur_p->sorted && do_sort) {
        std::sort(cur_p->data, cur_p->data + cur_p->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.logit > b.logit;
        });
        cur_p->sorted = true;
    }
    float max_l = cur_p->data[0].logit;
    if (!cur_p->sorted) {
        for (size_t i = 1; i < cur_p->size; ++i) {
            max_l = std::max(max_l, cur_p->data[i].logit);
        }
    }
    float cum_sum = 0.0f;
    for (size_t i = 0; i < cur_p->size; ++i) {
        float p = expf(cur_p->data[i].logit - max_l);
        cur_p->data[i].p = p;
        cum_sum += p;
    }

    for (size_t i = 0; i < cur_p->size; ++i) {
        cur_p->data[i].p /= cum_sum;
    }
}

void sample_top_k(llama_token_data_array * cur_p, int32_t k) {
    // TODO: move bucket sort to separate function so that top_p/tail_free/typical/softmax first is equally fast
    // if (k >= (int32_t)cur_p->size) {
    //     return;
    // }

    if (k <= 0) {
        k = cur_p->size;
    }

    k = std::max(k, (int) 1); //min keep of 1
    k = std::min(k, (int) cur_p->size);

    // Sort scores in descending order
    if (!cur_p->sorted) {
        auto comp = [](const llama_token_data & a, const llama_token_data & b) {
            return a.logit > b.logit;
        };
        if (k <= 128) {
            std::partial_sort(cur_p->data, cur_p->data + k, cur_p->data + cur_p->size, comp);
        } else {
            constexpr int   nbuckets     = 128;
            constexpr float bucket_low   = -10.0f;
            constexpr float bucket_high  =  10.0f;
            constexpr float bucket_scale = nbuckets/(bucket_high - bucket_low);
            constexpr float bucket_inter = -bucket_low * bucket_scale;

            static thread_local std::vector<int> bucket_idx;
            static thread_local std::vector<int> histo;
            static thread_local std::vector<llama_token_data> tmp_tokens;
            static thread_local std::vector<llama_token_data*> bucket_ptrs;

            bucket_idx.resize(cur_p->size);
            histo.assign(nbuckets, 0);

            for (int i = 0; i < (int)cur_p->size; ++i) {
                const float val = cur_p->data[i].logit;
                int ib = int(bucket_scale * val + bucket_inter); //nbuckets * (val - bucket_low) / (bucket_high - bucket_low);
                ib = std::max(0, std::min(nbuckets-1, ib));
                bucket_idx[i] = ib;
                ++histo[ib];
            }
            int nhave = 0;
            int ib = nbuckets - 1;
            for ( ; ib >= 0; --ib) {
                nhave += histo[ib];
                if (nhave >= k) {
                    break;
                }
            }
            tmp_tokens.resize(nhave);
            auto * ptr = tmp_tokens.data();
            bucket_ptrs.clear();
            bucket_ptrs.reserve(nbuckets - ib);
            for (int j = nbuckets - 1; j >= ib; --j) {
                bucket_ptrs.push_back(ptr);
                ptr += histo[j];
            }
            for (int i = 0; i < (int)cur_p->size; ++i) {
                int j = bucket_idx[i];
                if (j >= ib) {
                    *bucket_ptrs[nbuckets-1-j]++ = cur_p->data[i];
                }
            }

            ptr = tmp_tokens.data();
            int ndone = 0;
            for (int j = nbuckets-1; j > ib; --j) {
                std::sort(ptr, ptr + histo[j], comp);
                ptr += histo[j];
                ndone += histo[j];
            }
            std::partial_sort(ptr, ptr + k - ndone, ptr + histo[ib], comp);

            std::memcpy(cur_p->data, tmp_tokens.data(), k*sizeof(llama_token_data));

        }
        cur_p->sorted = true;
    }
    cur_p->size = k;
}

struct KcppTokenRng {
    virtual ~KcppTokenRng() = default;
    virtual uint64_t next64() = 0;

    virtual double nextf() {
        uint64_t combined = next64();
        return (combined >> 11) * 0x1.0p-53;
    }
};

struct KcppLowBias32Rng : KcppTokenRng {
    uint32_t hashed_seed = 0;
    uint32_t position = 0;

    KcppLowBias32Rng(uint32_t seed) : hashed_seed(hash(seed)) {}

    static uint32_t hash(uint32_t x) {
        x ^= x >> 16; x *= 0x21f0aaad;
        x ^= x >> 15; x *= 0x735a2d97;
        x ^= x >> 15;
        return x;
    }

    uint32_t next32() {
        uint32_t val = hash(position ^ hashed_seed);
        position++;
        return val;
    }

    uint64_t next64() override {
        uint64_t lo = hash(position ^ ~hashed_seed);
        uint64_t hi = next32();
        return (hi << 32) | lo;
    }
};

struct BlueNoiseRng : KcppTokenRng {
    uint8_t bit_depth = 16;
    KcppTokenRng * source = nullptr;
    std::vector<std::array<int8_t, 2>> states;

    BlueNoiseRng(KcppTokenRng & source) : source(&source), states((1 << bit_depth) - 1) {
        reset_states();
    }

    uint32_t next32_white() {
        return (uint32_t) (source->next64() >> 32);
    }

    uint64_t next64_white() {
        return source->next64();
    }

    void reset_states() {
        static const int8_t tbl[10][2] = {
            { 0,  0}, { 0,  0}, { 0,  0},
            {-1,  0}, {-1,  0}, {-1,  0},
            { 0, -1}, { 0, -1},
            {-2,  0},
            {-1, -1},
        };

        for (auto & state : states) {
            uint32_t h = (uint32_t) (((uint64_t) next32_white() * 10) >> 32);
            state = { tbl[h][0], tbl[h][1] };
        }
    }

    uint16_t advance(uint32_t h) {
        uint32_t acc = 0;
        for (int level = 0; level < bit_depth; level++) {
            auto & s = states[(1 << level) - 1 + acc];

            int    out = (s[0] >= 0) ? 1 : 0;
            int8_t qe  = s[0] + (int8_t) (out ? -1 : 1);

            s[0] = s[1];
            s[1] = 0;
            s[(h >> (31 - level)) & 1 ? 0 : 1] += qe;

            acc = acc * 2 + out;
        }
        return (uint16_t) acc;
    }

    uint64_t next64() override {
        uint64_t r = next64_white();
        uint32_t val = advance((uint32_t) (r >> 32));
        return ((uint64_t) val << (64 - bit_depth)) | (r & ((UINT64_C(1) << (64 - bit_depth)) - 1));
    }
};

struct KcppMt19937Rng : KcppTokenRng {
    std::mt19937 & rng;

    KcppMt19937Rng(std::mt19937 & rng) : rng(rng) {}

    uint64_t next64() override {
        return ((uint64_t) rng() << 32) | (uint64_t) rng();
    }
};

llama_token sample_token(llama_token_data_array * candidates, std::mt19937 & rng, KcppTokenRng * sampler_rng = nullptr)
{
    sample_softmax(candidates);

    // friend.cpp: when a custom token RNG (e.g. blue-noise) is active, draw the
    // roll from it; otherwise fall back to upstream's plain mt19937 roll.
    double roll;
    if (sampler_rng) {
        roll = sampler_rng->nextf();
    } else {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        roll = dist(rng);
    }
    int idx = (int)candidates->size - 1;
    double cum_sum = 0.0;
    for (size_t i = 0; i < candidates->size; ++i) {
        cum_sum += candidates->data[i].p;
        if (roll <= cum_sum) {
            idx = (int)i;
            break;
        }
    }

    TopPicksData newpick;
    newpick.tokens.reserve(std::min((size_t) logprobs_max, candidates->size));
    newpick.tokenid.reserve(std::min((size_t) logprobs_max, candidates->size));
    newpick.logprobs.reserve(std::min((size_t) logprobs_max, candidates->size));
    newpick.p.reserve(std::min((size_t) logprobs_max, candidates->size));

    newpick.selected_token = FileFormatTokenizeID(candidates->data[idx].id, file_format, true);
    float rp1 = (candidates->data[idx].p<=0.0001?0.0001f:candidates->data[idx].p);
    float sprob = logf(rp1);
    sprob = (sprob > 999.0f?999.0f:sprob);
    sprob = (sprob < -999.0f?-999.0f:sprob);
    newpick.selected_logprob = sprob;
    newpick.selected_probability = candidates->data[idx].p;
    newpick.selected_tokenid = candidates->data[idx].id;
    for (size_t i = 0; (i < candidates->size && i<logprobs_max); ++i)
    {
        newpick.tokens.push_back(FileFormatTokenizeID(candidates->data[i].id, file_format, true));
        float rp2 = (candidates->data[i].p<=0.0001?0.0001f:candidates->data[i].p);
        float prob = logf(rp2);
        prob = (prob > 999.0f?999.0f:prob);
        prob = (prob < -999.0f?-999.0f:prob);
        newpick.logprobs.push_back(prob);
        newpick.p.push_back(candidates->data[i].p);
        newpick.tokenid.push_back(candidates->data[i].id);
    }

    {
        std::lock_guard<std::mutex> lock(top_picks_history_mtx);
        top_picks_history.push_back(newpick);
    }

    llama_token result = candidates->data[idx].id;
    return result;
}

llama_token sample_token_mirostat(int n_vocab, llama_token_data_array * candidates, std::mt19937 & rng, float tau, float eta, int m, float * mu, KcppTokenRng * sampler_rng = nullptr)
{
    float N = float(n_vocab);
    sample_softmax(candidates);
    // Estimate s_hat using the most probable m tokens
    float s_hat = 0.0;
    float sum_ti_bi = 0.0;
    float sum_ti_sq = 0.0;
    for (size_t i = 0; i < size_t(m - 1) && i < candidates->size - 1; ++i) {
        float t_i = logf(float(i + 2) / float(i + 1));
        float b_i = logf(candidates->data[i].p / candidates->data[i + 1].p);
        sum_ti_bi += t_i * b_i;
        sum_ti_sq += t_i * t_i;
    }
    s_hat = sum_ti_bi / sum_ti_sq;
    // Compute k from the estimated s_hat and target surprise value
    float epsilon_hat = s_hat - 1;
    float k = powf((epsilon_hat * powf(2, *mu)) / (1 - powf(N, -epsilon_hat)), 1 / s_hat);
    // Sample the next word X using top-k sampling
    sample_top_k(candidates, int(k));
    llama_token X = sample_token(candidates, rng, sampler_rng);    // Compute error as the difference between observed surprise and target surprise value
    size_t X_idx = std::distance(candidates->data, std::find_if(candidates->data, candidates->data + candidates->size, [&](const llama_token_data & candidate) {
        return candidate.id == X;
    }));
    float observed_surprise = -log2f(candidates->data[X_idx].p);
    float e = observed_surprise - tau;
    // Update mu using the learning rate and error
    *mu = *mu - eta * e;
    return X;
}

llama_token sample_token_mirostat_v2(llama_token_data_array * candidates, std::mt19937 & rng, float tau, float eta, float * mu, KcppTokenRng * sampler_rng = nullptr)
{
    sample_softmax(candidates);
    // Truncate the words with surprise values greater than mu
    candidates->size = std::distance(candidates->data, std::find_if(candidates->data, candidates->data + candidates->size, [&](const llama_token_data & candidate) {
        return -log2f(candidate.p) > *mu;
    }));

    if (candidates->size == 0) {
        candidates->size = 1;
    }

    // Normalize the probabilities of the remaining words
    sample_softmax(candidates);
    // Sample the next word X from the remaining words
    llama_token X = sample_token(candidates, rng, sampler_rng);

    // Compute error as the difference between observed surprise and target surprise value
    size_t X_idx = std::distance(candidates->data, std::find_if(candidates->data, candidates->data + candidates->size, [&](const llama_token_data & candidate) {
        return candidate.id == X;
    }));
    float observed_surprise = -log2f(candidates->data[X_idx].p);
    float e = observed_surprise - tau;
    // Update mu using the learning rate and error
    *mu = *mu - eta * e;
    return X;
}

// Top-a (remove all tokens that have softmax probability less than top_a*m^2 where m is the maximum softmax probability)
// top-a 0 is off (no effect)
void sample_top_a(llama_token_data_array * candidates, float a, size_t min_keep) {
    if (a <= 0.0f || candidates->size<=1) {
        return;
    }

    sample_softmax(candidates);

    // Compute the cumulative probabilities
    float maxprob = candidates->data[0].p;

    float threshold = a * maxprob * maxprob; //tokens with probs less than this are removed
    size_t last_idx = candidates->size;

    for (size_t i = 0; i < candidates->size; ++i) {
        // Go until we reach a value under the threshold
        float checkprob = candidates->data[i].p;
        if (checkprob < threshold && i >= min_keep) {
            last_idx = i;
            break;
        }
    }
    // printf("\n\nCandidates: %d, A:%f, MaxProb: %f, Threshold: %f, LastIdx: %d",candidates->size,a,maxprob,threshold,last_idx);
    // printf("\nCandidates: %f %f %f %f\n",candidates->data[0].p,candidates->data[1].p,candidates->data[2].p,candidates->data[3].p);

    // Resize the output vector to keep only the selected tokens
    candidates->size = last_idx;
}

void sample_xtc(llama_token_data_array * candidates, float xtc_threshold, float xtc_probability, std::mt19937 & rng)
{
    if (xtc_threshold > 0.5f || xtc_probability <= 0.0f || candidates->size <= 1) {
        return;
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float roll = dist(rng);
    if(roll>=xtc_probability) //if dice roll fails, skip xtc
    {
        return;
    }

    sample_softmax(candidates);

    //calculate how many tokens cross the xtc threshold
    size_t last_idx = candidates->size;
    for (size_t i = 0; i < candidates->size; ++i) {
        // Go until we reach a value under the threshold
        float checkprob = candidates->data[i].p;
        if (checkprob < xtc_threshold) {
            last_idx = i;
            break;
        }
    }

    if(last_idx>1) //if there are 2 or more viable candidates
    {
        if (debugmode==1 && !is_quiet) {
            printf("XTC penalties [");
        }
        // then remove all other tokens above threshold EXCEPT the least likely one
        for (size_t i = 0; i < last_idx - 1; ++i) {
            if (debugmode==1 && !is_quiet)
            {
                gpt_vocab::id token = candidates->data[i].id;
                std::string tokenizedstr = FileFormatTokenizeID(token, file_format);
                ::utreplace(tokenizedstr, "\n", "\\n");
                printf("%s(%s %.02f%%)", i == 0 ? "" : " ", RemoveBell(tokenizedstr).c_str(), 100.f * candidates->data[i].p);
            }
            candidates->data[i].logit -= 999.0f; //infinity gets wonky results downstream, this hack works well enough
        }
        if (debugmode==1 && !is_quiet) {
            printf("]\n");
        }
        candidates->sorted = false;

    }  //otherwise xtc does not do anything

    // printf("\n\nCandidates: %d, Threshold: %f, LastIdx: %d",candidates->size,xtc_threshold,last_idx);
    // printf("\nCandidates: %f %f %f %f\n",candidates->data[0].p,candidates->data[1].p,candidates->data[2].p,candidates->data[3].p);

}

void sample_dry(int n_ctx, int penalty_range, float penalty_multiplier, float penalty_base, int allowed_length, const std::unordered_multimap<gpt_vocab::id, std::vector<gpt_vocab::id>>& restart_sequences, llama_token_data_array * candidates) {
    if (penalty_multiplier <= 0.0f || penalty_base <= 0.0f) {
        return;
    }
    if (penalty_range <= 0 || penalty_range>n_ctx) {
        penalty_range = n_ctx;
    }
    auto last_n_repeat = std::min(std::min((int)current_context_tokens.size(), penalty_range), n_ctx);
    if (last_n_repeat <= allowed_length) {
        return;
    }
    const llama_token * last_tokens = current_context_tokens.data() + current_context_tokens.size() - last_n_repeat;

    dry_repeat_count.assign(last_n_repeat, 0);
    dry_max_token_repeat.clear();

    // Step 1: Look for restart sequences to limit the maximum repetition length.
    // Work backwards through the context looking for any token that begins a restart sequence.
    //
    // The collection `restart_sequences` is a mapping from a "head" token to all "tail"
    // sequences that together comprise a restart sequence. This allows us to quickly check
    // whether each token is the head of a complete sequence. Most restart sequences are actually
    // a single token, and for these the "tail" is an empty vector.
    //
    // If the token is a "head", test all restart sequences that begin with this token
    // (there will often only be one sequence for each token, but if sequences like 'aaaq1' and
    // 'aaa1' are used as restart strings, both could start with 'aaa' when tokenized). The
    // longest matching sequence (if any) is used to limit the maximum repetition length.
    //
    // Note that in the case case of a short sequence contained in a longer one, this might fail to
    // find the smallest value for `rep_limit`. For example, if 'amniotic' and 'ni' are both used as
    // restart sequences, 'ni' will be found first, and since it's shorter it will fail to suppress
    // 'otic'. This is a minor issue since fully contained restart sequences are likely to be rare.
    //
    // This is theoretically worst-case O(N^2) for arbitrary restart sequences, which is why we
    // have already clamped the maximum tail sequence length when generating `restart_sequences`.
    // With clamping, this scan is O(N) in the context length.

    int rep_limit = last_n_repeat;
    for (size_t i = 0; i < last_n_repeat; ++i) {
        size_t ix = last_n_repeat - 1 - i;
        auto its = restart_sequences.equal_range(last_tokens[ix]);
        if (its.first == restart_sequences.end()) {
            continue;
        }
        int longest_match = -1;
        for (auto it = its.first; it != its.second; ++it) {
            // Note that (*it) does not contain the head character, so seq_len will be
            // the restart sequence length minus 1.
            // In the common case of a single-token restart sequence, (*it) will be empty
            // and we will trivially match.
            int seq_len = (int)it->second.size();
            if (seq_len > longest_match && seq_len <= i) {
                bool match = true;
                for (size_t offset = 0; offset < seq_len; ++offset) {
                    // The +1 when indexing `last_tokens` is because we already matched the head.
                    if (it->second[offset] != last_tokens[ix + 1 + offset]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    longest_match = seq_len;
                }
            }
        }
        if (longest_match >= 0) {
            // We found a restart sequence starting `i` tokens from the end and continuing for
            // `longest_match` tokens.
            rep_limit = (int)i - longest_match;
            break;
        }
    }
    if (rep_limit <= allowed_length) {
        return;
    }

    // Step 2: Iterate in reverse over the last N tokens of the context, using the "Z-algorithm" (in
    // the reverse direction) to efficiently compute the positions and lengths of suffixes appearing
    // elsewhere in the context. We limit the suffix length to `rep_limit` to respect restart sequences.
    //
    // This algorithm is not currently documented on Wikipedia, but there is a clear description here:
    // https://ivanyu.me/blog/2014/10/15/z-algorithm/
    //
    // The code below is adapted from the public domain implementation by the same author here:
    // https://github.com/ivanyu/string-algorithms/blob/master/z_algorithm.py
    //
    // Example:
    // Last N tokens: a b c c b c y a b c
    // Repeat counts: 0 0 3 1 0 2 0 0 0 0
    //                    ^
    //   This `3` means that the last three tokens of the context (a b c) also appear here.
    //
    // This step is worst case O(N) since the Z-algorithm is linear, despite the appearance of nested
    // for/while loops. This can be seen by observing that the `lt` and `rt` bounds are set after each
    // repeated suffix is detected (i.e. after each while loop when n > 0). These bound variables
    // ensure that the inner while loops only examine each token in the context once as the outer
    // for loop iterates over the context.

    {
        const int last = last_n_repeat - 1;
        int rt = 0, lt = 0;

        for (int k = 1; k < last_n_repeat; ++k) {
            if (k > rt) {
                // If k is outside the current Z-box, do naive computation.
                int n = 0;
                while (n + k < last_n_repeat && last_tokens[last - n] == last_tokens[last - (n+k)]) {
                    ++n;
                }
                dry_repeat_count[last - k] = std::min(n, rep_limit);
                if (n > 0) {
                    lt = k;
                    rt = k+n-1;
                }
            } else {
                // If k is inside the current Z-box, consider two cases.

                int p = k - lt; // Pair index.
                int right_part_len = rt - k + 1;

                if (dry_repeat_count[last - p] < right_part_len) {
                    int n = std::min(dry_repeat_count[last - p], rep_limit);
                    dry_repeat_count[last - k] = n;
                } else {
                    int i = rt + 1;
                    while (i < last_n_repeat && last_tokens[last - i] == last_tokens[last - (i - k)]) {
                        i += 1;
                    }

                    int n = std::min(i - k, rep_limit);
                    dry_repeat_count[last - k] = n;

                    lt = k;
                    rt = i - 1;
                }
            }
        }
    }

    // Step 3: Iterate over dry_repeat_count and last_tokens, examining the maximum repeat length
    // that would be generated by emitting each new token that would extend a sequence.
    //
    // Following the same example as above:
    // Last N tokens: a b c c b c y a b c
    // Repeat counts: 0 0 3 1 0 2 0 0 0 0
    //
    // For each non-zero, look ahead one token. This token, if emitted, would extend the repetition.
    // c: 3 -> 4 (from `a b c` to `a b c c`)
    // b: 1 -> 2 (from `c` to `c b`)
    // y: 2 -> 3 (from `b c` to `b c y`)

    for (size_t i = 0; i < last_n_repeat - 1; ++i) {
        int repeat_len = dry_repeat_count[i];
        if (repeat_len >= allowed_length) {
            // This token ends a repeat, so the next token would continue one.
            // By convention, the value of `repeat_len` only includes the tokens currently
            // in the context, not the new token that would be added.
            gpt_vocab::id token = last_tokens[i + 1];
            // Track the maximum sequence ending in this token.
            const auto& it = dry_max_token_repeat.find(token);
            if (it == dry_max_token_repeat.end() || it->second < repeat_len) {
                dry_max_token_repeat[token] = repeat_len;
            }
        }
    }

    // Step 4: Apply logit penalties based on the maximum repeat length for relevant tokens.

    // Prevent floating point overflow in `pow(penalty_base, exponent)` by clamping to `max_exponent`.
    // Compute it from `penalty_base` and the approximate log of `std::numeric_limits<float>::max()`
    const float FLOAT_MAX_LOG = 88.7228391f;
    int max_exponent = 0;
    if (penalty_base > 1.000001f) {
        max_exponent = FLOAT_MAX_LOG / std::log(penalty_base);
    }

    if (debugmode==1 && !is_quiet && !dry_max_token_repeat.empty()) {
        printf("DRY penalties [");
    }
    size_t count = 0;
    for (const auto& kvp: dry_max_token_repeat) {
        gpt_vocab::id token = kvp.first;
        int repeat_exp = kvp.second - allowed_length;
        if (max_exponent > 0 && repeat_exp > max_exponent) {
            repeat_exp = max_exponent;
        }
        float penalty = penalty_multiplier * pow(penalty_base, repeat_exp);
        if (debugmode==1 && !is_quiet)
        {
            std::string tokenizedstr = FileFormatTokenizeID(token, file_format);
            ::utreplace(tokenizedstr, "\n", "\\n");
            printf("%s(%s %.02f)", count == 0 ? "" : " ", RemoveBell(tokenizedstr).c_str(), penalty);
        }
        candidates->data[token].logit -= penalty;
        ++count;
    }
    if(count>0)
    {
        candidates->sorted = false;
    }
    if (debugmode==1 && !is_quiet && !dry_max_token_repeat.empty()) {
        printf("]\n");
    }
}

inline void adaptive_p_update_history(float selected_token_prob, float & weighted_sum, float & total_weight, float adaptive_decay) {
    // decay controls how quickly history influence fades (0.0 to 0.99)
    weighted_sum = selected_token_prob + adaptive_decay * weighted_sum;
    total_weight = 1.0f + adaptive_decay * total_weight;
}

llama_token sample_adaptive_p(
float target,            // desired average probability (0..1), <=0 disables
float & weighted_sum,    // persistent EMA state
float & total_weight,    // persistent EMA state
llama_token_data_array * cur_p,
float adaptive_decay, std::mt19937 & rng, KcppTokenRng * sampler_rng = nullptr)
{
    const float width = 0.3;              // DISTRIBUTION_WIDTH
    const float peak_logit = 5.0;         // PEAK_LOGIT_VALUE
    const float inv_width = 1.0f / width; // INV_WIDTH

    if (target <= 0.0f || cur_p->size == 0) {
        return sample_token(cur_p, rng, sampler_rng);
    }

    // target is the desired average probability for selected tokens (0.0 to 1.0)
    // higher values favor more probable tokens (more stable and predictable)
    // lower values favor less probable tokens (more creative)

    sample_softmax(cur_p);

    // Save the filtered distribution used by Adaptive-P, not the raw vocabulary.
    // Keep token IDs because sample_token sorts the transformed logits.
    static thread_local std::vector<llama_token_data> original_candidates;
    original_candidates.assign(cur_p->data, cur_p->data + cur_p->size);

    // compute the adapted target probability for the current sampling step
    float computed_target = std::clamp(total_weight == 0.0f ? target : 2.0f * target - (weighted_sum / total_weight),0.0f, 1.0f);

    // adaptive p transform
    const float k = 10.0f; // controls sharpness
    for (size_t i = 0; i < cur_p->size; ++i) {
        float dist = (cur_p->data[i].p - computed_target) * inv_width;
        float abs_dist = fabs(dist);
        cur_p->data[i].logit = peak_logit - k * abs_dist * (abs_dist / (1.0f + abs_dist));
    }

    cur_p->sorted = false;
    const llama_token id = sample_token(cur_p, rng, sampler_rng);
    for (const auto & candidate : original_candidates) {
        if (candidate.id == id) {
            adaptive_p_update_history(candidate.p, weighted_sum, total_weight, adaptive_decay);
            break;
        }
    }
    return id;
}


void sample_rep_pen(int n_ctx, int rep_pen_range, float rep_pen, float rep_pen_slope, float presence_penalty, llama_token_data_array * candidates_p)
{
    auto last_n_repeat = std::min(std::min((int)last_n_tokens.size(), rep_pen_range), n_ctx);

    const llama_token * last_tokens =  last_n_tokens.data() + last_n_tokens.size() - last_n_repeat;
    size_t last_tokens_size = last_n_repeat;
    llama_token_data_array * candidates = candidates_p;

    if (last_tokens_size == 0 || (rep_pen == 1.0f && presence_penalty==0)) {
        return;
    }

    static thread_local std::vector<uint8_t> token_marks;
    static thread_local std::vector<llama_token> touched_tokens;
    if(token_marks.size() < (size_t)n_vocab)
    {
        token_marks.resize(n_vocab, 0);
    }
    touched_tokens.clear();

    const size_t split = last_n_repeat / 2;
    for (size_t i = 0; i < split; ++i) {
        const llama_token tok = last_tokens[i];
        if(tok < 0)
        {
            continue;
        }
        if((size_t)tok >= token_marks.size())
        {
            token_marks.resize((size_t)tok + 1, 0);
        }
        if(token_marks[tok] == 0)
        {
            touched_tokens.push_back(tok);
        }
        token_marks[tok] = 1;
    }
    for (size_t i = split; i < last_tokens_size; ++i) {
        const llama_token tok = last_tokens[i];
        if(tok < 0)
        {
            continue;
        }
        if((size_t)tok >= token_marks.size())
        {
            token_marks.resize((size_t)tok + 1, 0);
        }
        if(token_marks[tok] == 0)
        {
            touched_tokens.push_back(tok);
        }
        token_marks[tok] = 2;
    }

    float rep_pen_reduced = rep_pen;
    if(rep_pen_reduced>1.0f)
    {
       rep_pen_reduced = 1.0f + ((rep_pen-1.0f)*rep_pen_slope);
    }
    for (size_t i = 0; i < candidates->size; ++i) {
        const llama_token tok = candidates->data[i].id;
        const uint8_t token_mark = tok >= 0 && (size_t)tok < token_marks.size() ? token_marks[tok] : 0;
        if (token_mark == 0) {
            continue;
        }

        float penalty = (token_mark == 2 ? rep_pen : rep_pen_reduced);

        // The academic publication that described this technique actually just only divided, but that would cause tokens with negative logits to become more likely, which is obviously wrong.
        // This is common fix for this problem, which is to multiply by the penalty instead of dividing.
        if (candidates->data[i].logit <= 0) {
            candidates->data[i].logit *= penalty;
        } else {
            candidates->data[i].logit /= penalty;
        }

        candidates->data[i].logit -= presence_penalty;
    }

    for (llama_token tok : touched_tokens)
    {
        token_marks[tok] = 0;
    }

    candidates->sorted = false;
}

void sample_top_p(llama_token_data_array * cur_p, float p, size_t min_keep) {
    if (p >= 1.0f) {
        return;
    }

    sample_softmax(cur_p);

    // Compute the cumulative probabilities
    float cum_sum = 0.0f;
    size_t last_idx = cur_p->size;

    for (size_t i = 0; i < cur_p->size; ++i) {
        cum_sum += cur_p->data[i].p;

        // Check if the running sum is at least p or if we have kept at least min_keep tokens
        // we set the last index to i+1 to indicate that the current iterate should be included in the set
        if (cum_sum >= p && i + 1 >= min_keep) {
            last_idx = i + 1;
            break;
        }
    }

    // Resize the output vector to keep only the top-p tokens
    cur_p->size = last_idx;
}

void sample_min_p(llama_token_data_array * cur_p, float p, size_t min_keep) {
    if (p <= 0.0f || !cur_p->size) {
        return;
    }

    bool min_p_applied = false;

    // if the cur_p aren't sorted, try the unsorted implementation first
    if (!cur_p->sorted) {
        std::vector<llama_token_data> filtered_tokens;

        float max_logit = -FLT_MAX;
        for (size_t i = 0; i < cur_p->size; ++i) {
            max_logit = std::max(max_logit, cur_p->data[i].logit);
        }
        const float min_logit = max_logit + logf(p); // min logit for p_i >= p * p_max

        for (size_t i = 0; i < cur_p->size; ++i) {
            if (cur_p->data[i].logit >= min_logit) {
                filtered_tokens.push_back(cur_p->data[i]);
            }
        }

        // if we have enough values the operation was a success
        if (filtered_tokens.size() >= min_keep) {
            memcpy(cur_p->data, filtered_tokens.data(), filtered_tokens.size()*sizeof(llama_token_data));
            cur_p->size = filtered_tokens.size();
            min_p_applied = true;
        }
    }

    // if the cur_p are sorted or the unsorted implementation failed, use this implementation
    if (!min_p_applied) {
        // Sort the logits in descending order
        if (!cur_p->sorted) {
            std::sort(cur_p->data, cur_p->data + cur_p->size, [](const llama_token_data & a, const llama_token_data & b) {
                return a.logit > b.logit;
            });
            cur_p->sorted = true;
        }

        const float min_logit = cur_p->data[0].logit + logf(p); // min logit for p_i >= p * p_max
        size_t i = 1; // first token always matches

        for (; i < cur_p->size; ++i) {
            if (cur_p->data[i].logit < min_logit && i >= min_keep) {
                break; // prob too small
            }
        }

        // Resize the output vector to keep only the matching tokens
        cur_p->size = i;
    }
}

void sample_tail_free(llama_token_data_array * cur_p, float z, size_t min_keep) {
    if (z >= 1.0f || cur_p->size <= 2) {
        return;
    }

    sample_softmax(cur_p);

    // Compute the first and second derivatives
    std::vector<float> second_derivatives(cur_p->size - 2);
    float second_derivatives_sum = 0.0f;

    for (size_t i = 0; i < second_derivatives.size(); ++i) {
        float first_derivatives_1 = cur_p->data[i].p - cur_p->data[i + 1].p;
        float first_derivatives_2 = cur_p->data[i + 1].p - cur_p->data[i + 2].p;
        second_derivatives[i] = std::abs(first_derivatives_1 - first_derivatives_2);
        second_derivatives_sum += second_derivatives[i];
    }

    // Normalize the second derivatives
    if (second_derivatives_sum > 1e-6f) {
        for (float & value : second_derivatives) {
            value /= second_derivatives_sum;
        }
    } else {
        for (float & value : second_derivatives) {
            value = 1.0f / second_derivatives.size();
        }
    }

    float cum_sum = 0.0f;
    size_t last_idx = cur_p->size;
    for (size_t i = 0; i < second_derivatives.size(); ++i) {
        cum_sum += second_derivatives[i];

        // Check if the running sum is greater than z or if we have kept at least min_keep tokens
        if (cum_sum > z && i >= min_keep) {
            last_idx = i;
            break;
        }
    }

    // Resize the output vector to keep only the tokens above the tail location
    cur_p->size = last_idx;
}

void sampler_typical(llama_token_data_array * cur_p, float p, size_t min_keep) {
    // Reference implementation:
    // https://github.com/huggingface/transformers/compare/main...cimeister:typical-sampling:typical-pr
    if (p >= 1.0f) {
        return;
    }

    // Compute the softmax of logits and calculate entropy
    sample_softmax(cur_p);

    float entropy = 0.0f;
    for (size_t i = 0; i < cur_p->size; ++i) {
        if(cur_p->data[i].p>0)
        {
            entropy += -cur_p->data[i].p * logf(cur_p->data[i].p);
        }
    }

    // Compute the absolute difference between negative log probability and entropy for each candidate
    std::vector<float> shifted_scores;
    for (size_t i = 0; i < cur_p->size; ++i) {
        float shifted_score = fabsf(-logf(cur_p->data[i].p) - entropy);
        shifted_scores.push_back(shifted_score);
    }

    // Sort tokens based on the shifted_scores and their corresponding indices
    std::vector<size_t> indices(cur_p->size);
    std::iota(indices.begin(), indices.end(), 0);

    std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
        return shifted_scores[a] < shifted_scores[b];
    });

    // Compute the cumulative probabilities
    float cum_sum = 0.0f;
    size_t last_idx = indices.size();

    for (size_t i = 0; i < indices.size(); ++i) {
        size_t idx = indices[i];
        cum_sum += cur_p->data[idx].p;

        // Check if the running sum is greater than typical or if we have kept at least min_keep tokens
        if (cum_sum > p && i >= min_keep - 1) {
            last_idx = i + 1;
            break;
        }
    }

    // Resize the output vector to keep only the locally typical tokens
    std::vector<llama_token_data> cur_p_new;
    for (size_t i = 0; i < last_idx; ++i) {
        size_t idx = indices[i];
        cur_p_new.push_back(cur_p->data[idx]);
    }

    // Replace the data in cur_p with the cur_p_new data
    std::copy(cur_p_new.begin(), cur_p_new.end(), cur_p->data);
    cur_p->size = cur_p_new.size();
    cur_p->sorted = false;
}

void sample_top_n_sigma(llama_token_data_array * cur_p, float nsigma) {
    if (nsigma <= 0.0f || cur_p->size <= 1) {
        return;
    }
    // find max logit and calculate mean
    float nsigmax    = cur_p->data[0].logit;
    float logits_sum = 0;
    for (size_t i = 0; i < cur_p->size; ++i) {
        if (cur_p->data[i].logit > nsigmax) {
            nsigmax = cur_p->data[i].logit;
        }
        logits_sum += cur_p->data[i].logit;
    }
    float nsigmean = logits_sum / cur_p->size;

    // calculate standard deviation
    float nsigacc = 0;
    for (size_t i = 0; i < cur_p->size; ++i) {
        nsigacc += pow(cur_p->data[i].logit - nsigmean, 2);
    }
    float nsigstd = sqrt(nsigacc / cur_p->size);

    //apply mask
    auto last   = std::remove_if(cur_p->data, cur_p->data + cur_p->size,
                                 [&](auto & tk) { return tk.logit < nsigmax - (nsigma * nsigstd); });
    cur_p->size = last - cur_p->data;

    sample_softmax(cur_p);
}

void sample_entropy(llama_token_data_array * cur_p, float min_temp, float max_temp, float exponent_val, float smoothing_factor, float smoothing_curve) {
    // no need to do anything if there is only one (or zero) candidates
    if (cur_p->size <= 1) {
        return;
    }

    // Calculate maximum possible entropy
    float max_entropy = -logf(1.0f / cur_p->size);

    sample_softmax(cur_p);

    // Calculate entropy of the softmax probabilities
    float entropy = 0.0f;
    for (size_t i = 0; i < cur_p->size; ++i) {
        float prob = cur_p->data[i].p;
        if (prob > 0.0f) { // Ensure no log(0)
            entropy -= prob * logf(prob);
        }
    }

    // Normalize the entropy (max_entropy cannot be 0 here because we checked cur_p->size != 1 above)
    float normalized_entropy = entropy / max_entropy;

    // Map the normalized entropy to the desired temperature range using the power function
    float dyn_temp = min_temp + (max_temp - min_temp) * powf(normalized_entropy, exponent_val);

    // Apply the dynamically calculated temperature scaling
    for (size_t i = 0; i < cur_p->size; ++i) {
        cur_p->data[i].logit /= dyn_temp;
    }

    // Re-compute softmax probabilities after scaling logits with dynamic temperature
    const double max_l_double = cur_p->data[0].logit;

    double cum_sum_double = 0.0;
    for (size_t i = 0; i < cur_p->size; ++i) {
        double p = exp(cur_p->data[i].logit - max_l_double);
        cur_p->data[i].p = p; // Store the scaled probability
        cum_sum_double += p;
    }

    for (size_t i = 0; i < cur_p->size; ++i) {
        cur_p->data[i].p /= cum_sum_double; // Re-normalize the probabilities
    }

    // Only apply smoothing if smoothing_factor is > 0. Do not change base implementation otherwise.
    if (smoothing_factor > 0 && cur_p->size > 1) {
        sample_softmax(cur_p);
        float h = cur_p->data[0].logit; // Find the maximum logit for h to be added after the transformation
        // Apply the modified quadratic transformation using the smoothing_factor and smoothing_curve
        for (size_t i = 0; i < cur_p->size; ++i) {
            float logit_shifted = cur_p->data[i].logit - h;
            float k = (3 - smoothing_curve) / 2;
            float s = (smoothing_curve - 1) / 2;
            cur_p->data[i].logit = -(k * smoothing_factor * logit_shifted * logit_shifted) + (s * smoothing_factor * logit_shifted * logit_shifted * logit_shifted) + h;
        }
        sample_softmax(cur_p);
    }

}

void sample_temperature(llama_token_data_array * candidates_p, float temp, float smoothing_factor, float smoothing_curve)
{
    if (temp <= 0)
    {
        sample_top_k(candidates_p, 1);  //only want first candidate
        return;
    }

    for (size_t i = 0; i < candidates_p->size; ++i) {
        candidates_p->data[i].logit /= temp;
    }
    // Only apply smoothing if smoothing_factor is > 0. Do not change base implementation otherwise.
    if (smoothing_factor > 0 && candidates_p->size > 1) {
        sample_softmax(candidates_p);
        float h = candidates_p->data[0].logit; // Find the maximum logit for h to be added after the transformation
        // Apply the modified quadratic transformation using the smoothing_factor and smoothing_curve
        for (size_t i = 0; i < candidates_p->size; ++i) {
            float logit_shifted = candidates_p->data[i].logit - h;
            float k = (3 - smoothing_curve) / 2;
            float s = (smoothing_curve - 1) / 2;
            candidates_p->data[i].logit = -(k * smoothing_factor * logit_shifted * logit_shifted) + (s * smoothing_factor * logit_shifted * logit_shifted * logit_shifted) + h;
        }
        sample_softmax(candidates_p);
    }
}

static std::pair<std::vector<uint32_t>, llama_partial_utf8> kcpp_decode_utf8(
        const std::string & src,
        llama_partial_utf8 partial_start) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4 };
    const char * pos = src.c_str();
    std::vector<uint32_t> code_points;

    code_points.reserve(src.size() + 1);
    uint32_t value    = partial_start.value;
    int      n_remain = partial_start.n_remain;

    while (*pos != 0 && n_remain > 0) {
        uint8_t next_byte = static_cast<uint8_t>(*pos);
        if ((next_byte >> 6) != 2) {
            code_points.push_back(0);
            return std::make_pair(std::move(code_points), llama_partial_utf8{ 0, -1 });
        }
        value = (value << 6) + (next_byte & 0x3F);
        ++pos;
        --n_remain;
    }

    if (partial_start.n_remain > 0 && n_remain == 0) {
        code_points.push_back(value);
    }

    while (*pos != 0) {
        uint8_t first_byte = static_cast<uint8_t>(*pos);
        uint8_t highbits   = first_byte >> 4;
        n_remain = lookup[highbits] - 1;

        if (n_remain < 0) {
            code_points.clear();
            code_points.push_back(0);
            return std::make_pair(std::move(code_points), llama_partial_utf8{ 0, n_remain });
        }

        uint8_t mask = (1 << (7 - n_remain)) - 1;
        value = first_byte & mask;

        ++pos;
        while (*pos != 0 && n_remain > 0) {
            value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
            ++pos;
            --n_remain;
        }
        if (n_remain == 0) {
            code_points.push_back(value);
        }
    }
    code_points.push_back(0);

    return std::make_pair(std::move(code_points), llama_partial_utf8{ value, n_remain });
}

static llama_grammar_candidates kcpp_llama_grammar_reject_candidates(
        const llama_grammar_rules      & rules,
        const llama_grammar_stacks     & stacks,
        const llama_grammar_candidates & candidates) {
    if (stacks.empty()) {
        return {};
    }

    auto rejects = llama_grammar_reject_candidates_for_stack(rules, stacks.front(), candidates);
    for (size_t i = 1, size = stacks.size(); i < size; ++i) {
        rejects = llama_grammar_reject_candidates_for_stack(rules, stacks[i], rejects);
    }

    return rejects;
}

void sample_grammar(FileFormat file_format, int32_t n_vocab, llama_token_data_array * candidates, const struct llama_grammar * grammar) {

    const int64_t t_start_sample_us = ggml_time_us();

    bool allow_eos = false;
    for (const auto & stack : grammar->stacks) {
        if (stack.empty()) {
            allow_eos = true;
            break;
        }
    }

    const std::vector<llama_token> eog_tokens = GetEogIDs(file_format,n_vocab);

    std::vector<std::pair<std::vector<uint32_t>, llama_partial_utf8>> candidates_decoded;
    std::vector<llama_grammar_candidate>                              candidates_grammar;
    std::vector<uint8_t> rejects;
    candidates_decoded.reserve(candidates->size);
    candidates_grammar.reserve(candidates->size);
    rejects.assign(candidates->size, false);

    for (size_t i = 0; i < candidates->size; ++i) {
        const llama_token id    = candidates->data[i].id;
        const std::string piece = FileFormatTokenizeID(id,file_format);
        bool found_eog = std::find(eog_tokens.begin(), eog_tokens.end(), id) != eog_tokens.end();
        if (found_eog) {
            if (!allow_eos) {
                rejects[i] = true;
            }
        } else if (piece.empty() || piece[0] == 0) {
            rejects[i] = true;
        } else {
            candidates_decoded.push_back(kcpp_decode_utf8(piece, grammar->partial_utf8));
            candidates_grammar.push_back({ i, candidates_decoded.back().first.data(), candidates_decoded.back().second, id });
        }
    }

    for (auto reject: kcpp_llama_grammar_reject_candidates(grammar->rules, grammar->stacks, candidates_grammar)) {
        rejects[reject.index] = true;
    }

    auto first = candidates->data;
    auto last  = first + candidates->size;
    last = std::remove_if(first, last,
                        [&](const llama_token_data & tk){ return rejects[&tk - first]; }); // tk.logit == -INFINITY; });
    candidates->size = last - first;
}

void sample_guidance(struct llama_context * ctx, struct llama_context * guidance_ctx, int n_vocab, float scale)
{
    float * guidanceLogitsPtr = llama_get_logits(guidance_ctx);
    float * mainLogitsPtr = llama_get_logits(ctx);

    if (scale < 0) {
        scale = 0;
    }

    if(debugmode==1 && !is_quiet)
    {
        int topidx1 = std::max_element(mainLogitsPtr, mainLogitsPtr + n_vocab) - mainLogitsPtr;
        int topidx2 = std::max_element(guidanceLogitsPtr, guidanceLogitsPtr + n_vocab) - guidanceLogitsPtr;
        printf("\nMain: (id:%d val:%f data:%s) Guided: (id:%d val:%f data:%s)\n", topidx1, mainLogitsPtr[topidx1],
               FileFormatTokenizeID(topidx1, file_format, true).c_str(), topidx2, guidanceLogitsPtr[topidx2],
               FileFormatTokenizeID(topidx2, file_format, true).c_str());
    }

    for (int i = 0; i < n_vocab; ++i) {
        float logit_guidance = guidanceLogitsPtr[i];
        float logit_main = mainLogitsPtr[i];
        mainLogitsPtr[i] = scale * (logit_main-logit_guidance) + logit_guidance;
    }
}

struct ReasoningBudgetTokenSequences
{
    std::vector<int> start;
    std::vector<int> end;
    std::vector<int> forced;
};

static ReasoningBudgetTokenSequences get_reasoning_budget_token_sequences()
{
    ReasoningBudgetTokenSequences result;
    if(file_format != FileFormat::GGUF_GENERIC)
    {
        return result;
    }

    std::string start = "<think>";
    std::string end = "</think>";
    std::string budget_exceeded = "\n(Reasoning budget exceeded)\nTime to respond now.\n</think>";
    size_t expected_start_tokens = 1;
    size_t expected_end_tokens = 1;

    switch(file_format_meta.model_architecture)
    {
        case llm_arch::LLM_ARCH_GEMMA4:
            start = "<|channel>thought";
            end = "<channel|>";
            budget_exceeded = "\n(Reasoning budget exceeded)\nTime to respond now.\n<channel|>";
            expected_start_tokens = 2;
            break;
        case llm_arch::LLM_ARCH_SEED_OSS:
            start = "<seed:think>";
            end = "</seed:think>";
            budget_exceeded = "\n(Reasoning budget exceeded)\n<seed:cot_budget_reflect>The current thinking budget is 0, so I will directly start answering the question.</seed:cot_budget_reflect>\nTime to respond now.\n</seed:think>";
            break;
        case llm_arch::LLM_ARCH_COHERE2MOE:
            start = "<|START_THINKING|>";
            end = "<|END_THINKING|>";
            budget_exceeded = "\n(Reasoning budget exceeded)\nTime to respond now.\n<|END_THINKING|>";
            break;
        case llm_arch::LLM_ARCH_MISTRAL3:
            start = "[THINK]";
            end = "[/THINK]";
            budget_exceeded = "\n(Reasoning budget exceeded)\nTime to respond now.\n[/THINK]";
            break;
        case llm_arch::LLM_ARCH_MUSE_GLIMMER:
            start = " to=self<|message|>";
            end = "<|eom|>";
            budget_exceeded = "\n(Reasoning budget exceeded)\nTime to respond now.\n<|eom|>";
            expected_start_tokens = 3;
            break;
        default:
            break;
    }

    TokenizeString(start, result.start, file_format, false);
    TokenizeString(end, result.end, file_format, false);
    TokenizeString(budget_exceeded, result.forced, file_format, false);
    if(result.start.size() != expected_start_tokens || result.end.size() != expected_end_tokens || result.forced.empty())
    {
        result.start.clear();
        result.end.clear();
        result.forced.clear();
    }
    return result;
}

static int apply_reasoning_budget(int id, const std::vector<int> & start_think, const std::vector<int> & end_think, std::vector<int> & think_end_phrase_toks, int budget)
{
    if(budget<0 || start_think.size()==0 || end_think.size()!=1 || think_end_phrase_toks.size()==0) //start_think can be 1-3 tokens long, end_think is always 1 token
    {
        return id;
    }

    int end_think_index = -1;
    int start_think_index = -1;
    int ctx_size = (int)current_context_tokens.size();

    for (int i = ctx_size - 1; i >= 0; --i) { // Search backwards for the latest end_think token
        if (end_think_index == -1 && current_context_tokens[i] == end_think[0]) {
            end_think_index = i;
        }
        if (start_think_index == -1) {  // Search backwards for the latest start_think sequence
            int seq_len = (int) start_think.size();
            if (i - seq_len + 1 >= 0) {
                bool match = true;
                for (int j = 0; j < seq_len; ++j) {
                    if (current_context_tokens[i - seq_len + 1 + j] != start_think[j]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    start_think_index = i;  // index of the last token of the start_think sequence
                }
            }
        }
        if (start_think_index != -1 && end_think_index != -1) {  // Early exit once both are found
            break;
        }
    }

    if (start_think_index == -1) {  // If no start_think found, do nothing
        return id;
    }

    if (end_think_index != -1 && end_think_index > start_think_index) { // If end_think comes after start_think, thinking is already closed
        return id;
    }

    int tokens_since_start = ctx_size - 1 - start_think_index; // start_think is unclosed, check budget
    if (tokens_since_start >= budget) {
        int popped = think_end_phrase_toks[0]; // Force-close thinking by returning the end thinking phrase, pop front and return
        think_end_phrase_toks.erase(think_end_phrase_toks.begin()); // Elements shift left
        return popped;
    }

    return id;
}

static void grammar_accept_token(FileFormat file_format, int32_t n_vocab, struct llama_grammar * grammar, llama_token token)
{
    const std::vector<llama_token> eog_tokens = GetEogIDs(file_format,n_vocab);
    bool found_eog = std::find(eog_tokens.begin(), eog_tokens.end(), token) != eog_tokens.end();
    if (found_eog) {
        for (const auto & stack : grammar->stacks) {
            if (stack.empty()) {
                return;
            }
        }
        GGML_ASSERT(false);
    }
    const std::string piece = FileFormatTokenizeID(token,file_format);
    llama_grammar_accept_token(*grammar, token, piece);
}

int SampleLogits(const float * logits, int n_ctx, int n_vocab, int rep_pen_range, float rep_pen, float rep_pen_slope, float presence_penalty, float top_k, float top_a, float top_p, float min_p, float typical_p, float tfs, float nsigma, float temp, std::mt19937 & rng,
int mirostat, float mirostat_tau, float mirostat_eta, float dry_multiplier, float dry_base, int dry_allowed_length, int dry_penalty_last_n, float xtc_threshold, float xtc_probability,
const std::vector<samplers> & sampler_order, llama_grammar * grammar, float dynatemp_range, float dynatemp_exponent, float smoothing_factor, float smoothing_curve, float adaptive_target, float adaptive_decay,
const std::vector<int> & think_start_seq, const std::vector<int> & think_end_seq, std::vector<int> & think_end_phrase_toks, int reasoning_budget, KcppTokenRng * sampler_rng)
{
    // printf("SampleLogits called with: n_ctx=%d, n_vocab=%d, rep_pen_range=%d, rep_pen=%f, rep_pen_slope=%f, presence_penalty=%f, top_k=%f, top_a=%f, top_p=%f, min_p=%f, typical_p=%f, tfs=%f, nsigma=%f, temp=%f, mirostat=%d, mirostat_tau=%f, mirostat_eta=%f, dry_multiplier=%f, dry_base=%f, dry_allowed_length=%d, dry_penalty_last_n=%d, xtc_threshold=%f, xtc_probability=%f, sampler_order_size=%zu, dynatemp_range=%f, dynatemp_exponent=%f, smoothing_factor=%f\n",
    // n_ctx, n_vocab, rep_pen_range, rep_pen, rep_pen_slope, presence_penalty, top_k, top_a, top_p, min_p, typical_p, tfs, nsigma, temp, mirostat, mirostat_tau, mirostat_eta, dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, xtc_threshold, xtc_probability, sampler_order.size(), dynatemp_range, dynatemp_exponent, smoothing_factor);

    static thread_local std::vector<llama_token_data> candidates;
    candidates.resize(n_vocab);
    for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
        candidates[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
    }
    int id = 0;

    for(int i=0;i<logit_biases.size();++i)
    {
        auto & itm = logit_biases[i];
        candidates[itm.token_id].logit += itm.bias;
    }

    llama_token_data_array candidates_p = { candidates.data(), candidates.size(), false };

    //apply reasoning budget
    int newid = apply_reasoning_budget(id, think_start_seq, think_end_seq, think_end_phrase_toks, kcpp_data->reasoning_budget);
    if (id != newid) {
        if(!is_quiet && debugmode!=-1)
        {
            printf("\n(Reasoning Budget of %d tokens exceeded! Finishing thinking...)\n", kcpp_data->reasoning_budget);
        }
        candidates[newid].logit += 99999;
        sample_top_k(&candidates_p, 1);
        id = sample_token(&candidates_p, rng, sampler_rng);
        // The injected budget message is outside the grammar. Only replay its
        // final end-of-thinking marker, which may be required before EOS.
        const bool forced_end_think = think_end_phrase_toks.empty() &&
                                      think_end_seq.size() == 1 &&
                                      id == think_end_seq[0];
        if (grammar != nullptr && forced_end_think) {
            llama_token_data forced_token = {id, 0.0f, 0.0f};
            llama_token_data_array forced_candidates = {&forced_token, 1, false};
            sample_grammar(file_format, n_vocab, &forced_candidates, grammar);
            if (forced_candidates.size != 0) {
                grammar_accept_token(file_format, n_vocab, grammar, id);
            }
        }
        return id;
    }

    //dry always first as logits cannot be resorted
    sample_dry(n_ctx, dry_penalty_last_n, dry_multiplier, dry_base, dry_allowed_length, dry_sequence_breakers, &candidates_p);

    //prefilter to top 3k tokens for improved speed
    bool use_grammar = grammar != nullptr;
    std::vector<llama_token_data> precache = (use_grammar ? std::vector<llama_token_data>(candidates) : std::vector<llama_token_data>(0));

    sample_top_k(&candidates_p, 3000);

    if (use_grammar) {
        sample_grammar(file_format, n_vocab, &candidates_p, grammar);
        // if top_k 3000 doesn't contain a valid candidate for this grammar, try again pre-cull
        if (candidates_p.size <= 0) {
            candidates_p = { precache.data(), precache.size(), false };
            sample_grammar(file_format, n_vocab, &candidates_p, grammar);
            sample_top_k(&candidates_p, 3000);
        }
    }

    if (mirostat == 1 || mirostat == 2)
    {
        static float mirostat_mu = 2.0f * mirostat_tau;
        const int mirostat_m = 100;
        sample_rep_pen(n_ctx, rep_pen_range, rep_pen, rep_pen_slope, presence_penalty, &candidates_p);
        sample_temperature(&candidates_p, temp, smoothing_factor, smoothing_curve);
        if (mirostat == 1)
        {
            id = sample_token_mirostat(n_vocab, &candidates_p, rng, mirostat_tau, mirostat_eta, mirostat_m, &mirostat_mu, sampler_rng);
        }
        else
        {
            id = sample_token_mirostat_v2(&candidates_p, rng, mirostat_tau, mirostat_eta, &mirostat_mu, sampler_rng);
        }
    }
    else
    {
        for (int i = 0; i < sampler_order.size(); i++)
        {
            switch (sampler_order[i])
            {
                case KCPP_SAMPLER_TOP_K:
                    sample_top_k(&candidates_p, top_k);
                    break;
                case KCPP_SAMPLER_TOP_A:
                    sample_top_a(&candidates_p, top_a, 1);
                    break;
                case KCPP_SAMPLER_TOP_P:
                    sample_top_p(&candidates_p, top_p, 1);
                    sample_min_p(&candidates_p, min_p, 1);
                    break;
                case KCPP_SAMPLER_TFS:
                    sample_tail_free(&candidates_p, tfs, 1);
                    break;
                case KCPP_SAMPLER_TYP:
                    sampler_typical(&candidates_p, typical_p, 1);
                    break;
                case KCPP_SAMPLER_TEMP:
                    if (dynatemp_range!=0)
                    {
                        float dynatemp_min = temp - dynatemp_range;
                        float dynatemp_max = temp + dynatemp_range;
                        //do not allow negative values
                        dynatemp_min = dynatemp_min<0?0:dynatemp_min;
                        dynatemp_max = dynatemp_max<0?0:dynatemp_max;
                        dynatemp_exponent = dynatemp_exponent<0?0:dynatemp_exponent;
                        sample_entropy(&candidates_p, dynatemp_min, dynatemp_max, dynatemp_exponent, smoothing_factor, smoothing_curve);
                    }
                    else
                    {
                        sample_temperature(&candidates_p, temp, smoothing_factor, smoothing_curve);
                    }
                    if (nsigma > 0.0f)
                    {
                        sample_top_n_sigma(&candidates_p, nsigma);
                    }
                    break;
                case KCPP_SAMPLER_REP_PEN:
                    sample_rep_pen(n_ctx, rep_pen_range, rep_pen, rep_pen_slope, presence_penalty, &candidates_p);
                    break;
                default:
                    printf("\nSampleLogits: Unknown Sampler : %d",sampler_order[i]);
                    break;
            }
        }
        //xtc always last
        sample_xtc(&candidates_p, xtc_threshold, xtc_probability, rng);
        //adaptive p must be last, it messes up all probs
        id = sample_adaptive_p(adaptive_target, adaptive_p_weighted_sum, adaptive_p_total_weight, &candidates_p, adaptive_decay, rng, sampler_rng);
    }

    // Normally sampled tokens have already passed grammar filtering.
    if (grammar != nullptr) {
        grammar_accept_token(file_format, n_vocab, grammar, id);
    }

    return id;
}

static void load_grammar(const std::string & gammarstr)
{
    if(grammar!=nullptr) //on demand free when next grammar is loaded
    {
        llama_grammar_reset_memos();
        llama_grammar_free_impl(grammar);
        grammar = nullptr;
    }

    if (!gammarstr.empty()) {
        parsed_grammar = llama_grammar_parser();
        parsed_grammar.parse(gammarstr.c_str());
        // will be empty (default) if there are parse errors
        if (parsed_grammar.rules.empty()) {
            printf("\nIgnored invalid grammar sampler.");
            return;
        }
        if(debugmode==1 && !is_quiet)
        {
            parsed_grammar.print(stderr);
        }
        std::vector<const llama_grammar_element *> grammar_rules(parsed_grammar.c_rules());
        grammar = llama_grammar_init_impl(nullptr,grammar_rules.data(), grammar_rules.size(), parsed_grammar.symbol_ids.at("root"));
    }
}

static bool kcpp_eval_media(llama_context * ctx_llama, const media_chunk & mediachunk, int n_batch, int * n_past) {
    if (mtmd_ctx && mediachunk.mtmd_chunk) {
        llama_pos new_n_past = *n_past;
        const auto * mtmd_chunk = static_cast<const mtmd_input_chunk *>(mediachunk.mtmd_chunk);
        int32_t result = 0;
        if(mediachunk.encoded_embd && !mediachunk.encoded_embd->empty()) {
            result = mtmd_helper_decode_image_chunk(mtmd_ctx, ctx_llama, mtmd_chunk,
                                                    const_cast<float *>(mediachunk.encoded_embd->data()),
                                                    *n_past, 0, n_batch, &new_n_past,
                                                    nullptr, nullptr);
        } else {
            result = mtmd_helper_eval_chunk_single(mtmd_ctx, ctx_llama, mtmd_chunk,
                                                    *n_past, 0, n_batch, false, &new_n_past);
        }
        if (result != 0) {
            fprintf(stderr, "\n%s : failed to eval mtmd media chunk, status %d\n", __func__, result);
            return false;
        }
        *n_past = new_n_past;
        return true;
    }
    fprintf(stderr, "\n%s : Error, MTMD or media chunk is not initialized!\n", __func__);
    return false;
}

static bool mtmd_text_chunk_has_invalid_tokens(const mtmd_input_chunk * mtmdchunk)
{
    if(mtmd_input_chunk_get_type(mtmdchunk) != MTMD_INPUT_CHUNK_TYPE_TEXT)
    {
        return false;
    }
    size_t n_tokens = 0;
    const llama_token * tokens = mtmd_input_chunk_get_tokens_text(mtmdchunk, &n_tokens);
    if(tokens == nullptr && n_tokens > 0)
    {
        return true;
    }
    for(size_t i = 0; i < n_tokens; ++i)
    {
        if(tokens[i] < 0 || tokens[i] >= n_vocab)
        {
            return true;
        }
    }
    return false;
}

static bool kcpp_is_media_token(int token)
{
    return token <= MEDIA_TOKEN_IDENTIFIER_A && token > MEDIA_TOKEN_IDENTIFIER_A - 4096;
}

static int kcpp_media_token_for_index(int media_index)
{
    return current_media_identifier - (media_index * 2);
}

static int kcpp_media_index_from_token(int token)
{
    if(!kcpp_is_media_token(token))
    {
        return -1;
    }
    const int diff = current_media_identifier - token;
    if(diff < 0 || (diff % 2) != 0)
    {
        return -1;
    }
    return diff / 2;
}

static bool kcpp_parse_attached_media_placeholder(
    const std::string & prompt,
    size_t pos,
    int image_count,
    int audio_count,
    const std::vector<media_object> & objects,
    int & media_index,
    size_t & placeholder_len)
{
    const std::string image_prefix = "(Attached Image ";
    const std::string audio_prefix = "(Attached Audio ";
    bool is_audio = false;
    size_t prefix_len = 0;

    if(prompt.compare(pos, image_prefix.size(), image_prefix) == 0)
    {
        prefix_len = image_prefix.size();
    }
    else if(prompt.compare(pos, audio_prefix.size(), audio_prefix) == 0)
    {
        is_audio = true;
        prefix_len = audio_prefix.size();
    }
    else
    {
        return false;
    }

    size_t number_pos = pos + prefix_len;
    size_t end_pos = number_pos;
    while(end_pos < prompt.size() && std::isdigit((unsigned char) prompt[end_pos]))
    {
        ++end_pos;
    }
    if(end_pos == number_pos || end_pos >= prompt.size() || prompt[end_pos] != ')')
    {
        return false;
    }

    int number = std::atoi(prompt.substr(number_pos, end_pos - number_pos).c_str());
    if(number <= 0)
    {
        return false;
    }

    int candidate = -1;
    if(is_audio)
    {
        if(number <= audio_count)
        {
            candidate = image_count + number - 1;
        }
        else if(number <= (int) objects.size() && objects[number - 1].is_audio)
        {
            candidate = number - 1;
        }
    }
    else
    {
        if(number <= image_count)
        {
            candidate = number - 1;
        }
        else if(number <= (int) objects.size() && !objects[number - 1].is_audio)
        {
            candidate = number - 1;
        }
    }

    if(candidate < 0 || candidate >= (int) objects.size())
    {
        return false;
    }
    media_index = candidate;
    placeholder_len = end_pos - pos + 1;
    return true;
}

static void kcpp_append_media_placeholder_tokens(
    std::vector<int> & tokens,
    int media_index,
    const std::vector<int> & token_counts,
    int media_identifier)
{
    if(media_index < 0 || media_index >= (int) token_counts.size())
    {
        return;
    }
    const int token_count = token_counts[media_index];
    const int media_token = media_identifier - (media_index * 2);
    for(int i = 0; i < token_count; ++i)
    {
        tokens.push_back(media_token);
    }
}

static bool kcpp_tokenize_prompt_with_inline_media(
    const std::string & prompt,
    std::vector<int> & output_tokens,
    FileFormat file_format,
    bool add_bos,
    int image_count,
    int audio_count,
    const std::vector<media_object> & objects,
    const std::vector<int> & token_counts,
    int media_identifier)
{
    output_tokens.clear();
    bool inserted_media = false;
    bool emitted_anything = false;
    size_t text_start = 0;

    auto append_text = [&](size_t start, size_t end)
    {
        if(end <= start)
        {
            return;
        }
        std::vector<int> text_tokens;
        TokenizeString(prompt.substr(start, end - start), text_tokens, file_format, add_bos && !emitted_anything);
        output_tokens.insert(output_tokens.end(), text_tokens.begin(), text_tokens.end());
        emitted_anything = true;
    };

    for(size_t pos = 0; pos < prompt.size(); ++pos)
    {
        int media_index = -1;
        size_t placeholder_len = 0;
        if(kcpp_parse_attached_media_placeholder(prompt, pos, image_count, audio_count, objects, media_index, placeholder_len))
        {
            append_text(text_start, pos);
            if(add_bos && !emitted_anything)
            {
                std::vector<int> bos;
                TokenizeString("", bos, file_format, true);
                output_tokens.insert(output_tokens.end(), bos.begin(), bos.end());
            }
            kcpp_append_media_placeholder_tokens(output_tokens, media_index, token_counts, media_identifier);
            emitted_anything = true;
            inserted_media = true;
            pos += placeholder_len - 1;
            text_start = pos + 1;
        }
    }

    append_text(text_start, prompt.size());
    if(!inserted_media)
    {
        output_tokens.clear();
    }
    return inserted_media;
}

static int kcpp_adjust_media_truncation_start(const std::vector<int> & tokens, int offset)
{
    if(offset <= 0 || offset >= (int) tokens.size())
    {
        return offset;
    }
    const int token = tokens[offset];
    if(kcpp_is_media_token(token))
    {
        while(offset < (int) tokens.size() && tokens[offset] == token)
        {
            ++offset;
        }
    }
    return offset;
}

static bool kcpp_media_span_boundary_ok(const std::vector<int> & tokens, int pos)
{
    if(pos <= 0 || pos >= (int) tokens.size())
    {
        return true;
    }
    return !(kcpp_is_media_token(tokens[pos]) && tokens[pos - 1] == tokens[pos]);
}

static void kcpp_free_media_objects(std::vector<media_object> & objects)
{
    for(auto & object : objects)
    {
        for(auto & chunk : object.mediachunks)
        {
            if(chunk.mtmd_chunk)
            {
                mtmd_input_chunk_free(static_cast<mtmd_input_chunk *>(chunk.mtmd_chunk));
                chunk.mtmd_chunk = nullptr;
            }
        }
        object.mediachunks.clear();
    }
}

//given an old GGUF context and a new context that has some middle portion removed,
//find and remove the middle portion from the old context from the KV. Does not fast forward after this destructive action
//returns true if contextshift is doable, executes it if dryrun is false
bool DoContextShifting(llama_context * ctx, llama_context * draft_ctx, std::vector<int> &current_context_tokens, std::vector<int> &new_context_tokens, const int genamt, const int nctx, bool dryrun)
{
    //scan from start old and new ctx, until first mismatch found, save as p0
    //check remaining old and new ctx for longest common subseq, which needs to be at 256 tokens
    //test: longest common subseq (LCQ) MUST start within 0 tokens from end of memory, otherwise purge fails
    //if passed, save beginning of LCQ from old ctx as p1
    //remove all tokens from old ctx between p0 and p1, updating both arrays and kv, then continue as normal

    const int ShortfallThreshold = 200 + std::min((nctx/30),140); //dont trigger shifting if the distance between trimstart and currhead < this
    const int SlackAllowance = 60 + std::min((nctx/60),70); //in case the end text is slightly modified, be forgiving

    int trimstart = 0;
    int new_tokens_len = new_context_tokens.size();
    bool purgeneeded = true;

    for (int i = 0; i < current_context_tokens.size(); ++i)
    {
        if(i >= new_tokens_len)
        {
            purgeneeded = false;
            break;
        }
        if (current_context_tokens[i] == new_context_tokens[i])
        {
            trimstart += 1;
        }
        else
        {
            break;
        }
        if ((i + 2) >= new_tokens_len)
        {
            purgeneeded = false;
            break; //no surgery required
        }
    }

    if(!purgeneeded || new_tokens_len < 6 || current_context_tokens.size() < 6 || new_tokens_len - trimstart < ShortfallThreshold)
    {
        return false; //no purge is needed
    }

    //at least this many tokens need to match, otherwise don't bother trimming
    const int LCSTokThreshold = std::max(std::min((new_tokens_len - trimstart) - (genamt+SlackAllowance), (int)(nctx*0.45)), ShortfallThreshold-SlackAllowance);

    auto curr_ctx_without_memory = std::vector<int>(current_context_tokens.begin() + trimstart, current_context_tokens.end());
    auto new_ctx_without_memory = std::vector<int>(new_context_tokens.begin() + trimstart, new_context_tokens.end());

    auto shared = LongestCommonSubseq(curr_ctx_without_memory, new_ctx_without_memory);

    //printf("\nSharedSize: %d, LCSTokThreshold: %d, ArrPass: %d\n",shared.size(),LCSTokThreshold,ArrStartWith(new_ctx_without_memory, shared));
    if (shared.size() > LCSTokThreshold && ArrStartWith(new_ctx_without_memory, shared)) // enough tokens in common
    {
        int found = ArrFindIndexOf(current_context_tokens,shared);
        if(found>=0 && found > trimstart)
        {
            if(!kcpp_media_span_boundary_ok(current_context_tokens, trimstart) || !kcpp_media_span_boundary_ok(current_context_tokens, found))
            {
                if(debugmode==1 && !is_quiet)
                {
                    printf("\n[Context Shifting skipped: refusing to split a multimodal span]");
                }
                return false;
            }
            bool ok = true;
            if(!dryrun)
            {
                //extract the unwanted tokens out from context and KV
                int diff = found - trimstart;
                ok = llama_memory_seq_rm(llama_get_memory(ctx), 0, trimstart, trimstart + diff);
                llama_memory_seq_add(llama_get_memory(ctx), 0, trimstart + diff, -1, -diff);
                if(draft_ctx)
                {
                    llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, trimstart, trimstart + diff);
                    llama_memory_seq_add(llama_get_memory(draft_ctx), 0, trimstart + diff, -1, -diff);
                }
                // friend.cpp: dspark's staged features carry absolute positions and were
                // captured with the erased span in the target's context; rather than
                // shift them, forget everything from trimstart on. The prompt-reuse sync
                // then re-decodes that range through the (shifted) target to recapture.
                // (Only reachable for non-recurrent targets; qwen35 never shifts.)
                kcpp_dspark_rewind(trimstart);
                for (size_t i = trimstart + diff; i < current_context_tokens.size() - 1; i++)
                {
                    current_context_tokens[i - diff] = current_context_tokens[i];
                }
                if(ok)
                {
                    printf("\n[Context Shifting: Erased %d tokens at position %d]", diff, trimstart + 1);
                }
                else
                {
                    printf("\n[Warning: Context Shifting FAILED to erase %d tokens at position %d]", diff, trimstart + 1);
                }
                current_context_tokens.resize(current_context_tokens.size() - diff);
            }
            return true;
        }
    }
    return false;

}

//returns true if context shifting is possible. does not execute the shift
bool CanContextShift(std::vector<int> &current_context_tokens, std::vector<int> &new_context_tokens, const int genamt, const int nctx)
{
    return DoContextShifting(nullptr,nullptr,current_context_tokens,new_context_tokens,genamt,nctx,true);
}


static int GetBatchSize(int desiredBlasBatchSize,FileFormat in_file_format)
{
    //check if approved to use BLAS
    bool approved_format = !(file_format == FileFormat::BADFORMAT ||
                            file_format == FileFormat::GPT2_1 ||
                            file_format == FileFormat::GPTJ_1 ||
                            file_format == FileFormat::GPTJ_2 ||
                            file_format == FileFormat::RWKV_1 ||
                            file_format==FileFormat::RWKV_2);
    if(!approved_format && desiredBlasBatchSize>0)
    {
        desiredBlasBatchSize = 16;
    }
    if(desiredBlasBatchSize<=0)
    {
        desiredBlasBatchSize = 1;
    }
    if (file_format != FileFormat::GGML && file_format != FileFormat::GGHF && file_format != FileFormat::GGJT && file_format != FileFormat::GGJT_2 && file_format != FileFormat::GGJT_3 && file_format != FileFormat::GGUF_GENERIC)
    {
        desiredBlasBatchSize = (desiredBlasBatchSize > 256 ? 256 : desiredBlasBatchSize);
    }
    if (file_format == FileFormat::RWKV_1 || file_format==FileFormat::RWKV_2)
    {
        desiredBlasBatchSize = 1;
    }
    return desiredBlasBatchSize;
}

//this function applies automatic scaling to rope freq base when the desired context exceeds trained context
static float CalcGradientAIRopeFreqBase(float original_rope_base, int n_ctx_train, int n_ctx_desired)
{
    if(n_ctx_desired <= n_ctx_train || n_ctx_desired <= 2048)
    {
        return original_rope_base;
    }
	else
	{
        float ctx_multiplier = 1.0f;
        float chi_ctx_train_value = (n_ctx_train * ctx_multiplier) / 6.28318;
        float chi_ctx_value = (n_ctx_desired * ctx_multiplier) / 6.28318;
        float gradient_ai_rope_freq_base_value = powf(original_rope_base, log10f(chi_ctx_value) / log10f(chi_ctx_train_value));
	    return gradient_ai_rope_freq_base_value;
    }
}

bool host_rpc_server(std::string endpoint, std::string devices_str, std::string cache_dir)
{
    llama_backend_init();
    int num_backends = ggml_backend_reg_count();
    printf("Number of Backends: %d\n",num_backends);
    for (size_t i = 0; i < num_backends; i++) {
        auto * reg = ggml_backend_reg_get(i);
        printf("Backend %d: %s\n", i, ggml_backend_reg_name(reg));
    }

    ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
    if (!reg) {
        fprintf(stderr, "Error: Failed to find RPC backend\n");
        return false;
    }

    auto start_server_fn = (decltype(ggml_backend_rpc_start_server)*) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_start_server");
    if (!start_server_fn) {
        fprintf(stderr, "Failed to obtain RPC backend start server function\n");
        return false;
    }

    std::vector<ggml_backend_dev_t> devices;

    if(devices_str!="") //check if devices is overridden
    {
        devices = kcpp_parse_device_list(devices_str);
        // Remove all nullptr elements
        devices.erase( std::remove(devices.begin(), devices.end(), nullptr), devices.end());
    }

    //try dGPU first
    if (devices.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                devices.push_back(dev);
            }
        }
    }

    // if not, find other non-cpu devices
    if (devices.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                devices.push_back(dev);
            }
        }
    }

    // If there are no accelerators, fallback to CPU device
    if (devices.empty()) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (dev) {
            devices.push_back(dev);
        }
    }
    printf("\nUsing %d Devices for this RPC server:",devices.size());
    for(int i=0;i<devices.size();++i)
    {
        printf("\n%d: %s",i,ggml_backend_dev_name(devices[i]));
    }

    printf("\nNote: It's not advised to expose RPC server to the open internet.\n=====\nStarting RPC server on %s, clients may now connect\n=====\n",endpoint.c_str());

    //cache lets the client skip re-sending large weight tensors the server already has on disk
    start_server_fn(endpoint.c_str(), (cache_dir!=""?cache_dir.c_str():nullptr), 4, devices.size(), devices.data());
    return true;
}

static void connect_rpc_servers(const std::string & servers) {
    auto rpc_servers = string_split<std::string>(servers, ',');
    if (rpc_servers.empty()) {
        throw std::invalid_argument("no RPC servers specified");
    }
    ggml_backend_load_all();
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (!rpc_reg) {
        throw std::invalid_argument("failed to find RPC backend");
    }
    typedef ggml_backend_reg_t (*ggml_backend_rpc_add_server_t)(const char * endpoint);
    ggml_backend_rpc_add_server_t ggml_backend_rpc_add_server_fn = (ggml_backend_rpc_add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (!ggml_backend_rpc_add_server_fn) {
        throw std::invalid_argument("failed to find RPC add server function");
    }
    printf("\n");
    for (const auto & server : rpc_servers) {
        printf("Use RPC server: %s\n",server.c_str());
        auto reg = ggml_backend_rpc_add_server_fn(server.c_str());
        ggml_backend_register(reg);
    }
}

mtmd_context_params init_mtmd_ctx_params(bool mmproj_cpu, bool dryrun)
{
    if(kcpp_backend_check(KCPP_BACKENDS_METAL)) {
        if(file_format_meta.model_architecture == llm_arch::LLM_ARCH_QWEN2VL || file_format_meta.model_architecture == llm_arch::LLM_ARCH_GEMMA3)
        {
            mmproj_cpu = true;
            if(!dryrun)
            {
                printf("MTMD will use CPU for this model!\n");
            }
        }
    }
    llama_flash_attn_type mtmd_fa = (kcpp_data->flash_attn?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED);
    if(kcpp_backend_check(KCPP_BACKENDS_USE_CUDA)) {
        mtmd_fa = LLAMA_FLASH_ATTN_TYPE_DISABLED; //kcpp: disabled in 1.102.2 as some headsizes break on turing
    }
    if(mmproj_cpu)
    {
        if(!dryrun)
        {
            printf("MTMD forced to use CPU!\n");
        }
        mtmd_fa = (kcpp_data->flash_attn?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED); //however if using CPU, fa is fine
    }
    mtmd_context_params ctx_mtmd_params = mtmd_context_params_default();
    ctx_mtmd_params.use_gpu = !mmproj_cpu;
    ctx_mtmd_params.print_timings = false;
    ctx_mtmd_params.n_threads = kcpp_data->n_threads;
    ctx_mtmd_params.media_marker = mtmd_default_marker();
    ctx_mtmd_params.flash_attn_type = mtmd_fa;
    ctx_mtmd_params.warmup = false;
    ctx_mtmd_params.image_min_tokens = kcpp_data->vision_min_tokens;
    ctx_mtmd_params.image_max_tokens = kcpp_data->vision_max_tokens;

    return ctx_mtmd_params;
}

ModelLoadResult gpttype_load_model(const load_model_inputs inputs, FileFormat in_file_format, FileFormatExtraMeta in_file_format_meta)
{
    is_quiet = inputs.quiet;
    ggml_time_init();
    kcpp_data = new kcpp_params(); //allocate on heap to avoid linux segfault. yes this leaks memory.

    file_format = in_file_format;
    file_format_meta = in_file_format_meta;
    kcpp_data->n_threads = inputs.threads;
    kcpp_data->n_blasthreads = inputs.blasthreads;
    bool isGguf = (file_format == FileFormat::GGUF_GENERIC);
    kcpp_pipeline_parallelism = false;
    kcpp_data->n_batch = GetBatchSize(inputs.batchsize, in_file_format);
    kcpp_data->n_ubatch = inputs.ubatchsize > 0 ? std::min(inputs.ubatchsize, kcpp_data->n_batch) : kcpp_data->n_batch;
    continuous_batching_slots = (isGguf && inputs.continuous_batching_slots > 1) ? inputs.continuous_batching_slots : 0;
    batch_kv_token_budget = 0;
    batch_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    batch_swa_size = 0;
    friend_prefill_tokens = std::max(0, inputs.friend_prefill_tokens);
    friend_ngram_draft = std::clamp(inputs.friend_ngram_draft, 0, 32);
    friend_suffix_draft = std::clamp(inputs.friend_suffix_draft, 0, 32);
    friend_schedule_tokens = std::max(0, inputs.friend_schedule_tokens);
    friend_max_queued_requests = std::max(0, inputs.friend_max_queued_requests);
    friend_max_lora_profiles = std::clamp(inputs.friend_max_lora_profiles, 0, 1024);
    friend_disaggregated_prefill = inputs.friend_disaggregated_prefill;
    friend_kv_watermark = std::clamp(inputs.friend_kv_watermark, 0.0f, 0.9f);
    if(continuous_batching_slots > 0)
    {
        printf("Continuous batching: prepared %d GGUF sequence slots.\n", continuous_batching_slots);
    }
    kcpp_data->vision_min_tokens = inputs.visionmintokens;
    kcpp_data->vision_max_tokens = inputs.visionmaxtokens;
    vision_max_res = inputs.visionmaxres;
    kcpp_data->flash_attn = inputs.flash_attention;
    kcpp_data->model_filename = inputs.model_filename;
    kcpp_data->use_smartcontext = inputs.use_smartcontext;
    kcpp_data->use_contextshift = inputs.use_contextshift;
    kcpp_data->use_fastforward = inputs.use_fastforward;
    kcpp_data->smartcache = inputs.smartcache;
    kcpp_extra_swa_padding = inputs.swa_padding;
    kcpp_data->swa_full = inputs.prevent_swa;

    debugmode = inputs.debugmode;
    // Preserve an existing logger and avoid wrapping ourselves on reload.
    ggml_log_callback current_log_callback;
    void * current_log_user_data;
    llama_log_get(&current_log_callback, &current_log_user_data);
    if (current_log_callback != kcpp_log_callback) {
        kcpp_original_log_callback = current_log_callback;
        kcpp_original_log_user_data = current_log_user_data;
        llama_log_set(kcpp_log_callback, nullptr);
    }
    if(draft_spec)
    {
        common_speculative_free(draft_spec);
        draft_spec = nullptr;
    }
    draft_ctx = nullptr;
    draft_is_mtp = false;
    draft_is_dspark_standalone = false;
    draft_spec_type_active = COMMON_SPECULATIVE_TYPE_NONE;
    mtp_uses_spec_checkpoint = false;
    mtp_spec_ckpt.clear();
    guidance_ctx = nullptr;
    if(mtmd_ctx)
    {
        clear_multimodal_cache();
        mtmd_free(mtmd_ctx);
        mtmd_ctx = nullptr;
    }
    audio_multimodal_supported = false;
    vision_multimodal_supported = false;
    use_mrope = false;
    overridden_jinja_template = inputs.jinja_template;

    auto clamped_max_context_length = inputs.max_context_length;

    if(clamped_max_context_length>16384 &&
    file_format != FileFormat::GGUF_GENERIC)
    {
        printf("Warning: Only GGUF models can use max context above 16k. Max context lowered to 16k.\n");
        clamped_max_context_length = 16384;
    }

    kcpp_data->n_ctx = clamped_max_context_length;
    max_context_limit_at_load = clamped_max_context_length;
    add_bos_token = !inputs.no_bos_token;
    load_guidance = inputs.load_guidance;
    check_slowness = inputs.check_slowness;
    highpriority = inputs.highpriority;

    if(!add_bos_token)
    {
        printf("\n======\nBOS token prefix was disabled! Your output may be degraded unless model was designed for it!\n======\n");
    }

    neox_ctx_v2.hparams.n_ctx  = neox_ctx_v3.hparams.n_ctx
    = gptj_ctx_v1.hparams.n_ctx = gptj_ctx_v2.hparams.n_ctx = gptj_ctx_v3.hparams.n_ctx
    = gpt2_ctx_v1.hparams.n_ctx = gpt2_ctx_v2.hparams.n_ctx = gpt2_ctx_v3.hparams.n_ctx
    = mpt_ctx_v3.hparams.n_ctx = kcpp_data->n_ctx;


    //determine rope scaling params
    float rope_freq_scale = 1.0f;
    float rope_freq_base = 10000.0f;
    bool overwriteRope = false;
    if(inputs.rope_freq_scale>0.0f && inputs.overridenativecontext==0)
    {
        rope_freq_scale = inputs.rope_freq_scale;
        rope_freq_base = inputs.rope_freq_base;
        overwriteRope = true;
        printf("Using Custom RoPE scaling (scale:%.3f, base:%.1f).\n",rope_freq_scale,rope_freq_base);
    }
    else
    {
        const int maxctxtrain = (inputs.overridenativecontext>0?inputs.overridenativecontext:2048);
        //Set freq base for all, including non GGUF. If we are using GGUF, this will be overwritten with more accurate values later.
        rope_freq_base = CalcGradientAIRopeFreqBase(10000.0f,maxctxtrain,kcpp_data->n_ctx);
        if(file_format==FileFormat::GGUF_GENERIC)
        {
            printf("Using automatic RoPE scaling for GGUF. If the model has custom RoPE settings, they'll be used directly instead!\n");
        }
        else
        {
            printf("Using Automatic RoPE scaling, Pre-GGUF (scale:%.3f, base:%.1f).\n",rope_freq_scale, rope_freq_base);
        }
    }
    gptj_ctx_v3.hparams.rope_freq_scale = neox_ctx_v3.hparams.rope_freq_scale = rope_freq_scale;
    gptj_ctx_v3.hparams.rope_freq_base = neox_ctx_v3.hparams.rope_freq_base = rope_freq_base;

    //this is used for the mem_per_token eval, blas needs more RAM
    bool v3_use_scratch = ggml_v3_cpu_has_gpublas();

    int kcpp_parseinfo_maindevice = inputs.kcpp_main_gpu<=0?0:inputs.kcpp_main_gpu;

    printf("System Info: %s\n", kcpp_print_system_info());
    if(file_format!=FileFormat::GGUF_GENERIC)
    {
        if(ggml_v3_cpu_has_gpublas() && kcpp_parseinfo_maindevice>0)
        {
            kcpp_backend_cuda_ggmlv3_set_main_device(kcpp_parseinfo_maindevice);
        }
    }

    SetQuantsUnshuffled(false);
    if(file_format == FileFormat::GGML || file_format == FileFormat::GGHF || file_format == FileFormat::GGJT || file_format == FileFormat::GGJT_2)
    {
        //newer format has bit unshuffling
        SetQuantsUnshuffled(file_format == FileFormat::GGJT_2);
        llama_v2_context_params llama_ctx_params_v2 = llama_v2_context_default_params();
        llama_ctx_params_v2.n_ctx = clamped_max_context_length;
        llama_ctx_params_v2.seed = -1;
        llama_ctx_params_v2.f16_kv = true;
        llama_ctx_params_v2.logits_all = false;
        llama_ctx_params_v2.use_mmap = inputs.use_mmap;
        llama_ctx_params_v2.use_mlock = inputs.use_mlock;
        llama_ctx_params_v2.n_gpu_layers = inputs.gpulayers;

        llama_ctx_v2 = llama_v2_init_from_file(kcpp_data->model_filename.c_str(), llama_ctx_params_v2);

        if (llama_ctx_v2 == NULL)
        {
            fprintf(stderr, "%s: error: failed to load model '%s'\n", __func__, kcpp_data->model_filename.c_str());
            return ModelLoadResult::FAIL;
        }

        printf("\n---\nWarning: Your model may be an OUTDATED format (ver %d). Please reconvert it for better results!\n---\n", file_format);

        if (lora_filename != "")
        {
            printf("\nAttempting to apply LORA adapter: %s\n", lora_filename.c_str());

            int err = llama_v2_apply_lora_from_file(llama_ctx_v2,
                                                 lora_filename.c_str(),
                                                 nullptr,
                                                 kcpp_data->n_threads);
            if (err != 0)
            {
                fprintf(stderr, "%s: error: failed to apply lora adapter\n", __func__);
                return ModelLoadResult::FAIL;
            }
        }

        n_vocab = llama_v2_n_vocab(llama_ctx_v2);

        //determine mem per token
        const std::vector<int> tmp = {1, 2, 3, 4};
        llama_v2_eval(llama_ctx_v2, tmp.data(), tmp.size(), 0, kcpp_data->n_threads);
        return ModelLoadResult::SUCCESS;
    }
    else if(file_format == FileFormat::GGJT_3)
    {
        llama_v3_context_params llama_ctx_params = llama_v3_context_default_params();
        llama_ctx_params.n_ctx = clamped_max_context_length;
        llama_ctx_params.seed = -1;
        llama_ctx_params.f16_kv = true;
        llama_ctx_params.low_vram = inputs.low_vram;
        llama_ctx_params.mul_mat_q = inputs.use_mmq;
        llama_ctx_params.logits_all = false;
        llama_ctx_params.use_mmap = inputs.use_mmap;
        llama_ctx_params.use_mlock = inputs.use_mlock;
        llama_ctx_params.n_gpu_layers = inputs.gpulayers;
        llama_ctx_params.main_gpu = kcpp_parseinfo_maindevice;
        llama_ctx_params.rope_freq_base = rope_freq_base;
        llama_ctx_params.rope_freq_scale = rope_freq_scale;
        llama_ctx_params.n_batch = kcpp_data->n_batch;

        if(has_tensor_split(inputs.tensor_split, tensor_split_max)) {
            printf("\nApplying Tensor Split...\n");
            llama_ctx_params.tensor_split = inputs.tensor_split;
        }

        llama_ctx_v3 = llama_v3_init_from_file(kcpp_data->model_filename.c_str(), llama_ctx_params);

        if (llama_ctx_v3 == NULL)
        {
            fprintf(stderr, "%s: error: failed to load model '%s'\n", __func__, kcpp_data->model_filename.c_str());
            return ModelLoadResult::FAIL;
        }
        if (lora_filename != "")
        {
            printf("\nAttempting to apply LORA adapter: %s\n", lora_filename.c_str());

            int err = llama_v3_apply_lora_from_file(llama_ctx_v3,
                                                 lora_filename.c_str(),
                                                 nullptr,
                                                 kcpp_data->n_threads);
            if (err != 0)
            {
                fprintf(stderr, "%s: error: failed to apply lora adapter\n", __func__);
                return ModelLoadResult::FAIL;
            }
        }

        n_vocab = llama_v3_n_vocab(llama_ctx_v3);

        //determine mem per token
        const std::vector<int> tmp = {1, 2, 3, 4};
        auto er = llama_v3_eval(llama_ctx_v3, tmp.data(), tmp.size(), 0, kcpp_data->n_threads);
        if(er!=0)
        {
            printf("\nModel Warmup Failed! (code:%d)\n",er);
        }
        return ModelLoadResult::SUCCESS;
    }
    else if(file_format==FileFormat::GGUF_GENERIC)
    {
        llama_backend_init();
        int num_backends = ggml_backend_reg_count();
        printf("Number of Backends: %d\n",num_backends);
        for (size_t i = 0; i < num_backends; i++) {
            auto * reg = ggml_backend_reg_get(i);
            printf("Backend %d: %s\n", i, ggml_backend_reg_name(reg));
        }

        if(inputs.rpc_mode==2) //host mode, not supposed to happen
        {
            printf("\nShould not reach here, RPC host does not need to load models.\n");
            return ModelLoadResult::FAIL;
        }
        else if(inputs.rpc_mode==1) //connect
        {
            std::string servers = inputs.rpc_targets;
            connect_rpc_servers(servers);
        }

        if (kcpp_data->n_ubatch < kcpp_data->n_batch) {
            int gpu_count = 0;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                gpu_count += ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
            }
            kcpp_pipeline_parallelism = gpu_count > 1;
        }

        llama_model_params model_params = llama_model_default_params();
        llama_context_params llama_ctx_params = llama_context_default_params();
        model_params.lazy_mode = static_cast<llama_lazy_mode>(inputs.lazy_mode);
        llama_ctx_params.moe_cache_size = static_cast<size_t>(inputs.moe_cache_mib) * 1024 * 1024;
        const bool configure_batch_cache = continuous_batching_slots > 1 &&
            !inputs.use_mtp && draftmodel_filename.empty() && !load_guidance &&
            !kcpp_data->use_smartcontext && !kcpp_data->use_contextshift;
        uint64_t kv_token_budget = std::max(1, clamped_max_context_length);
        if(configure_batch_cache && inputs.parallel_total_context > 0)
        {
            if(inputs.parallel_total_context < clamped_max_context_length)
            {
                printf("Warning: Parallel total context cannot be smaller than the per-request context; using %d tokens.\n",
                    clamped_max_context_length);
            }
            else
            {
                kv_token_budget = (uint64_t)inputs.parallel_total_context;
            }
        }
        const uint64_t max_kv_token_budget = (uint64_t)std::numeric_limits<uint32_t>::max() -
            extra_context_handle_fragmentation - 255; // leave room for llama.cpp's 256-token alignment
        if(kv_token_budget > max_kv_token_budget)
        {
            printf("Warning: Requested continuous batching KV pool is too large; clamping to %llu tokens.\n",
                (unsigned long long)max_kv_token_budget);
            kv_token_budget = max_kv_token_budget;
        }
        batch_kv_token_budget = (int64_t)kv_token_budget;
        llama_ctx_params.n_ctx = (uint32_t)kv_token_budget;
        llama_ctx_params.n_ctx += extra_context_handle_fragmentation;
        if(configure_batch_cache)
        {
            printf("Continuous batching: shared KV token budget is %lld (%.2fx per-request context).\n",
                (long long)batch_kv_token_budget,
                (double)batch_kv_token_budget / std::max(1, clamped_max_context_length));
        }

        llama_ctx_params.offload_kqv = !inputs.low_vram;
        llama_ctx_params.kv_unified = true;
        if((inputs.use_mtp || draftmodel_filename != "") && inputs.draft_amount > 0)
        {
            // Match llama-server's target rollback slots for speculative verification.
            llama_ctx_params.n_rs_seq = inputs.draft_amount;
        }
        if(inputs.use_direct_io)
        {
            model_params.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
        }
        else if(inputs.use_mlock)
        {
            model_params.load_mode = inputs.use_mmap ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MLOCK;
        }
        else
        {
            model_params.load_mode = inputs.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
        }
        model_params.n_gpu_layers = inputs.gpulayers;
        model_params.no_host = inputs.no_host;
        model_params.load_mtp = inputs.use_mtp;
        kcpp_permit_any_repack = !(inputs.use_mmap || inputs.use_direct_io);

        //set device overrides if needed
        std::vector<ggml_backend_dev_t> devices_override;
        std::string dev_override_str = inputs.devices_override;
        if(dev_override_str!="")
        {
            devices_override = kcpp_parse_device_list(dev_override_str);
            if(devices_override.size()>0)
            {
                printf("\nOverriding with %zu devices...\n",devices_override.size()-1);
                model_params.devices = devices_override.data();
            }
        }

        if(kcpp_parseinfo_maindevice>0)
        {
            printf("Main GPU device: Try set to %d\n",kcpp_parseinfo_maindevice);
        }

        if(kcpp_backend_check(KCPP_BACKENDS_USE_CUDA)) {
            printf("CUDA MMQ: %s\n",(inputs.use_mmq?"True":"False"));
            printf("---\nInitializing CUDA/HIP, please wait, the following step may take a few minutes (only for first launch)...\n---\n");
            kcpp_backend_cuda_set_mul_mat_q(inputs.use_mmq);
        }

        model_params.main_gpu = kcpp_parseinfo_maindevice;
        model_params.split_mode = (inputs.splitmode>0?((llama_split_mode)(inputs.splitmode)):llama_split_mode::LLAMA_SPLIT_MODE_LAYER);

        llama_ctx_params.n_batch = kcpp_data->n_batch;
        llama_ctx_params.n_ubatch = kcpp_data->n_ubatch;
        if(continuous_batching_slots > 0)
        {
            // friend.cpp: + scratch sequences, so /api/extra/score evaluates several
            // continuations in one decode on top of a shared prompt (friend_score_eval)
            llama_ctx_params.n_seq_max = continuous_batching_slots + 1 + FRIEND_SCORE_SEQS;
        }
        llama_ctx_params.n_threads = kcpp_data->n_threads;
        llama_ctx_params.n_threads_batch = kcpp_data->n_blasthreads;

        if(has_tensor_split(inputs.tensor_split, tensor_split_max)) {
            printf("\nApplying Tensor Split...\n");
            model_params.tensor_split = inputs.tensor_split;
        }

        //compat for old falcon
        if(file_format_meta.fileversion==1)
        {
            //apply compat fix
            printf("\nUsing older tokenizer for GGUFv1...");
            OldBPETokenizerMode = true;
        }

        std::vector<llama_model_kv_override> kvos; //ensure it keeps in scope until model is created
        std::vector<llama_model_tensor_buft_override> tenos; //ensure it keeps in scope until model is created
        std::vector<std::string> temp_tensor_names; //store temp tensor names to have mem references.
        temp_tensor_names.reserve(llama_max_tensor_buft_overrides()); //very important, prevents vector from reallocating
        tenos.reserve(llama_max_tensor_buft_overrides());
        if(inputs.moe_experts>0)
        {
            printf("\nOverriding number of experts to %d\n",inputs.moe_experts);
            llama_model_kv_override kvo;
            std::string moekeystr = "llama";
            if(file_format_meta.model_architecture_str!="")
            {
                moekeystr = file_format_meta.model_architecture_str;
            }
            moekeystr += ".expert_used_count";

            const char * moekey = moekeystr.c_str();
            std::strncpy(kvo.key, moekey, sizeof(kvo.key) - 1);
            kvo.key[sizeof(kvo.key) - 1] = '\0'; // Ensure null termination
            kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
            kvo.val_i64 = inputs.moe_experts;
            kvos.push_back(kvo);
        }
        for(int x=0;x<overridekv_max;++x)
        {
            std::string override_kv = inputs.override_kv[x];
            if(override_kv != "" && file_format==FileFormat::GGUF_GENERIC)
            {
                printf("\nAttempting to apply KV override: %s...\n",override_kv.c_str());
                bool kvo_ok = string_parse_kv_override(override_kv.c_str(),kvos);
                LLAMA_LOG_INFO("\nKV override parse: %s\n",(kvo_ok?"success":"failed"));
                fflush(stdout);
            }
        }

        if(kvos.size()>0)
        {
            kvos.emplace_back();
            kvos.back().key[0] = 0;
            model_params.kv_overrides = kvos.data();
        }
        //handle override tensor
        std::string tensoroverrides = inputs.override_tensors;

        if(ggml_backend_dev_count()>1 && inputs.moecpu>0)
        {
            std::string toadd = "";
            for (int i = 0; i < inputs.moecpu; ++i) {
                std::string tmp = string_format("blk\\.%d\\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU", i);
                if(i>0)
                {
                    tmp = "," + tmp;
                }
                toadd += tmp;
            }
            if (tensoroverrides == "") {
                tensoroverrides = toadd;
            } else {
                tensoroverrides += "," + toadd;
            }
            printf("Overriding %d MoE layers to CPU...\n",inputs.moecpu);
        }
        if(ggml_backend_dev_count()>1 && inputs.ffncpu>0)
        {
            std::string toadd = "";
            for (int i = 0; i < inputs.ffncpu; ++i) {
                std::string tmp = string_format("blk\\.%d\\.ffn_(up|down|gate)\\.=CPU", i);
                if(i>0)
                {
                    tmp = "," + tmp;
                }
                toadd += tmp;
            }
            if (tensoroverrides == "") {
                tensoroverrides = toadd;
            } else {
                tensoroverrides += "," + toadd;
            }
            printf("Overriding %d dense FFN layers to CPU...\n",inputs.ffncpu);
        }
        if(tensoroverrides!="" && ggml_backend_dev_count()>1)
        {
            printf("Handling Override Tensors for backends: ");
            std::map<std::string, ggml_backend_buffer_type_t> buft_list;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto *      dev  = ggml_backend_dev_get(i);
                auto *      buft = ggml_backend_dev_buffer_type(dev);
                if (buft) {
                    std::string name = ggml_backend_buft_name(buft);
                    printf("%s ", name.c_str());
                    buft_list[name] = buft;
                }
            }
            printf("\n\n");
            for (const auto & overrider : string_split<std::string>(tensoroverrides, ',')) {
                std::string::size_type pos = overrider.find('=');
                if (pos == std::string::npos) {
                    printf("\nInvalid Override Tensor: %s\n",overrider.c_str());
                    continue;
                }
                std::string tensor_name = overrider.substr(0, pos);
                std::string buffer_type = overrider.substr(pos + 1);
                string_trim_whitespace(tensor_name);
                string_trim_whitespace(buffer_type);

                if (buft_list.find(buffer_type) == buft_list.end()) {
                    printf("\nUnknown Buffer Type: %s\n",buffer_type.c_str());
                    continue;
                }
                llama_model_tensor_buft_override nto;
                temp_tensor_names.push_back(tensor_name);
                nto.pattern = temp_tensor_names[temp_tensor_names.size()-1].c_str();
                nto.buft =  buft_list.at(buffer_type);
                tenos.push_back(nto);
                printf("Override Tensor: %s to %s\n",tensor_name.c_str(),buffer_type.c_str());
            }
        }
        if(tenos.size()>0)
        {
            tenos.push_back({nullptr, nullptr});
            model_params.tensor_buft_overrides = tenos.data();
        }

        //set some ctx params early so autofit can use them.
        llama_ctx_params.flash_attn_type = (kcpp_data->flash_attn?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED);
        llama_ctx_params.swa_full = kcpp_data->swa_full;
        llama_ctx_params.type_k = (inputs.quant_k==4?GGML_TYPE_Q4_0:(inputs.quant_k==3?GGML_TYPE_Q5_1:(inputs.quant_k==2?GGML_TYPE_Q8_0:(inputs.quant_k==1?GGML_TYPE_BF16:GGML_TYPE_F16))));
        llama_ctx_params.type_v = (inputs.quant_v==4?GGML_TYPE_Q4_0:(inputs.quant_v==3?GGML_TYPE_Q5_1:(inputs.quant_v==2?GGML_TYPE_Q8_0:(inputs.quant_v==1?GGML_TYPE_BF16:GGML_TYPE_F16))));

        //apply overrides from autofit
        std::vector<float> tensor_split_temp(llama_max_devices(), 0.0f);
        std::vector<llama_model_tensor_buft_override> fit_tensor_overrides;
        std::vector<size_t> fit_params_target = std::vector<size_t>(llama_max_devices(),1024*1024*1024);
        if(inputs.autofit)
        {
            kcpp_backend_hip_initialize();

            std::map<ggml_backend_dev_t, size_t> mmproj_reserves;
            if(mmproj_filename != "" && file_format==FileFormat::GGUF_GENERIC && !inputs.mmproj_cpu)
            {
                mtmd_context_params ctx_mtmd_params = init_mtmd_ctx_params(inputs.mmproj_cpu,true);
                if(ctx_mtmd_params.use_gpu)
                {
                    printf("\nEstimating MMProj GPU usage...\n");
                    mmproj_reserves = mtmd_get_memory_usage(mmproj_filename.c_str(), ctx_mtmd_params).backend_mem_usage;
                    if(mmproj_reserves.empty())
                    {
                        printf("Warning: failed to estimate MMProj memory usage; autofit cannot reserve space for it.\n");
                    }
                    for (const auto & [dev, size] : mmproj_reserves) {
                        if(ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU)
                        {
                            printf("MMProj Autofit Usage (%s): %.2f MiB\n", ggml_backend_dev_name(dev), size / (1024.0 * 1024.0));
                        }
                    }
                }
            }

            size_t taxmb = inputs.autofit_tax_mb;
            if(file_format==FileFormat::GGUF_GENERIC && (draftmodel_filename != "" || inputs.use_mtp))
            {
                try
                {
                    size_t drafttax = estimate_draft_autofit_tax_mb(
                        kcpp_data->model_filename,
                        draftmodel_filename,
                        model_params,
                        llama_ctx_params,
                        inputs.draft_gpusplit,
                        inputs.draft_gpulayers,
                        inputs.use_mtp);
                    if(drafttax > 0)
                    {
                        taxmb += drafttax;
                        printf("\nDraft Autofit Usage: %zu MB", drafttax);
                    }
                }
                catch(const std::exception & e)
                {
                    printf("\nWarning: failed to estimate draft model autofit usage: %s\n", e.what());
                }
            }
            printf("\nAttempting to use llama.cpp's automating fitting code. This will override all your layer configs, may or may not work!\n");
            const llama_model_params original_model_params = model_params;
            const llama_context_params original_ctx_params = llama_ctx_params;
            //zero out any customizations made
            fit_tensor_overrides.resize(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
            model_params.tensor_buft_overrides = fit_tensor_overrides.data();
            model_params.tensor_split = tensor_split_temp.data();
            model_params.n_gpu_layers = -1; //must be this value to be considered default
            printf("Autofit Reserve Space: %zu MB\n",taxmb);
            //disable log spam
            bool dospam = (debugmode==1 && !is_quiet);
            ggml_log_callback currlogger;
            void * curruserdat;
            auto oldverbosity = common_log_get_verbosity_thold();
            if(!dospam)
            {
                llama_log_get(&currlogger, &curruserdat);
                llama_log_set(log_callback_off, nullptr);
                common_log_set_verbosity_thold(GGML_LOG_LEVEL_NONE);
            }
            fit_params_target[0] = taxmb*1024*1024;
            bool success = (common_fit_params(kcpp_data->model_filename.c_str(), &model_params, &llama_ctx_params,
            tensor_split_temp.data(), fit_tensor_overrides.data(), fit_params_target.data(), kcpp_data->n_ctx, nullptr,
            dospam?GGML_LOG_LEVEL_DEBUG:GGML_LOG_LEVEL_NONE, mmproj_reserves)==COMMON_PARAMS_FIT_STATUS_SUCCESS);
            if(!dospam)
            {
                llama_log_set(currlogger, curruserdat);
                common_log_set_verbosity_thold(oldverbosity);
            }
            common_log_flush(common_log_main());
            fflush(stderr);
            const std::string fitted_params = get_fitted_params_str(model_params,llama_ctx_params);
            printf("Autofit Success: %d, Autofit Result: %s\n",success,fitted_params.c_str());
            fflush(stdout);
            if(!success)
            {
                //revert to previous
                model_params = original_model_params;
                llama_ctx_params = original_ctx_params;
            }
        }

        llama_model * llamamodel = llama_model_load_from_file(kcpp_data->model_filename.c_str(), model_params);
        if (llamamodel == nullptr)
        {
            fprintf(stderr, "%s: error: failed to load model '%s'\n", __func__, kcpp_data->model_filename.c_str());
            return ModelLoadResult::FAIL;
        }

        //now that the model is loaded, immediately check if SWA is used
        bool model_has_swa = (llama_model_n_swa(llamamodel)!=0);
        if(!model_has_swa)
        {
             printf("\nThis model does not use SWA\n");
        }
        else if(kcpp_data->swa_full)
        {
            printf("\nThis model has SWA, but SWA Mode IS DISABLED! Full sized context will be used.\n");
        }
        else
        {
            if (kcpp_data->use_contextshift) {
                kcpp_data->use_contextshift = false;  //cannot use shifting with SWA
                printf("\nSWA Mode is ENABLED!\nNote that using SWA Mode cannot be used with Context Shifting!\nContext shifting is DISABLED!\n");
            } else if (kcpp_data->use_fastforward) {
                printf("\nSWA Mode is ENABLED!\nNote that using SWA Mode cannot be used with Context Shifting, and can lead to degraded recall when combined with Fast Forwarding!\n");
            } else {
                printf("\nSWA Mode IS ENABLED!\nNote that using SWA Mode cannot be used with Context Shifting\n");
            }
        }

        //prepare savestate slots
        savestate_limit = inputs.smartcacheslots;
        rnn_reusable_slot_idx = -1;
        rnn_lifeboat_slot_idx = -1;
        rnn_lifeboat_hard_reserved = false;

        //if RNN model AND shifting and fastforward is on, enable smartcache
        if((llama_model_is_recurrent(llamamodel) || llama_model_is_hybrid(llamamodel)) && kcpp_data->use_fastforward && kcpp_data->use_contextshift)
        {
            if(savestate_limit>0)
            {
                printf("RNN or Hybrid model with FF and shifting flags enabled - SmartCache will be enabled with extra slots. Disable CtxShift if you do not want this.\n",savestate_limit);
                kcpp_data->smartcache = true;
                savestate_limit += 1;
                rnn_reusable_slot_idx = savestate_limit - 1;
                if(inputs.smartcacheslots >= smartcache_rnn_lifeboat_extra_slot_min_user_slots)
                {
                    savestate_limit += 1;
                    rnn_lifeboat_slot_idx = savestate_limit - 1;
                    rnn_lifeboat_hard_reserved = true;
                }
            }
        }
        savestates.resize(savestate_limit);

        // friend.cpp: tiered prompt cache. Reuse needs fast-forward; when on it replaces
        // SmartCache's automatic slot switching (the admin save/load slots keep working).
        {
            friend_cache::store::config cc;
            cc.ram_budget  = (size_t) std::max(0, inputs.friend_cache_ram_mb) << 20;
            cc.disk_budget = (size_t) std::max(0, inputs.friend_cache_disk_mb) << 20;
            cc.disk_dir    = inputs.friend_cache_dir ? inputs.friend_cache_dir : "";
            cc.min_tokens  = (size_t) std::max(1, inputs.friend_cache_min_tokens);
            friend_cache_capture_tokens = (size_t) std::max(1, inputs.friend_cache_capture_tokens);
            friend_cvec_dir = inputs.friend_cvec_dir ? inputs.friend_cvec_dir : "";
            friend_draft_adaptive = !inputs.friend_draft_fixed;
            friend_idle_ms = std::max(0, inputs.friend_cache_idle_ms);
            if(!kcpp_data->use_fastforward)
            {
                cc.ram_budget = 0;
            }
            // everything that changes what a seq state means or how it is laid out
            std::string fp = "friend-cache-v1|" + kcpp_data->model_filename + "|" + draftmodel_filename;
            for(const std::string & f : {kcpp_data->model_filename, draftmodel_filename})
            {
                std::error_code ec;
                if(!f.empty())
                {
                    fp += "|" + std::to_string(std::filesystem::file_size(f, ec));
                    fp += "|" + std::to_string((long long) std::filesystem::last_write_time(f, ec).time_since_epoch().count());
                }
            }
            fp += "|k" + std::to_string((int) llama_ctx_params.type_k) + "|v" + std::to_string((int) llama_ctx_params.type_v);
            fp += "|fa" + std::to_string((int) llama_ctx_params.flash_attn_type) + "|swa" + std::to_string((int) llama_ctx_params.swa_full);
            fp += "|mtp" + std::to_string((int) inputs.use_mtp);
            cc.fingerprint = friend_cache::hash_hex(fp);
            friend_cache::global().configure(cc);
            friend_cache_on = friend_cache::global().enabled();
            friend_cache_recurrent = llama_model_is_recurrent(llamamodel) || llama_model_is_hybrid(llamamodel);
            if(friend_cache_on)
            {
                kcpp_data->smartcache = false;
            }
        }
        if(kcpp_data->smartcache)
        {
            printf("SmartCache: Prepared %d KV slots\n",savestate_limit);
        }
        if(!kcpp_data->use_fastforward && kcpp_data->smartcache)
        {
            kcpp_data->smartcache = false;
            printf("\nSmartCache IS DISABLED!\nSmartCache requires Fast Forwarding!\n");
        }

        if(llama_model_rope_type(llamamodel)==LLAMA_ROPE_TYPE_MROPE || llama_model_rope_type(llamamodel)==LLAMA_ROPE_TYPE_IMROPE)
        {
            printf("\nMRope is used, context shift will be disabled!\n");
            kcpp_data->use_contextshift = false;
            use_mrope = true;
        }

        if(overwriteRope)
        {
            llama_ctx_params.rope_freq_base = rope_freq_base;
            llama_ctx_params.rope_freq_scale = rope_freq_scale;
        }
        else
        {
            //if the model modifes rope in any way, or uses yarn, use the model values. Otherwise, use our automatic ones
            //special exception for llama, which uses auto scale
            if(inputs.overridenativecontext > 0)
            {
                printf("Automatic RoPE Scaling: Adjust based on override train context of %d.\n",inputs.overridenativecontext);
                rope_freq_base = CalcGradientAIRopeFreqBase(llamamodel->hparams.rope_freq_base_train, inputs.overridenativecontext, kcpp_data->n_ctx);
                llama_ctx_params.rope_freq_base = rope_freq_base;
                llama_ctx_params.rope_freq_scale = rope_freq_scale;
                printf("Automatic RoPE Scaling: Using (scale:%.3f, base:%.1f).\n", rope_freq_scale, rope_freq_base);
            }
            else if((llamamodel->hparams.rope_freq_base_train!=10000.0f && llamamodel->hparams.rope_freq_base_train!=500000.0f) ||
            llamamodel->hparams.rope_freq_scale_train!=1.0f ||
            llamamodel->hparams.rope_scaling_type_train==2)
            {
                printf("Automatic RoPE Scaling: Using model internal value.\n");
            }
            else
            {
				//Calculate rope_freq_base using the gradientAI formula, solar requires ctx *8 for correct scaling
                rope_freq_base = CalcGradientAIRopeFreqBase(llamamodel->hparams.rope_freq_base_train, file_format_meta.n_ctx_train, kcpp_data->n_ctx);
                llama_ctx_params.rope_freq_base = rope_freq_base;
                llama_ctx_params.rope_freq_scale = rope_freq_scale;
                printf("Automatic RoPE Scaling: Using (scale:%.3f, base:%.1f).\n", rope_freq_scale, rope_freq_base);
            }
        }

        if(file_format_meta.model_architecture==llm_arch::LLM_ARCH_RWKV6 || file_format_meta.model_architecture==llm_arch::LLM_ARCH_RWKV7
        || file_format_meta.model_architecture==llm_arch::LLM_ARCH_ARWKV7 || file_format_meta.model_architecture==llm_arch::LLM_ARCH_RWKV6QWEN2)
        {
            printf("\nRWKV6 Overriding EOS and BOS IDs to 0\n");
            llamamodel->vocab.set_eos_bos(0,0);
        }

        llama_ctx_v4 = llama_init_from_model(llamamodel, llama_ctx_params);
        if(load_guidance)
        {
            // The configured cache is a target-context VRAM budget. Reusing the
            // same params here would allocate it a second time and autofit only
            // accounts for the target context.
            llama_context_params guidance_ctx_params = llama_ctx_params;
            guidance_ctx_params.moe_cache_size = 0;
            guidance_ctx = llama_init_from_model(llamamodel, guidance_ctx_params);
        }

        if (llama_ctx_v4 == NULL)
        {
            fprintf(stderr, "%s: error: failed to load model '%s'\n", __func__, kcpp_data->model_filename.c_str());
            return ModelLoadResult::FAIL;
        }

        //we use a threadpool, greatly speeds up qwen3moe tg
        ggml_threadpool_params threadpool1_params, threadpool2_params;
        ggml_threadpool_params_init(&threadpool1_params,kcpp_data->n_threads);
        ggml_threadpool_params_init(&threadpool2_params,kcpp_data->n_blasthreads);
        if(inputs.highpriority)
        {
            threadpool1_params.prio = GGML_SCHED_PRIO_HIGH;
            threadpool2_params.prio = GGML_SCHED_PRIO_HIGH;
        }

        printf("Threadpool set to %d threads and %d blasthreads...\n", kcpp_data->n_threads,kcpp_data->n_blasthreads);
        struct ggml_threadpool * threadpool1 = ggml_threadpool_new(&threadpool1_params);
        struct ggml_threadpool * threadpool2 = ggml_threadpool_new(&threadpool2_params);
        if (!threadpool1 || !threadpool2) {
            fprintf(stderr, "%s: error: failed to create threadpool.\n", __func__);
            return ModelLoadResult::FAIL;
        }
        llama_attach_threadpool(llama_ctx_v4, threadpool1, threadpool2);

        // friend.cpp: LoRA / control-vector / head pools. The legacy --lora file arrives in
        // the LoRA pool as a default-on entry (scale = --loramult), so old command lines
        // behave exactly as before; everything else is selectable per request.
        friend_adapters::free_pools();
        if (!friend_adapters::load_pools(llamamodel, inputs.friend_lora_pool, inputs.friend_cvec_pool, inputs.friend_head_pool))
        {
            fprintf(stderr, "%s: error: failed to load adapter pools\n", __func__);
            return ModelLoadResult::FAIL;
        }
        friend_active_profile = friend_adapters::default_profile();
        friend_ctx_kv_key = friend_active_profile.kv_key;
        friend_active_scope = friend_adapters::kv_scope();
        friend_active_scope.key = friend_active_profile.kv_key;
        if (!friend_adapters::apply(friend_active_profile, friend_model_contexts()))
        {
            return ModelLoadResult::FAIL;
        }
        if(inputs.friend_profile_lanes > 1 && (inputs.use_mtp || load_guidance || !draftmodel_filename.empty())) {
            fprintf(stderr, "friend: profile lanes require batching without model speculation or CFG\n");
            return ModelLoadResult::FAIL;
        }
        if(friend_disaggregated_prefill && inputs.friend_profile_lanes < 2) {
            fprintf(stderr, "friend: --disaggregated-prefill requires --profile-lanes >= 2\n");
            return ModelLoadResult::FAIL;
        }
        if(!friend_init_batch_lanes(llamamodel, llama_ctx_params, inputs.friend_profile_lanes))
            return ModelLoadResult::FAIL;
        // The main context already has the default profile from above.  Extra
        // lanes are new llama contexts, so bind that same profile before the
        // first request can reach them.  Without this, a lane would silently
        // run the base weights while its sibling ran the configured default
        // LoRA/vector/head profile.
        if(!friend_bind_default_profile_to_lanes()) return ModelLoadResult::FAIL;
        friend_register_head_pools();

        if(mmproj_filename != "" && file_format==FileFormat::GGUF_GENERIC)
        {
            printf("\nAttempting to apply Multimodal Projector: %s\n", mmproj_filename.c_str());
            mtmd_context_params ctx_mtmd_params = init_mtmd_ctx_params(inputs.mmproj_cpu,false);
            mtmd_ctx = mtmd_init_from_file(mmproj_filename.c_str(), llamamodel, ctx_mtmd_params);
            if(mtmd_ctx == nullptr) {
                fprintf(stderr, "%s: error: failed to load mmproj model!\n", __func__);
                return ModelLoadResult::FAIL;
            }
            vision_multimodal_supported = mtmd_support_vision(mtmd_ctx);
            audio_multimodal_supported = mtmd_support_audio(mtmd_ctx);
        }

        const llama_vocab * tmpvocab = llama_model_get_vocab(llamamodel);
        n_vocab = llama_vocab_n_tokens(tmpvocab);

        if((draftmodel_filename != "" || inputs.use_mtp) && file_format==FileFormat::GGUF_GENERIC)
        {
            if(mtmd_ctx!=nullptr)
            {
                printf("Warning: Speculative decoding and MTP may not work well with multimodal projectors!\n");
            }

            speculative_chunk_amt = inputs.draft_amount;
            if(draftmodel_filename != "")
            {
                if(inputs.use_mtp)
                {
                    printf("\nBoth --draftmodel and --usemtp were provided. The draft model will be used for speculative decoding.\n");
                }
                printf("\nAttempting to load draft model for speculative decoding. It will be fully offloaded if possible. Vocab must match the main model.\n");
                speculative_decoding_setup(draftmodel_filename, llama_ctx_v4, model_params, llama_ctx_params, n_vocab, inputs.draft_gpusplit, inputs.draft_gpulayers);
            }
            else
            {
                mtp_decoding_setup(llamamodel, llama_ctx_v4, llama_ctx_params);
            }

        }
        if(draft_is_mtp && draft_spec)
        {
            mtp_uses_spec_checkpoint = common_context_can_seq_rm(llama_ctx_v4) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
            if(mtp_uses_spec_checkpoint)
            {
                printf("\nMTP speculative decoding will use checkpoints for draft mismatch recovery.\n");
            }
        }

        //we cannot really trust the add bos in vocab. old models don't set it.
        // instead, we EXPLICITY need to find the add_bos_token key==false to automatically set it off.
        if(!llamamodel->vocab.get_add_bos() && add_bos_token && file_format_meta.explicitly_no_bos && file_format_meta.model_architecture!=llm_arch::LLM_ARCH_GEMMA4) //gemma4 MUST have bos even if meta says no
        {
            printf("\nThis architecture has explicitly disabled the BOS token - if you need it, you must add it manually.\n");
            add_bos_token = false;
        }
        if (file_format == FileFormat::GGUF_GENERIC && (file_format_meta.model_architecture == llm_arch::LLM_ARCH_GLM4 || file_format_meta.model_architecture == llm_arch::LLM_ARCH_GLM4_MOE || file_format_meta.model_architecture == llm_arch::LLM_ARCH_DEEPSEEK2)) {
            std::string temp = gpttype_get_chat_template();
            if (temp.find("[gMASK]<sop>") != std::string::npos) {
                printf("GLM-4 will have no automatic BOS token.\n");
                add_bos_token = false;
            }
        }
        printf("Starting model warm up, please wait a moment...\n");

        //warmup at least 33 tokens to trigger batch
        std::vector<int> tmp;
        for (int i = 1; i <= 33; ++i) {
            tmp.push_back(i);
        }
        llama_memory_clear(llama_get_memory(llama_ctx_v4),true);
        auto er = llama_decode(llama_ctx_v4, llama_batch_get_one(tmp.data(), tmp.size()));
        if(er!=0)
        {
            printf("\nModel Warmup Failed! (code:%d)\n",er);
        }
        tmp = {1};
        llama_memory_clear(llama_get_memory(llama_ctx_v4),true);
        er = llama_decode(llama_ctx_v4, llama_batch_get_one(tmp.data(), tmp.size()));
        if(er!=0)
        {
            printf("\nModel Warmup Failed! (code:%d)\n",er);
        }
        if(configure_batch_cache)
        {
            batch_seq_rm_type = common_context_can_seq_rm(llama_ctx_v4);
            batch_swa_size = kcpp_data->swa_full ? 0 : std::max(0, llama_model_n_swa(llamamodel));
            if(debugmode==1 && !is_quiet)
            {
                printf("\n[Continuous batching cache: seq_rm=%d, SWA=%d, prompt checkpoints=%s]\n",
                    (int) batch_seq_rm_type, batch_swa_size,
                    (batch_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                     batch_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS || batch_swa_size > 0) ? "enabled" : "not needed");
            }
        }
        return ModelLoadResult::SUCCESS;
    }
    else if (file_format == FileFormat::RWKV_1 || file_format==FileFormat::RWKV_2)
    {
        //start loading the models first
        bool useWorldTokenizer = false;
        if (file_format == FileFormat::RWKV_1)
        {
            rwkv_ctx_v2 = rwkv_v2_init_from_file(kcpp_data->model_filename.c_str(), kcpp_data->n_threads);
            if (rwkv_ctx_v2 == NULL)
            {
                fprintf(stderr, "\nFailed to initialize legacy RWKV model.\n");
                return ModelLoadResult::FAIL;
            }
        }
        else //rwkv_2
        {
            rwkv_ctx_v3 = rwkv_init_from_file(kcpp_data->model_filename.c_str(), kcpp_data->n_threads);
            if (rwkv_ctx_v3 == NULL)
            {
                fprintf(stderr, "\nFailed to initialize RWKV model.\n");
                return ModelLoadResult::FAIL;
            }

            if(inputs.gpulayers>0)
            {
                rwkv_gpu_offload_layers(rwkv_ctx_v3,inputs.gpulayers);
            }

            const struct rwkv_file_header & header = rwkv_ctx_v3->instance->model.header;
            const size_t n_vocab = header.n_vocab;
            printf("\nDetected Vocab: %zu",n_vocab);
            if(n_vocab>60000)
            {
                printf("\nUsing WORLD TOKENIZER");
                useWorldTokenizer = true;
            }
        }

        std::string word;
        if(useWorldTokenizer)
        {
            read_rwkv_world_vocab();
        }
        else
        {
            read_rwkv_vocab();
        }

        int vocabsiz = rwkv_vocab.size();
        for (int i = 0; i < vocabsiz; i++)
        {
            uint32_t len;
            word = rwkv_vocab[i];
            vocab.token_to_id[word] = i;
            vocab.id_to_token[i] = word;
        }
        printf("\nRWKV Vocab: %u\n", vocabsiz);
        logits.resize(vocabsiz);

        n_vocab = vocab.id_to_token.size(); //handled separately

        if (file_format == FileFormat::RWKV_1)
        {

            //setup buffers for rwkv state
            auto padding = 512u;
            const size_t state_count = rwkv_v2_get_state_buffer_element_count(rwkv_ctx_v2);
            const size_t logit_count = rwkv_v2_get_logits_buffer_element_count(rwkv_ctx_v2);
            if (state_count > (SIZE_MAX - padding) / sizeof(float) ||
                logit_count > (SIZE_MAX - padding) / sizeof(float) ||
                (size_t) vocabsiz > logit_count)
            {
                fprintf(stderr, "\nInvalid RWKV state, logits, or vocabulary size.\n");
                return ModelLoadResult::FAIL;
            }
            auto statebufsiz = state_count * sizeof(float) + padding;
            auto logitbufsiz = logit_count * sizeof(float) + padding;

            printf("\nRWKV old Init: State Buffer:%lu, Logit Buffer:%lu\n", statebufsiz, logitbufsiz);
            rwkv_ctx_v2->state_out = (float *)malloc(statebufsiz);
            rwkv_ctx_v2->logits_out = (float *)malloc(logitbufsiz);
            rwkv_ctx_v2->state_in = nullptr;
            if (rwkv_ctx_v2->state_out == NULL || rwkv_ctx_v2->logits_out == NULL)
            {
                fprintf(stderr, "\nFailed to allocate legacy RWKV state or logits buffers.\n");
                free(rwkv_ctx_v2->state_out);
                free(rwkv_ctx_v2->logits_out);
                rwkv_ctx_v2->state_out = NULL;
                rwkv_ctx_v2->logits_out = NULL;
                return ModelLoadResult::FAIL;
            }

            bool testeval = rwkv_v2_eval(rwkv_ctx_v2, 0, rwkv_ctx_v2->state_in, rwkv_ctx_v2->state_out, rwkv_ctx_v2->logits_out);
            if (!testeval)
            {
                printf("\nError: RWKV old Init Eval Failed!\n");
                return ModelLoadResult::FAIL;
            }

            memcpy(logits.data(), rwkv_ctx_v2->logits_out, sizeof(float) * vocabsiz);
            return ModelLoadResult::SUCCESS;
        }
        else
        {
            //setup buffers for rwkv state
            auto padding = 512u;
            const size_t state_count = rwkv_get_state_buffer_element_count(rwkv_ctx_v3);
            const size_t logit_count = rwkv_get_logits_buffer_element_count(rwkv_ctx_v3);
            if (state_count > (SIZE_MAX - padding) / sizeof(float) ||
                logit_count > (SIZE_MAX - padding) / sizeof(float) ||
                (size_t) vocabsiz > logit_count)
            {
                fprintf(stderr, "\nInvalid RWKV state, logits, or vocabulary size.\n");
                return ModelLoadResult::FAIL;
            }
            auto statebufsiz = state_count * sizeof(float) + padding;
            auto logitbufsiz = logit_count * sizeof(float) + padding;

            printf("\nRWKV Init: State Buffer:%lu, Logit Buffer:%lu\n", statebufsiz, logitbufsiz);
            rwkv_ctx_v3->state_out = (float *)malloc(statebufsiz);
            rwkv_ctx_v3->logits_out = (float *)malloc(logitbufsiz);
            rwkv_ctx_v3->state_in = nullptr;
            if (rwkv_ctx_v3->state_out == NULL || rwkv_ctx_v3->logits_out == NULL)
            {
                fprintf(stderr, "\nFailed to allocate RWKV state or logits buffers.\n");
                free(rwkv_ctx_v3->state_out);
                free(rwkv_ctx_v3->logits_out);
                rwkv_ctx_v3->state_out = NULL;
                rwkv_ctx_v3->logits_out = NULL;
                return ModelLoadResult::FAIL;
            }

            bool testeval = rwkv_eval(rwkv_ctx_v3, kcpp_data->n_threads, 0, rwkv_ctx_v3->state_in, rwkv_ctx_v3->state_out, rwkv_ctx_v3->logits_out);
            if (!testeval)
            {
                printf("\nError: RWKV Init Eval Failed!\n");
                return ModelLoadResult::FAIL;
            }

            memcpy(logits.data(), rwkv_ctx_v3->logits_out, sizeof(float) * vocabsiz);
            return ModelLoadResult::SUCCESS;
        }
    }
    else if (file_format == FileFormat::GPT2_1)
    {
        ModelLoadResult res = legacy_gpt2_model_load(kcpp_data->model_filename, gpt2_ctx_v1, vocab, file_format);
        if(res==ModelLoadResult::FAIL)
        {
            fprintf(stderr, "%s: failed to load model from '%s'\n", __func__, kcpp_data->model_filename.c_str());
            return res;
        }
        else if(res==ModelLoadResult::RETRY_LOAD)
        {
            printf("\nTensor Transposition Detected! Retrying GPT-2 model loading...");
            return res;
        }

        n_vocab = gpt2_ctx_v1.hparams.n_vocab;

         // determine the required inference memory per token:
        legacy_gpt2_eval(gpt2_ctx_v1, kcpp_data->n_threads, 0, { 0, 1, 2, 3 }, logits, mem_per_token, file_format);
        return ModelLoadResult::SUCCESS;
    }
    else if (file_format == FileFormat::GPT2_2 || file_format==FileFormat::GPT2_3 || file_format==FileFormat::GPT2_4)
    {
        if(file_format==FileFormat::GPT2_4)
        {
            ModelLoadResult res = gpt2_model_load(kcpp_data->model_filename, gpt2_ctx_v3, vocab, file_format, inputs.gpulayers);
            if(res==ModelLoadResult::FAIL)
            {
                fprintf(stderr, "%s: failed to load model from '%s'\n", __func__, kcpp_data->model_filename.c_str());
                return res;
            }
            else if(res==ModelLoadResult::RETRY_LOAD)
            {
                printf("\nTensor Transposition Detected! Retrying GPT-2 model loading...");
                return res;
            }

            n_vocab = gpt2_ctx_v3.hparams.n_vocab;

            // determine the required inference memory per token:
            gpt2_eval(gpt2_ctx_v3, kcpp_data->n_threads, 0, { 0, 1, 2, 3 }, logits, mem_per_token, v3_use_scratch);
            return ModelLoadResult::SUCCESS;
        }
        else
        {
            //newer format has bit unshuffling
            SetQuantsUnshuffled(file_format == FileFormat::GPT2_3);

            ModelLoadResult res = gpt2_v2_model_load(kcpp_data->model_filename, gpt2_ctx_v2, vocab, file_format, inputs.gpulayers);
            if(res==ModelLoadResult::FAIL)
            {
                fprintf(stderr, "%s: failed to load model from '%s'\n", __func__, kcpp_data->model_filename.c_str());
                return res;
            }
            else if(res==ModelLoadResult::RETRY_LOAD)
            {
                printf("\nTensor Transposition Detected! Retrying GPT-2 model loading...");
                return res;
            }

            n_vocab = gpt2_ctx_v2.hparams.n_vocab;

            // determine the required inference memory per token:
            gpt2_v2_eval(gpt2_ctx_v2, kcpp_data->n_threads, 0, { 0, 1, 2, 3 }, logits, mem_per_token, file_format);
            return ModelLoadResult::SUCCESS;
        }
    }
    else if (file_format == FileFormat::GPTJ_1 || file_format == FileFormat::GPTJ_2)
    {
        ModelLoadResult res = legacy_gptj_model_load(kcpp_data->model_filename, gptj_ctx_v1, vocab, file_format);
        if(res==ModelLoadResult::FAIL)
        {
            fprintf(stderr, "%s: failed to load model from '%s'\n", __func__, kcpp_data->model_filename.c_str());
            return res;
        }
        else if(res==ModelLoadResult::RETRY_LOAD)
        {
            printf("\nTensor Transposition Detected! Retrying GPT-J model loading...");
            return res;
        }

        n_vocab = gptj_ctx_v1.hparams.n_vocab;

         // determine the required inference memory per token:
        legacy_gptj_eval(gptj_ctx_v1, kcpp_data->n_threads, 0, { 0, 1, 2, 3 }, logits, mem_per_token, file_format);

        //if the logits are NAN or duplicated, it means the model is incompatible
        if(logits.size()>0 && IsNanCheck(logits[0]))
        {
            printf("\nBad Logits detected! Retrying GPT-J model loading...");
            ggml_v1_free(gptj_ctx_v1.ctx);
            return ModelLoadResult::RETRY_LOAD;
        }

        return ModelLoadResult::SUCCESS;
    }
    else if(file_format == FileFormat::GPTJ_3 || file_format == FileFormat::GPTJ_4 || file_format == FileFormat::GPTJ_5)
    {
        if(file_format == FileFormat::GPTJ_5)
        {
            ModelLoadResult loadresult = gptj_model_load(kcpp_data->model_filename, gptj_ctx_v3, vocab, inputs.gpulayers);
            if (loadresult == ModelLoadResult::FAIL)
            {
                fprintf(stderr, "%s: failed to load model from '%s'\n", __func__, kcpp_data->model_filename.c_str());
                return loadresult;
            }
            else if (loadresult == ModelLoadResult::RETRY_LOAD)
            {
                printf("\nTensor Transposition Detected! Retrying GPT-J model loading...");
                return loadresult;
            }

            n_vocab = gptj_ctx_v3.hparams.n_vocab;

            // determine the required inference memory per token:
            gptj_eval(gptj_ctx_v3, kcpp_data->n_threads, 0, { 0, 1, 2, 3 }, logits, mem_per_token, v3_use_scratch);

            //if the logits are NAN or duplicated, it means the model is incompatible
            std::vector<float> oldlogits(logits);

            //this is another hack because they change the library - we run the eval through the model
            //twice and compare logits. if they give the same logits for different inputs, model is broken
            gptj_eval(gptj_ctx_v3, kcpp_data->n_threads, 0, {4, 5, 6, 7}, logits, mem_per_token, v3_use_scratch);

            if(logits.size()>0 && (IsNanCheck(logits[0]) || LogitsDuplicated(oldlogits,logits)))
            {
                printf("\nBad Logits detected! Retrying GPT-J model loading...");
                ggml_v3_free(gptj_ctx_v3.ctx);
                return ModelLoadResult::RETRY_LOAD;
            }

            return ModelLoadResult::SUCCESS;
        }
        else
        {
            //newer format has bit unshuffling
            SetQuantsUnshuffled(file_format == FileFormat::GPTJ_4);

            ModelLoadResult loadresult = gptj_v2_model_load(kcpp_data->model_filename, gptj_ctx_v2, vocab, inputs.gpulayers);
            if (loadresult == ModelLoadResult::FAIL)
            {
                fprintf(stderr, "%s: failed to load model from '%s'\n", __func__, kcpp_data->model_filename.c_str());
                return loadresult;
            }
            else if (loadresult == ModelLoadResult::RETRY_LOAD)
            {
                printf("\nTensor Transposition Detected! Retrying GPT-J model loading...");
                return loadresult;
            }

            n_vocab = gptj_ctx_v2.hparams.n_vocab;

            // determine the required inference memory per token:
            gptj_v2_eval(gptj_ctx_v2, kcpp_data->n_threads, 0, { 0, 1, 2, 3 }, logits, mem_per_token);

            //if the logits are NAN or duplicated, it means the model is incompatible
            std::vector<float> oldlogits(logits);

            //this is another hack because they change the library - we run the eval through the model
            //twice and compare logits. if they give the same logits for different inputs, model is broken
            gptj_v2_eval(gptj_ctx_v2, kcpp_data->n_threads, 0, {4, 5, 6, 7}, logits, mem_per_token);

            if(logits.size()>0 && (IsNanCheck(logits[0]) || LogitsDuplicated(oldlogits,logits)))
            {
                printf("\nBad Logits detected! Retrying GPT-J model loading...");
                ggml_v2_free(gptj_ctx_v2.ctx);
                return ModelLoadResult::RETRY_LOAD;
            }

            return ModelLoadResult::SUCCESS;
        }
    }
    else if(file_format==FileFormat::NEOX_1 || file_format==FileFormat::NEOX_2 || file_format==FileFormat::NEOX_3 || file_format==FileFormat::NEOX_4 || file_format==FileFormat::NEOX_5|| file_format==FileFormat::NEOX_6|| file_format==FileFormat::NEOX_7)
    {
        if(file_format==FileFormat::NEOX_6|| file_format==FileFormat::NEOX_7)
        {
            ModelLoadResult res = gpt_neox_model_load(kcpp_data->model_filename, neox_ctx_v3, vocab, file_format, inputs.gpulayers);
            if(res==ModelLoadResult::FAIL)
            {
                fprintf(stderr, "%s: failed to load model from '%s'\n", __func__, kcpp_data->model_filename.c_str());
                return res;
            }
            else if(res==ModelLoadResult::RETRY_LOAD)
            {
                printf("\nIncorrect Tensor Size Detected! Retrying GPT-NeoX model loading...");
                return res;
            }

            n_vocab = neox_ctx_v3.hparams.n_vocab;

            // determine the required inference memory per token:
            gpt_neox_eval(neox_ctx_v3, kcpp_data->n_threads, 0, { 0, 1, 2, 3 }, logits, mem_per_token, v3_use_scratch);

            return ModelLoadResult::SUCCESS;
        }
        else
        {
            //newer format has bit unshuffling
            SetQuantsUnshuffled(file_format==FileFormat::NEOX_4 || file_format==FileFormat::NEOX_5);

            ModelLoadResult res = gpt_neox_v2_model_load(kcpp_data->model_filename, neox_ctx_v2, vocab, file_format);
            if(res==ModelLoadResult::FAIL)
            {
                fprintf(stderr, "%s: failed to load model from '%s'\n", __func__, kcpp_data->model_filename.c_str());
                return res;
            }
            else if(res==ModelLoadResult::RETRY_LOAD)
            {
                printf("\nIncorrect Tensor Size Detected! Retrying GPT-NeoX model loading...");
                return res;
            }

            n_vocab = neox_ctx_v2.hparams.n_vocab;

            // determine the required inference memory per token:
            gpt_neox_v2_eval(neox_ctx_v2, kcpp_data->n_threads, 0, { 0, 1, 2, 3 }, logits, mem_per_token);

            if(logits.size()>0 && file_format==FileFormat::NEOX_2 && !IsNanCheck(logits[0]))
            {
                //run the black magic eval to determine if it's redpajama. VERY UGLY HACK!
                std::vector<int> test_embd = ::gpt_tokenize(vocab, "1 2 3 4 5 6 7");
                auto orig_par_res = neox_ctx_v2.hparams.par_res;
                neox_ctx_v2.hparams.par_res = 0; //test with residual false
                gpt_neox_v2_eval(neox_ctx_v2, kcpp_data->n_threads, 0, test_embd, logits, mem_per_token);
                neox_ctx_v2.hparams.par_res = orig_par_res;
                int topid = std::max_element(logits.begin(),logits.end())-logits.begin();
                std::string predicted = vocab.id_to_token[topid].c_str();
                auto findresult = predicted.find("8");
                if(findresult != std::string::npos && findresult<2)
                {
                    printf("\n---\nOld RedPajama NeoX Detected! Switching to new format! (use_parallel_residual=False)\n");
                    ggml_v2_free(neox_ctx_v2.ctx);
                    return ModelLoadResult::RETRY_LOAD;
                }
            }

            return ModelLoadResult::SUCCESS;
        }

    }
    else if(file_format==FileFormat::MPT_1)
    {
        bool res = mpt_model_load(kcpp_data->model_filename, mpt_ctx_v3, vocab, inputs.gpulayers);
        if(res==false)
        {
            fprintf(stderr, "%s: failed to load model from '%s'\n", __func__, kcpp_data->model_filename.c_str());
            return ModelLoadResult::FAIL;
        }

        n_vocab = mpt_ctx_v3.hparams.n_vocab;

        // determine the required inference memory per token:
        mpt_eval(mpt_ctx_v3, kcpp_data->n_threads, 0, { 0, 1, 2, 3 }, logits, false, mem_per_token, v3_use_scratch);
        return ModelLoadResult::SUCCESS;
    }
    else
    {
        printf("\nUnknown Model, cannot load.\n");
        return ModelLoadResult::FAIL;
    }

}

bool gpttype_generate_abort()
{
    if(kcpp_data==nullptr)
    {
        printf("\nWarning: KCPP text generation not initialized!\n");
    }
    early_abort = true;
    return true;
}

//some quick prompt manipulation helper functions, these mutate the inputs
void ApplyPromptFormatAdjustments(std::string & added_memory, std::string & input_prompt)
{
    //prompt mod to improve coherency for GLM4, by ensuring injection for gmask, sop and an extra space
    //deepseek2 is actually used for glm 4.7 flash
    if (file_format == FileFormat::GGUF_GENERIC && (file_format_meta.model_architecture == llm_arch::LLM_ARCH_GLM4 || file_format_meta.model_architecture == llm_arch::LLM_ARCH_GLM4_MOE || file_format_meta.model_architecture == llm_arch::LLM_ARCH_DEEPSEEK2)) {
        std::string temp = gpttype_get_chat_template();
        if (temp.find("[gMASK]<sop>") != std::string::npos) {
            if (added_memory == "") {
                if (!input_prompt.empty() && input_prompt.rfind("[gMASK]", 0) == 0) {  //check startswith
                    input_prompt.erase(0, 7);
                }
                if (!input_prompt.empty() && input_prompt.rfind("<sop>", 0) == 0) {  //check startswith
                    input_prompt.erase(0, 5);
                }
                if (!input_prompt.empty() && input_prompt[0] == ' ') {  // check for leading space
                    input_prompt.erase(0, 1);
                }
                added_memory = "[gMASK]<sop> ";
            } else {
                if (!added_memory.empty() && added_memory.rfind("[gMASK]", 0) == 0) {  //check startswith
                    added_memory.erase(0, 7);
                }
                if (!added_memory.empty() && added_memory.rfind("<sop>", 0) == 0) {  //check startswith
                    added_memory.erase(0, 5);
                }
                if (!added_memory.empty() && added_memory[0] == ' ') {  // check for leading space
                    added_memory.erase(0, 1);
                }
                added_memory = "[gMASK]<sop> " + added_memory;
            }
        }
    }

    // prompt mod to increase coherency for gemma4
    if (file_format == FileFormat::GGUF_GENERIC && (file_format_meta.model_architecture == llm_arch::LLM_ARCH_GEMMA4)) {
        std::string temp = gpttype_get_chat_template();
        if (temp.find("<|channel>thought\\n<channel|>") != std::string::npos) {
            const std::string channel_open  = "<|channel>";
            const std::string channel_close = "<channel|>";
            const std::string channel_prefix = channel_open + channel_close;
            const std::string systhink = "<|think|>";

            const std::string fullbody = added_memory + input_prompt;

            const bool has_open  = fullbody.find(channel_open)  != std::string::npos;
            const bool has_close = fullbody.find(channel_close) != std::string::npos;
            const bool has_systhink = fullbody.find(systhink) != std::string::npos;
            const bool ends_with_turn = kcpp_string_ends_with(kcpp_rstrip(fullbody),"<|turn>model");
            const bool acceptable_jinja_exception = (ends_with_turn && has_systhink);

            // If neither opening nor closing tag is present anywhere, prepend both
            if (!has_open && !has_close && !acceptable_jinja_exception) {
                added_memory = channel_prefix + added_memory;
            }
        }
    }
}

void AppendDedicatedMemoryAndNegativePrompt(std::vector<int> & embd_inp, const std::vector<int> & embd_inp_mem, const std::vector<int> & negprompt_tokens, int n_predict, int nctx)
{
    //added special memory, overwrite if needed
    if (embd_inp_mem.size() + negprompt_tokens.size() > 0)
    {
        std::vector<int> embd_inp_mem_copy = embd_inp_mem;

        //remove bos token from prompt, it'll be taken from memory
        std::vector<int> bos;
        TokenizeString("", bos, file_format, add_bos_token);

        if (bos.size()>0 && !embd_inp.empty() && bos[0]==embd_inp[0]) { //strip away bos if exists
            embd_inp.erase(embd_inp.begin());
        }

        //shorten memory if needed
        if (embd_inp_mem_copy.size() > 0 && embd_inp_mem_copy.size() + n_predict + 4 > nctx)
        {
            int offset = embd_inp_mem_copy.size() - nctx + n_predict + 4;
            offset = kcpp_adjust_media_truncation_start(embd_inp_mem_copy, offset);
            embd_inp_mem_copy = std::vector<int>(embd_inp_mem_copy.begin() + offset, embd_inp_mem_copy.end());
            //replace bos into front if exists
            if(bos.size()>0 && embd_inp_mem_copy.size()>0)
            {
                embd_inp_mem_copy[0] = bos[0];
            }
        }

        //shorten main prompt by trimming the front if needed
        int addmemtokens = embd_inp_mem_copy.size() + negprompt_tokens.size() + 1;
        int totalsize = (addmemtokens + embd_inp.size() + n_predict);
        if(totalsize > nctx)
        {
            int excess = totalsize - nctx;
            excess = kcpp_adjust_media_truncation_start(embd_inp, excess);
            if (embd_inp.size() >= excess) {
                embd_inp.erase(embd_inp.begin(), embd_inp.begin() + excess);
            } else {
                embd_inp.clear();
            }
        }

        //stick memory to front of prompt
        embd_inp.insert(embd_inp.begin(), embd_inp_mem_copy.begin(), embd_inp_mem_copy.end());
        if(add_bos_token && embd_inp.size()>0 && bos.size()>0 && bos[0]!=embd_inp[0])
        {
            embd_inp.insert(embd_inp.begin(), bos[0]);  //insert bos at front, if added
        }
    }
}


//alpin's batching stuff

enum class BatchState
{
    WAITING,
    PREPARING, // upstream: claimed with media; the worker tokenizes + encodes outside the lock
    READY,     // upstream: prepared, waiting for KV pages / budget before prefill
    PREFILL,
    GENERATING,
    PAUSED,
    FINISHED,
    FAILED,
    ABORTED,
};

struct BatchMediaState
{
    std::vector<media_object> objects;
    std::vector<int> token_counts;
    std::vector<int> placeholder_tokens;
    std::vector<int> intro_tokens;
    std::vector<int> outro_tokens;
    int image_count = 0;
    int audio_count = 0;
    int identifier = MEDIA_TOKEN_IDENTIFIER_A;

    BatchMediaState() = default;
    BatchMediaState(const BatchMediaState &) = delete;
    BatchMediaState & operator=(const BatchMediaState &) = delete;

    ~BatchMediaState()
    {
        kcpp_free_media_objects(objects);
    }
};

struct BatchGenerateRequest
{
    int id = 0;
    int slot = -1;
    int lane = 0;
    int priority = 0;
    // Global scheduler epoch when this request most recently entered the
    // waiting queue.  Admission uses this to age requests across native lanes
    // instead of letting a steady stream of urgent work starve older traffic.
    uint64_t waiting_since_epoch = 0;
    int logprobs = -1;
    int prompt_logprobs = -1;
    // logit_ids: tokens whose logprobs are reported at every generated position, whatever
    // was sampled (a "how likely was she to say X here" probe). Non-empty forces logprobs >= 0.
    std::vector<llama_token> logit_ids;
    BatchState state = BatchState::WAITING;
    std::string prompt;
    std::string prompt_added_memory;
    std::vector<std::string> stop_sequences;
    std::vector<llama_logit_bias> logit_biases;
    int max_context_length = 0;
    int max_length = 0;
    // -1 uses the process-wide draft setting; zero disables history drafting.
    int draft_max = -1;
    int seed = 0;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float typical_p = 1.0f;
    float rep_pen = 1.0f;
    float rep_pen_slope = 1.0f;
    int rep_pen_range = 0;
    float presence_penalty = 0.0f;
    bool allow_eos_token = true;
    bool bypass_eos_token = false;
    bool render_special = false;
    bool blue_noise = false;
    int rng_type = LLAMA_RNG_TYPE_MT19937;
    // friend.cpp: adapter profile. LoRA sets and heads are context-wide, so the worker only
    // decodes requests sharing those per llama_decode (see batch_pick_profile_locked);
    // steering is bound per sequence, so profile_key leaves it out and different doses
    // share a decode.
    friend_adapters::profile profile;
    std::string profile_key;
    // which KV positions this request may share/publish, and under which key (steer_from:
    // the prompt prefix as base-profile KV); resolved once the prompt is tokenized
    friend_adapters::kv_scope scope;
    uint64_t last_served_round = 0;
    // upstream fields (samplers, media, stats)
    std::string grammar;
    std::vector<std::string> dry_sequence_breakers;
    std::vector<samplers> sampler_order;
    float top_a = 0.0f;
    float tfs = 1.0f;
    float nsigma = 0.0f;
    int mirostat = 0;
    float mirostat_tau = 5.0f;
    float mirostat_eta = 0.1f;
    float xtc_threshold = 0.2f;
    float xtc_probability = 0.0f;
    float dynatemp_range = 0.0f;
    float dynatemp_exponent = 1.0f;
    float smoothing_factor = 0.0f;
    float smoothing_curve = 1.0f;
    float adaptive_target = -1.0f;
    float adaptive_decay = 0.9f;
    float dry_multiplier = 0.0f;
    float dry_base = 1.75f;
    int dry_allowed_length = 2;
    int dry_penalty_last_n = 0;
    int reasoning_budget = -1;
    bool tool_call_fix = false;
    BatchMediaState media;
    std::vector<llama_token> generated_token_ids;
    int reused_prompt_token_count = 0;
    bool admission_wait_logged = false;
    bool has_media() const { return !media.objects.empty(); } // friend.cpp: no KV reuse/caching for media
    std::vector<llama_token> prompt_tokens;
    std::vector<llama_token> kv_tokens; // friend.cpp: token ids in this slot's KV, in position order
    friend_kv::block_table kv_blocks;   // logical prefix blocks for reuse/eviction bookkeeping
    std::vector<friend_kv::paged_allocator::page_id> physical_blocks; // scheduler-owned page references
    int reused_tokens = 0;              // friend.cpp: prompt tokens that came from a retained slot / cache
    bool capture_after_decode = false;  // friend.cpp: snapshot into the prompt cache once this prefill lands
    bool capture_at_finish = false;     // friend.cpp: same, deferred until a steered tail is cut off
    // friend.cpp: /api/extra/score. The prompt goes through ordinary admission, reuse and
    // chunked prefill; then, instead of sampling, the worker scores the continuations on
    // top of the prompt KV (friend_score_eval) and the request finishes with score_json.
    bool score = false;
    bool score_pending = false;         // prompt done, continuation pass waiting for the worker
    std::vector<std::vector<llama_token>> score_conts;
    std::vector<float> score_first_logits; // logits after the last prompt token
    std::string score_json;
    std::vector<int> checkpoints;       // friend.cpp: turn-boundary positions to snapshot at (recurrent models)
    bool checkpoint_after_decode = false;
    int prompt_pos = 0;
    int n_past = 0;
    bool has_pending = false;
    llama_token pending_token = 0;
    int i_batch = -1;
    bool i_batch_is_prefill = false;
    std::vector<llama_token> ngram_proposals;
    std::vector<int> ngram_rows;
    int ngram_base_past = 0;
    llama_sampler * sampler = nullptr;
    std::vector<std::string> generated_pieces;
    std::string output;
    // Per-request logprobs keep concurrent batch requests isolated. The legacy
    // endpoint still uses its existing thread-local top-picks buffer.
    nlohmann::json prompt_logprob_items = nlohmann::json::array();
    nlohmann::json completion_logprob_items = nlohmann::json::array();
    std::vector<int> prefill_logprob_rows;
    std::vector<llama_token> prefill_logprob_targets;
    std::string logprobs_json;
    std::string timing_json;
    int prompt_token_count = 0;
    int completion_token_count = 0;
    std::chrono::steady_clock::time_point submitted_time = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_sample_time;
    std::chrono::steady_clock::time_point start_time;
    std::chrono::steady_clock::time_point process_start_time;
    std::chrono::steady_clock::time_point generation_start_time;
    float init_time = 0.0f;
    float process_time = 0.0f;
    stop_reason finish_reason = stop_reason::INVALID;
    bool abort_requested = false;
    std::chrono::steady_clock::time_point cancel_requested_time;
    bool pause_requested = false;
    BatchState resume_state = BatchState::WAITING;
    std::vector<uint8_t> paused_kv;
    bool paused_kv_packed = false;
    size_t paused_kv_raw_size = 0;
    bool preempted = false;
    bool disaggregated_prefill = false;
    bool transfer_pending = false;
    uint32_t pause_count = 0;
    uint32_t preemption_count = 0;
    double paused_seconds = 0.0;
    std::chrono::steady_clock::time_point paused_start_time;

    generation_outputs result;

    ~BatchGenerateRequest()
    {
        if(sampler)
        {
            llama_sampler_free(sampler);
            sampler = nullptr;
        }
    }
};

static std::mutex batch_mutex;

static friend_serving::metrics batch_metrics;

// Bounded host storage for explicitly paused requests. Device KV is released only
// after a complete snapshot succeeds. Samplers remain owned by their request.
static size_t batch_paused_bytes = 0;
static constexpr size_t BATCH_PAUSED_LIMIT = size_t(512) << 20;
static llama_context * batch_context();

// Serialize a sequence before releasing its device KV. Compression is optional
// and lossless; the budget is charged against the stored representation, so a
// large preemption burst cannot quietly consume unbounded host memory.
static bool batch_snapshot_paused_locked(BatchGenerateRequest & req, int slot, bool count_pause = true)
{
    const size_t size = llama_state_seq_get_size(batch_context(), slot);
    if(size == 0 || size > BATCH_PAUSED_LIMIT - batch_paused_bytes) return false;
    std::vector<uint8_t> raw(size);
    if(llama_state_seq_get_data(batch_context(), raw.data(), raw.size(), slot) != size) return false;
    auto packed = friend_cache::codec::pack(raw.data(), raw.size(), 2);
    if(!packed.empty() && packed.size() < raw.size()) {
        req.paused_kv = std::move(packed);
        req.paused_kv_packed = true;
    } else {
        req.paused_kv = std::move(raw);
        req.paused_kv_packed = false;
    }
    req.paused_kv_raw_size = size;
    if(!llama_memory_seq_rm(llama_get_memory(batch_context()), slot, -1, -1)) {
        req.paused_kv.clear();
        req.paused_kv_raw_size = 0;
        req.paused_kv_packed = false;
        return false;
    }
    batch_paused_bytes += req.paused_kv.size();
    if(count_pause) ++req.pause_count;
    if(count_pause && req.paused_start_time.time_since_epoch().count() == 0)
        req.paused_start_time = std::chrono::steady_clock::now();
    return true;
}

static bool batch_restore_paused_locked(BatchGenerateRequest & req, int slot)
{
    std::vector<uint8_t> raw;
    const uint8_t * data = req.paused_kv.data();
    size_t size = req.paused_kv.size();
    if(req.paused_kv_packed) {
        if(!friend_cache::codec::unpack(data, size, raw) || raw.size() != req.paused_kv_raw_size) return false;
        data = raw.data();
        size = raw.size();
    }
    const bool restored = llama_state_seq_set_data(batch_context(), data, size, slot) == req.paused_kv_raw_size;
    if(req.paused_start_time.time_since_epoch().count() != 0) {
        req.paused_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - req.paused_start_time).count();
        req.paused_start_time = std::chrono::steady_clock::time_point();
    }
    return restored;
}

static void batch_release_paused_bytes_locked(BatchGenerateRequest & req)
{
    batch_paused_bytes -= std::min(batch_paused_bytes, req.paused_kv.size());
    std::vector<uint8_t>().swap(req.paused_kv);
    req.paused_kv_packed = false;
    req.paused_kv_raw_size = 0;
}

// friend.cpp: KV a finished request leaves behind in its slot, reused by the next request
// that shares a prefix with it (see batch_claim_waiting_locked). Indexed by seq id.
struct BatchRetainedSlot
{
    bool valid = false;
    std::vector<llama_token> tokens; // exactly the KV content of the slot
    friend_kv::block_table blocks;
    std::vector<friend_kv::paged_allocator::page_id> physical_blocks;
    std::string kv_key;              // adapter identity it was computed under
    uint64_t retained_at = 0;        // batch_round when retained (for LRU victim choice)
};

static const uint64_t FRIEND_BATCH_MAX_WAIT_ROUNDS = 8;
static std::vector<BatchRetainedSlot> batch_retained;

static std::string batch_active_profile_key;

static uint64_t batch_round = 0;
static uint64_t batch_schedule_epoch = 0;
struct BatchLane {
    int id = 0;
    llama_context * ctx = nullptr;
    friend_kv::paged_allocator pages;
    std::vector<BatchRetainedSlot> retained;
    std::string active_profile_key;
    uint64_t round = 0;
    std::string affinity_key;
    bool has_affinity = false;
};

static std::vector<std::unique_ptr<BatchLane>> batch_lanes;

static thread_local BatchLane * batch_lane = nullptr;
static llama_context * batch_context() {
    return batch_lane ? batch_lane->ctx : llama_ctx_v4;
}

static friend_kv::paged_allocator & batch_pages_for() {
    static friend_kv::paged_allocator fallback;
    return batch_lane ? batch_lane->pages : fallback;
}

static uint64_t batch_physical_key(uint64_t hash, const std::string & profile_key) {
    uint64_t key = hash ^ UINT64_C(0x9e3779b97f4a7c15);
    for(unsigned char c : profile_key) {
        key ^= c;
        key *= UINT64_C(0x100000001b3);
    }
    return key;
}

static void batch_release_pages_locked(std::vector<friend_kv::paged_allocator::page_id> & pages) {
    auto & allocator = batch_pages_for();
    for(auto id : pages) allocator.release(id);
    pages.clear();
}

static bool batch_assign_pages_locked(BatchGenerateRequest & req) {
    batch_release_pages_locked(req.physical_blocks);
    req.physical_blocks.reserve(req.kv_blocks.hashes.size());
    for(uint64_t hash : req.kv_blocks.hashes) {
        const auto id = batch_pages_for().acquire(batch_physical_key(hash, req.scope.key));
        if(id == friend_kv::paged_allocator::invalid_page) {
            batch_release_pages_locked(req.physical_blocks);
            return false;
        }
        req.physical_blocks.push_back(id);
    }
    return true;
}

static void batch_release_retained_pages_locked(BatchRetainedSlot & slot) {
    auto & allocator = batch_pages_for();
    for(auto id : slot.physical_blocks) allocator.release(id);
    slot.physical_blocks.clear();
}

static std::vector<BatchRetainedSlot> & batch_retained_for() {
    return batch_lane && batch_lane->id > 0 ? batch_lane->retained : batch_retained;
}

static std::string & batch_active_profile_for() {
    return batch_lane && batch_lane->id > 0 ? batch_lane->active_profile_key : batch_active_profile_key;
}

static uint64_t & batch_round_for() {
    return batch_lane && batch_lane->id > 0 ? batch_lane->round : batch_round;
}

static bool batch_owns(const BatchGenerateRequest * req) {
    return req && req->lane == (batch_lane ? batch_lane->id : 0);
}

static bool friend_init_batch_lanes(llama_model * model, llama_context_params params, int count) {
    count = std::clamp(count, 1, 32);
    if(count > 1 && continuous_batching_slots <= 1) {
        fprintf(stderr, "friend: --profile-lanes requires --parallelrequests greater than 1\n");
        return false;
    }
    if(count > 1 && count > continuous_batching_slots) {
        fprintf(stderr, "friend: --profile-lanes (%d) cannot exceed --parallelrequests (%d)\n",
                count, continuous_batching_slots);
        return false;
    }
    if(count > 1 && !friend_adapters::reg().heads.empty() &&
       llama_set_adapter_head(llama_ctx_v4, llama_get_adapter_head(llama_ctx_v4)) == -2) {
        fprintf(stderr, "friend: architecture has model-wide head bindings; concurrent head lanes are unsupported\n");
        return false;
    }
    params.n_threads = std::max(1, params.n_threads / count);
    params.n_threads_batch = std::max(1, params.n_threads_batch / count);
    const size_t page_capacity = std::max<size_t>(count * 4,
        ((size_t) std::max(1, params.n_ctx ? (int) params.n_ctx : kcpp_data->n_ctx) *
         (size_t) std::max(1, continuous_batching_slots)) / friend_kv::block_table::block_tokens);
    for(int i = 0; i < count; ++i) {
        auto lane = std::make_unique<BatchLane>();
        lane->id = i;
        lane->pages.reset(page_capacity);
        lane->ctx = i == 0 ? llama_ctx_v4 : llama_init_from_model(model, params);
        if(!lane->ctx) {
            for(auto & previous : batch_lanes) if(previous->id) llama_free(previous->ctx);
            batch_lanes.clear();
            return false;
        }
        // Extra contexts create backend-private CPU pools; never attach the
        // primary context's pool to a concurrently executing context.
        llama_set_n_threads(lane->ctx, params.n_threads, params.n_threads_batch);
        batch_lanes.push_back(std::move(lane));
    }
    printf("friend: %d native lane(s), shared model weights, independent KV and compute buffers\n", count);
    return true;
}

static bool friend_bind_default_profile_to_lanes() {
    for(auto & lane : batch_lanes)
    {
        if(lane->id > 0 && !friend_adapters::apply(friend_active_profile, {lane->ctx}))
        {
            fprintf(stderr, "friend: failed to apply the default profile to lane %d\n", lane->id);
            return false;
        }
    }
    return true;
}

// friend.cpp: register the pooled heads on every context that runs the main model (main,
// guidance, MTP draft, and every extra batch lane), so graphs can bind a request's head
// per context and per token (see batch_add_token).
static void friend_register_head_pools()
{
    const auto head_ptrs = friend_adapters::head_ptrs();
    std::vector<llama_context *> head_ctxs = friend_model_contexts();
    for(const auto & lane : batch_lanes)
        if(lane && std::find(head_ctxs.begin(), head_ctxs.end(), lane->ctx) == head_ctxs.end()) head_ctxs.push_back(lane->ctx);
    for(llama_context * ctx : head_ctxs) llama_set_adapter_head_pool(ctx, head_ptrs.data(), head_ptrs.size());
}

static std::condition_variable batch_cv;

static std::deque<int> batch_waiting;

static std::vector<std::unique_ptr<BatchGenerateRequest>> batch_requests;

static std::thread batch_worker_thread;

static bool batch_worker_stop = false;
static bool batch_worker_started = false;
static bool batch_legacy_active = false;
static bool batch_touched_since_legacy = false;
static int batch_legacy_waiting = 0;
static int batch_next_request_id = 1;
static std::string batch_empty_string = "";

// Build the small, endpoint-neutral representation used by both prompt and
// completion logprobs. This reads the logits row produced by the current batch;
// it never touches the shared legacy top-picks history, so concurrent requests
// remain independent.
static nlohmann::json batch_logprob_item(llama_context * ctx, int row, llama_token selected, int top_n,
                                         const std::vector<llama_token> * probe_ids = nullptr)
{
    nlohmann::json item;
    if(!ctx || row < 0 || top_n < 0) return item;
    const float * logits = llama_get_logits_ith(ctx, row);
    if(!logits) return item;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    if(vocab <= 0) return item;
    top_n = std::min(top_n, 20);
    std::vector<int> ids;
    float max_logit = logits[0];
    if(top_n > 0)
    {
        ids.resize(vocab);
        std::iota(ids.begin(), ids.end(), 0);
        const int keep = std::min(top_n, vocab);
        std::partial_sort(ids.begin(), ids.begin() + keep, ids.end(), [&](int a, int b) {
            return logits[a] > logits[b];
        });
        max_logit = logits[ids[0]];
    }
    else
    {
        for(int id = 1; id < vocab; ++id) max_logit = std::max(max_logit, logits[id]);
    }
    double denom = 0.0;
    for(int id = 0; id < vocab; ++id) denom += std::exp((double) logits[id] - max_logit);
    if(!(denom > 0.0)) return item;
    auto one = [&](int id) {
        const float lp = (float) ((double) logits[id] - max_logit - std::log(denom));
        const auto piece = FileFormatTokenizeID(id, file_format, true);
        return nlohmann::json{{"token", piece}, {"bytes", std::vector<uint8_t>(piece.begin(), piece.end())},
                              {"token_id", id}, {"logprob", lp}};
    };
    item["token"] = FileFormatTokenizeID(selected, file_format, true);
    const auto piece = item["token"].get<std::string>();
    item["bytes"] = std::vector<uint8_t>(piece.begin(), piece.end());
    item["token_id"] = selected;
    double selected_lp = 0.0;
    if(selected >= 0 && selected < vocab)
        selected_lp = (double) logits[selected] - max_logit - std::log(denom);
    item["logprob"] = (float) selected_lp;
    item["top_logprobs"] = nlohmann::json::array();
    for(int i = 0; i < std::min(top_n, vocab); ++i) item["top_logprobs"].push_back(one(ids[i]));
    if(probe_ids && !probe_ids->empty())
    {
        // same normalisation as the selected token: the post-steering, pre-sampler distribution
        item["logit_ids"] = nlohmann::json::array();
        for(const llama_token id : *probe_ids)
            if(id >= 0 && id < vocab)
                item["logit_ids"].push_back({{"token_id", id},
                    {"logprob", (float) ((double) logits[id] - max_logit - std::log(denom))}});
    }
    return item;
}

static BatchGenerateRequest * batch_find_request_locked(int request_id)
{
    for(auto & req : batch_requests)
    {
        if(req && req->id == request_id)
        {
            return req.get();
        }
    }
    return nullptr;
}

static bool batch_is_live_state(BatchState state)
{
    // friend.cpp: PAUSED (preempted, KV snapshotted to host) is still a live request
    return state == BatchState::WAITING || state == BatchState::PREPARING || state == BatchState::READY ||
        state == BatchState::PREFILL || state == BatchState::GENERATING || state == BatchState::PAUSED;
}

static bool batch_has_live_locked()
{
    for(const auto & req : batch_requests)
    {
        if(req && batch_is_live_state(req->state))
        {
            return true;
        }
    }
    return false;
}

static int batch_choose_decode_lane_locked() {
    if(batch_lanes.size() < 2) return -1;
    std::vector<size_t> load(batch_lanes.size(), 0);
    for(const auto & req : batch_requests)
        if(req && batch_is_live_state(req->state) && req->lane >= 1 && req->lane < (int) load.size())
            ++load[req->lane];
    int best = 1;
    for(int lane = 2; lane < (int) load.size(); ++lane)
        if(load[lane] < load[best]) best = lane;
    return best;
}

// Prefer the least-loaded context first so a hot profile cannot pin all of its
// traffic to one lane.  Affinity is a tie-breaker among equally idle lanes:
// it preserves head/adapter locality without sacrificing actual parallelism.
// When profiles outnumber lanes, each lane retains the fair profile scheduler.
static int batch_choose_lane_locked(const friend_adapters::profile & profile) {
    std::vector<size_t> load(batch_lanes.size(), 0);
    for(const auto & req : batch_requests)
        if(req && batch_is_live_state(req->state)) ++load[req->lane];
    // Head bindings are part of the execution state even when the LoRA/vector
    // identity is shared.  Include the head key so base and alternate heads
    // can actually occupy separate native lanes instead of serialising behind
    // one context and defeating the point of --profile-lanes.
    const std::string lane_key = profile.lora_key + "|head=" + profile.head_key;
    const size_t minimum = *std::min_element(load.begin(), load.end());
    int id = -1;
    for(const auto & lane : batch_lanes)
        if(load[lane->id] == minimum && lane->has_affinity && lane->affinity_key == lane_key)
            { id = lane->id; break; }
    if(id < 0) id = (int) std::distance(load.begin(), std::min_element(load.begin(), load.end()));
    auto & lane = *batch_lanes[id];
    if(load[id] == 0) {
        lane.affinity_key = lane_key;
        lane.has_affinity = true;
    }
    return id;
}

static void batch_invalidate_legacy_context_locked()
{
    if(!batch_touched_since_legacy)
    {
        return;
    }
    batch_touched_since_legacy = false;
    n_past = 0;
    current_context_tokens.clear();
    last_n_tokens.clear();
    smartcontext.clear();
    loaded_latest_logits.clear();
    if(llama_ctx_v4)
    {
        llama_memory_seq_rm(llama_get_memory(llama_ctx_v4), 0, -1, -1);
    }
    if(draft_ctx)
    {
        llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, -1, -1);
    }
    kcpp_dspark_rewind(0); //friend.cpp
    if(debugmode==1 && !is_quiet)
    {
        printf("\n[Continuous batching touched shared context; forcing next legacy generation to reprocess prompt]\n");
    }
}

static bool friend_cache_capture_seq(llama_context * ctx, llama_seq_id seq, const std::vector<llama_token> & tokens, const std::string & kv_key, const char * label);

static std::vector<int> friend_plan_checkpoints(const std::vector<int> & embd_inp, int n_past_start);

// friend.cpp: before a single-user generation, park retained batch slots in the prompt cache
// and release them -- the legacy path may clear the whole KV, which would silently
// invalidate them.
static void batch_release_retained_locked(bool capture)
{
    for(int slot = 1; slot < (int) batch_retained_for().size(); ++slot)
    {
        BatchRetainedSlot & keep = batch_retained_for()[slot];
        if(!keep.valid && keep.physical_blocks.empty())
        {
            continue;
        }
        if(capture && friend_cache_on)
        {
            friend_cache_capture_seq(batch_context(), slot, keep.tokens, keep.kv_key, "batch");
        }
        if(batch_context())
        {
            llama_memory_seq_rm(llama_get_memory(batch_context()), slot, -1, -1);
        }
        batch_release_retained_pages_locked(keep);
        keep = BatchRetainedSlot();
    }
}

class BatchLegacyGuard
{
public:
    BatchLegacyGuard()
    {
        std::unique_lock<std::mutex> lock(batch_mutex);
        batch_legacy_waiting++;
        batch_cv.notify_all();
        batch_cv.wait(lock, [](){ return !batch_legacy_active && !batch_has_live_locked(); });
        batch_legacy_waiting--;
        // Retained KV belongs to the lane that owns its sequence ids.  Park
        // every lane before legacy generation clears the shared main context;
        // releasing only lane 0 leaks device cells and makes later requests
        // appear to have a mysteriously full KV cache.
        BatchLane * previous_lane = batch_lane;
        for(auto & lane : batch_lanes)
        {
            batch_lane = lane.get();
            batch_release_retained_locked(true);
        }
        batch_lane = previous_lane;
        batch_invalidate_legacy_context_locked();
        batch_legacy_active = true;
    }

    ~BatchLegacyGuard()
    {
        std::lock_guard<std::mutex> lock(batch_mutex);
        batch_legacy_active = false;
        batch_cv.notify_all();
    }
};

static bool batch_inputs_eligible(const generation_inputs & inputs)
{
    if(continuous_batching_slots <= 1 || file_format != FileFormat::GGUF_GENERIC || !batch_context() || !kcpp_data)
    {
        return false;
    }
    if(draft_ctx || guidance_ctx)
    {
        return false;
    }
    if(kcpp_data->use_smartcontext || kcpp_data->use_contextshift)
    {
        return false;
    }
    if(inputs.negative_prompt && std::string(inputs.negative_prompt).size() > 0)
    {
        return false;
    }
    if(inputs.guidance_scale != 1.0f)
    {
        return false;
    }
    if(inputs.images_len < 0 || inputs.audio_len < 0 || inputs.images_len > 2048 ||
       inputs.audio_len > 2048 || inputs.images_len + inputs.audio_len > 2048)
    {
        return false;
    }
    if((inputs.images_len > 0 && (!mtmd_ctx || !vision_multimodal_supported)) ||
       (inputs.audio_len > 0 && (!mtmd_ctx || !audio_multimodal_supported)))
    {
        return false;
    }
    if(inputs.grammar_retain_state)
    {
        return false;
    }
    if(inputs.banned_tokens_len > 0)
    {
        return false;
    }
    if(inputs.sampler_len > 0)
    {
        if(inputs.sampler_len > KCPP_SAMPLER_MAX)
        {
            return false;
        }
        for(int i = 0; i < inputs.sampler_len; ++i)
        {
            const int sampler = (int) inputs.sampler_order[i];
            if(sampler < 0 || sampler >= KCPP_SAMPLER_MAX)
            {
                return false;
            }
        }
    }
    return true;
}

struct BatchRepPenSampler
{
    int32_t penalty_last_n = 0;
    float penalty_repeat = 1.0f;
    float penalty_slope = 1.0f;
    float penalty_present = 0.0f;
    std::vector<llama_token> prev;
};

static const char * batch_rep_pen_name(const llama_sampler * /*smpl*/)
{
    return "kcpp-batch-rep-pen";
}

static void batch_rep_pen_accept(llama_sampler * smpl, llama_token token)
{
    auto * ctx = (BatchRepPenSampler *) smpl->ctx;
    if(ctx->penalty_last_n <= 0)
    {
        return;
    }
    if(ctx->prev.size() >= (size_t) ctx->penalty_last_n)
    {
        ctx->prev.erase(ctx->prev.begin());
    }
    ctx->prev.push_back(token);
}

static void batch_rep_pen_apply(llama_sampler * smpl, llama_token_data_array * cur_p)
{
    auto * ctx = (BatchRepPenSampler *) smpl->ctx;
    int last_n_repeat = std::min((int) ctx->prev.size(), ctx->penalty_last_n);
    if(last_n_repeat <= 0 || (ctx->penalty_repeat == 1.0f && ctx->penalty_present == 0.0f))
    {
        return;
    }

    const llama_token * last_tokens = ctx->prev.data() + ctx->prev.size() - last_n_repeat;
    std::unordered_set<llama_token> tokens_near(last_tokens + last_n_repeat / 2, last_tokens + last_n_repeat);
    std::unordered_set<llama_token> tokens_far(last_tokens, last_tokens + last_n_repeat / 2);

    float penalty_reduced = ctx->penalty_repeat;
    if(penalty_reduced > 1.0f)
    {
        penalty_reduced = 1.0f + ((ctx->penalty_repeat - 1.0f) * ctx->penalty_slope);
    }

    for(size_t i = 0; i < cur_p->size; ++i)
    {
        const bool token_in_near = tokens_near.find(cur_p->data[i].id) != tokens_near.end();
        const bool token_in_far = tokens_far.find(cur_p->data[i].id) != tokens_far.end();
        if(!token_in_near && !token_in_far)
        {
            continue;
        }

        float penalty = token_in_near ? ctx->penalty_repeat : penalty_reduced;
        if(cur_p->data[i].logit <= 0)
        {
            cur_p->data[i].logit *= penalty;
        }
        else
        {
            cur_p->data[i].logit /= penalty;
        }
        cur_p->data[i].logit -= ctx->penalty_present;
    }

    cur_p->sorted = false;
}

static void batch_rep_pen_reset(llama_sampler * smpl)
{
    auto * ctx = (BatchRepPenSampler *) smpl->ctx;
    ctx->prev.clear();
}

static llama_sampler * batch_rep_pen_clone(const llama_sampler * smpl)
{
    const auto * ctx = (const BatchRepPenSampler *) smpl->ctx;
    auto * result = llama_sampler_init(smpl->iface, new BatchRepPenSampler {
        ctx->penalty_last_n,
        ctx->penalty_repeat,
        ctx->penalty_slope,
        ctx->penalty_present,
        ctx->prev,
    });
    return result;
}

static void batch_rep_pen_free(llama_sampler * smpl)
{
    delete (BatchRepPenSampler *) smpl->ctx;
}

static llama_sampler_i batch_rep_pen_i = {
    /* .name              = */ batch_rep_pen_name,
    /* .accept            = */ batch_rep_pen_accept,
    /* .apply             = */ batch_rep_pen_apply,
    /* .reset             = */ batch_rep_pen_reset,
    /* .clone             = */ batch_rep_pen_clone,
    /* .free              = */ batch_rep_pen_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static llama_sampler * batch_rep_pen_init(int32_t penalty_last_n, float penalty_repeat, float penalty_slope, float penalty_present)
{
    penalty_last_n = std::max(penalty_last_n, 0);
    if(penalty_slope <= 0.0f || penalty_slope > 1.0f)
    {
        penalty_slope = 1.0f;
    }
    return llama_sampler_init(&batch_rep_pen_i, new BatchRepPenSampler {
        penalty_last_n,
        penalty_repeat <= 0.0f ? 1.0f : penalty_repeat,
        penalty_slope,
        penalty_present,
        {},
    });
}

struct BatchTopASampler
{
    float top_a = 0.0f;
};

static const char * batch_top_a_name(const llama_sampler * /*smpl*/)
{
    return "kcpp-batch-top-a";
}

static void batch_top_a_apply(llama_sampler * smpl, llama_token_data_array * cur_p)
{
    const auto * ctx = (const BatchTopASampler *) smpl->ctx;
    sample_top_a(cur_p, ctx->top_a, 1);
}

static llama_sampler * batch_top_a_clone(const llama_sampler * smpl)
{
    const auto * ctx = (const BatchTopASampler *) smpl->ctx;
    return llama_sampler_init(smpl->iface, new BatchTopASampler {ctx->top_a});
}

static void batch_top_a_free(llama_sampler * smpl)
{
    delete (BatchTopASampler *) smpl->ctx;
}

static llama_sampler_i batch_top_a_i = {
    /* .name              = */ batch_top_a_name,
    /* .accept            = */ nullptr,
    /* .apply             = */ batch_top_a_apply,
    /* .reset             = */ nullptr,
    /* .clone             = */ batch_top_a_clone,
    /* .free              = */ batch_top_a_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static constexpr float batch_smoothing_factor_max = 10.0f;
static constexpr float batch_smoothing_curve_min = 0.1f;
static constexpr float batch_smoothing_curve_max = 5.0f;

static llama_sampler * batch_top_a_init(float top_a)
{
    return llama_sampler_init(&batch_top_a_i, new BatchTopASampler {std::clamp(top_a, 0.0f, 1.0f)});
}

struct BatchTFSSampler
{
    float tfs = 1.0f;
};

static const char * batch_tfs_name(const llama_sampler * /*smpl*/)
{
    return "kcpp-batch-tfs";
}

static void batch_tfs_apply(llama_sampler * smpl, llama_token_data_array * cur_p)
{
    const auto * ctx = (const BatchTFSSampler *) smpl->ctx;
    sample_tail_free(cur_p, ctx->tfs, 1);
}

static llama_sampler * batch_tfs_clone(const llama_sampler * smpl)
{
    const auto * ctx = (const BatchTFSSampler *) smpl->ctx;
    return llama_sampler_init(smpl->iface, new BatchTFSSampler {ctx->tfs});
}

static void batch_tfs_free(llama_sampler * smpl)
{
    delete (BatchTFSSampler *) smpl->ctx;
}

static llama_sampler_i batch_tfs_i = {
    /* .name              = */ batch_tfs_name,
    /* .accept            = */ nullptr,
    /* .apply             = */ batch_tfs_apply,
    /* .reset             = */ nullptr,
    /* .clone             = */ batch_tfs_clone,
    /* .free              = */ batch_tfs_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static llama_sampler * batch_tfs_init(float tfs)
{
    return llama_sampler_init(&batch_tfs_i, new BatchTFSSampler {std::clamp(tfs, 0.0f, 1.0f)});
}

struct BatchTemperatureSampler
{
    float temperature = 0.0f;
    float dynatemp_range = 0.0f;
    float dynatemp_exponent = 1.0f;
    float smoothing_factor = 0.0f;
    float smoothing_curve = 1.0f;
};

static const char * batch_temperature_name(const llama_sampler * /*smpl*/)
{
    return "kcpp-batch-temperature";
}

static void batch_temperature_apply(llama_sampler * smpl, llama_token_data_array * cur_p)
{
    const auto * ctx = (const BatchTemperatureSampler *) smpl->ctx;
    if(ctx->dynatemp_range > 0.0f)
    {
        const float min_temp = std::max(ctx->temperature - ctx->dynatemp_range, 0.0f);
        const float max_temp = std::max(ctx->temperature + ctx->dynatemp_range, 0.0f);
        sample_entropy(cur_p, min_temp, max_temp, ctx->dynatemp_exponent, ctx->smoothing_factor, ctx->smoothing_curve);
    }
    else
    {
        sample_temperature(cur_p, ctx->temperature, ctx->smoothing_factor, ctx->smoothing_curve);
    }
}

static llama_sampler * batch_temperature_clone(const llama_sampler * smpl)
{
    const auto * ctx = (const BatchTemperatureSampler *) smpl->ctx;
    return llama_sampler_init(smpl->iface, new BatchTemperatureSampler {
        ctx->temperature,
        ctx->dynatemp_range,
        ctx->dynatemp_exponent,
        ctx->smoothing_factor,
        ctx->smoothing_curve,
    });
}

static void batch_temperature_free(llama_sampler * smpl)
{
    delete (BatchTemperatureSampler *) smpl->ctx;
}

static llama_sampler_i batch_temperature_i = {
    /* .name              = */ batch_temperature_name,
    /* .accept            = */ nullptr,
    /* .apply             = */ batch_temperature_apply,
    /* .reset             = */ nullptr,
    /* .clone             = */ batch_temperature_clone,
    /* .free              = */ batch_temperature_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static llama_sampler * batch_temperature_init(float temperature, float dynatemp_range, float dynatemp_exponent, float smoothing_factor, float smoothing_curve)
{
    const float safe_temperature = std::isfinite(temperature) ? temperature : 0.0f;
    return llama_sampler_init(&batch_temperature_i, new BatchTemperatureSampler {
        safe_temperature,
        safe_temperature > 0.0f && std::isfinite(dynatemp_range) ? std::max(dynatemp_range, 0.0f) : 0.0f,
        std::isfinite(dynatemp_exponent) ? std::max(dynatemp_exponent, 0.0f) : 1.0f,
        std::isfinite(smoothing_factor) ? std::clamp(smoothing_factor, 0.0f, batch_smoothing_factor_max) : 0.0f,
        std::isfinite(smoothing_curve) ? std::clamp(smoothing_curve, batch_smoothing_curve_min, batch_smoothing_curve_max) : 1.0f,
    });
}

struct BatchToolCallSampler
{
    std::vector<uint8_t> prevented_tokens;
    bool render_special = false;
    int generated_tokens = 0;
    int opening_bracket_count = 0;
};

static const char * batch_tool_call_name(const llama_sampler * /*smpl*/)
{
    return "kcpp-batch-tool-call-fix";
}

static void batch_tool_call_accept(llama_sampler * smpl, llama_token token)
{
    auto * ctx = (BatchToolCallSampler *) smpl->ctx;
    ctx->generated_tokens++;
    const std::string piece = FileFormatTokenizeID(token, file_format, ctx->render_special);
    ctx->opening_bracket_count += std::count(piece.begin(), piece.end(), '[');
}

static void batch_tool_call_apply(llama_sampler * smpl, llama_token_data_array * cur_p)
{
    auto * ctx = (BatchToolCallSampler *) smpl->ctx;
    if(ctx->generated_tokens >= 3 || ctx->opening_bracket_count > 1 || cur_p->size == 0)
    {
        return;
    }

    float lowest_logit = cur_p->data[0].logit;
    for(size_t i = 1; i < cur_p->size; ++i)
    {
        lowest_logit = std::min(lowest_logit, cur_p->data[i].logit);
    }
    for(size_t i = 0; i < cur_p->size; ++i)
    {
        llama_token token = cur_p->data[i].id;
        if(token >= 0 && (size_t) token < ctx->prevented_tokens.size() && ctx->prevented_tokens[token])
        {
            cur_p->data[i].logit = lowest_logit;
        }
    }
    cur_p->sorted = false;
}

static void batch_tool_call_reset(llama_sampler * smpl)
{
    auto * ctx = (BatchToolCallSampler *) smpl->ctx;
    ctx->generated_tokens = 0;
    ctx->opening_bracket_count = 0;
}

static llama_sampler * batch_tool_call_clone(const llama_sampler * smpl)
{
    const auto * ctx = (const BatchToolCallSampler *) smpl->ctx;
    return llama_sampler_init(smpl->iface, new BatchToolCallSampler {
        ctx->prevented_tokens,
        ctx->render_special,
        ctx->generated_tokens,
        ctx->opening_bracket_count,
    });
}

static void batch_tool_call_free(llama_sampler * smpl)
{
    delete (BatchToolCallSampler *) smpl->ctx;
}

static llama_sampler_i batch_tool_call_i = {
    /* .name              = */ batch_tool_call_name,
    /* .accept            = */ batch_tool_call_accept,
    /* .apply             = */ batch_tool_call_apply,
    /* .reset             = */ batch_tool_call_reset,
    /* .clone             = */ batch_tool_call_clone,
    /* .free              = */ batch_tool_call_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static llama_sampler * batch_tool_call_init(int32_t n_vocab, bool render_special)
{
    std::vector<uint8_t> prevented_tokens(n_vocab, 0);
    for(llama_token token = 0; token < n_vocab; ++token)
    {
        const std::string piece = FileFormatTokenizeID(token, file_format, true);
        if(piece.find(']') != std::string::npos)
        {
            prevented_tokens[token] = 1;
        }
    }
    return llama_sampler_init(&batch_tool_call_i, new BatchToolCallSampler {
        std::move(prevented_tokens),
        render_special,
        0,
        0,
    });
}

struct BatchReasoningGrammarSampler
{
    llama_sampler * reasoning = nullptr;
    llama_sampler * grammar = nullptr;
};

static bool batch_reasoning_is_active(const llama_sampler * reasoning)
{
    const common_reasoning_budget_state state = common_reasoning_budget_get_state(reasoning);
    return state == REASONING_BUDGET_COUNTING ||
           state == REASONING_BUDGET_WAITING_UTF8 ||
           state == REASONING_BUDGET_FORCING;
}

static const char * batch_reasoning_grammar_name(const llama_sampler * /*smpl*/)
{
    return "kcpp-batch-reasoning-grammar";
}

static void batch_reasoning_grammar_accept(llama_sampler * smpl, llama_token token)
{
    auto * ctx = (BatchReasoningGrammarSampler *) smpl->ctx;
    const bool reasoning_was_active = batch_reasoning_is_active(ctx->reasoning);
    llama_sampler_accept(ctx->reasoning, token);
    const bool reasoning_is_active = batch_reasoning_is_active(ctx->reasoning);
    if(ctx->grammar && !reasoning_was_active && !reasoning_is_active)
    {
        llama_sampler_accept(ctx->grammar, token);
    }
}

static void batch_reasoning_grammar_apply(llama_sampler * smpl, llama_token_data_array * cur_p)
{
    auto * ctx = (BatchReasoningGrammarSampler *) smpl->ctx;
    llama_sampler_apply(ctx->reasoning, cur_p);
    if(ctx->grammar && !batch_reasoning_is_active(ctx->reasoning))
    {
        llama_sampler_apply(ctx->grammar, cur_p);
    }
}

static void batch_reasoning_grammar_reset(llama_sampler * smpl)
{
    auto * ctx = (BatchReasoningGrammarSampler *) smpl->ctx;
    llama_sampler_reset(ctx->reasoning);
    llama_sampler_reset(ctx->grammar);
}

static llama_sampler * batch_reasoning_grammar_clone(const llama_sampler * smpl)
{
    const auto * ctx = (const BatchReasoningGrammarSampler *) smpl->ctx;
    return llama_sampler_init(smpl->iface, new BatchReasoningGrammarSampler {
        llama_sampler_clone(ctx->reasoning),
        llama_sampler_clone(ctx->grammar),
    });
}

static void batch_reasoning_grammar_free(llama_sampler * smpl)
{
    auto * ctx = (BatchReasoningGrammarSampler *) smpl->ctx;
    llama_sampler_free(ctx->reasoning);
    llama_sampler_free(ctx->grammar);
    delete ctx;
}

static llama_sampler_i batch_reasoning_grammar_i = {
    /* .name              = */ batch_reasoning_grammar_name,
    /* .accept            = */ batch_reasoning_grammar_accept,
    /* .apply             = */ batch_reasoning_grammar_apply,
    /* .reset             = */ batch_reasoning_grammar_reset,
    /* .clone             = */ batch_reasoning_grammar_clone,
    /* .free              = */ batch_reasoning_grammar_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static int batch_find_last_sequence_end(const llama_tokens & tokens, const llama_tokens & sequence)
{
    if(sequence.empty() || tokens.size() < sequence.size())
    {
        return -1;
    }
    for(size_t offset = tokens.size() - sequence.size() + 1; offset-- > 0;)
    {
        if(std::equal(sequence.begin(), sequence.end(), tokens.begin() + offset))
        {
            return (int) (offset + sequence.size() - 1);
        }
    }
    return -1;
}

static void batch_prime_reasoning_sampler(
    llama_sampler * reasoning_sampler,
    const llama_tokens & prompt_tokens,
    const llama_tokens & start_tokens,
    const llama_tokens & end_tokens)
{
    const int start_end = batch_find_last_sequence_end(prompt_tokens, start_tokens);
    const int end_end = batch_find_last_sequence_end(prompt_tokens, end_tokens);
    if(start_end < 0 || end_end > start_end)
    {
        return;
    }

    const size_t start_pos = (size_t) (start_end + 1 - (int) start_tokens.size());
    for(size_t i = start_pos; i < prompt_tokens.size(); ++i)
    {
        if(prompt_tokens[i] < 0)
        {
            continue;
        }
        llama_sampler_accept(reasoning_sampler, prompt_tokens[i]);
        if(common_reasoning_budget_get_state(reasoning_sampler) == REASONING_BUDGET_FORCING)
        {
            // Remaining prompt tokens are context, not tokens from the forced sequence.
            break;
        }
    }
}

static llama_sampler * batch_build_sampler(const BatchGenerateRequest & req)
{
    llama_sampler_chain_params params = llama_sampler_chain_default_params();
    llama_sampler * chain = llama_sampler_chain_init(params);
    const uint32_t sampler_seed = req.seed < 0 ? LLAMA_DEFAULT_SEED : (uint32_t) req.seed;
    const llama_vocab * sampler_vocab = llama_model_get_vocab(llama_get_model(batch_context()));
    const int32_t sampler_n_vocab = llama_vocab_n_tokens(sampler_vocab);

    llama_sampler * reasoning_sampler = nullptr;
    llama_sampler * grammar_sampler = nullptr;
    if(req.reasoning_budget >= 0)
    {
        const ReasoningBudgetTokenSequences reasoning_tokens = get_reasoning_budget_token_sequences();
        if(!reasoning_tokens.start.empty() && !reasoning_tokens.end.empty() && !reasoning_tokens.forced.empty())
        {
            const llama_tokens start_tokens(reasoning_tokens.start.begin(), reasoning_tokens.start.end());
            const llama_tokens end_tokens(reasoning_tokens.end.begin(), reasoning_tokens.end.end());
            const llama_tokens forced_tokens(reasoning_tokens.forced.begin(), reasoning_tokens.forced.end());
            reasoning_sampler = common_reasoning_budget_init(
                sampler_vocab,
                {start_tokens},
                {end_tokens},
                forced_tokens,
                req.reasoning_budget);
            batch_prime_reasoning_sampler(reasoning_sampler, req.prompt_tokens, start_tokens, end_tokens);
        }
    }

    if(!req.grammar.empty())
    {
        grammar_sampler = llama_sampler_init_grammar(sampler_vocab, req.grammar.c_str(), "root");
        if(!grammar_sampler)
        {
            printf("\nIgnored invalid grammar sampler.");
        }
    }

    if(reasoning_sampler && grammar_sampler)
    {
        llama_sampler_chain_add(chain, llama_sampler_init(&batch_reasoning_grammar_i, new BatchReasoningGrammarSampler {
            reasoning_sampler,
            grammar_sampler,
        }));
        reasoning_sampler = nullptr;
        grammar_sampler = nullptr;
    }
    else
    {
        if(reasoning_sampler)
        {
            llama_sampler_chain_add(chain, reasoning_sampler);
            reasoning_sampler = nullptr;
        }
        if(grammar_sampler)
        {
            llama_sampler_chain_add(chain, grammar_sampler);
            grammar_sampler = nullptr;
        }
    }

    if(req.tool_call_fix)
    {
        // This sampler must not be primed with prompt tokens: its three-token window starts at generation.
        llama_sampler_chain_add(chain, batch_tool_call_init(sampler_n_vocab, req.render_special));
    }

    if(req.logit_biases.size()>0)
    {
        llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(sampler_n_vocab, req.logit_biases.size(), req.logit_biases.data()));
    }

    if(req.dry_multiplier > 0.0f && req.dry_base >= 1.0f)
    {
        std::vector<const char *> dry_breakers;
        dry_breakers.reserve(req.dry_sequence_breakers.size());
        for(const std::string & breaker : req.dry_sequence_breakers)
        {
            dry_breakers.push_back(breaker.c_str());
        }
        int dry_last_n = req.dry_penalty_last_n;
        const int request_n_ctx = req.max_context_length > 0 ? std::min(req.max_context_length, kcpp_data->n_ctx) : kcpp_data->n_ctx;
        dry_last_n = dry_last_n <= 0 ? request_n_ctx : std::min(dry_last_n, request_n_ctx);
        llama_sampler * dry_sampler = llama_sampler_init_dry(
            sampler_vocab,
            req.dry_multiplier,
            req.dry_base,
            req.dry_allowed_length,
            dry_last_n,
            dry_breakers.data(),
            dry_breakers.size());
        for(llama_token token : req.prompt_tokens)
        {
            if(token >= 0 && token < sampler_n_vocab)
            {
                llama_sampler_accept(dry_sampler, token);
            }
        }
        llama_sampler_chain_add(chain, dry_sampler);
    }

    const auto add_rep_pen_sampler = [&]()
    {
        llama_sampler * rep_pen_sampler = batch_rep_pen_init(
            req.rep_pen_range,
            req.rep_pen,
            req.rep_pen_slope,
            req.presence_penalty);
        for(llama_token token : req.prompt_tokens)
        {
            if(token >= 0 && token < sampler_n_vocab)
            {
                llama_sampler_accept(rep_pen_sampler, token);
            }
        }
        llama_sampler_chain_add(chain, rep_pen_sampler);
    };

    if(req.mirostat == 1 || req.mirostat == 2)
    {
        add_rep_pen_sampler();
        if(req.smoothing_factor > 0.0f)
        {
            llama_sampler_chain_add(chain, batch_temperature_init(req.temperature, 0.0f, 1.0f, req.smoothing_factor, req.smoothing_curve));
        }
        else
        {
            llama_sampler_chain_add(chain, llama_sampler_init_temp(req.temperature));
        }
        if(req.mirostat == 1)
        {
            llama_sampler_chain_add(chain, llama_sampler_init_mirostat(sampler_n_vocab, sampler_seed, req.mirostat_tau, req.mirostat_eta, 100));
        }
        else
        {
            llama_sampler_chain_add(chain, llama_sampler_init_mirostat_v2(sampler_seed, req.mirostat_tau, req.mirostat_eta));
        }
        return chain;
    }

    for(samplers sampler : req.sampler_order)
    {
        switch(sampler)
        {
            case KCPP_SAMPLER_REP_PEN:
                add_rep_pen_sampler();
                break;
            case KCPP_SAMPLER_TOP_K:
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(req.top_k));
                break;
            case KCPP_SAMPLER_TOP_A:
                if(req.top_a > 0.0f)
                {
                    llama_sampler_chain_add(chain, batch_top_a_init(req.top_a));
                }
                break;
            case KCPP_SAMPLER_TOP_P:
                if(req.top_p < 1.0f)
                {
                    llama_sampler_chain_add(chain, llama_sampler_init_top_p(req.top_p, 1));
                }
                if(req.min_p > 0.0f)
                {
                    llama_sampler_chain_add(chain, llama_sampler_init_min_p(req.min_p, 1));
                }
                break;
            case KCPP_SAMPLER_TFS:
                if(req.tfs < 1.0f)
                {
                    llama_sampler_chain_add(chain, batch_tfs_init(req.tfs));
                }
                break;
            case KCPP_SAMPLER_TYP:
                if(req.typical_p < 1.0f)
                {
                    llama_sampler_chain_add(chain, llama_sampler_init_typical(req.typical_p, 1));
                }
                break;
            case KCPP_SAMPLER_TEMP:
                if(req.smoothing_factor > 0.0f)
                {
                    llama_sampler_chain_add(chain, batch_temperature_init(req.temperature, req.dynatemp_range, req.dynatemp_exponent, req.smoothing_factor, req.smoothing_curve));
                }
                else if(req.dynatemp_range > 0.0f)
                {
                    llama_sampler_chain_add(chain, llama_sampler_init_temp_ext(req.temperature, req.dynatemp_range, req.dynatemp_exponent));
                }
                else
                {
                    llama_sampler_chain_add(chain, llama_sampler_init_temp(req.temperature));
                }
                if(req.nsigma > 0.0f)
                {
                    llama_sampler_chain_add(chain, llama_sampler_init_top_n_sigma(req.nsigma));
                }
                break;
            default:
                break;
        }
    }

    // XTC and Adaptive-P are not part of sampler_order in the legacy path.
    if(req.xtc_probability > 0.0f)
    {
        llama_sampler_chain_add(chain, llama_sampler_init_xtc(req.xtc_probability, req.xtc_threshold, 1, sampler_seed));
    }
    if(req.adaptive_target > 0.0f)
    {
        llama_sampler_chain_add(chain, llama_sampler_init_adaptive_p(req.adaptive_target, req.adaptive_decay, sampler_seed));
    }
    else
    {
        // friend.cpp: the final draw honours the request's blue-noise / RNG choice
        // (anti-correlated randomness, see FRIEND.md "Blue-noise sampling")
        llama_sampler_chain_add(chain, llama_sampler_init_dist_rng(sampler_seed, req.blue_noise, (enum llama_rng_type) req.rng_type));
    }
    return chain;
}

static int64_t batch_request_reserved_cells(const BatchGenerateRequest & req)
{
    const int64_t prompt_cells = (int64_t)req.prompt_tokens.size();
    if(req.score)
    {
        // friend.cpp: the prompt plus one wave of continuation tokens on scratch sequences
        int64_t wave = 0;
        for(size_t j = 0; j < req.score_conts.size() && j < (size_t) FRIEND_SCORE_SEQS; ++j)
            wave += (int64_t) req.score_conts[j].size();
        return prompt_cells + wave;
    }
    if(req.max_length > 0)
    {
        // Reserve one cell per requested token. The final sampled token is normally
        // not evaluated, so this is deliberately conservative by one cell.
        return prompt_cells + req.max_length;
    }
    const int64_t request_limit = req.max_context_length > 0 ?
        std::min(req.max_context_length, kcpp_data->n_ctx) : kcpp_data->n_ctx;
    return std::max(prompt_cells, request_limit);
}

static int64_t batch_reserved_cells_locked()
{
    int64_t reserved = 0;
    for(const auto & req : batch_requests)
    {
        // friend.cpp: slots are taken at claim time, so PREPARING/READY already hold KV
        if(req && batch_owns(req.get()) && (req->state == BatchState::PREPARING || req->state == BatchState::READY ||
                   req->state == BatchState::PREFILL || req->state == BatchState::GENERATING))
        {
            reserved += batch_request_reserved_cells(*req);
        }
    }
    return reserved;
}

static void batch_finish_request_locked(BatchGenerateRequest & req, stop_reason reason)
{
    auto finish_time = std::chrono::steady_clock::now();
    if(req.paused_start_time.time_since_epoch().count() != 0) {
        req.paused_seconds += std::chrono::duration<double>(finish_time - req.paused_start_time).count();
        req.paused_start_time = {};
    }
    if(reason == stop_reason::ERROR_ENCOUNTERED) ++batch_metrics.failed;
    else if(reason == stop_reason::INVALID) ++batch_metrics.cancelled;
    else ++batch_metrics.completed;
    float total_time = req.start_time.time_since_epoch().count() == 0 ? 0.0f : std::chrono::duration<float>(finish_time - req.start_time).count();
    float init_time = req.init_time;
    float process_time = req.process_time;
    float gen_time = req.generation_start_time.time_since_epoch().count() == 0 ? 0.0f : std::chrono::duration<float>(finish_time - req.generation_start_time).count();
    if(process_time == 0.0f && req.prompt_token_count > 0 && total_time > 0.0f)
    {
        process_time = std::max(0.0f, total_time - init_time);
    }
    float processed_tps = process_time > 0.0f ? (float) std::max(0, req.prompt_token_count - req.reused_prompt_token_count) / process_time : 0.0f;
    float generated_tps = gen_time > 0.0f ? (float) req.completion_token_count / gen_time : 0.0f;
    req.finish_reason = reason;
    req.result.status = (reason == stop_reason::ERROR_ENCOUNTERED) ? 0 : 1;
    req.result.stopreason = reason;
    req.result.prompt_tokens = req.prompt_token_count;
    req.result.completion_tokens = req.completion_token_count;
    req.result.text = req.output.c_str();
    if(req.logprobs >= 0 || req.prompt_logprobs >= 0)
    {
        req.logprobs_json = nlohmann::json({
            {"prompt", req.prompt_logprob_items},
            {"completion", req.completion_logprob_items},
        }).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        req.result.logprobs_json = req.logprobs_json.c_str();
    }
    req.timing_json = nlohmann::json({
        {"queue_seconds", std::chrono::duration<double>((req.start_time.time_since_epoch().count() == 0 ? finish_time : req.start_time) - req.submitted_time).count()},
        {"prefill_seconds", process_time},
        {"time_to_first_token_seconds", req.generation_start_time.time_since_epoch().count() == 0 ? 0.0 : std::chrono::duration<double>(req.generation_start_time - req.start_time).count()},
        {"decode_seconds", gen_time},
        {"total_seconds", total_time},
        {"end_to_end_seconds", std::chrono::duration<double>(finish_time - req.submitted_time).count()},
        {"request_id", req.id},
        {"lane", req.lane},
        {"cancelled", reason == stop_reason::INVALID},
        {"cancellation_seconds", req.cancel_requested_time.time_since_epoch().count() == 0 ? 0.0 : std::chrono::duration<double>(finish_time - req.cancel_requested_time).count()},
        {"paused_seconds", req.paused_seconds},
        {"pause_count", req.pause_count},
        {"preemptions", req.preemption_count},
    }).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    req.result.timing_json = req.timing_json.c_str();
    req.state = reason == stop_reason::ERROR_ENCOUNTERED ? BatchState::FAILED : (reason == stop_reason::INVALID ? BatchState::ABORTED : BatchState::FINISHED);
    if(req.slot >= 0 && batch_context())
    {
        // friend.cpp: keep the slot's KV for prefix reuse unless something went wrong
        if(batch_retained_for().size() <= (size_t) req.slot)
        {
            batch_retained_for().resize(req.slot + 1);
        }
        BatchRetainedSlot & keep = batch_retained_for()[req.slot];
        batch_release_retained_pages_locked(keep);
        const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(batch_context()), req.slot);
        // friend.cpp: media placeholder ids are not unique per image, so a media request's KV
        // is never offered for prefix reuse
        bool keep_ok = reason != stop_reason::ERROR_ENCOUNTERED && !req.has_media() && pmax >= 0 && (size_t) pmax + 1 == req.kv_tokens.size();
        bool truncated = false;
        if(keep_ok && req.kv_tokens.size() > req.scope.limit)
        {
            // friend.cpp: steer_from -- only the unsteered prefix may outlive the request
            keep_ok = llama_memory_seq_rm(llama_get_memory(batch_context()), req.slot, (llama_pos) req.scope.limit, -1);
            if(keep_ok)
            {
                req.kv_tokens.resize(req.scope.limit);
                truncated = true;
            }
        }
        if(keep_ok)
        {
            keep.valid = true;
            keep.tokens = req.kv_tokens;
            keep.blocks.rebuild(keep.tokens);
            keep.kv_key = req.scope.key;
            // pages are keyed by block hash, and the last (partial) block's hash changes
            // as tokens are appended, so move them as-is only if the keys still match
            if(!truncated && req.physical_blocks.size() == keep.blocks.hashes.size() &&
               req.kv_blocks.hashes == keep.blocks.hashes)
            {
                keep.physical_blocks = std::move(req.physical_blocks);
            }
            else
            {
                // Release stale/truncated tail pages and match retained pages to keep.blocks
                batch_release_pages_locked(req.physical_blocks);
                req.kv_blocks = keep.blocks;
                if(batch_assign_pages_locked(req))
                {
                    keep.physical_blocks = std::move(req.physical_blocks);
                }
                else
                {
                    keep_ok = false;
                }
            }
        }
        if(keep_ok)
        {
            keep.retained_at = batch_round_for();
            // the steered tail kept this prefix out of the prefill-time snapshot
            if(req.capture_at_finish && friend_cache_on && keep.tokens.size() >= friend_cache::global().min_tokens())
            {
                friend_cache_capture_seq(batch_context(), req.slot, keep.tokens, keep.kv_key, "batch-prefix");
            }
        }
        else
        {
            batch_release_pages_locked(req.physical_blocks);
            keep = BatchRetainedSlot();
            llama_memory_seq_rm(llama_get_memory(batch_context()), req.slot, -1, -1);
        }
    }
    else
    {
        batch_release_pages_locked(req.physical_blocks);
    }
    batch_release_paused_bytes_locked(req);
    req.slot = -1;
    const int processed_token_count = std::max(0, req.prompt_token_count - req.reused_prompt_token_count);
    printf("\n[%s] BatchRequest:%d, Init:%.2fs, Prompt:%d, Cached:%d, Processed:%d in %.2fs (%.2fT/s), Generated:%d/%d in %.2fs (%.2fT/s), Total:%.2fs, Stop:%d",
        get_timestamp_str().c_str(), req.id, init_time, req.prompt_token_count, req.reused_prompt_token_count, processed_token_count, process_time, processed_tps, req.completion_token_count, req.max_length, gen_time, generated_tps, total_time, (int) reason);
    fflush(stdout);
    batch_cv.notify_all();
}

static bool batch_output_hit_stop(const BatchGenerateRequest & req)
{
    for(const auto & stopper : req.stop_sequences)
    {
        if(!stopper.empty() && req.output.find(stopper) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

static int batch_media_index_from_token(const BatchGenerateRequest & req, llama_token token)
{
    const int diff = req.media.identifier - token;
    if(diff < 0 || (diff % 2) != 0)
    {
        return -1;
    }
    const int index = diff / 2;
    return index < (int) req.media.objects.size() ? index : -1;
}

// friend.cpp: head_id travels per token. Requests with different LM heads are still
// scheduled in separate decodes (the profile key includes the head): per-row head
// projection returned another row's head on Metal, so mixed-head batches are off.
static int batch_add_token(common_batch & batch, llama_token token, llama_pos pos, llama_seq_id seq_id, bool output, int32_t head_id = -1)
{
    const int index = batch.add(token, pos, seq_id, output);
    batch.tokens[index].head_id = head_id;
    if(use_mrope)
    {
        batch.tokens[index].pos = { pos, pos, pos, 0 };
    }
    return index;
}

static bool batch_decode_media_tokens(BatchGenerateRequest & req, const std::vector<int> & tokens, bool logits_last)
{
    const int batch_cap = std::max(1, kcpp_data->n_batch);
    int offset = 0;
    while(offset < (int) tokens.size())
    {
        const int count = std::min(batch_cap, (int) tokens.size() - offset);
        common_batch batch(batch_context());
        for(int i = 0; i < count; ++i)
        {
            const bool output = logits_last && offset + i == (int) tokens.size() - 1;
            batch_add_token(batch, tokens[offset + i], req.n_past + i, req.slot, output, req.profile.head);
        }
        if(llama_process(batch_context(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
        {
            return false;
        }
        req.n_past += count;
        offset += count;
    }
    return true;
}

static bool batch_process_media(BatchGenerateRequest & req, bool & final_logits)
{
    final_logits = false;
    if(req.prompt_pos >= (int) req.prompt_tokens.size())
    {
        return false;
    }
    const llama_token marker = req.prompt_tokens[req.prompt_pos];
    const int media_index = batch_media_index_from_token(req, marker);
    if(media_index < 0 || media_index >= (int) req.media.token_counts.size())
    {
        return false;
    }

    int placeholder_count = 0;
    while(req.prompt_pos < (int) req.prompt_tokens.size() && req.prompt_tokens[req.prompt_pos] == marker)
    {
        req.prompt_pos++;
        placeholder_count++;
    }
    const bool include_header = media_index == 0 &&
        placeholder_count == req.media.token_counts[media_index] + (int) req.media.intro_tokens.size() + (int) req.media.outro_tokens.size();
    media_object & object = req.media.objects[media_index];
    int repetitions = 1;
    if(!include_header)
    {
        const int object_positions = req.media.token_counts[media_index];
        if(object_positions <= 0 || placeholder_count % object_positions != 0)
        {
            return false;
        }
        repetitions = placeholder_count / object_positions;
    }

    int operation_count = 0;
    operation_count += include_header && !req.media.intro_tokens.empty();
    operation_count += repetitions * (!object.chunk_start_seq.empty() + (int) object.mediachunks.size() + !object.chunk_end_seq.empty());
    operation_count += include_header && !req.media.outro_tokens.empty();
    const bool is_final_prompt_operation = req.prompt_pos == (int) req.prompt_tokens.size();
    int operation = 0;
    int evaluated_positions = 0;

    auto decode_tokens = [&](const std::vector<int> & tokens) -> bool
    {
        if(tokens.empty())
        {
            return true;
        }
        operation++;
        const bool output = is_final_prompt_operation && operation == operation_count;
        if(!batch_decode_media_tokens(req, tokens, output))
        {
            return false;
        }
        evaluated_positions += tokens.size();
        final_logits = final_logits || output;
        return true;
    };

    if(include_header && !decode_tokens(req.media.intro_tokens))
    {
        return false;
    }
    for(int repetition = 0; repetition < repetitions; ++repetition)
    {
        if(!decode_tokens(object.chunk_start_seq))
        {
            return false;
        }
        for(const media_chunk & chunk : object.mediachunks)
        {
            operation++;
            const bool output = is_final_prompt_operation && operation == operation_count;
            llama_pos new_n_past = req.n_past;
            int32_t result = 0;
            if(!output && chunk.encoded_embd && !chunk.encoded_embd->empty())
            {
                // friend.cpp: encoder-cache hit -- decode the stored embeddings, no re-encode
                result = mtmd_helper_decode_image_chunk(mtmd_ctx, batch_context(),
                    static_cast<const mtmd_input_chunk *>(chunk.mtmd_chunk),
                    const_cast<float *>(chunk.encoded_embd->data()),
                    req.n_past, req.slot, std::max(1, kcpp_data->n_batch), &new_n_past, nullptr, nullptr);
            }
            else
            {
                result = mtmd_helper_eval_chunk_single(
                    mtmd_ctx,
                    batch_context(),
                    static_cast<const mtmd_input_chunk *>(chunk.mtmd_chunk),
                    req.n_past,
                    req.slot,
                    std::max(1, kcpp_data->n_batch),
                    output,
                    &new_n_past);
            }
            if(result != 0)
            {
                fprintf(stderr, "\nFailed to evaluate media for batch request %d (status %d).\n", req.id, result);
                return false;
            }
            req.n_past = new_n_past;
            evaluated_positions += chunk.clp_image_tokens;
            final_logits = final_logits || output;
        }
        if(!decode_tokens(object.chunk_end_seq))
        {
            return false;
        }
    }
    if(include_header && !decode_tokens(req.media.outro_tokens))
    {
        return false;
    }

    if(placeholder_count != evaluated_positions)
    {
        fprintf(stderr, "\nMedia token mismatch for batch request %d (%d placeholders, %d positions).\n",
                req.id, placeholder_count, evaluated_positions);
        return false;
    }
    return true;
}

// upstream's batch_prepare_request, for media requests only (text requests are tokenized at
// claim time so the slot can be chosen by prefix overlap). Runs on the worker WITHOUT
// batch_mutex: mtmd encoding is slow. friend.cpp: no prefix reuse or prompt snapshots here --
// media placeholder ids are not unique per image, so the sequence always starts empty.
static bool PrepareMediaEmbdsForObjects(std::vector<media_object> & objects, std::vector<int> & token_counts,
    std::vector<int> & placeholder_tokens, const int nctx, const std::vector<int> & media_intro,
    const std::vector<int> & media_outro, const int media_identifier);

static bool batch_prepare_media_request(BatchGenerateRequest & req)
{
    ApplyPromptFormatAdjustments(req.prompt_added_memory, req.prompt);
    const int n_ctx = req.max_context_length > 0 ? std::min(req.max_context_length, kcpp_data->n_ctx) : kcpp_data->n_ctx;
    const int n_predict = std::clamp(req.max_length, 0, std::max(0, n_ctx - 1));
    req.max_length = n_predict;
    std::vector<llama_token> added_memory_tokens;

    if(!req.media.objects.empty())
    {
        TokenizeString("\nAttached Media:\n", req.media.intro_tokens, file_format, false);
        for(auto & object : req.media.objects)
        {
            TokenizeString("\n\n", object.chunk_end_seq, file_format, false);
        }
        // Invalid individual media objects are filtered out by receiving a zero token count.
        PrepareMediaEmbdsForObjects(req.media.objects, req.media.token_counts, req.media.placeholder_tokens,
                                    n_ctx, req.media.intro_tokens, req.media.outro_tokens, req.media.identifier);
    }

    bool media_inserted_inline = false;
    if(!req.media.placeholder_tokens.empty())
    {
        media_inserted_inline = kcpp_tokenize_prompt_with_inline_media(
            req.prompt,
            req.prompt_tokens,
            file_format,
            add_bos_token,
            req.media.image_count,
            req.media.audio_count,
            req.media.objects,
            req.media.token_counts,
            req.media.identifier);
    }
    if(!media_inserted_inline)
    {
        TokenizeString(req.prompt, req.prompt_tokens, file_format, add_bos_token);
    }
    if(!req.prompt_added_memory.empty())
    {
        TokenizeString(req.prompt_added_memory, added_memory_tokens, file_format, add_bos_token);
    }

    if((int) req.prompt_tokens.size() + n_predict > n_ctx)
    {
        std::vector<int> bos;
        TokenizeString("", bos, file_format, add_bos_token);
        int offset = (int) req.prompt_tokens.size() - n_ctx + n_predict;
        offset = kcpp_adjust_media_truncation_start(req.prompt_tokens, offset);
        req.prompt_tokens.erase(req.prompt_tokens.begin(), req.prompt_tokens.begin() + offset);
        if(!bos.empty() && !req.prompt_tokens.empty())
        {
            if(kcpp_is_media_token(req.prompt_tokens.front()))
            {
                req.prompt_tokens.insert(req.prompt_tokens.begin(), bos[0]);
            }
            else
            {
                req.prompt_tokens[0] = bos[0];
            }
        }
    }

    if(!req.media.placeholder_tokens.empty() && !media_inserted_inline)
    {
        std::vector<int> bos;
        TokenizeString("", bos, file_format, add_bos_token);
        const int media_prefix_size = (int) req.media.placeholder_tokens.size() + (bos.empty() ? 0 : 1);
        if(media_prefix_size + n_predict + 4 > n_ctx)
        {
            printf("\nWarning: Too many multimodal tokens for batch request %d; media will be ignored.\n", req.id);
        }
        else
        {
            if(!added_memory_tokens.empty() && !bos.empty() && added_memory_tokens[0] == bos[0])
            {
                added_memory_tokens.erase(added_memory_tokens.begin());
            }
            added_memory_tokens.insert(added_memory_tokens.begin(), req.media.placeholder_tokens.begin(), req.media.placeholder_tokens.end());
            if(!bos.empty())
            {
                added_memory_tokens.insert(added_memory_tokens.begin(), bos[0]);
            }
            const int memory_limit = std::max(0, n_ctx - (n_predict + 4));
            if((int) added_memory_tokens.size() > memory_limit)
            {
                added_memory_tokens.resize(memory_limit);
            }
        }
    }

    AppendDedicatedMemoryAndNegativePrompt(req.prompt_tokens, added_memory_tokens, std::vector<llama_token>(), n_predict, n_ctx);
    if(req.prompt_tokens.empty())
    {
        TokenizeString("", req.prompt_tokens, file_format, add_bos_token);
    }

    if(debugmode==1 && !is_quiet)
    {
        printf("\n\n[Debug: Dump %zu Raw Input Tokens]\n", req.prompt_tokens.size());
        printf("%s\n", RemoveBell(get_tok_vec_str(req.prompt_tokens)).c_str());
    }

    req.prompt_token_count = req.prompt_tokens.size();
    req.scope = friend_adapters::scope_for(req.profile, req.prompt_tokens.size()); // friend.cpp
    req.reused_prompt_token_count = 0;
    req.reused_tokens = 0;
    req.prompt_pos = 0;
    req.n_past = 0;
    req.kv_tokens.clear();
    req.kv_blocks.clear();
    req.checkpoints.clear();
    req.sampler = batch_build_sampler(req);
    req.has_pending = false;
    req.i_batch = -1;
    req.i_batch_is_prefill = false;
    req.process_start_time = std::chrono::steady_clock::now();
    req.generation_start_time = std::chrono::steady_clock::time_point();
    req.init_time = std::chrono::duration<float>(req.process_start_time - req.start_time).count();
    req.process_time = 0.0f;
    return req.sampler != nullptr && !req.prompt_tokens.empty();
}

// friend.cpp: tokenize a waiting request once (idempotent), so slot choice can use it
static bool batch_prepare_prompt_locked(BatchGenerateRequest & r)
{
    if(!r.prompt_tokens.empty())
    {
    return true;
    }
    BatchGenerateRequest * req = &r;
    ApplyPromptFormatAdjustments(req->prompt_added_memory, req->prompt);
    std::vector<llama_token> added_memory_tokens; //temporary buf before copying over

    TokenizeString(req->prompt, req->prompt_tokens, file_format, add_bos_token);
    if(req->prompt_tokens.empty())
    {
        TokenizeString("", req->prompt_tokens, file_format, add_bos_token);
    }
    if(req->prompt_added_memory!="")
    {
        TokenizeString(req->prompt_added_memory, added_memory_tokens, file_format, add_bos_token);
    }

    int n_ctx = req->max_context_length > 0 ? std::min(req->max_context_length, kcpp_data->n_ctx) : kcpp_data->n_ctx;
    AppendDedicatedMemoryAndNegativePrompt(req->prompt_tokens, added_memory_tokens, std::vector<llama_token>(), req->max_length, n_ctx);

    if(req->max_length > 0 && (int) req->prompt_tokens.size() + req->max_length > n_ctx)
    {
        int keep = std::max(1, n_ctx - req->max_length);
        if((int) req->prompt_tokens.size() > keep)
        {
            req->prompt_tokens.erase(req->prompt_tokens.begin(), req->prompt_tokens.end() - keep);
        }
    }

    return !req->prompt_tokens.empty();
}

static bool friend_batch_recurrent()
{
    const llama_model * mdl = llama_get_model(batch_context());
    return llama_model_is_recurrent(mdl) || llama_model_is_hybrid(mdl);
}

// friend.cpp (X36): can the KV of `seq`, cut back to its first `keep` positions, stand in
// for those `keep` prompt tokens?
//
// Not always, on a model with sliding-window attention (Laguna: 3 layers in 4, window 512).
// llama keeps the window layers in a second, small cache (llama_kv_cache_iswa: 2688 cells
// next to 8448 with our flags) that holds only a sequence's most recent positions: a cell
// that has fallen out of the window is handed to the next token that needs one. The token
// record (current_context_tokens, a retained slot's tokens, a prompt-cache entry) still
// lists every position, and the full-attention layers do still have them all, so a common
// prefix looks reusable when the window layers have nothing left below the cut.
//
// Decoding on from such a cut gives the next n_swa tokens a window with a hole in it. When
// the prompt is a prefix of what the context held (so only its last token is decoded again,
// for its logits) that token gets no window at all: the full-attention layers see the whole
// prompt and the window layers see one token. The numbers that come out look plausible and
// are wrong (0.0003 for 0.89 in X36), and they stay wrong, because the damaged KV is what
// the next request reuses and what the prompt cache snapshots.
//
// The token at position `keep` attends, in the window layers, to [keep - (n_swa - 1), keep).
// All of it must still be cached. llama_memory_seq_pos_min is the window cache's lowest
// position for the sequence, and the cache is contiguous from there up to pos_max.
//
// When this says no, read the prompt from the start. There is no exact partial repair:
// replaying a stretch before the cut recomputes the full-attention layers' cells for that
// stretch from window layers that were themselves short of context. (gpttype_generate does
// replay 2 windows, and calls it approximate. A score is a measurement, so it stays exact.)
static bool friend_swa_window_cached(llama_context * ctx, llama_seq_id seq, size_t keep)
{
    if(keep == 0 || !ctx)
    {
        return true;
    }
    const llama_model * mdl = llama_get_model(ctx);
    const llama_pos n_swa = llama_model_n_swa(mdl);
    if(n_swa <= 0)
    {
        return true;
    }
    const llama_pos cut = (llama_pos) keep;
    llama_pos need = 0; // the lowest position the token at `cut` attends to in a window layer
    switch(mdl->hparams.swa_type)
    {
        case LLAMA_SWA_TYPE_NONE:      return true;
        case LLAMA_SWA_TYPE_STANDARD:  need = cut - (n_swa - 1); break;
        case LLAMA_SWA_TYPE_CHUNKED:   need = (cut / n_swa) * n_swa; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: need = cut - n_swa / 2; break;
    }
    need = std::max<llama_pos>(0, need);
    if(need >= cut)
    {
        return true; // a chunk starts exactly at the cut: nothing below it is looked at
    }
    llama_memory_t mem = llama_get_memory(ctx);
    const llama_pos pos_min = llama_memory_seq_pos_min(mem, seq);
    const llama_pos pos_max = llama_memory_seq_pos_max(mem, seq);
    return pos_min >= 0 && pos_min <= need && pos_max >= cut - 1;
}

// How many prompt tokens `have` (the KV content of some sequence) can serve. Always leaves
// at least one prompt token to decode, since the request needs fresh logits.
static size_t friend_batch_usable(const std::vector<llama_token> & have, const std::vector<llama_token> & prompt, bool recurrent)
{
    if(prompt.empty())
    {
        return 0;
    }
    size_t usable = recurrent ? (friend_cache::is_prefix(have, prompt) ? have.size() : 0) : friend_cache::lcp(have, prompt);
    if(usable > prompt.size() - 1)
    {
        // recurrent state can't be rolled back by the one token we must re-decode for logits
        return recurrent ? 0 : prompt.size() - 1;
    }
    return usable;
}

// llama_memory_seq_cp shares cells when two sequence IDs use the same KV stream.
// Aligning shared prefixes to complete logical blocks makes that sharing stable:
// the destination can append without invalidating a partial source block.
static size_t friend_batch_block_usable(const std::vector<llama_token> & have, const std::vector<llama_token> & prompt)
{
    const size_t usable = friend_batch_usable(have, prompt, false);
    return usable - usable % friend_kv::block_table::block_tokens;
}

// Which free slot a request should take. The slot whose retained KV overlaps the prompt
// most wins if that overlap is worth having (>= the cache's min_tokens); otherwise take an
// empty slot, and only then evict the least recently retained one -- a new conversation
// should not wipe a valuable context to save a handful of tokens. -1 if none free.
template <typename Occupied>
static int batch_pick_slot_locked(const BatchGenerateRequest & req, Occupied occupied)
{
    const bool recurrent = friend_batch_recurrent();
    const size_t worth = friend_cache_on ? friend_cache::global().min_tokens() : 32;
    int best = -1, empty = -1, lru = -1;
    size_t best_len = 0;
    uint64_t lru_at = UINT64_MAX;
    for(int slot = 1; slot <= continuous_batching_slots; ++slot)
    {
        if(occupied(slot))
        {
            continue;
        }
        const bool has = (size_t) slot < batch_retained_for().size() && batch_retained_for()[slot].valid;
        if(!has)
        {
            if(empty < 0) empty = slot;
            continue;
        }
        if(batch_retained_for()[slot].retained_at < lru_at)
        {
            lru_at = batch_retained_for()[slot].retained_at;
            lru = slot;
        }
        if(batch_retained_for()[slot].kv_key == req.scope.key)
        {
            const size_t len = std::min(req.scope.limit, friend_batch_usable(batch_retained_for()[slot].tokens, req.prompt_tokens, recurrent));
            if(len > best_len)
            {
                best_len = len;
                best = slot;
            }
        }
    }
    if(best >= 0 && best_len >= worth)
    {
        return best;
    }
    return empty >= 0 ? empty : lru;
}

// Prepare `slot` for `req` and return how many prompt tokens are already in its KV.
static int batch_seed_slot_locked(BatchGenerateRequest & req, int slot)
{
    llama_memory_t mem = llama_get_memory(batch_context());
    const bool recurrent = friend_batch_recurrent();
    if(batch_retained_for().size() <= (size_t) slot)
    {
        batch_retained_for().resize(slot + 1);
    }
    BatchRetainedSlot & own = batch_retained_for()[slot];

    // Cached KV has no per-position logits, and head-only reuse may have been
    // produced with a different head. Prompt scoring therefore evaluates every
    // prompt token under this request's profile rather than returning holes.
    if(req.prompt_logprobs >= 0) {
        llama_memory_seq_rm(mem, slot, -1, -1);
        batch_release_retained_pages_locked(own);
        own = BatchRetainedSlot();
        req.kv_tokens.clear();
        req.kv_blocks.clear();
        req.prompt_logprob_items = nlohmann::json::array({nullptr});
        return 0;
    }

    // friend.cpp: every source below is a (tokens, key) record whose KV is entirely under
    // `key`; under steer_from this request can only take base-key KV, and only below its F
    const std::string & want_key = req.scope.key;
    const size_t limit = req.scope.limit;
    size_t own_len = 0;
    if(own.valid && own.kv_key == want_key)
    {
        own_len = friend_batch_usable(own.tokens, req.prompt_tokens, recurrent);
        if(own_len > limit) own_len = recurrent ? 0 : limit; // a recurrent state can't be cut
        // friend.cpp (X36): the sliding-window layers may no longer hold what precedes the cut
        if(!recurrent && !friend_swa_window_cached(batch_context(), slot, own_len)) own_len = 0;
    }

    // attention models: any other sequence's KV can be shared (unified cells, no copy)
    int src_seq = -1;
    size_t src_len = 0;
    const std::vector<llama_token> * src_tokens = nullptr;
    if(!recurrent)
    {
        for(auto & other : batch_requests)
        {
            if(batch_owns(other.get()) && other.get() != &req && other->slot >= 0 && other->slot != slot && batch_is_live_state(other->state) &&
               other->scope.key == want_key)
            {
                // a live sequence only vouches for its positions below its own limit
                size_t l = friend_batch_block_usable(other->kv_tokens, req.prompt_tokens);
                l = std::min({l, other->scope.limit, limit});
                l -= l % friend_kv::block_table::block_tokens;
                // friend.cpp (X36): seq_cp shares the cells that exist; the window layers' may not
                if(l > src_len && friend_swa_window_cached(batch_context(), other->slot, l)) { src_len = l; src_seq = other->slot; src_tokens = &other->kv_tokens; }
            }
        }
        for(int s2 = 1; s2 < (int) batch_retained_for().size(); ++s2)
        {
            if(s2 != slot && batch_retained_for()[s2].valid && batch_retained_for()[s2].kv_key == want_key)
            {
                size_t l = friend_batch_block_usable(batch_retained_for()[s2].tokens, req.prompt_tokens);
                l = std::min(l, limit);
                l -= l % friend_kv::block_table::block_tokens;
                if(l > src_len && friend_swa_window_cached(batch_context(), s2, l)) { src_len = l; src_seq = s2; src_tokens = &batch_retained_for()[s2].tokens; } // X36
            }
        }
    }

    // the prompt cache (shared with the single-user path)
    friend_cache::match m;
    if(friend_cache_on)
    {
        m = friend_cache::global().find(req.prompt_tokens, want_key, "", recurrent); // batching never carries media
        if(m.e && m.usable > limit)
        {
            if(recurrent) m = friend_cache::match();
            else m.usable = limit;
        }
        if(m.e && m.usable > req.prompt_tokens.size() - 1)
        {
            if(recurrent)
            {
                m = friend_cache::match(); // would need a rollback the state can't do
            }
            else
            {
                m.usable = req.prompt_tokens.size() - 1;
            }
        }
    }

    // friend.cpp: prefer zero-copy in-VRAM reuse (retained own slot or seq_cp from another
    // sequence) over a RAM/disk prompt-cache restore unless the snapshot saves at least 64
    // more tokens. src_len is block-aligned to 16 tokens, so without this margin a snapshot
    // with 1-15 extra tokens triggered a full decompress + copy and duplicated KV cells.
    const size_t zero_copy_best = std::max(own_len, src_len);
    const size_t cache_len = (m.e && m.usable >= zero_copy_best + 64) ? m.usable : 0;
    const size_t best = std::max(zero_copy_best, cache_len);
    size_t reused = 0;
    friend_cache::payload cached; // friend.cpp: uncompressed bytes of the cache entry, if we use one
    if(best > 0 && best == own_len)
    {
        if(recurrent || llama_memory_seq_rm(mem, slot, (llama_pos) own_len, -1))
        {
            reused = own_len;
        }
    }
    else if(best > 0 && best == src_len && src_seq >= 0)
    {
        llama_memory_seq_rm(mem, slot, -1, -1);
        llama_memory_seq_cp(mem, src_seq, slot, 0, (llama_pos) src_len);
        ++batch_metrics.kv_block_shares;
        reused = src_len;
    }
    else if(best > 0 && m.e && friend_cache::global().load(m.e, cached))
    {
        llama_memory_seq_rm(mem, slot, -1, -1);
        batch_release_retained_pages_locked(own);
        own = BatchRetainedSlot();
        size_t restored_bytes = llama_state_seq_set_data(batch_context(), cached.state->data(), cached.state->size(), slot);
        if(restored_bytes == 0)
        {
            // friend.cpp: retained idle slots may hold KV cells needed for the snapshot restore
            batch_release_retained_locked(false);
            restored_bytes = llama_state_seq_set_data(batch_context(), cached.state->data(), cached.state->size(), slot);
        }
        if(restored_bytes != 0 &&
           (recurrent || llama_memory_seq_rm(mem, slot, (llama_pos) m.usable, -1)))
        {
            // friend.cpp (X36): a snapshot holds the sliding-window layers only for the end of
            // what it recorded, so one that is cut far back can't be used (known only once it
            // is loaded). The slot is emptied below and the prompt is read from the start.
            if(recurrent || friend_swa_window_cached(batch_context(), slot, m.usable))
            {
                reused = m.usable;
            }
            else if(!is_quiet)
            {
                printf("\n[Batch slot %d: prompt-cache entry lacks the sliding window before token %zu, reading the prompt from the start]", slot, m.usable);
            }
        }
    }
    if(reused == 0)
    {
        llama_memory_seq_rm(mem, slot, -1, -1);
    }
    batch_release_retained_pages_locked(own);
    own = BatchRetainedSlot(); // the slot now belongs to the live request
    req.kv_tokens.assign(req.prompt_tokens.begin(), req.prompt_tokens.begin() + reused);
    req.kv_blocks.rebuild(req.kv_tokens);
    if(!batch_assign_pages_locked(req))
    {
        // friend.cpp: evict idle retained slots' page references before reporting a page stall
        batch_release_retained_locked(false);
        if(!batch_assign_pages_locked(req)) return -1;
    }
    if(reused > 0 && !is_quiet)
    {
        printf("\n[Batch slot %d: reusing %zu of %zu prompt tokens (%s)]", slot, reused, req.prompt_tokens.size(),
               reused == own_len ? "retained" : (reused == src_len ? "shared" : "prompt cache"));
    }
    return (int) reused;
}

// This is deliberately a scheduler-level watermark until the physical paged KV
// allocator lands. llama.cpp allocates its context buffers up front, so use the
// model context length and live sequence positions as a conservative estimate.
// A request is allowed when no sequence is active; otherwise reserve the configured
// fraction for the sequences already decoding and let priority preemption handle
// urgent work that cannot fit.
static bool batch_watermark_allows_locked(const BatchGenerateRequest & req)
{
    if(friend_kv_watermark <= 0.0f || !kcpp_data || continuous_batching_slots <= 0) return true;
    size_t active = 0;
    size_t used = 0;
    for(const auto & other : batch_requests) {
        if(!batch_owns(other.get()) || !other || other->slot < 0 || !batch_is_live_state(other->state)) continue;
        ++active;
        const llama_pos end = llama_memory_seq_pos_max(llama_get_memory(batch_context()), other->slot);
        if(end >= 0) used += (size_t) end + 1;
    }
    if(active == 0) return true;
    // upstream sizes the batch context as one shared KV pool (batch_kv_token_budget)
    const size_t capacity = batch_kv_token_budget > 0 ? (size_t) batch_kv_token_budget
        : (size_t) std::max(1, kcpp_data->n_ctx) * (size_t) continuous_batching_slots;
    const size_t reserve = (size_t) std::ceil((double) capacity * friend_kv_watermark);
    const size_t projected = used + req.prompt_tokens.size();
    return projected + reserve <= capacity;
}

static void batch_mark_waiting_locked(BatchGenerateRequest & req)
{
    req.waiting_since_epoch = batch_schedule_epoch;
}

// Pick from the shared queue without depending on insertion order.  Priority
// remains the first choice for fresh work, but a request that has waited through
// eight completed rounds is promoted so a busy high-priority stream cannot
// starve an otherwise healthy lane forever.
static int batch_pick_waiting_locked()
{
    BatchGenerateRequest * best = nullptr;
    bool have_starved = false;
    for(int id : batch_waiting)
    {
        BatchGenerateRequest * req = batch_find_request_locked(id);
        if(!req || req->state != BatchState::WAITING || !batch_owns(req)) continue;
        const bool starved = batch_schedule_epoch >= req->waiting_since_epoch &&
            batch_schedule_epoch - req->waiting_since_epoch >= FRIEND_BATCH_MAX_WAIT_ROUNDS;
        if(!best ||
           (starved && !have_starved) ||
           (starved == have_starved &&
            (starved ? req->waiting_since_epoch < best->waiting_since_epoch :
             req->priority < best->priority ||
             (req->priority == best->priority && req->waiting_since_epoch < best->waiting_since_epoch))))
        {
            best = req;
            have_starved = starved;
        }
    }
    return best ? best->id : -1;
}

static bool batch_claim_waiting_locked()
{
    bool claimed = false;
    auto slot_occupied = [](int slot) {
        for(const auto & req : batch_requests)
        {
            if(batch_owns(req.get()) && req->slot == slot && batch_is_live_state(req->state))
            {
                return true;
            }
        }
        return false;
    };
    // Prepared media requests already own a slot; admit them once the KV pool has room.
    for(auto & ready : batch_requests)
    {
        if(!ready || !batch_owns(ready.get()) || ready->state != BatchState::READY) continue;
        if(batch_kv_token_budget > 0)
        {
            const int64_t needed = batch_request_reserved_cells(*ready);
            if(needed > batch_kv_token_budget)
            {
                fprintf(stderr, "\nBatch request %d requires %lld KV cells, exceeding the %lld-token batch pool.\n",
                    ready->id, (long long) needed, (long long) batch_kv_token_budget);
                batch_finish_request_locked(*ready, stop_reason::ERROR_ENCOUNTERED);
                continue;
            }
            // READY counts itself in the reservation already
            if(batch_reserved_cells_locked() > batch_kv_token_budget) continue;
        }
        ready->state = BatchState::PREFILL;
        ready->last_served_round = batch_round_for();
        claimed = true;
    }
    while(!batch_waiting.empty())
    {
        const int request_id = batch_pick_waiting_locked();
        if(request_id < 0) break;
        BatchGenerateRequest * req = batch_find_request_locked(request_id);
        if(!req || req->state != BatchState::WAITING)
        {
            batch_waiting.erase(std::remove(batch_waiting.begin(), batch_waiting.end(), request_id), batch_waiting.end());
            continue;
        }
        if(!batch_owns(req)) {
            break;
        }
        if(req->has_media() && req->paused_kv.empty())
        {
            // upstream: media needs mtmd tokenization + encoding, which is slow, so the worker
            // does it outside batch_mutex (PREPARING -> READY). friend.cpp: media requests start
            // from an empty sequence -- their placeholder ids can't be matched for reuse.
            int slot = batch_pick_slot_locked(*req, slot_occupied);
            if(slot < 0) break;
            batch_waiting.erase(std::remove(batch_waiting.begin(), batch_waiting.end(), request_id), batch_waiting.end());
            llama_memory_seq_rm(llama_get_memory(batch_context()), slot, -1, -1);
            if((size_t) slot < batch_retained_for().size()) {
                batch_release_retained_pages_locked(batch_retained_for()[slot]);
                batch_retained_for()[slot] = BatchRetainedSlot();
            }
            req->slot = slot;
            req->state = BatchState::PREPARING;
            req->last_served_round = batch_round_for();
            batch_touched_since_legacy = true;
            req->start_time = std::chrono::steady_clock::now();
            batch_metrics.queue.observe(std::chrono::duration<double>(req->start_time - req->submitted_time).count());
            claimed = true;
            continue;
        }
        // friend.cpp: tokenize first so the slot can be chosen by prefix overlap
        if(!batch_prepare_prompt_locked(*req))
        {
            batch_waiting.erase(std::remove(batch_waiting.begin(), batch_waiting.end(), request_id), batch_waiting.end());
            continue;
        }
        if(req->paused_kv.empty())
        {
            // a resumed request keeps the scope its KV was computed under
            req->scope = friend_adapters::scope_for(req->profile, req->prompt_tokens.size());
        }
        if(!batch_watermark_allows_locked(*req)) {
            ++batch_metrics.watermark_stalls;
            break;
        }
        // upstream: never admit more work than the shared KV pool can hold
        if(batch_kv_token_budget > 0)
        {
            const int64_t needed = batch_request_reserved_cells(*req);
            if(needed > batch_kv_token_budget)
            {
                fprintf(stderr, "\nBatch request %d requires %lld KV cells, exceeding the %lld-token batch pool.\n",
                    req->id, (long long) needed, (long long) batch_kv_token_budget);
                batch_waiting.erase(std::remove(batch_waiting.begin(), batch_waiting.end(), request_id), batch_waiting.end());
                batch_finish_request_locked(*req, stop_reason::ERROR_ENCOUNTERED);
                continue;
            }
            if(batch_reserved_cells_locked() + needed > batch_kv_token_budget)
            {
                break; // FIFO-by-priority: wait for KV rather than let small requests starve this one
            }
        }
        int slot = batch_pick_slot_locked(*req, slot_occupied);
        if(slot < 0)
        {
            break; // all slots busy
        }
        batch_waiting.erase(std::remove(batch_waiting.begin(), batch_waiting.end(), request_id), batch_waiting.end());
        req->slot = slot;
        if(!req->paused_kv.empty()) {
            // Restore exactly the evaluated tokens; pending output and sampler RNG
            // stayed on the request, so resumption consumes no extra sample.
            llama_memory_seq_rm(llama_get_memory(batch_context()), slot, -1, -1);
            if((size_t) slot < batch_retained_for().size()) {
                batch_release_retained_pages_locked(batch_retained_for()[slot]);
                batch_retained_for()[slot] = BatchRetainedSlot();
            }
            const bool restored = batch_restore_paused_locked(*req, slot);
            batch_release_paused_bytes_locked(*req);
            if(!restored) {
                if(req->transfer_pending) ++batch_metrics.kv_transfer_failures;
                req->transfer_pending = false;
                batch_finish_request_locked(*req, stop_reason::ERROR_ENCOUNTERED);
                continue;
            }
            req->transfer_pending = false;
            if(!batch_assign_pages_locked(*req)) {
                ++batch_metrics.kv_page_stalls;
                batch_finish_request_locked(*req, stop_reason::ERROR_ENCOUNTERED);
                continue;
            }
            req->state = req->resume_state;
            req->preempted = false;
            req->last_served_round = batch_round_for();
            claimed = true;
            continue;
        }
        req->state = BatchState::PREFILL;
        req->last_served_round = batch_round_for(); // friend.cpp: starvation clock starts at claim
        batch_touched_since_legacy = true;
        req->start_time = std::chrono::steady_clock::now();
        batch_metrics.queue.observe(std::chrono::duration<double>(req->start_time - req->submitted_time).count());

        if (debugmode==1 && !is_quiet)
        {
            std::string outstr = "";
            printf("\n\n[Debug: Dump %zu Raw Input Tokens]\n",req->prompt_tokens.size());
            outstr += get_tok_vec_str(req->prompt_tokens);
            printf("%s\n", RemoveBell(outstr).c_str());
        }

        req->prompt_token_count = req->prompt_tokens.size();
        // upstream's builder primes the history samplers (rep-pen, DRY, reasoning budget)
        // with the prompt itself, and never the grammar or the tool-call window
        req->sampler = batch_build_sampler(*req);
        req->has_pending = false;
        req->i_batch = -1;
        req->i_batch_is_prefill = false;
        // friend.cpp: start from the longest reusable prefix (retained slot, another
        // sequence, or the prompt cache) instead of an empty sequence
        const int reuse = batch_seed_slot_locked(*req, slot);
        if(reuse < 0) {
            // The scheduler page table is an ownership guard. Do not let a
            // request execute after its logical blocks could not be admitted.
            ++batch_metrics.kv_page_stalls;
            llama_memory_seq_rm(llama_get_memory(batch_context()), slot, -1, -1);
            llama_sampler_free(req->sampler);
            req->sampler = nullptr;
            req->slot = -1;
            bool other_active = false;
            for(const auto & other : batch_requests)
            {
                if(batch_owns(other.get()) && other.get() != req && other->slot >= 0 && batch_is_live_state(other->state))
                {
                    other_active = true;
                    break;
                }
            }
            if(!other_active)
            {
                // No active requests can free pages; fail cleanly instead of spinning forever.
                batch_finish_request_locked(*req, stop_reason::ERROR_ENCOUNTERED);
                continue;
            }
            req->state = BatchState::WAITING;
            batch_mark_waiting_locked(*req);
            batch_waiting.push_back(req->id);
            break;
        }
        req->prompt_pos = reuse;
        req->n_past = reuse;
        req->reused_tokens = reuse;
        req->reused_prompt_token_count = reuse;
        batch_metrics.reused_tokens += reuse;
        req->checkpoints.clear();
        if(friend_cache_on && friend_cache_recurrent)
        {
            // recurrent state only resumes from exact snapshots: checkpoint at turn boundaries
            const std::vector<int> rest(req->prompt_tokens.begin() + reuse, req->prompt_tokens.end());
            req->checkpoints = friend_plan_checkpoints(rest, reuse);
        }
        req->process_start_time = std::chrono::steady_clock::now();
        req->generation_start_time = std::chrono::steady_clock::time_point();
        req->init_time = std::chrono::duration<float>(req->process_start_time - req->start_time).count();
        req->process_time = 0.0f;
        claimed = true;
    }
    return claimed;
}

// If all sequence slots are occupied, a higher-priority waiting request can make
// progress by moving one lower-priority sequence to the bounded host snapshot tier.
// This is deliberately conservative: equal-priority work keeps its slot, avoiding
// thrash under a uniform workload.
static bool batch_preempt_for_waiting_locked() {
    if (batch_waiting.empty() || batch_paused_bytes >= BATCH_PAUSED_LIMIT) return false;
    for (int slot = 1; slot <= continuous_batching_slots; ++slot) {
        bool occupied = false;
        for (const auto & ptr : batch_requests) {
            if (batch_owns(ptr.get()) && ptr->slot == slot && batch_is_live_state(ptr->state)) {
                occupied = true;
                break;
            }
        }
        if (!occupied) return false;
    }
    BatchGenerateRequest * incoming = nullptr;
    for (int id : batch_waiting) {
        BatchGenerateRequest * req = batch_find_request_locked(id);
        if (batch_owns(req) && req->state == BatchState::WAITING &&
            (!incoming || req->priority < incoming->priority)) incoming = req;
    }
    if (!incoming) return false;

    BatchGenerateRequest * victim = nullptr;
    for (auto & ptr : batch_requests) {
        if (!batch_owns(ptr.get()) || ptr->slot < 0 || ptr->state == BatchState::PAUSED ||
            ptr->state == BatchState::WAITING || ptr->abort_requested ||
            ptr->priority <= incoming->priority) continue;
        if (!victim || ptr->priority > victim->priority ||
            (ptr->priority == victim->priority && ptr->last_served_round > victim->last_served_round))
            victim = ptr.get();
    }
    if (!victim) return false;

    if (!batch_snapshot_paused_locked(*victim, victim->slot)) return false;
    batch_release_pages_locked(victim->physical_blocks);
    if ((size_t) victim->slot < batch_retained_for().size()) {
        batch_release_retained_pages_locked(batch_retained_for()[victim->slot]);
        batch_retained_for()[victim->slot] = BatchRetainedSlot();
    }
    victim->resume_state = victim->state;
    victim->state = BatchState::WAITING;
    victim->preempted = true;
    ++victim->preemption_count;
    victim->slot = -1;
    batch_mark_waiting_locked(*victim);
    batch_waiting.push_back(victim->id);
    ++batch_metrics.preemptions;
    return true;
}

// friend.cpp: which adapter profile the next decode serves. Stick with the current
// profile while it has work (switching costs a scheduler re-reserve), but switch to the
// most-starved other profile once it has waited FRIEND_BATCH_MAX_WAIT_ROUNDS decodes.

static std::string batch_pick_profile_locked()
{
    const BatchGenerateRequest * starving = nullptr;
    bool current_has_work = false;
    for(auto & req_ptr : batch_requests)
    {
        if(!batch_owns(req_ptr.get()) || req_ptr->slot < 0)
        {
            continue;
        }
        const BatchGenerateRequest & req = *req_ptr;
        const bool has_work = req.state == BatchState::PREFILL || (req.state == BatchState::GENERATING && req.has_pending);
        if(!has_work)
        {
            continue;
        }
        if(req.profile_key == batch_active_profile_for())
        {
            current_has_work = true;
        }
        else if(!starving || req.priority < starving->priority ||
                (req.priority == starving->priority && req.last_served_round < starving->last_served_round))
        {
            starving = &req;
        }
    }
    if(current_has_work && (!starving || batch_round_for() - starving->last_served_round < FRIEND_BATCH_MAX_WAIT_ROUNDS))
    {
        return batch_active_profile_for();
    }
    if(starving)
    {
        batch_active_profile_for() = starving->profile_key;
    }
    return batch_active_profile_for();
}

// Only the worker touches device state, after the previous verification round
// has completed and speculative suffixes have been trimmed.
static void batch_process_controls_locked() {
    for(auto & ptr : batch_requests) {
        if(!batch_owns(ptr.get()) || !batch_is_live_state(ptr->state)) continue;
        auto & req = *ptr;
        if(req.abort_requested) {
            batch_finish_request_locked(req, stop_reason::INVALID);
            continue;
        }
        if(!req.pause_requested || req.state == BatchState::PAUSED) continue;
        req.pause_requested = false;
        req.resume_state = req.state;
        if(req.slot >= 0) {
            if(!batch_snapshot_paused_locked(req, req.slot)) continue;
            batch_release_pages_locked(req.physical_blocks);
            if((size_t) req.slot < batch_retained_for().size()) {
                batch_release_retained_pages_locked(batch_retained_for()[req.slot]);
                batch_retained_for()[req.slot] = BatchRetainedSlot();
            }
            req.slot = -1;
        }
        req.state = BatchState::PAUSED;
    }
}

// friend.cpp: first sample for a prompt that ends in media (upstream's media path produced
// the logits, at output index -1). Mirrors the worker's per-token bookkeeping for the
// non-speculative case; the worker's main loop handles every other token.
static void batch_sample_after_media_locked(BatchGenerateRequest & req)
{
    const auto now = std::chrono::steady_clock::now();
    if(req.generation_start_time.time_since_epoch().count() == 0)
    {
        req.generation_start_time = now;
        req.process_time = std::chrono::duration<float>(now - req.process_start_time).count();
    }
    const llama_token sampled = llama_sampler_sample(req.sampler, batch_context(), -1);
    req.generated_token_ids.push_back(sampled);
    if(req.logprobs >= 0)
    {
        const auto item = batch_logprob_item(batch_context(), -1, sampled, req.logprobs, &req.logit_ids);
        if(!item.empty()) req.completion_logprob_items.push_back(item);
    }
    req.completion_token_count++;
    ++batch_metrics.generated_tokens;
    batch_metrics.first_token.observe(std::chrono::duration<double>(now - req.submitted_time).count());
    req.last_sample_time = now;
    const std::vector<llama_token> eog_tokens = GetEogIDs(file_format, n_vocab);
    if(std::find(eog_tokens.begin(), eog_tokens.end(), sampled) != eog_tokens.end() && !req.bypass_eos_token)
    {
        batch_finish_request_locked(req, stop_reason::EOS_TOKEN_HIT);
        return;
    }
    const std::string piece = FileFormatTokenizeID(sampled, file_format, req.render_special);
    req.generated_pieces.push_back(piece);
    req.output += piece;
    if(batch_output_hit_stop(req)) { batch_finish_request_locked(req, stop_reason::CUSTOM_STOPPER); return; }
    if(req.max_length > 0 && req.completion_token_count >= req.max_length) { batch_finish_request_locked(req, stop_reason::OUT_OF_TOKENS); return; }
    req.pending_token = sampled;
    req.has_pending = true;
    req.i_batch = -1;
}

// friend.cpp: log-softmax of one logits row, evaluated at `token`.
static float friend_token_logprob(const float * logits, int n_vocab, llama_token token)
{
    if(!logits || token < 0 || token >= n_vocab) return -INFINITY;
    float mx = logits[0];
    for(int i = 1; i < n_vocab; ++i) mx = std::max(mx, logits[i]);
    double z = 0.0;
    for(int i = 0; i < n_vocab; ++i) z += std::exp((double) logits[i] - mx);
    return (float) ((double) logits[token] - mx - std::log(z));
}

// friend.cpp: /api/extra/score -- log P(continuation | prompt) for several continuations of
// one prompt whose KV is already in `seq`, exactly positions [0, n_prompt).
//
// The first token of every continuation is scored from the prompt's own last logits
// (`first_logits`), so a one-token continuation costs nothing beyond the prompt. The rest of
// a longer one is decoded on top of the prompt. With scratch sequences, each continuation gets
// a sequence that *shares* the prompt's cells (llama_memory_seq_cp on a unified KV cache links
// cells, it copies nothing), so all of them decode together in one batch; without, they
// decode one after another into `seq` itself and are cut off again (recurrent models, which
// can't be cut, get their state restored from a snapshot instead). Either way the prompt's KV
// is left exactly as it was, and nothing a continuation evaluated survives the call.
//
// Steering follows the request: every continuation sequence is bound like `seq`, from
// `steer_from` on, so a continuation is scored under the same dose a generation would use.
static bool friend_score_eval(llama_context * ctx, llama_seq_id seq, int n_prompt,
                              const std::vector<llama_seq_id> & scratch,
                              const std::vector<std::vector<llama_token>> & conts,
                              const std::vector<float> & first_logits,
                              const friend_adapters::profile & prof, llama_pos steer_from,
                              std::vector<std::vector<float>> & out, std::string & err,
                              const std::function<void()> & on_kv_full = {})
{
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    llama_memory_t mem = llama_get_memory(ctx);
    const int cap = std::max(1, kcpp_data ? kcpp_data->n_batch : 512);
    out.assign(conts.size(), {});
    for(size_t j = 0; j < conts.size(); ++j)
    {
        if(conts[j].empty()) continue;
        out[j].push_back(friend_token_logprob(first_logits.data(), (int) first_logits.size(), conts[j][0]));
    }

    // jobs: continuations with tokens left to evaluate, each on its own sequence
    struct job { size_t j; llama_seq_id s; size_t next; };
    std::vector<size_t> todo;
    for(size_t j = 0; j < conts.size(); ++j) if(conts[j].size() >= 2) todo.push_back(j);
    if(todo.empty()) return true;

    const bool sequential = scratch.empty();
    const llama_model * mdl = llama_get_model(ctx);
    const bool recurrent = llama_model_is_recurrent(mdl) || llama_model_is_hybrid(mdl);
    std::vector<uint8_t> snapshot; // sequential + recurrent: the prompt state to come back to
    if(sequential && recurrent)
    {
        snapshot.resize(llama_state_seq_get_size(ctx, seq));
        if(snapshot.empty() || llama_state_seq_get_data(ctx, snapshot.data(), snapshot.size(), seq) != snapshot.size())
        {
            err = "could not snapshot the prompt state";
            return false;
        }
    }

    size_t wave_start = 0;
    while(wave_start < todo.size())
    {
        // one wave: as many continuations as there are sequences to put them on
        const size_t wave = sequential ? 1 : std::min(scratch.size(), todo.size() - wave_start);
        std::vector<job> jobs;
        for(size_t w = 0; w < wave; ++w)
        {
            job jb{todo[wave_start + w], sequential ? seq : scratch[w], 0};
            if(!sequential)
            {
                llama_memory_seq_rm(mem, jb.s, -1, -1);
                llama_memory_seq_cp(mem, seq, jb.s, 0, n_prompt);
                if(!friend_adapters::bind_seq(prof, ctx, jb.s, steer_from))
                {
                    llama_memory_seq_rm(mem, jb.s, -1, -1);
                    for(const auto & prev : jobs) llama_memory_seq_rm(mem, prev.s, -1, -1);
                    err = "could not bind steering";
                    return false;
                }
            }
            jobs.push_back(jb);
        }
        // decode the wave in rounds of at most n_batch tokens
        bool ok = true;
        while(ok)
        {
            common_batch batch(ctx);
            std::vector<std::pair<size_t, size_t>> rows; // (job, token index whose successor it predicts)
            for(size_t w = 0; w < jobs.size() && batch.size() < cap; ++w)
            {
                auto & jb = jobs[w];
                const auto & c = conts[jb.j];
                while(jb.next + 1 < c.size() && batch.size() < cap)
                {
                    rows.push_back({w, jb.next});
                    batch_add_token(batch, c[jb.next], n_prompt + (int) jb.next, jb.s, true, prof.head);
                    ++jb.next;
                }
            }
            if(batch.size() == 0) break;
            int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if(status == 1 && on_kv_full)
            {
                on_kv_full();
                status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            }
            if(status != 0)
            {
                err = "decode failed while scoring (KV cache full?)";
                ok = false;
                break;
            }
            for(size_t r = 0; r < rows.size(); ++r)
            {
                const auto & jb = jobs[rows[r].first];
                const llama_token next_tok = conts[jb.j][rows[r].second + 1];
                out[jb.j].push_back(friend_token_logprob(llama_get_logits_ith(ctx, (int32_t) r), vocab, next_tok));
            }
        }
        // put the KV back the way it was
        for(const auto & jb : jobs)
        {
            if(!sequential)
            {
                llama_memory_seq_rm(mem, jb.s, -1, -1);
            }
            else if(!llama_memory_seq_rm(mem, seq, n_prompt, -1))
            {
                llama_memory_seq_rm(mem, seq, -1, -1);
                if(snapshot.empty() || llama_state_seq_set_data(ctx, snapshot.data(), snapshot.size(), seq) != snapshot.size())
                {
                    err = "could not restore the prompt state after scoring";
                    return false;
                }
            }
        }
        if(!ok) return false;
        wave_start += wave;
    }
    return true;
}

static nlohmann::json friend_score_results_json(const std::vector<std::string> & texts,
                                                 const std::vector<std::vector<llama_token>> & conts,
                                                 const std::vector<std::vector<float>> & lps)
{
    nlohmann::json results = nlohmann::json::array();
    for(size_t j = 0; j < conts.size(); ++j)
    {
        double sum = 0.0;
        for(float v : lps[j]) sum += v;
        std::vector<std::string> pieces;
        for(llama_token t : conts[j]) pieces.push_back(FileFormatTokenizeID(t, file_format, true));
        results.push_back({{"continuation", j < texts.size() ? texts[j] : std::string()},
                           {"tokens", conts[j]}, {"pieces", pieces},
                           {"logprobs", lps[j]}, {"sum", sum}});
    }
    return results;
}

static void batch_worker_loop(BatchLane * lane)
{
    batch_lane = lane;
        const int batch_cap = std::max(1, std::min(kcpp_data ? kcpp_data->n_batch : 512,
            friend_schedule_tokens > 0 ? friend_schedule_tokens : (kcpp_data ? kcpp_data->n_batch : 512)));
    // upstream: common_batch carries M-RoPE positions per entry (batch_add_token)
    common_batch batch(batch_context());
    while(true)
    {
        std::vector<int> decode_ids;
        std::vector<int> scheduled_ids;
        friend_adapters::profile active_profile_copy;
        const friend_adapters::profile * active_profile = nullptr;
        {
            std::unique_lock<std::mutex> lock(batch_mutex);
            batch_cv.wait_for(lock, std::chrono::milliseconds(5), [](){
                if(batch_worker_stop) return true;
                if(batch_legacy_active) return false;
                for(const auto & req : batch_requests)
                    if(batch_owns(req.get()) && batch_is_live_state(req->state) && (req->state != BatchState::PAUSED || req->abort_requested)) return true;
                return false;
            });
            if(batch_worker_stop)
            {
                break;
            }
            if(batch_legacy_active)
            {
                continue;
            }
            batch_process_controls_locked();
            batch_preempt_for_waiting_locked();
            batch_claim_waiting_locked();

            // upstream media jobs. Both run outside batch_mutex (mtmd is slow) and then
            // `continue`: leaving this scope with the lock re-held releases it as usual.
            // Only this lane's worker touches its requests, so the pointers stay valid.
            BatchGenerateRequest * prepare_req = nullptr;
            BatchGenerateRequest * media_req = nullptr;
            for(auto & r : batch_requests)
                if(batch_owns(r.get()) && r->state == BatchState::PREPARING && r->slot >= 0) { prepare_req = r.get(); break; }
            if(!prepare_req)
                for(auto & r : batch_requests)
                    if(batch_owns(r.get()) && r->state == BatchState::PREFILL && r->slot >= 0 && r->has_media() &&
                       r->prompt_pos < (int) r->prompt_tokens.size() &&
                       batch_media_index_from_token(*r, r->prompt_tokens[r->prompt_pos]) >= 0) { media_req = r.get(); break; }
            if(prepare_req)
            {
                const int id = prepare_req->id;
                bool prepared = false;
                if(!prepare_req->abort_requested)
                {
                    lock.unlock();
                    prepared = batch_prepare_media_request(*prepare_req);
                    lock.lock();
                }
                BatchGenerateRequest * r = batch_find_request_locked(id);
                if(r && r->state == BatchState::PREPARING)
                {
                    if(r->abort_requested) batch_finish_request_locked(*r, stop_reason::INVALID);
                    else if(!prepared) batch_finish_request_locked(*r, stop_reason::ERROR_ENCOUNTERED);
                    else r->state = BatchState::READY; // admitted by the next claim pass
                }
                batch_cv.notify_all();
                continue;
            }
            // friend.cpp: a score request's prompt is in; evaluate its continuations
            BatchGenerateRequest * score_req = nullptr;
            for(auto & r : batch_requests)
                if(batch_owns(r.get()) && r->score_pending && r->slot >= 0 && r->state == BatchState::GENERATING) { score_req = r.get(); break; }
            if(score_req)
            {
                const int id = score_req->id;
                score_req->score_pending = false;
                if(score_req->abort_requested) { batch_finish_request_locked(*score_req, stop_reason::INVALID); continue; }
                // the round that finished the prompt may have run another LoRA set since;
                // the next round's apply() puts its own back (apply tracks this per context)
                bool ok = friend_adapters::apply(score_req->profile, {batch_context()});
                std::vector<llama_seq_id> scratch;
                for(int k = 0; k < FRIEND_SCORE_SEQS; ++k) scratch.push_back(continuous_batching_slots + 1 + k);
                const auto conts = score_req->score_conts;
                const auto first = std::move(score_req->score_first_logits);
                const auto prof = score_req->profile;
                const llama_pos from = score_req->scope.steer_from;
                const int slot = score_req->slot;
                const int n_prompt = (int) score_req->kv_tokens.size();
                std::vector<std::vector<float>> lps;
                std::string err = ok ? "" : "could not apply the adapter profile";
                const auto t0 = std::chrono::steady_clock::now();
                lock.unlock();
                if(ok) ok = friend_score_eval(batch_context(), slot, n_prompt, scratch, conts, first, prof, from, lps, err, [&]() {
                    std::lock_guard<std::mutex> relock(batch_mutex);
                    batch_release_retained_locked(false);
                });
                lock.lock();
                BatchGenerateRequest * r = batch_find_request_locked(id);
                if(!r || !batch_is_live_state(r->state)) continue;
                nlohmann::json j;
                if(ok)
                {
                    std::vector<std::string> texts;
                    j["results"] = friend_score_results_json(texts, conts, lps);
                    j["continuation_seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                }
                else
                {
                    j["error"] = err;
                }
                r->score_json = j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                batch_finish_request_locked(*r, ok ? stop_reason::OUT_OF_TOKENS : stop_reason::ERROR_ENCOUNTERED);
                batch_cv.notify_all();
                continue;
            }
            if(media_req)
            {
                const int id = media_req->id;
                if(media_req->abort_requested) { batch_finish_request_locked(*media_req, stop_reason::INVALID); continue; }
                // the media decode runs under this request's adapter profile like any prefill
                if(!friend_adapters::apply(media_req->profile, {batch_context()}) ||
                   !friend_adapters::bind_seq(media_req->profile, batch_context(), media_req->slot, media_req->scope.steer_from))
                {
                    batch_finish_request_locked(*media_req, stop_reason::ERROR_ENCOUNTERED);
                    continue;
                }
                const int pos_before = media_req->prompt_pos;
                bool final_logits = false;
                lock.unlock();
                const bool processed = batch_process_media(*media_req, final_logits);
                lock.lock();
                BatchGenerateRequest * r = batch_find_request_locked(id);
                if(!r || r->state != BatchState::PREFILL) continue;
                // keep kv_tokens in step with KV positions (placeholders == evaluated positions,
                // checked by batch_process_media); has_media() keeps them out of every reuse path
                for(int i = pos_before; i < r->prompt_pos; ++i) r->kv_tokens.push_back(r->prompt_tokens[i]);
                if(r->abort_requested) batch_finish_request_locked(*r, stop_reason::INVALID);
                else if(!processed) batch_finish_request_locked(*r, stop_reason::ERROR_ENCOUNTERED);
                else if(r->prompt_pos == (int) r->prompt_tokens.size())
                {
                    r->state = BatchState::GENERATING;
                    if(!final_logits) batch_finish_request_locked(*r, stop_reason::ERROR_ENCOUNTERED);
                    else batch_sample_after_media_locked(*r);
                }
                continue;
            }
            batch.clear();
            const std::string active_key = batch_pick_profile_locked();
            // vLLM-style scheduling: admit every ready decode first, then spend the
            // remaining batch capacity on prompt work. This keeps inter-token latency
            // stable when a long prompt arrives while several chats are generating.
            const int prefill_budget = friend_prefill_tokens > 0 ?
                std::min(friend_prefill_tokens, batch_cap) : batch_cap;
            int prefill_tokens = 0;
            auto select_profile = [&](BatchGenerateRequest & req) -> bool {
                if(req.profile_key != active_key) return false;
                if(active_profile == nullptr) {
                    active_profile_copy = req.profile;
                    active_profile = &active_profile_copy;
                }
                req.last_served_round = batch_round_for();
                return true;
            };

            // Reset every request before capacity checks: an unscheduled request must
            // never retain a logits index from a previous decode.
            for(auto & req : batch_requests) {
                if(!batch_owns(req.get())) continue;
                req->i_batch = -1;
                req->i_batch_is_prefill = false;
                req->ngram_proposals.clear();
                req->ngram_rows.clear();
                req->prefill_logprob_rows.clear();
                req->prefill_logprob_targets.clear();
                if(batch_is_live_state(req->state) && req->abort_requested)
                    batch_finish_request_locked(*req, stop_reason::INVALID);
            }
            // Oldest-served requests go first within each phase, including when the
            // batch is smaller than the number of ready sequences.
            std::vector<BatchGenerateRequest *> ready;
            for(auto & req : batch_requests)
                if(batch_owns(req.get()) && req->slot >= 0 && batch_is_live_state(req->state) && req->profile_key == active_key)
                    ready.push_back(req.get());
            std::stable_sort(ready.begin(), ready.end(), [](const auto * a, const auto * b) {
                if (a->priority != b->priority) return a->priority < b->priority;
                return a->last_served_round < b->last_served_round;
            });
            // Decode pass. A request contributes at most one token here.
            for(auto * req_ptr : ready)
            {
                if(!req_ptr || !batch_is_live_state(req_ptr->state) || req_ptr->slot < 0 || batch.size() >= batch_cap)
                    continue;
                BatchGenerateRequest & req = *req_ptr;
                req.i_batch = -1;
                req.i_batch_is_prefill = false;
                if(req.abort_requested) { batch_finish_request_locked(req, stop_reason::INVALID); continue; }
                if(req.state != BatchState::GENERATING || !req.has_pending || !select_profile(req)) continue;
                scheduled_ids.push_back(req.id);
                if((friend_ngram_draft > 0 || friend_suffix_draft > 0) && !friend_batch_recurrent()) {
                    const int context_limit = req.max_context_length > 0 ? std::min(req.max_context_length, kcpp_data->n_ctx) : kcpp_data->n_ctx;
                    const int configured_global = friend_suffix_draft > 0 ? friend_suffix_draft : friend_ngram_draft;
                    const int configured = req.draft_max >= 0 ? std::min(configured_global, req.draft_max) : configured_global;
                    const int remaining = req.max_length > 0 ? req.max_length - req.completion_token_count - 1 : configured;
                    const int cap = std::max(0, std::min({configured, remaining, context_limit - req.n_past - 1}));
                    if(cap > 0) {
                        req.ngram_proposals = friend_suffix_draft > 0
                            ? friend_spec::suffix_draft(req.kv_tokens, req.pending_token, cap)
                            : common_ngram_simple_draft({4, (uint16_t) cap}, req.kv_tokens, req.pending_token);
                    }
                }
                req.i_batch = batch.size();
                batch_add_token(batch, req.pending_token, req.n_past, req.slot, true, req.profile.head);
                req.kv_tokens.push_back(req.pending_token);
                req.n_past++;
                req.has_pending = false;
                req.ngram_base_past = req.n_past;
                req.ngram_rows.push_back(req.i_batch);
            }

            // All ordinary decodes have capacity before any speculative work. Cap
            // verification at the remaining batch space, with every row requesting
            // logits for target-only sampling. Recurrent state needs checkpointed
            // rollback and is deliberately excluded here.
            for(auto * req : ready) {
                if(req->ngram_rows.empty()) continue;
                const size_t count = std::min(req->ngram_proposals.size(), (size_t)(batch_cap - batch.size()));
                req->ngram_proposals.resize(count);
                for(llama_token token : req->ngram_proposals) {
                    req->ngram_rows.push_back(batch.size());
                    batch_add_token(batch, token, req->n_past++, req->slot, true, req->profile.head);
                    req->kv_tokens.push_back(token);
                }
                batch_metrics.draft_proposed += count;
            }

            // Prefill pass. Chunk each prompt to the configured budget and never let
            // it consume capacity needed by decodes already admitted above.
            for(auto * req_ptr : ready)
            {
                if(!req_ptr || !batch_is_live_state(req_ptr->state) || req_ptr->slot < 0 || batch.size() >= batch_cap || prefill_tokens >= prefill_budget)
                    continue;
                BatchGenerateRequest & req = *req_ptr;
                if(req.state != BatchState::PREFILL || !select_profile(req)) continue;
                scheduled_ids.push_back(req.id);
                    // friend.cpp: never pack past the next planned checkpoint in one round
                    while(!req.checkpoints.empty() && req.checkpoints.front() <= req.prompt_pos)
                    {
                        req.checkpoints.erase(req.checkpoints.begin());
                    }
                    const int stop_at = req.checkpoints.empty() ? (int) req.prompt_tokens.size() : req.checkpoints.front();
                    while(req.prompt_pos < stop_at && batch.size() < batch_cap && prefill_tokens < prefill_budget)
                    {
                        if(req.has_media() && batch_media_index_from_token(req, req.prompt_tokens[req.prompt_pos]) >= 0)
                        {
                            break; // upstream: media chunks are evaluated by the media job below
                        }
                        bool is_last = req.prompt_pos == (int) req.prompt_tokens.size() - 1;
                        if(is_last)
                        {
                            req.i_batch = batch.size();
                            req.i_batch_is_prefill = true;
                        }
                        const int prompt_row = batch.size();
                        batch_add_token(batch, req.prompt_tokens[req.prompt_pos], req.n_past, req.slot, is_last || req.prompt_logprobs >= 0, req.profile.head);
                        if(req.prompt_logprobs >= 0 && req.prompt_pos + 1 < (int) req.prompt_tokens.size())
                        {
                            req.prefill_logprob_rows.push_back(prompt_row);
                            req.prefill_logprob_targets.push_back(req.prompt_tokens[req.prompt_pos + 1]);
                        }
                        req.kv_tokens.push_back(req.prompt_tokens[req.prompt_pos]);
                        req.prompt_pos++;
                        prefill_tokens++;
                        req.n_past++;
                    }
                    if(req.prompt_pos == stop_at && stop_at < (int) req.prompt_tokens.size())
                    {
                        req.checkpoint_after_decode = true; // snapshot once this round's decode lands
                        req.checkpoints.erase(req.checkpoints.begin());
                    }
                    if(req.prompt_pos == (int) req.prompt_tokens.size())
                    {
                        req.state = BatchState::GENERATING;
                        req.capture_after_decode = friend_cache_on &&
                            (size_t) (req.prompt_tokens.size() - req.reused_tokens) >= friend_cache_capture_tokens;
                    }
            }
            if(batch.size() == 0)
            {
                continue;
            }
            for(auto & req_ptr : batch_requests)
            {
                if(batch_owns(req_ptr.get()) && req_ptr->i_batch >= 0)
                {
                    decode_ids.push_back(req_ptr->id);
                }
            }
            batch_round_for()++;
            ++batch_schedule_epoch;
            ++batch_metrics.rounds;
            batch_metrics.batch_tokens += batch.size();
            batch_metrics.prompt_tokens += prefill_tokens;
        }

        // friend.cpp: switch adapters only when the profile actually changes; the legacy
        // path may have applied something else meanwhile, which apply() detects per context
        const auto decode_start_time = std::chrono::steady_clock::now();
        int decode_status = 0;
        {
            std::lock_guard<std::mutex> lock(batch_mutex);
            if(active_profile && !friend_adapters::apply(*active_profile, {batch_context()})) decode_status = -1;
            // steering rides per sequence: each scheduled request binds its own dose (a
            // no-op when unchanged), so different doses share this decode
            for(int request_id : scheduled_ids)
            {
                BatchGenerateRequest * req = batch_find_request_locked(request_id);
                if(decode_status == 0 && req && req->slot >= 0 &&
                   !friend_adapters::bind_seq(req->profile, batch_context(), req->slot, req->scope.steer_from))
                    decode_status = -1;
            }

        }
        if(decode_status == 0)
        {
            decode_status = llama_process(batch_context(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if(decode_status == 1)
            {
                // friend.cpp: no free KV cells -- retained slots are the first thing to give up
                std::lock_guard<std::mutex> relock(batch_mutex);
                batch_release_retained_locked(false);
            }
            if(decode_status == 1)
            {
                decode_status = llama_process(batch_context(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
            }
        }
        auto decode_finish_time = std::chrono::steady_clock::now();

        std::lock_guard<std::mutex> lock(batch_mutex);

        batch_metrics.decode.observe(std::chrono::duration<double>(decode_finish_time - decode_start_time).count());
        if(decode_status != 0)
        {
            for(int request_id : scheduled_ids)
            {
                BatchGenerateRequest * req = batch_find_request_locked(request_id);
                if(req && batch_is_live_state(req->state))
                {
                    batch_finish_request_locked(*req, stop_reason::ERROR_ENCOUNTERED);
                }
            }
            continue;
        }

        for(auto & req_ptr : batch_requests)
        {
            if(batch_owns(req_ptr.get()) && req_ptr->checkpoint_after_decode && req_ptr->slot >= 0)
            {
                req_ptr->checkpoint_after_decode = false;
                if(req_ptr->kv_tokens.size() <= req_ptr->scope.limit)
                    friend_cache_capture_seq(batch_context(), req_ptr->slot, req_ptr->kv_tokens, req_ptr->scope.key, "turn");
            }
        }
        const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(batch_context()));
        const std::vector<llama_token> eog_tokens = GetEogIDs(file_format,n_vocab);
        if(active_profile)
        {
            for(auto & req_ptr : batch_requests)
            {
                if(!batch_owns(req_ptr.get()) || req_ptr->prompt_logprobs < 0 || req_ptr->prefill_logprob_rows.empty()) continue;
                auto & req = *req_ptr;
                const size_t count = std::min(req.prefill_logprob_rows.size(), req.prefill_logprob_targets.size());
                for(size_t i = 0; i < count; ++i)
                {
                    const auto item = batch_logprob_item(batch_context(), req.prefill_logprob_rows[i], req.prefill_logprob_targets[i], req.prompt_logprobs);
                    if(!item.empty()) req.prompt_logprob_items.push_back(item);
                }
            }
        }
        for(int request_id : decode_ids)
        {
            BatchGenerateRequest * req = batch_find_request_locked(request_id);
            if(!req || req->state != BatchState::GENERATING || req->i_batch < 0)
            {
                continue;
            }
            if(req->capture_after_decode)
            {
                req->capture_after_decode = false;
                if(req->kv_tokens.size() <= req->scope.limit)
                    friend_cache_capture_seq(batch_context(), req->slot, req->kv_tokens, req->scope.key, "batch-prefill");
                else
                    req->capture_at_finish = true; // steered tail: snapshot the prefix once it's cut
            }
            if(req->i_batch_is_prefill && req->generation_start_time.time_since_epoch().count() == 0)
            {
                req->generation_start_time = decode_finish_time;
                req->process_time = std::chrono::duration<float>(decode_finish_time - req->process_start_time).count();
            }
            if(req->score)
            {
                // friend.cpp: keep the logits after the last prompt token; the worker scores
                // the continuations at the top of its next iteration
                const float * lg = llama_get_logits_ith(batch_context(), req->i_batch);
                req->score_first_logits.assign(lg, lg + llama_vocab_n_tokens(vocab));
                req->score_pending = true;
                req->i_batch = -1;
                continue;
            }
            if(req->ngram_rows.empty()) req->ngram_rows.push_back(req->i_batch);
            int accepted = 0;
            auto trim_draft = [&]() {
                if(req->ngram_proposals.empty()) return;
                const int keep = req->ngram_base_past + accepted;
                llama_memory_seq_rm(llama_get_memory(batch_context()), req->slot, keep, -1);
                req->n_past = keep;
                req->kv_tokens.resize(keep);
            };
            for(size_t row = 0; row < req->ngram_rows.size(); ++row) {
            llama_token sampled = llama_sampler_sample(req->sampler, batch_context(), req->ngram_rows[row]);
            req->generated_token_ids.push_back(sampled);
            if(req->logprobs >= 0)
            {
                const auto item = batch_logprob_item(batch_context(), req->ngram_rows[row], sampled, req->logprobs, &req->logit_ids);
                if(!item.empty()) req->completion_logprob_items.push_back(item);
            }
            req->completion_token_count++;
            ++batch_metrics.generated_tokens;
            const auto sample_time = std::chrono::steady_clock::now();
            if(req->last_sample_time.time_since_epoch().count() == 0)
                batch_metrics.first_token.observe(std::chrono::duration<double>(sample_time - req->submitted_time).count());
            else
                batch_metrics.inter_token.observe(std::chrono::duration<double>(sample_time - req->last_sample_time).count());
            req->last_sample_time = sample_time;
            bool is_eog = std::find(eog_tokens.begin(), eog_tokens.end(), sampled) != eog_tokens.end();
            if(is_eog && !req->bypass_eos_token)
            {
                trim_draft();
                batch_finish_request_locked(*req, stop_reason::EOS_TOKEN_HIT);
                break;
            }
            std::string piece = FileFormatTokenizeID(sampled, file_format, req->render_special);
            req->generated_pieces.push_back(piece);
            req->output += piece;
            if(batch_output_hit_stop(*req))
            {
                trim_draft();
                batch_finish_request_locked(*req, stop_reason::CUSTOM_STOPPER);
                break;
            }
            if(req->max_length > 0 && req->completion_token_count >= req->max_length)
            {
                trim_draft();
                batch_finish_request_locked(*req, stop_reason::OUT_OF_TOKENS);
                break;
            }
            req->pending_token = sampled;
            req->has_pending = true;
            if(row < req->ngram_proposals.size() && sampled == req->ngram_proposals[row]) {
                ++accepted;
                ++batch_metrics.draft_accepted;
                req->has_pending = false;
                continue;
            }
            break;
            }
            if(req->slot < 0 || !batch_is_live_state(req->state))
            {
                req->i_batch = -1;
                continue;
            }
            trim_draft();
            req->kv_blocks.rebuild(req->kv_tokens);
            if(!batch_assign_pages_locked(*req)) {
                batch_release_retained_locked(false);
                if(!batch_assign_pages_locked(*req)) {
                    ++batch_metrics.kv_page_stalls;
                    batch_finish_request_locked(*req, stop_reason::ERROR_ENCOUNTERED);
                    continue;
                }
            }
            req->i_batch = -1;

            // Disaggregated mode evaluates the prompt on lane 0, samples the
            // first token there, then hands the prompt KV plus pending token to
            // a decode lane. The handoff is a real state snapshot; no prompt
            // text is replayed on the decode side.
            // Do not migrate a sequence while an operator control is already
            // pending. Resolving pause/abort on the current lane first avoids
            // a race where a request is snapshotted and then stranded between
            // the source and decode queues.
            if(req->disaggregated_prefill && !req->pause_requested && !req->abort_requested &&
               req->i_batch_is_prefill && req->state == BatchState::GENERATING) {
                const int decode_lane = batch_choose_decode_lane_locked();
                if(decode_lane < 0 || !batch_snapshot_paused_locked(*req, req->slot, false)) {
                    ++batch_metrics.kv_transfer_failures;
                    batch_finish_request_locked(*req, stop_reason::ERROR_ENCOUNTERED);
                    continue;
                }
                batch_metrics.kv_transfer_bytes += req->paused_kv.size();
                ++batch_metrics.kv_transfer_count;
                req->transfer_pending = true;
                batch_release_pages_locked(req->physical_blocks);
                req->resume_state = BatchState::GENERATING;
                req->state = BatchState::WAITING;
                req->slot = -1;
                req->lane = decode_lane;
                req->disaggregated_prefill = false;
                req->preempted = false;
                batch_mark_waiting_locked(*req);
                batch_waiting.push_back(req->id);
                batch_cv.notify_all();
            }

        }
    }
}

static void batch_start_worker_locked()
{
    if(batch_worker_started) return;
    batch_worker_stop = false;
    for(auto & lane : batch_lanes) std::thread(batch_worker_loop, lane.get()).detach();
    batch_worker_started = true;
}

bool gpttype_batch_generate_enabled()
{
    return continuous_batching_slots > 1 && file_format == FileFormat::GGUF_GENERIC && llama_ctx_v4 && kcpp_data && !draft_ctx && !guidance_ctx;
}

int gpttype_batch_generate_submit(const generation_inputs inputs)
{
    if(!batch_inputs_eligible(inputs))
    {
        return -1;
    }
    friend_adapters::profile profile;
    std::string profile_err;
    if(!friend_adapters::parse_profile(inputs.adapter_profile, profile, profile_err))
    {
        return -1; // the legacy path reports the error properly
    }
    std::lock_guard<std::mutex> lock(batch_mutex);
    if(batch_legacy_active || batch_legacy_waiting > 0)
    {
        return -1;
    }
    if(friend_max_queued_requests > 0) {
        size_t live = 0;
        for(const auto & pending : batch_requests)
            if(pending && batch_is_live_state(pending->state)) ++live;
        if(live >= (size_t) friend_max_queued_requests) {
            ++batch_metrics.rejected;
            return -2; // overload: the API layer must not silently fall back to legacy generation
        }
    }
    // steering is per sequence (bind_seq): only the LoRA set and head split decodes
    const std::string requested_profile_key = profile.lora_key + "|" + profile.head_key;
    if(friend_max_lora_profiles > 0) {
        std::unordered_set<std::string> live_profiles;
        for(const auto & pending : batch_requests) {
            if(pending && batch_is_live_state(pending->state))
                live_profiles.insert(pending->profile_key);
        }
        if(!live_profiles.count(requested_profile_key) &&
           live_profiles.size() >= (size_t) friend_max_lora_profiles) {
            ++batch_metrics.rejected;
            ++batch_metrics.lora_profile_rejections;
            return -2; // retryable: wait for a resident profile to drain
        }
    }
    auto req = std::make_unique<BatchGenerateRequest>();
    req->id = batch_next_request_id++;
    req->priority = inputs.priority;
    req->disaggregated_prefill = inputs.disaggregated_prefill && friend_disaggregated_prefill;
    req->logprobs = std::clamp(inputs.logprobs, -1, 20);
    req->prompt_logprobs = std::clamp(inputs.prompt_logprobs, -1, 20);
    if(inputs.logit_ids && inputs.logit_ids[0])
    {
        // Python already validated the list; out-of-vocab ids are dropped again when the
        // item is built, so a stray value can never index past the logits row.
        std::stringstream ss(inputs.logit_ids);
        std::string tok;
        while(std::getline(ss, tok, ',') && req->logit_ids.size() < 64)
            if(!tok.empty()) req->logit_ids.push_back((llama_token) std::strtol(tok.c_str(), nullptr, 10));
        if(!req->logit_ids.empty() && req->logprobs < 0) req->logprobs = 0;
    }
    ++batch_metrics.submitted;
    req->prompt = inputs.prompt ? inputs.prompt : "";
    req->prompt_added_memory = inputs.memory ? inputs.memory : "";
    // upstream: images/audio ride along in batched requests (prepared by the worker)
    for(int i = 0; i < inputs.images_len; ++i)
    {
        if(inputs.images && inputs.images[i] && inputs.images[i][0] != '\0')
        {
            media_object object;
            object.b64data = inputs.images[i];
            object.is_audio = false;
            req->media.objects.push_back(std::move(object));
            req->media.image_count++;
        }
    }
    for(int i = 0; i < inputs.audio_len; ++i)
    {
        if(inputs.audio && inputs.audio[i] && inputs.audio[i][0] != '\0')
        {
            media_object object;
            object.b64data = inputs.audio[i];
            object.is_audio = true;
            req->media.objects.push_back(std::move(object));
            req->media.audio_count++;
        }
    }
    req->max_context_length = inputs.max_context_length;
    req->max_length = inputs.max_length;
    req->draft_max = std::clamp(inputs.friend_draft_max, -1, 32);
    req->seed = inputs.seed;
    req->temperature = inputs.temperature;
    req->top_k = inputs.top_k;
    req->top_p = inputs.top_p;
    req->min_p = inputs.min_p;
    req->typical_p = inputs.typical_p;
    req->rep_pen = inputs.rep_pen;
    req->rep_pen_slope = inputs.rep_pen_slope;
    req->rep_pen_range = inputs.rep_pen_range;
    req->presence_penalty = inputs.presence_penalty;
    req->allow_eos_token = inputs.allow_eos_token;
    req->bypass_eos_token = inputs.bypass_eos_token;
    req->render_special = inputs.render_special;
    req->blue_noise = inputs.blue_noise;
    req->profile = profile;
    req->scope.key = profile.kv_key; // refined by scope_for once the prompt is tokenized
    req->lane = req->disaggregated_prefill ? 0 : batch_choose_lane_locked(profile);
    req->profile_key = requested_profile_key;
    req->grammar = inputs.grammar ? inputs.grammar : "";
    if(!req->grammar.empty())
    {
        // reject unparseable grammars here so the legacy path reports them properly
        llama_sampler * g = llama_sampler_init_grammar(llama_model_get_vocab(llama_get_model(llama_ctx_v4)), req->grammar.c_str(), "root");
        if(!g)
        {
            return -1;
        }
        llama_sampler_free(g);
    }
    // upstream: the full kobold sampler set, in the request's sampler order
    req->top_a = std::isfinite(inputs.top_a) ? std::clamp(inputs.top_a, 0.0f, 1.0f) : 0.0f;
    req->tfs = std::isfinite(inputs.tfs) ? std::clamp(inputs.tfs, 0.0f, 1.0f) : 1.0f;
    req->nsigma = inputs.nsigma;
    req->mirostat = inputs.mirostat;
    req->mirostat_tau = inputs.mirostat_tau;
    req->mirostat_eta = inputs.mirostat_eta;
    req->xtc_threshold = inputs.xtc_threshold;
    req->xtc_probability = inputs.xtc_probability;
    req->dynatemp_range = std::isfinite(inputs.temperature) && inputs.temperature > 0.0f && std::isfinite(inputs.dynatemp_range) ? std::max(inputs.dynatemp_range, 0.0f) : 0.0f;
    req->dynatemp_exponent = std::isfinite(inputs.dynatemp_exponent) ? std::max(inputs.dynatemp_exponent, 0.0f) : 1.0f;
    req->smoothing_factor = std::isfinite(inputs.smoothing_factor) ? std::clamp(inputs.smoothing_factor, 0.0f, batch_smoothing_factor_max) : 0.0f;
    req->smoothing_curve = std::isfinite(inputs.smoothing_curve) ? std::clamp(inputs.smoothing_curve, batch_smoothing_curve_min, batch_smoothing_curve_max) : 1.0f;
    req->adaptive_target = inputs.adaptive_target;
    req->adaptive_decay = inputs.adaptive_decay;
    req->dry_multiplier = std::isfinite(inputs.dry_multiplier) ? std::max(inputs.dry_multiplier, 0.0f) : 0.0f;
    req->dry_base = std::isfinite(inputs.dry_base) && inputs.dry_base > 0.0f ? std::max(inputs.dry_base, 1.0f) : 0.0f;
    req->dry_allowed_length = inputs.dry_allowed_length;
    req->dry_penalty_last_n = inputs.dry_penalty_last_n;
    if(inputs.sampler_len > 0)
    {
        req->sampler_order.reserve(inputs.sampler_len);
        for(int i = 0; i < inputs.sampler_len; ++i)
        {
            req->sampler_order.push_back(inputs.sampler_order[i]);
        }
    }
    else
    {
        req->sampler_order = {
            KCPP_SAMPLER_REP_PEN,
            KCPP_SAMPLER_TOP_K,
            KCPP_SAMPLER_TOP_A,
            KCPP_SAMPLER_TFS,
            KCPP_SAMPLER_TYP,
            KCPP_SAMPLER_TOP_P,
            KCPP_SAMPLER_TEMP,
        };
    }
    req->reasoning_budget = inputs.reasoning_budget;
    req->tool_call_fix = inputs.tool_call_fix;
    for(int i = 0; i < inputs.dry_sequence_breakers_len; ++i)
    {
        if(inputs.dry_sequence_breakers[i])
        {
            req->dry_sequence_breakers.emplace_back(inputs.dry_sequence_breakers[i]);
        }
    }
    req->rng_type = inputs.rng_type;
    req->logit_biases = {};
    for(int i = 0; i < inputs.logit_biases_len; ++i)
    {
        int32_t t_id = inputs.logit_biases[i].token_id;
        float bias = inputs.logit_biases[i].bias;
        if(t_id >= 0 && t_id < n_vocab && bias!=0)
        {
           req->logit_biases.push_back({t_id, bias});
        }
    }
    if(!req->allow_eos_token && !req->bypass_eos_token) //eos token bans
    {
        const std::vector<llama_token> eog_tokens = GetEogIDs(file_format,n_vocab);
        for(int x = 0; x < eog_tokens.size(); ++x)
        {
            req->logit_biases.push_back({eog_tokens[x], -999.0f});
        }
    }
    for(int i = 0; i < inputs.stop_sequence_len; ++i)
    {
        if(inputs.stop_sequence[i])
        {
            req->stop_sequences.emplace_back(inputs.stop_sequence[i]);
        }
    }
    batch_start_worker_locked();
    int request_id = req->id;
    batch_mark_waiting_locked(*req);
    batch_requests.emplace_back(std::move(req));
    batch_waiting.push_back(request_id);
    batch_start_worker_locked();
    batch_cv.notify_all();
    return request_id;
}

bool gpttype_batch_generate_has_finished(int request_id)
{
    std::lock_guard<std::mutex> lock(batch_mutex);
    BatchGenerateRequest * req = batch_find_request_locked(request_id);
    return !req || !batch_is_live_state(req->state);
}

int gpttype_batch_generate_stream_count(int request_id)
{
    std::lock_guard<std::mutex> lock(batch_mutex);
    BatchGenerateRequest * req = batch_find_request_locked(request_id);
    return req ? req->generated_pieces.size() : 0;
}

const char * gpttype_batch_generate_new_token(int request_id, int idx)
{
    static thread_local std::string reader_copy;
    std::lock_guard<std::mutex> lock(batch_mutex);
    BatchGenerateRequest * req = batch_find_request_locked(request_id);
    if(!req || idx < 0 || idx >= (int) req->generated_pieces.size())
    {
        return nullptr;
    }
    reader_copy = req->generated_pieces[idx];
    return reader_copy.c_str();
}

const char * gpttype_batch_generate_pending_output(int request_id)
{
    static thread_local std::string reader_copy;
    std::lock_guard<std::mutex> lock(batch_mutex);
    BatchGenerateRequest * req = batch_find_request_locked(request_id);
    if(!req)
    {
        return batch_empty_string.c_str();
    }
    reader_copy = req->output;
    return reader_copy.c_str();
}

// A nonblocking, bounded slice for streaming. The caller owns its cursor and
// copies the JSON before the next call on the same thread.
const char * gpttype_batch_generate_logprobs(int request_id, int begin, int end)
{
    static thread_local std::string buffer;
    std::lock_guard<std::mutex> lock(batch_mutex);
    auto * req = batch_find_request_locked(request_id);
    nlohmann::json items = nlohmann::json::array();
    if(req) {
        const int size = (int) req->completion_logprob_items.size();
        begin = std::clamp(begin, 0, size);
        end = std::clamp(end, begin, size);
        for(int i = begin; i < end; ++i) items.push_back(req->completion_logprob_items[i]);
    }
    buffer = items.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    return buffer.c_str();
}

generation_outputs gpttype_batch_generate_result(int request_id)
{
    static thread_local std::string reader_copy;
    static thread_local std::string logprob_copy;
    static thread_local std::string timing_copy;
    std::unique_lock<std::mutex> lock(batch_mutex);
    batch_cv.wait(lock, [request_id](){
        BatchGenerateRequest * req = batch_find_request_locked(request_id);
        return !req || !batch_is_live_state(req->state);
    });
    BatchGenerateRequest * req = batch_find_request_locked(request_id);
    if(!req)
    {
        generation_outputs output;
        output.status = 0;
        output.stopreason = stop_reason::ERROR_ENCOUNTERED;
        output.prompt_tokens = 0;
        output.completion_tokens = 0;
        output.text = batch_empty_string.c_str();
        output.logprobs_json = nullptr;
        output.timing_json = nullptr;
        return output;
    }
    reader_copy = req->output;
    generation_outputs output = req->result;
    output.text = reader_copy.c_str();
    logprob_copy = req->logprobs_json;
    output.logprobs_json = logprob_copy.empty() ? nullptr : logprob_copy.c_str();
    timing_copy = req->timing_json;
    output.timing_json = timing_copy.empty() ? nullptr : timing_copy.c_str();
    return output;
}

bool gpttype_batch_generate_abort(int request_id)
{
    std::lock_guard<std::mutex> lock(batch_mutex);
    BatchGenerateRequest * req = batch_find_request_locked(request_id);
    if(!req || !batch_is_live_state(req->state))
    {
        return false;
    }
    if(!req->abort_requested) req->cancel_requested_time = std::chrono::steady_clock::now();
    req->abort_requested = true;
    batch_cv.notify_all();
    return true;
}

void gpttype_batch_generate_release(int request_id)
{
    std::lock_guard<std::mutex> lock(batch_mutex);
    batch_requests.erase(std::remove_if(batch_requests.begin(), batch_requests.end(), [request_id](const std::unique_ptr<BatchGenerateRequest> & req){
        if(req && req->id == request_id && !batch_is_live_state(req->state))
        {
            if(!req->physical_blocks.empty() && req->lane >= 0 && req->lane < (int) batch_lanes.size() && batch_lanes[req->lane])
            {
                auto & allocator = batch_lanes[req->lane]->pages;
                for(auto id : req->physical_blocks) allocator.release(id);
                req->physical_blocks.clear();
            }
            return true;
        }
        return false;
    }), batch_requests.end());
    batch_cv.notify_all();
}

std::string gpttype_get_chat_template()
{
    if(kcpp_data==nullptr)
    {
        printf("\nWarning: KCPP text generation not initialized!\n");
        return "";
    }
    if(overridden_jinja_template!="")
    {
        return overridden_jinja_template;
    }
    if(file_format!=FileFormat::GGUF_GENERIC || !llama_ctx_v4)
    {
        return "";
    }
    // copied from examples/server/utils.hpp::llama_get_chat_template
    std::string template_key = "tokenizer.chat_template";
    // call with NULL buffer to get the total size of the string
    int32_t res = llama_model_meta_val_str(llama_get_model(llama_ctx_v4), template_key.c_str(), NULL, 0);
    if (res < 0) {
        return "";
    }

    std::vector<char> model_template(res + 1, 0);
    llama_model_meta_val_str(llama_get_model(llama_ctx_v4), template_key.c_str(), model_template.data(), model_template.size());
    return std::string(model_template.data(), model_template.size() - 1);
}

std::string gpttype_parse_chat_tool_calls(const std::string & generated_text,
                                          const std::string & tools_json,
                                          const std::string & chat_template,
                                          const std::string & chat_template_kwargs_json,
                                          const std::string & tool_choice,
                                          bool parallel_tool_calls,
                                          bool is_partial)
{
    try
    {
        if(generated_text.empty() || tools_json.empty())
        {
            return "";
        }

        common_json tools = common_json::parse(tools_json);
        if(!tools.is_array() || tools.empty())
        {
            return "";
        }

        std::string tmpl_src = chat_template.empty() ? gpttype_get_chat_template() : chat_template;
        if(tmpl_src.empty())
        {
            return "";
        }

        auto tmpls = common_chat_templates_init(nullptr, tmpl_src);

        common_chat_msg msg;
        msg.role = "user";
        msg.content = "tool parser warmup";

        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.messages = { msg };
        inputs.tools = common_chat_tools_parse_oaicompat(tools);
        inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(tool_choice.empty() ? "auto" : tool_choice);
        inputs.parallel_tool_calls = parallel_tool_calls;
        inputs.add_generation_prompt = true;
        // Consume reasoning (including a <think> in the generation prompt) before tools.
        inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;

        if(!chat_template_kwargs_json.empty())
        {
            common_json kwargs = common_json::parse(chat_template_kwargs_json);
            if(kwargs.is_object())
            {
                if(kwargs.contains("enable_thinking") && kwargs["enable_thinking"].is_boolean())
                {
                    inputs.enable_thinking = kwargs["enable_thinking"].get<bool>();
                }
                for(const auto & item : kwargs.items())
                {
                    inputs.chat_template_kwargs[item.key()] = item.value().dump();
                }
            }
        }

        common_chat_params chat_params = common_chat_templates_apply(tmpls.get(), inputs);
        if(chat_params.parser.empty())
        {
            return "";
        }

        common_chat_parser_params parser_params(chat_params);
        parser_params.parser = std::move(chat_params.parser);

        ggml_log_callback currlogger = nullptr;
        void * curruserdat = nullptr;
        int oldverbosity = common_log_get_verbosity_thold();
        llama_log_get(&currlogger, &curruserdat);
        llama_log_set(log_callback_off, nullptr);
        common_log_set_verbosity_thold(GGML_LOG_LEVEL_NONE);

        common_chat_msg parsed;
        try
        {
            parsed = common_chat_parse(common_chat_input(generated_text), is_partial, parser_params);
        }
        catch(...)
        {
            llama_log_set(currlogger, curruserdat);
            common_log_set_verbosity_thold(oldverbosity);
            throw;
        }

        llama_log_set(currlogger, curruserdat);
        common_log_set_verbosity_thold(oldverbosity);
        if(parsed.tool_calls.empty())
        {
            return "";
        }

        common_json tool_calls = parsed.to_json_oaicompat().value("tool_calls", common_json::array());
        return tool_calls.dump();
    }
    catch(const std::exception & e)
    {
        if(debugmode == 1 && !is_quiet)
        {
            printf("\nNative tool parser failed: %s\n", e.what());
        }
    }
    catch(...)
    {
        if(debugmode == 1 && !is_quiet)
        {
            printf("\nNative tool parser failed with unknown error.\n");
        }
    }
    return "";
}

std::vector<int> gpttype_get_token_arr(const std::string & input, bool addbos)
{
    std::vector<int> toks;
    if(kcpp_data==nullptr)
    {
        printf("\nWarning: KCPP text generation not initialized!\n");
        return toks;
    }
    if(debugmode==1 && !is_quiet)
    {
        printf("\nFileFormat: %d, Tokenizing: %s",file_format ,input.c_str());
    }
    TokenizeString(input, toks, file_format,addbos);
    int tokcount = toks.size();
    if(debugmode==1 && !is_quiet)
    {
        printf("\nTokens Counted: %d\n",tokcount);
    }
    return toks;
}

std::string gpttype_detokenize(const std::vector<int> & inputids, bool render_special)
{
    if(kcpp_data==nullptr)
    {
        printf("\nWarning: KCPP text generation not initialized!\n");
        return "";
    }

    std::string output = "";
    for (auto eid : inputids)
    {
        if(eid<0 || eid>=n_vocab)
        {
            continue;
        }
        std::string tokenizedstr = FileFormatTokenizeID(eid, file_format, render_special);
        output += tokenizedstr;
    }
    return output;
}

// friend.cpp: check a request's adapter profile spec (see friend/adapters.hpp) against the
// loaded model before the request is queued, so the HTTP layer can answer 400 with the
// actual reason instead of a generic generation failure. Returns "" when the spec is valid.
// Does not apply anything: parse_profile only reads the (load-time) registry.
std::string gpttype_friend_validate_profile(const char * spec)
{
    const std::string s = spec ? spec : "";
    if (!friend_adapters::reg().model) {
        return s.empty() ? "" : "LoRA/steering/neuron/head selection needs a GGUF text model";
    }
    friend_adapters::profile profile;
    std::string err;
    if (!friend_adapters::parse_profile(s.c_str(), profile, err)) {
        return err.empty() ? std::string("invalid adapter profile") : err;
    }
    return "";
}

const std::string & gpttype_get_pending_output()
{
    // Keep the returned storage alive until this thread's next call.
    static thread_local std::string concat_output_reader_copy_poll;
    if(kcpp_data==nullptr)
    {
        printf("\nWarning: KCPP text generation not initialized!\n");
        return concat_output_reader_copy_poll;
    }
    std::lock_guard<std::mutex> lock(concat_output_mtx);
    concat_output_reader_copy_poll = concat_output;
    return concat_output_reader_copy_poll;
}

int gpttype_get_stream_count()
{
    std::lock_guard<std::mutex> lock(concat_output_mtx);
    return static_cast<int>(generated_tokens.size());
}

const char * gpttype_new_token(int idx)
{
    static thread_local std::string generated_token_reader_copy;
    std::lock_guard<std::mutex> lock(concat_output_mtx);
    if (idx < 0 || idx >= (int) generated_tokens.size())
    {
        return nullptr;
    }
    generated_token_reader_copy = generated_tokens[idx];
    return generated_token_reader_copy.c_str();
}

const std::vector<TopPicksData> gpttype_get_top_picks_data()
{
    std::lock_guard<std::mutex> lock(top_picks_history_mtx);
    return top_picks_history;
}

bool VecContainsIntVal(const std::vector<int> & vec, const int val)
{
    for (const auto &matched : vec)
    {
        if (val == matched)
        {
            return true;
        }
    }
    return false;
}

int GetThreadsToUse(bool blasmode)
{
    if (blasmode)
    {
        if(kcpp_backend_check(KCPP_BACKENDS_USE_CUDA "|vulkan"))
            return kcpp_data->n_blasthreads;
        else
            return std::min(kcpp_data->n_blasthreads, 4);
    }
    return kcpp_data->n_threads;
}

static mtmd_bitmap * kcpp_mtmd_bitmap_init_image_from_buf(const unsigned char * buf, size_t len, int maxdims)
{
    int nx = 0;
    int ny = 0;
    int nc = 0;
    uint8_t * data = stbi_load_from_memory(buf, (int)len, &nx, &ny, &nc, 3);
    if(data == nullptr)
    {
        data = kcpp_decode_webp_from_memory(buf, len, &nx, &ny, &nc, 3);
    }
    if(data == nullptr)
    {
        printf("\nError: MTMD image failed to decode bytes.");
        return nullptr;
    }

    if(maxdims > 0 && (nx > maxdims || ny > maxdims))
    {
        const float aspect_ratio = static_cast<float>(nx) / ny;
        int new_width = nx;
        int new_height = ny;
        if(aspect_ratio > 1.0f)
        {
            new_width = maxdims;
            new_height = std::max(1, static_cast<int>(maxdims / aspect_ratio));
        }
        else
        {
            new_height = maxdims;
            new_width = std::max(1, static_cast<int>(maxdims * aspect_ratio));
        }

        printf("\nImage requires resizing: original size %d x %d scaling to max %d px", nx, ny, maxdims);
        uint8_t * resized_image = (uint8_t *)malloc((size_t)new_width * new_height * 3);
        if(resized_image != nullptr && stbir_resize_uint8(data, nx, ny, 0, resized_image, new_width, new_height, 0, 3))
        {
            stbi_image_free(data);
            data = resized_image;
            nx = new_width;
            ny = new_height;
            printf("\nResized to clamped to %d x %d", nx, ny);
        }
        else
        {
            printf("\nWarning: MTMD image resize failed, using original image.");
            free(resized_image);
        }
    }

    const float maxaspect = 4.0f;
    const float aspect_ratio = static_cast<float>(nx) / ny;
    int out_width = nx;
    int out_height = ny;
    bool need_letterbox = false;
    if(aspect_ratio > maxaspect)
    {
        out_height = std::max(1, static_cast<int>(nx / maxaspect));
        need_letterbox = true;
    }
    else if(aspect_ratio < 1.0f / maxaspect)
    {
        out_width = std::max(1, static_cast<int>(ny / maxaspect));
        need_letterbox = true;
    }

    mtmd_bitmap * bitmap = nullptr;
    if(need_letterbox)
    {
        printf("\nImage requires letterboxing: %d x %d changed to %d x %d", nx, ny, out_width, out_height);
        std::vector<uint8_t> letterboxed((size_t)out_width * out_height * 3, 0);
        int offset_x = (out_width - nx) / 2;
        int offset_y = (out_height - ny) / 2;
        for(int y = 0; y < ny; ++y)
        {
            memcpy(
                letterboxed.data() + ((y + offset_y) * out_width + offset_x) * 3,
                data + y * nx * 3,
                (size_t)nx * 3);
        }
        bitmap = mtmd_bitmap_init(out_width, out_height, letterboxed.data());
    }
    else
    {
        bitmap = mtmd_bitmap_init(nx, ny, data);
    }

    stbi_image_free(data);
    return bitmap;
}

static bool PrepareMediaEmbdsForObjects(
    std::vector<media_object> & objects,
    std::vector<int> & token_counts,
    std::vector<int> & placeholder_tokens,
    const int nctx,
    const std::vector<int> & media_intro,
    const std::vector<int> & media_outro,
    const int media_identifier)
{
    // friend.cpp: the encoder cache and mtmd itself are shared by the legacy path and every
    // batch lane's worker, so preparation is serialized
    std::lock_guard<std::mutex> cache_lock(multimodal_cache_mutex);
    if (!mtmd_ctx)
    {
        return false;
    }
    int introsize = media_intro.size();
    int outrosize = media_outro.size();
    token_counts.clear();
    placeholder_tokens.clear();
    bool success = true;

        for(int i=0;i<objects.size();++i)
        {
            std::string media_obj = objects[i].b64data;
            // friend.cpp: multimodal encoder cache -- identical bytes reuse the encoded chunks
            const std::string cache_key = multimodal_cache_key(media_obj, objects[i].is_audio);
            if(auto * cached = find_multimodal_cache(cache_key)) {
                if(copy_media_chunks(cached->chunks, objects[i].mediachunks)) {
                    objects[i].chunk_start_seq = cached->chunk_start_seq;
                    objects[i].chunk_end_seq = cached->chunk_end_seq;
                    token_counts.push_back(cached->token_count);
                    int cached_tokens = cached->token_count;
                    if(i == 0) cached_tokens += introsize + outrosize;
                    const int media_token = media_identifier - (i * 2);
                    for(int n=0; n<cached_tokens; ++n) placeholder_tokens.push_back(media_token);
                    if(debugmode==1 && !is_quiet) printf("\nMTMD media %d encoder cache hit", i);
                    continue;
                }
            }
            const std::vector<uint8_t> media_data_buffer = kcpp_base64_decode(media_obj);
            mtmd::bitmap bitmap(objects[i].is_audio
                ? mtmd_helper_bitmap_init_from_buf(mtmd_ctx, media_data_buffer.data(), media_data_buffer.size(), false, mtmd_helper_init_opt_default()).bitmap
                : kcpp_mtmd_bitmap_init_image_from_buf(media_data_buffer.data(), media_data_buffer.size(), vision_max_res));
            if(!bitmap.ptr)
            {
                token_counts.push_back(0);
                success = false;
                printf("\nError: MTMD media %d failed to load!",i);
                continue;
            }
            const auto * marker = mtmd_default_marker();
            mtmd_input_text inp_txt = {
                marker,
                strlen(marker),
                /* add_special */ false,
                /* parse_special */ true,
            };
            mtmd::input_chunks chunks(mtmd_input_chunks_init());
            std::vector<const mtmd_bitmap *> bitmaps = { bitmap.ptr.get() };
            int32_t tokenized = mtmd_tokenize(mtmd_ctx, chunks.ptr.get(), &inp_txt, bitmaps.data(), bitmaps.size());
            if(tokenized != 0)
            {
                token_counts.push_back(0);
                success = false;
                printf("\nError: MTMD media %d failed to tokenize! (status %d)",i, tokenized);
                continue;
            }

            int mediatokensneeded = 0;
            bool seen_media_embedding = false;
            bool used_fallback_boundary_tokens = false;
            std::vector<int> fallback_start_seq;
            std::vector<int> fallback_end_seq;
            for(size_t j=0;j<chunks.size();++j)
            {
                const mtmd_input_chunk * mtmdchunk = chunks[j];
                if(mtmd_text_chunk_has_invalid_tokens(mtmdchunk))
                {
                    std::vector<int> fallback_tokens;
                    TokenizeString(seen_media_embedding ? "</media>" : "<media>", fallback_tokens, file_format, false);
                    if(fallback_tokens.size() > 0)
                    {
                        if(seen_media_embedding)
                        {
                            fallback_end_seq.insert(fallback_end_seq.end(), fallback_tokens.begin(), fallback_tokens.end());
                        }
                        else
                        {
                            fallback_start_seq.insert(fallback_start_seq.end(), fallback_tokens.begin(), fallback_tokens.end());
                        }
                    }
                    used_fallback_boundary_tokens = true;
                    continue;
                }
                media_chunk chunk;
                chunk.is_audio = objects[i].is_audio;
                chunk.mtmd_chunk = mtmd_input_chunk_copy(mtmdchunk);
                chunk.clp_image_tokens = mtmd_input_chunk_get_n_pos(mtmdchunk);
                if(!chunk.mtmd_chunk || chunk.clp_image_tokens <= 0)
                {
                    if(chunk.mtmd_chunk)
                    {
                        mtmd_input_chunk_free(static_cast<mtmd_input_chunk *>(chunk.mtmd_chunk));
                    }
                    success = false;
                    continue;
                }
                // friend.cpp: encode now and keep the embeddings, so the cache can replay them
                if(mtmd_input_chunk_get_type(mtmdchunk) != MTMD_INPUT_CHUNK_TYPE_TEXT &&
                   mtmd_encode_chunk(mtmd_ctx, static_cast<const mtmd_input_chunk *>(chunk.mtmd_chunk)) == 0) {
                    const size_t n_embd = (size_t) llama_model_n_embd_inp(llama_get_model(llama_ctx_v4));
                    const size_t n_values = n_embd * (size_t) mtmd_input_chunk_get_n_tokens(mtmdchunk);
                    const float * encoded = mtmd_get_output_embd(mtmd_ctx);
                    if(encoded && n_values > 0)
                        chunk.encoded_embd = std::make_shared<const std::vector<float>>(encoded, encoded + n_values);
                }
                mediatokensneeded += chunk.clp_image_tokens;
                objects[i].mediachunks.push_back(chunk);
                if(mtmd_input_chunk_get_type(mtmdchunk) != MTMD_INPUT_CHUNK_TYPE_TEXT)
                {
                    seen_media_embedding = true;
                }
            }
            if(fallback_start_seq.size() > 0)
            {
                objects[i].chunk_start_seq.insert(objects[i].chunk_start_seq.end(), fallback_start_seq.begin(), fallback_start_seq.end());
            }
            if(fallback_end_seq.size() > 0)
            {
                objects[i].chunk_end_seq.insert(objects[i].chunk_end_seq.begin(), fallback_end_seq.begin(), fallback_end_seq.end());
            }
            if(used_fallback_boundary_tokens)
            {
                printf("\nWarning: MTMD media %d produced invalid model-specific boundary tokens. Falling back to generic <media> and </media> marker text.", i);
            }
            const int boundarytokensneeded = objects[i].chunk_start_seq.size() + objects[i].chunk_end_seq.size();
            mediatokensneeded += boundarytokensneeded;
            if(debugmode==1 && !is_quiet)
            {
                printf("\nMTMD Media %i used Tokens: %d",i,mediatokensneeded);
            }
            if(mediatokensneeded>0 && mediatokensneeded < nctx)
            {
                token_counts.push_back(mediatokensneeded);
                store_multimodal_cache(cache_key, objects[i], mediatokensneeded);
                int tokcnt = mediatokensneeded;
                if(i==0)
                {
                    tokcnt += introsize + outrosize;
                }
                const int media_token = media_identifier - (i * 2);
                for(int n=0;n<tokcnt;++n)
                {
                    placeholder_tokens.push_back(media_token);
                }
            }
            else
            {
                token_counts.push_back(0);
                success = false;
                printf("\nWarning: Media excluded - Context size too low or not enough mtmd tokens! (needed %d)\nMedia will be IGNORED! You probably want to relaunch with a larger context size!\n",mediatokensneeded);
            }
        }
    return success;
}

//this function prepares the mtmd chunks for media. it's only needed when media changes
static void PrepareMediaEmbds(const int nctx, const std::vector<int> & media_intro, const std::vector<int> & media_outro)
{
    if(!PrepareMediaEmbdsForObjects(media_objects, media_object_token_counts, last_media_mem, nctx,
                                    media_intro, media_outro, current_media_identifier))
    {
        media_composite_image_signature = ""; //force invalidate
    }
}

static const int smartcache_snapshot_min_spacing = 150;

static bool smartcache_slot_in_range(int slot)
{
    return slot >= 0 && slot < savestate_limit && (size_t)slot < savestates.size();
}

static bool smartcache_slot_usable(int slot)
{
    if(!smartcache_slot_in_range(slot))
    {
        return false;
    }
    const auto & state = savestates[slot];
    return state.current_savestate_size > 0
        && state.current_savestate_size <= state.current_savestate_buffer.size()
        && (!draft_ctx || (state.current_draft_savestate_size > 0
            && state.current_draft_savestate_size <= state.current_draft_savestate_buffer.size()));
}

static bool smartcache_prefix_compatible(const std::vector<gpt_vocab::id> & a, const std::vector<gpt_vocab::id> & b)
{
    const size_t min_size = std::min(a.size(), b.size());
    for(size_t i=0;i<min_size;++i)
    {
        if(a[i]!=b[i])
        {
            return false;
        }
    }
    return true;
}

static int get_nearby_compatible_smartcache_slot()
{
    int best_slot = -1;
    size_t best_size = (size_t)-1;
    const size_t currctxsize = current_context_tokens.size();
    for(int i=0;i<savestate_limit;++i)
    {
        if(!smartcache_slot_usable(i))
        {
            continue;
        }
        const auto & slot_tokens = savestates[i].savestate_context_tokens;
        if(slot_tokens.empty() || savestates[i].media_signature!=media_composite_image_signature || savestates[i].kv_key!=friend_active_scope.key)
        {
            continue;
        }
        const size_t slot_size = slot_tokens.size();
        const size_t distance = slot_size > currctxsize ? slot_size - currctxsize : currctxsize - slot_size;
        if(distance > smartcache_snapshot_min_spacing)
        {
            continue;
        }
        if(!smartcache_prefix_compatible(slot_tokens,current_context_tokens))
        {
            continue;
        }
        if(slot_size < best_size)
        {
            best_size = slot_size;
            best_slot = i;
        }
    }
    return best_slot;
}

static bool friend_cache_capture(const char * label, bool pinned);

int smartcache_quick_snapshot(int specific_slot = -1)
{
    if(friend_cache_on)
    {
        // friend.cpp: recurrent checkpoints go to the prompt cache (exact snapshots, spaced by the store)
        friend_cache_capture("checkpoint", false);
        return -1;
    }
    if(specific_slot != -1 && !smartcache_slot_in_range(specific_slot))
    {
        return -1;
    }
    int identical_slot = get_identical_existing_slot();
    if(identical_slot==-1)
    {
        if(specific_slot==-1)
        {
            int nearby_slot = get_nearby_compatible_smartcache_slot();
            if(nearby_slot!=-1)
            {
                if(savestates[nearby_slot].savestate_context_tokens.size() <= current_context_tokens.size())
                {
                    touch_slot(nearby_slot);
                    return nearby_slot;
                }
                // Moving a nearby checkpoint earlier on the same prefix preserves its reuse value,
                // including for a lifeboat, and avoids evicting an unrelated checkpoint.
                return gpttype_save_state_kv(nearby_slot) > 0 ? nearby_slot : -1;
            }
        }
        if(specific_slot!=-1)
        {
            return gpttype_save_state_kv(specific_slot) > 0 ? specific_slot : -1;
        }
        else
        {
            int oldest_slot = get_oldest_slot(-1);
            return oldest_slot >= 0 && gpttype_save_state_kv(oldest_slot) > 0 ? oldest_slot : -1;
        }
    }
    else
    {
        touch_slot(identical_slot);
        return identical_slot;
    }
}

static bool smartcache_switch_slot(int slot)
{
    if(!smartcache_slot_usable(slot))
    {
        return false;
    }
    if(current_context_tokens.size() > 32)
    {
        const int identical_slot = get_identical_existing_slot();
        if(identical_slot >= 0)
        {
            touch_slot(identical_slot);
        }
        else
        {
            const int oldest_slot = get_oldest_slot(slot);
            if(oldest_slot >= 0)
            {
                // Saving the outgoing context is optional; failure must not prevent loading the match.
                gpttype_save_state_kv(oldest_slot);
            }
        }
    }
    return gpttype_load_state_kv(slot);
}

// --- friend.cpp: prompt cache glue ---------------------------------------------------

// Media placeholders are negative ids that don't identify *which* media; entries holding
// them are keyed on a hash of the actual media payload.
static std::string friend_media_hash()
{
    return media_composite_image_signature.empty() ? "" : friend_cache::hash_hex(media_composite_image_signature);
}

// Snapshot seq 0 (main context, plus the draft context if one exists) into the prompt
// cache. Stores exactly the tokens present in the KV -- current_context_tokens can run
// ahead of it (tokens are staged before they're decoded, and the last sampled token is
// never decoded).
static bool friend_cache_capture(const char * label, bool pinned = false)
{
    if(!friend_cache_on || !llama_ctx_v4)
    {
        return false;
    }
    const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(llama_ctx_v4), 0);
    if(pmax < 0)
    {
        return false;
    }
    const size_t n_kv = std::min((size_t) pmax + 1, current_context_tokens.size());
    if(n_kv < friend_cache::global().min_tokens())
    {
        return false;
    }
    if((size_t) pmax + 1 > friend_ctx_kv_limit)
    {
        return false; // friend.cpp: the KV reaches into a steer_from request's steered tail
    }
    const auto t_capture = std::chrono::steady_clock::now(); // friend.cpp: capture latency (blocks generation)
    auto e = std::make_shared<friend_cache::entry>();
    e->tokens.assign(current_context_tokens.begin(), current_context_tokens.begin() + n_kv);
    e->kv_key = friend_ctx_kv_key;
    e->media_hash = std::any_of(e->tokens.begin(), e->tokens.end(), [](int32_t t){ return t < 0; }) ? friend_media_hash() : "";
    // already stored (e.g. by the idle-time capture)? then skip the expensive device copy
    if(!pinned && friend_cache::global().covers(e->tokens, e->kv_key, e->media_hash, friend_cache_recurrent))
    {
        return false;
    }
    e->exact_only = friend_cache_recurrent;
    e->pinned = pinned;
    e->label = label ? label : "";

    // friend.cpp: captured uncompressed; the store's worker compresses it in the background
    const size_t sz = llama_state_seq_get_size(llama_ctx_v4, 0);
    friend_cache::bytes state(sz);
    const size_t got = llama_state_seq_get_data(llama_ctx_v4, state.data(), sz, 0);
    if(got == 0)
    {
        return false;
    }
    state.resize(got);
    e->state.raw = friend_cache::share(std::move(state));
    if(draft_ctx)
    {
        if(draft_is_dspark_standalone && draft_spec)
        {
            // standalone dspark keeps not-yet-drafted target features outside its KV;
            // commit them so the drafter snapshot covers the same prefix as the target's
            common_speculative_friend_flush(draft_spec, 0);
        }
        const size_t dsz = llama_state_seq_get_size(draft_ctx, 0);
        friend_cache::bytes draft(dsz);
        const size_t dgot = llama_state_seq_get_data(draft_ctx, draft.data(), dsz, 0);
        draft.resize(dgot);
        e->draft.raw = friend_cache::share(std::move(draft));
    }
    // next-token logits are only meaningful if the last decode ended exactly at pmax,
    // which holds whenever the snapshot covers everything that is in the KV
    if(n_kv == (size_t) pmax + 1 && n_kv != friend_stale_logits_at)
    {
        const float * lg = draft_is_mtp ? llama_get_logits_ith(llama_ctx_v4, -1) : llama_get_logits(llama_ctx_v4);
        if(lg)
        {
            e->logits.assign(lg, lg + n_vocab);
            e->logits_head_key = friend_logits_head_key;
        }
    }
    const size_t mb = (e->state.raw->size() + (e->draft.raw ? e->draft.raw->size() : 0)) >> 20;
    const bool stored = friend_cache::global().insert(e);
    if(stored && !is_quiet)
    {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_capture).count();
        printf("\n[Prompt cache: stored %zu tokens (%zu MiB, %s%s, %.0f ms)]\n", n_kv, mb, e->label.c_str(), pinned ? ", pinned" : "", ms);
    }
    return stored;
}

// Snapshot an arbitrary sequence (batch slots). No logits/draft: batching has neither.
static bool friend_cache_capture_seq(llama_context * ctx, llama_seq_id seq, const std::vector<llama_token> & tokens, const std::string & kv_key, const char * label)
{
    if(!friend_cache_on || !ctx || tokens.size() < friend_cache::global().min_tokens())
    {
        return false;
    }
    const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(ctx), seq);
    if(pmax < 0 || (size_t) pmax + 1 != tokens.size())
    {
        return false; // KV and token record disagree: don't store something we can't vouch for
    }
    auto e = std::make_shared<friend_cache::entry>();
    e->tokens.assign(tokens.begin(), tokens.end());
    e->kv_key = kv_key;
    e->exact_only = friend_cache_recurrent;
    e->label = label;
    const size_t sz = llama_state_seq_get_size(ctx, seq);
    friend_cache::bytes state(sz);
    const size_t got = llama_state_seq_get_data(ctx, state.data(), sz, seq);
    if(got == 0)
    {
        return false;
    }
    state.resize(got);
    e->state.raw = friend_cache::share(std::move(state));
    const bool stored = friend_cache::global().insert(e);
    if(stored && !is_quiet)
    {
        printf("\n[Prompt cache: stored %zu tokens from batch slot %d (%s)]\n", tokens.size(), (int) seq, label);
    }
    return stored;
}

// Load a cache entry into seq 0. On failure seq 0 is left empty and the entry is dropped.
static bool friend_cache_restore(const friend_cache::entry_ptr & e)
{
    auto & store = friend_cache::global();
    if(draft_ctx && e->draft.size == 0)
    {
        return false; // the draft model would be left without the prefix
    }
    friend_cache::payload bytes; // friend.cpp: decompressed (or shared raw) state
    if(!store.load(e, bytes))
    {
        store.forget(e);
        return false;
    }
    llama_memory_seq_rm(llama_get_memory(llama_ctx_v4), 0, -1, -1);
    if(llama_state_seq_set_data(llama_ctx_v4, bytes.state->data(), bytes.state->size(), 0) == 0)
    {
        llama_memory_seq_rm(llama_get_memory(llama_ctx_v4), 0, -1, -1);
        current_context_tokens.clear();
        store.forget(e); // incompatible with the current context layout
        return false;
    }
    if(draft_ctx)
    {
        llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, -1, -1);
        if(llama_state_seq_set_data(draft_ctx, bytes.draft->data(), bytes.draft->size(), 0) == 0)
        {
            llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, -1, -1);
            llama_memory_seq_rm(llama_get_memory(llama_ctx_v4), 0, -1, -1);
            current_context_tokens.clear();
            store.forget(e);
            return false;
        }
        if(draft_is_dspark_standalone && draft_spec)
        {
            // re-derive dspark's covered prefix from the restored drafter KV; any
            // shortfall is re-primed by the prompt-reuse sync before the prefill
            common_speculative_friend_resync(draft_spec, 0);
        }
    }
    current_context_tokens.assign(e->tokens.begin(), e->tokens.end());
    friend_ctx_kv_key = e->kv_key;
    loaded_latest_logits = e->logits;
    loaded_latest_logits_head_key = e->logits_head_key;
    if(loaded_latest_logits_head_key != friend_active_profile.head_key)
    {
        loaded_latest_logits.clear(); // produced by a different LM head
    }
    return true;
}

// Checkpoint positions for a recurrent model's prefill. A position p means "snapshot when
// the KV holds exactly tokens [0, p)". We pick turn boundaries -- right before a control
// token that follows a newline or another control token (<|im_start|>, <start_of_turn>,
// <|start_header_id|> ...) -- because that is where later prompts diverge: the end of the
// system prompt / persona card, and the start of the final turn(s). Plus kobold's classic
// "32 tokens before the end" point, which guards against token-boundary mutations.
static std::vector<int> friend_plan_checkpoints(const std::vector<int> & embd_inp, int n_past_start)
{
    std::vector<int> cps;
    const int n = (int) embd_inp.size();
    if(n < 2)
    {
        return cps;
    }
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(llama_ctx_v4));
    const int min_tokens = (int) friend_cache::global().min_tokens();
    auto is_control = [&](int t) {
        return t >= 0 && (llama_vocab_get_attr(vocab, t) & LLAMA_TOKEN_ATTR_CONTROL);
    };
    std::vector<int> boundaries;
    for(int i = 1; i < n - 1; ++i)
    {
        if(!is_control(embd_inp[i]))
        {
            continue;
        }
        const int prev = embd_inp[i-1];
        bool after_break = is_control(prev);
        if(!after_break && prev >= 0)
        {
            const std::string piece = FileFormatTokenizeID(prev, file_format, true);
            after_break = !piece.empty() && piece.back() == '\n';
        }
        const int abs_pos = n_past_start + i;
        if(after_break && abs_pos >= min_tokens)
        {
            boundaries.push_back(abs_pos);
        }
    }
    // turn boundaries take priority: the first (end of system prompt / persona card) and the
    // last two (start of the final turns). Near-duplicates are dropped.
    std::vector<int> picks;
    if(!boundaries.empty())
    {
        picks.push_back(boundaries.front());
        for(size_t k = boundaries.size() >= 2 ? boundaries.size() - 2 : 0; k < boundaries.size(); ++k)
        {
            picks.push_back(boundaries[k]);
        }
    }
    std::sort(picks.begin(), picks.end());
    for(int p : picks)
    {
        if(p > n_past_start && p < n_past_start + n && (cps.empty() || p - cps.back() >= 16))
        {
            cps.push_back(p);
        }
    }
    // kobold's classic "32 before the end" checkpoint, only if no boundary already covers the tail
    const int tail = n_past_start + n - 32;
    if(n > 64 && tail > n_past_start && std::all_of(cps.begin(), cps.end(), [&](int p){ return std::abs(p - tail) >= 64; }))
    {
        cps.push_back(tail);
        std::sort(cps.begin(), cps.end());
    }
    if(getenv("FRIEND_DEBUG_CKPT"))
    {
        printf("\n[ckpt plan] n=%d start=%d boundaries=%zu -> checkpoints:", n, n_past_start, boundaries.size());
        for(int c : cps) printf(" %d", c);
        printf("\n");
    }
    return cps;
}

// Before fast-forward: pick the best starting point for this prompt (the live context or
// a cache entry), and stash the live context first if we're about to throw a lot of it away.
static void friend_cache_select(const std::vector<int> & embd_inp, bool is_recurrent, bool live_can_shift)
{
    auto & store = friend_cache::global();
    const bool live_ok = friend_ctx_kv_key == friend_active_scope.key;
    size_t live = 0;
    if(live_ok)
    {
        live = is_recurrent ? (friend_cache::is_prefix(current_context_tokens, embd_inp) ? current_context_tokens.size() : 0)
                            : friend_cache::lcp(current_context_tokens, embd_inp);
    }
    const size_t live_size = current_context_tokens.size();
    const size_t lost = live_size - std::min(live, live_size);
    // a context shift (attention models) keeps the live context cheaply; don't fight it
    const bool keep_live = live_ok && live_can_shift;
    const bool stash = !keep_live && live_size >= store.min_tokens() &&
                       (!live_ok || lost >= std::max<size_t>(256, live_size / 4));

    friend_cache::match m;
    if(!keep_live)
    {
        m = store.find(embd_inp, friend_active_scope.key, friend_media_hash(), is_recurrent);
    }
    if(m.e && m.usable >= live + 32)
    {
        if(stash)
        {
            friend_cache_capture("switch");
        }
        const auto t_restore = std::chrono::steady_clock::now(); // friend.cpp: restore latency, for tuning the cache
        if(friend_cache_restore(m.e))
        {
            if(!is_quiet)
            {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_restore).count();
                printf("\n[Prompt cache: reusing %zu of %zu prompt tokens from entry %llu%s%s, restored in %.0f ms]\n", m.usable, embd_inp.size(),
                       (unsigned long long) m.e->id, m.e->label.empty() ? "" : ", ", m.e->label.c_str(), ms);
            }
            return;
        }
        printf("\n[Prompt cache: entry %llu could not be restored, reprocessing]\n", (unsigned long long) m.e->id);
        return;
    }
    if(stash)
    {
        friend_cache_capture("evicted");
    }
}

// --- friend.cpp: idle-time snapshots ----------------------------------------------------
// Switching conversations used to pay for stashing the old context (a device->host copy of
// its KV, 100-250 ms on a 1-2k token context) on the *next* request's critical path. Most
// switches follow some idle time, so after each single-user generation a background thread
// waits friend_idle_ms of quiet and then snapshots the live context. When the switch does
// come, friend_cache_capture sees the context is already covered and skips the copy. The
// thread never competes with batched work: if anything batched is live or waiting, or batching
// touched the shared context, it skips rather than blocking.
static std::mutex friend_idle_mu;

static std::condition_variable friend_idle_cv;

static uint64_t friend_gen_epoch = 0;   // bumped at the start and end of every generation
static bool friend_idle_pending = false;
static std::once_flag friend_idle_once;

static void friend_idle_worker()
{
    std::unique_lock<std::mutex> lk(friend_idle_mu);
    while(true)
    {
        friend_idle_cv.wait(lk, []{ return friend_idle_pending; });
        const uint64_t epoch = friend_gen_epoch;
        // quiet period: any new generation bumps the epoch and cancels this capture
        if(friend_idle_cv.wait_for(lk, std::chrono::milliseconds(friend_idle_ms), [&]{ return friend_gen_epoch != epoch; }))
        {
            continue; // a generation started; it re-arms us when it finishes
        }
        friend_idle_pending = false;
        lk.unlock();
        bool acquired = false;
        {
            std::lock_guard<std::mutex> blk(batch_mutex);
            if(!batch_legacy_active && batch_legacy_waiting == 0 && !batch_has_live_locked() && !batch_touched_since_legacy)
            {
                batch_legacy_active = true; // excludes single-user and batch decodes while we copy
                acquired = true;
            }
        }
        if(acquired)
        {
            bool still_idle;
            {
                std::lock_guard<std::mutex> relock(friend_idle_mu);
                still_idle = friend_gen_epoch == epoch;
            }
            if(still_idle && friend_cache_on && llama_ctx_v4)
            {
                friend_cache_capture("idle", false);
            }
            std::lock_guard<std::mutex> blk(batch_mutex);
            batch_legacy_active = false;
            batch_cv.notify_all();
        }
        lk.lock();
    }
}

// RAII: marks a single-user generation as running for the idle worker, arms it on the way out
struct FriendGenMarker
{
    FriendGenMarker()
    {
        std::lock_guard<std::mutex> lk(friend_idle_mu);
        ++friend_gen_epoch;
        friend_idle_pending = false;
    }
    ~FriendGenMarker()
    {
        if(!friend_cache_on || friend_idle_ms <= 0)
        {
            return;
        }
        std::call_once(friend_idle_once, []{ std::thread(friend_idle_worker).detach(); });
        {
            std::lock_guard<std::mutex> lk(friend_idle_mu);
            ++friend_gen_epoch;
            friend_idle_pending = true;
        }
        friend_idle_cv.notify_all();
    }
};

// friend.cpp: end of a steer_from request on seq 0 -- cut the live KV back to the part that
// is plain base-profile KV (friend_ctx_kv_limit), so the steered tail can never be reused as
// if it were unsteered. Runs on every exit path; declared after the legacy guard so it runs
// while the context is still exclusively ours, and before the idle snapshot is armed.
static void friend_enforce_kv_limit()
{
    if(friend_ctx_kv_limit == SIZE_MAX || !llama_ctx_v4)
    {
        return;
    }
    const size_t n = friend_ctx_kv_limit;
    friend_ctx_kv_limit = SIZE_MAX;
    const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(llama_ctx_v4), 0);
    if(pmax < 0 || (size_t) pmax + 1 <= n)
    {
        friend_pending_pin.clear(); // nothing steered was evaluated, so the pin already happened
        return;
    }
    bool ok = llama_memory_seq_rm(llama_get_memory(llama_ctx_v4), 0, (llama_pos) n, -1);
    if(ok && draft_ctx)
    {
        ok = llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, (llama_pos) n, -1);
    }
    // the KV positions only line up with current_context_tokens while its first n are the
    // ones this request evaluated; anything else (or a recurrent state that can't roll back)
    // gets a clean slate rather than a guess
    if(!ok || current_context_tokens.size() < n)
    {
        llama_memory_seq_rm(llama_get_memory(llama_ctx_v4), 0, -1, -1);
        if(draft_ctx) llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, -1, -1);
        kcpp_dspark_rewind(0);
        current_context_tokens.clear();
        n_past = 0;
    }
    else
    {
        kcpp_dspark_rewind((int) n);
        // Keep one token past the KV, the token at the steer point itself, exactly like the
        // state after an ordinary generation (the last sampled token is never decoded).
        // ContextFastForward never reuses the final token of current_context_tokens, so
        // truncating to exactly n would make the next request re-evaluate token n-1 too. That
        // costs a token, but worse, it recomputes n-1's KV in a 2-token batch, which is not
        // bit-identical to the prefill's. Repeated steered turns then drift apart at near-ties.
        current_context_tokens.resize(std::min(current_context_tokens.size(), n + 1));
        n_past = std::min(n_past, (int) n);
    }
    loaded_latest_logits.clear();
    friend_stale_logits_at = n; // KV length; the context's logits are for a later position
    if(!friend_pending_pin.empty())
    {
        friend_cache_capture(friend_pending_pin.c_str(), true);
        friend_pending_pin.clear();
    }
}

struct FriendSteerTailGuard
{
    ~FriendSteerTailGuard() { friend_enforce_kv_limit(); }
};

generation_outputs gpttype_generate(const generation_inputs inputs)
{
    FriendGenMarker friend_gen_marker; // friend.cpp: before the guard, so it's destroyed after it
    BatchLegacyGuard batch_legacy_guard;
    FriendSteerTailGuard friend_steer_tail_guard; // friend.cpp: destroyed first (see friend_enforce_kv_limit)
    generation_outputs output;

    if(kcpp_data==nullptr)
    {
        printf("\nWarning: KCPP text generation not initialized!\n");
        output.text = nullptr;
        output.status = 0;
        output.prompt_tokens = output.completion_tokens = 0;
        last_stop_reason = stop_reason::ERROR_ENCOUNTERED;
        output.stopreason = last_stop_reason;
        generation_finished = true;
        return output;
    }

    if(debugmode==1 && file_format == FileFormat::GGUF_GENERIC)
    {
        llama_perf_context_reset(llama_ctx_v4);
    }

    // friend.cpp: resolve and apply this request's adapter profile before anything touches
    // the KV cache. Unknown names are rejected up front by koboldcpp.py; this is the backstop.
    if(file_format == FileFormat::GGUF_GENERIC)
    {
        friend_adapters::profile prof;
        std::string perr;
        bool ok = friend_adapters::parse_profile(inputs.adapter_profile, prof, perr);
        if(ok && !friend_adapters::apply(prof, friend_model_contexts()))
        {
            ok = false;
            perr = "could not apply adapter profile";
        }
        if(!ok)
        {
            printf("\nfriend: rejecting request: %s\n", perr.c_str());
            output.text = nullptr;
            output.status = 0;
            output.prompt_tokens = output.completion_tokens = 0;
            last_stop_reason = stop_reason::ERROR_ENCOUNTERED;
            output.stopreason = last_stop_reason;
            generation_finished = true;
            return output;
        }
        if(debugmode==1 && prof.kv_key + prof.head_key != friend_active_profile.kv_key + friend_active_profile.head_key)
        {
            printf("\nfriend: adapter profile -> %s\n", prof.describe().c_str());
        }
        friend_active_profile = prof;
    }

    if(draft_spec && friend_draft_adaptive)
    {
        friend_tuner.new_request(); //friend.cpp: different text may draft very differently
    }
    showed_rnn_warning = false;
    generation_finished = false; // Set current generation status
    {
        std::lock_guard<std::mutex> lock(concat_output_mtx);
        generated_tokens.clear(); // New Generation, new tokens
        generated_tokens.reserve(16);
    }
    delayed_generated_tokens.clear();

    concat_output_mtx.lock();
    concat_output = "";
    concat_output_reader_copy_res = "";
    concat_output_mtx.unlock();
    last_stop_reason = stop_reason::OUT_OF_TOKENS;
    stop_sequence.clear();
    special_stop_sequence.clear();
    dry_repeat_count.clear();
    dry_sequence_breakers.clear();
    dry_max_token_repeat.clear();
    {
        std::lock_guard<std::mutex> lock(top_picks_history_mtx);
        top_picks_history.clear();
    }
    early_abort = false;

    double init_time = 0, process_time = 0, gen_time = 0;
    timer_start();

    bool media_data_changed = false;

    for(int x=0;x<inputs.stop_sequence_len;++x)
    {
        std::string stopper = inputs.stop_sequence[x];
        if(stopper!="")
        {
            stop_sequence.push_back(stopper);

            //if it tokenizes to a single token, AND it's a single non-printable special token, use that
            std::vector<int> tmp;
            TokenizeString(stopper, tmp, file_format, false);

            if(tmp.size()==1) //tokenizes to exactly 1 special token
            {
                int specialid = tmp[0];
                std::string tokenizedstr = FileFormatTokenizeID(specialid, file_format);
                if(tokenizedstr=="") //must NOT have a text representation
                {
                    special_stop_sequence.push_back(specialid);
                }
            }
        }
    }

    //handle custom token bans and antislop phrase banning
    banned_phrases.clear();
    delayed_generated_tokens_limit = 0;
    antislop_banned_token_ids.clear();
    banned_tokens.clear();
    for(int x=0;x<inputs.banned_tokens_len;++x)
    {
        std::string word = inputs.banned_tokens[x];
        word = toLowerCase(word);
        if(word!="")
        {
            std::vector<int> toks;
            TokenizeString(word, toks, file_format, false);
            int tokcount = toks.size();
            if(tokcount==0)
            {
                continue;
            }
            if(tokcount==1 && word.length()<12) //only use banned tokens for single characters, we can assume that means less than 12 chars usually
            {
                banned_tokens.push_back(word);
            }
            else
            {
                tokcount += 3; //add some extra buffer
                delayed_generated_tokens_limit = (tokcount > delayed_generated_tokens_limit ? tokcount : delayed_generated_tokens_limit);
                banned_phrases.push_back(word);
            }
        }
    }

    banned_token_ids.clear();
    toolcall_prevented_ids.clear();
    if(banned_tokens.size()>0)
    {
        if(debugmode==1 && !is_quiet)
        {
            printf("\nBanning %zu single character sequences...",banned_tokens.size());
        }
        for(int v=0;v<n_vocab;++v)
        {
            std::string word = FileFormatTokenizeID(v,file_format, true);
            word = toLowerCase(word);
            for(int i=0;i<banned_tokens.size();++i)
            {
                if (word.find(banned_tokens[i]) != std::string::npos)
                {
                    banned_token_ids.push_back(v);
                    break;
                }
            }
        }
        if(debugmode==1 && !is_quiet)
        {
            printf("\nBanned a total of %zu individual tokens.\n",banned_token_ids.size());
        }
    }
    if(inputs.tool_call_fix)
    {
        for(int v=0;v<n_vocab;++v)
        {
            std::string word = FileFormatTokenizeID(v,file_format, true);
            word = toLowerCase(word);
            if (word.find(']') != std::string::npos)
            {
                toolcall_prevented_ids.push_back(v);
            }
        }
    }

    if(debugmode==1 && !is_quiet && banned_phrases.size()>0)
    {
        printf("\nBanned a total of %zu phrases, with max token count of %d.\n",banned_phrases.size(),delayed_generated_tokens_limit);
    }

    logit_biases.clear();
    for(int x=0;x<inputs.logit_biases_len;++x)
    {
        int32_t t_id = inputs.logit_biases[x].token_id;
        float bias = inputs.logit_biases[x].bias;
        if(t_id >= 0 && t_id < n_vocab && bias!=0)
        {
           logit_biases.push_back(inputs.logit_biases[x]);
        }
    }

    std::string addedmemory = inputs.memory;
    std::string negative_prompt = inputs.negative_prompt;

    std::vector<int> media_intro; //added before media list
    std::vector<int> media_outro; //added before media list
    std::string intro = "\nAttached Media:\n";

    TokenizeString(intro, media_intro, file_format, false);

    //clear previous run media memory, just-in-time free
    kcpp_free_media_objects(media_objects);
    media_objects.clear();
    std::string new_media_composite = "";

    for(int x=0;x<inputs.images_len;++x)
    {
        std::string item = inputs.images[x];
        if(item!="")
        {
            media_object lv;
            lv.b64data = item;
            lv.is_audio = false;
            TokenizeString("\n\n", lv.chunk_end_seq, file_format, false);
            media_objects.push_back(lv);
            new_media_composite += item;
        }
    }
    for(int x=0;x<inputs.audio_len;++x)
    {
        std::string item = inputs.audio[x];
        if(item!="")
        {
            media_object lv;
            lv.b64data = item;
            lv.is_audio = true;
            TokenizeString("\n\n", lv.chunk_end_seq, file_format, false);
            media_objects.push_back(lv);
            new_media_composite += item;
        }
    }
    if(media_composite_image_signature!=new_media_composite)
    {
        //images have changed. swap identifiers to force reprocessing
        current_media_identifier = (current_media_identifier==MEDIA_TOKEN_IDENTIFIER_A?MEDIA_TOKEN_IDENTIFIER_B:MEDIA_TOKEN_IDENTIFIER_A);
        media_composite_image_signature = new_media_composite;
        if(debugmode==1 && !is_quiet)
        {
            printf("\nAttached media changed, existing multimodal cache invalidated");
        }
        media_data_changed = true;
    }
    else if(!media_objects.empty())
    {
        // The request wrapper rebuilds media_objects for every generation; the
        // encoder chunks must therefore be restored from the bounded cache even
        // when the composite content signature is unchanged.
        media_data_changed = true;
    }

    kcpp_data->prompt = inputs.prompt;
    kcpp_data->seed = inputs.seed;
    kcpp_data->n_predict = inputs.max_length;
    kcpp_data->top_k = inputs.top_k;
    kcpp_data->top_p = inputs.top_p;
    kcpp_data->min_p = inputs.min_p;
    kcpp_data->typical_p = inputs.typical_p;
    kcpp_data->tfs_z = inputs.tfs;
    kcpp_data->nsigma = inputs.nsigma;
    kcpp_data->temp = inputs.temperature;
    kcpp_data->repeat_last_n = inputs.rep_pen_range;
    kcpp_data->rep_pen_slope = inputs.rep_pen_slope;
    kcpp_data->repeat_penalty = inputs.rep_pen;
    kcpp_data->presence_penalty = inputs.presence_penalty;
    kcpp_data->mirostat = inputs.mirostat;
    kcpp_data->mirostat_eta = inputs.mirostat_eta;
    kcpp_data->mirostat_tau = inputs.mirostat_tau;
    kcpp_data->dry_multiplier = inputs.dry_multiplier;
    kcpp_data->dry_base = inputs.dry_base;
    kcpp_data->dry_allowed_length = inputs.dry_allowed_length;
    kcpp_data->dry_penalty_last_n = inputs.dry_penalty_last_n;
    kcpp_data->xtc_threshold = inputs.xtc_threshold;
    kcpp_data->xtc_probability = inputs.xtc_probability;
    kcpp_data->dynatemp_range = inputs.dynatemp_range;
    kcpp_data->dynatemp_exponent = inputs.dynatemp_exponent;
    kcpp_data->n_ctx = inputs.max_context_length;
    kcpp_data->smoothing_factor = inputs.smoothing_factor;
    kcpp_data->smoothing_curve = inputs.smoothing_curve;
    kcpp_data->adaptive_target = inputs.adaptive_target;
    kcpp_data->adaptive_decay = inputs.adaptive_decay;
    kcpp_data->reasoning_budget = inputs.reasoning_budget;
    kcpp_data->blue_noise = inputs.blue_noise;
    kcpp_data->rng_type = inputs.rng_type;

    adaptive_p_weighted_sum = 0;
    adaptive_p_total_weight = 0;
    if(kcpp_data->adaptive_target > 0.0f && kcpp_data->adaptive_decay<1.0f)
    {
        adaptive_p_weighted_sum = kcpp_data->adaptive_target / (1.0f - kcpp_data->adaptive_decay);
        adaptive_p_total_weight = 1.0f / (1.0f - kcpp_data->adaptive_decay);
    }

    // Parse dry sequence breakers / restart sequences
    kcpp_data->dry_sequence_breakers.clear();
    dry_sequence_breakers.clear();

    if (kcpp_data->dry_multiplier > 0)
    {
        for (int x = 0; x < inputs.dry_sequence_breakers_len; ++x)
        {
            std::string word = inputs.dry_sequence_breakers[x];
            if (word != "")
            {
                kcpp_data->dry_sequence_breakers.push_back(word);
            }
        }
        if (kcpp_data->dry_sequence_breakers.size() > 0)
        {
            // Restrict the maximum length of sequences used as sequence breakers. There are
            // very few use cases for a long sequence breaker, and limiting the max length
            // prevents a potential denial of service attack in which long repetitive sequence
            // breakers could result in slow DRY sampling with a suitably crafted context.
            const int MAX_CHAR_LEN = 40;
            const int MAX_SEQ_LEN = 20;

            if (debugmode == 1 && !is_quiet)
            {
                printf("\nProcessing %zu dry break strings...", kcpp_data->dry_sequence_breakers.size());
            }
            for (auto sequence_break : kcpp_data->dry_sequence_breakers)
            {
                if (sequence_break.size() > MAX_CHAR_LEN)
                {
                    sequence_break.resize(MAX_CHAR_LEN);
                }
                GetOverlappingTokenSequences(sequence_break, dry_sequence_breakers, MAX_SEQ_LEN);
            }
            if (debugmode == 1 && !is_quiet)
            {
                int trivial = 0, non_trivial = 0;
                for (const auto &seq : dry_sequence_breakers)
                {
                    if (seq.second.empty())
                    {
                        ++trivial;
                    }
                    else
                    {
                        ++non_trivial;
                    }
                }
                printf("\nFound a total of %zu restart heads, %d trivial, %d non-trivial.\n", dry_sequence_breakers.size(), trivial, non_trivial);
            }
        }
    }

    ApplyPromptFormatAdjustments(addedmemory, kcpp_data->prompt);

    //thinking budget handling
    ReasoningBudgetTokenSequences reasoning_tokens = get_reasoning_budget_token_sequences();
    std::vector<int> thinking_start_sequence = std::move(reasoning_tokens.start);
    std::vector<int> thinking_end_sequence = std::move(reasoning_tokens.end);
    std::vector<int> thinking_end_phrase_toksleft = std::move(reasoning_tokens.forced);


    bool stream_sse = inputs.stream_sse;
    bool allow_regular_prints = (!is_quiet && debugmode!=-1);

    std::string grammarstr = inputs.grammar;
    bool grammar_retain_state = inputs.grammar_retain_state;
    if(grammar_retain_state)
    {
        if(grammarstr=="" || current_grammar!=grammarstr) //if grammar is identical, retain state
        {
            load_grammar(grammarstr);
        }
    }
    else
    {
        load_grammar(grammarstr);
    }
    current_grammar = grammarstr;


    if (kcpp_data->repeat_last_n < 1)
    {
        kcpp_data->repeat_last_n = 1;
    }
    if (kcpp_data->rep_pen_slope > 1 || kcpp_data->rep_pen_slope<=0)
    {
        kcpp_data->rep_pen_slope = 1;
    }
    if (kcpp_data->top_k < 1)
    {
        kcpp_data->top_k = n_vocab; // all tokens in the vocabulary should be considered if top k is disabled
    }
    if (kcpp_data->seed <= 0 || kcpp_data->seed==0xFFFFFFFF)
    {
        kcpp_data->seed = (((uint32_t)time(NULL)) % 1000000u);
        if(debugmode==1 && !is_quiet)
        {
            printf("\nUsing Seed: %d",kcpp_data->seed);
        }
    }

    // tokenize the prompt
    std::vector<int> embd_inp;
    std::vector<int> embd_inp_mem; //for storing added memory
    std::vector<int> guidance_embd; //holds the guidance prompt
    bool media_embds_built = false;

    int32_t nctx = kcpp_data->n_ctx;

    if(media_composite_image_signature=="")
    {
        last_media_mem.clear();
        media_object_token_counts.clear();
    }
    if(media_data_changed)
    {
        PrepareMediaEmbds(nctx, media_intro, media_outro);
        media_embds_built = true;
    }

    bool media_inserted_inline = false;
    if(last_media_mem.size()>0)
    {
        media_inserted_inline = kcpp_tokenize_prompt_with_inline_media(
            kcpp_data->prompt,
            embd_inp,
            file_format,
            add_bos_token,
            inputs.images_len,
            inputs.audio_len,
            media_objects,
            media_object_token_counts,
            current_media_identifier);
    }
    if(!media_inserted_inline)
    {
        TokenizeString(kcpp_data->prompt, embd_inp, file_format, add_bos_token);
    }
    if(addedmemory!="")
    {
        TokenizeString(addedmemory, embd_inp_mem, file_format, add_bos_token);
    }

    //truncate to front of the prompt if its too long
    if (embd_inp.size() + kcpp_data->n_predict > nctx)
    {
        //get bos token
        std::vector<int> bos;
        TokenizeString("", bos, file_format, add_bos_token);
        int offset = embd_inp.size() - nctx + kcpp_data->n_predict;
        offset = kcpp_adjust_media_truncation_start(embd_inp, offset);
        embd_inp = std::vector<int>(embd_inp.begin() + offset, embd_inp.end());
        //replace bos into front if exists
        if(bos.size()>0 && embd_inp.size()>0)
        {
            embd_inp[0] = bos[0];
        }
    }

    if(last_media_mem.size()>0 && !media_inserted_inline) //stick the media placeholders before the added mem if no inline placeholders were found
    {
        if(last_media_mem.size() + kcpp_data->n_predict + 4 > nctx)
        {
            printf("\nWarning: Too many multimodal tokens, max context exceeded! They will be ignored!\n");
        }
        else
        {
            std::vector<int> bos;
            TokenizeString("", bos, file_format, add_bos_token);
            if(embd_inp_mem.size()>0) //remove existing bos if exists
            {
                if (bos.size()>0 && !embd_inp_mem.empty() && bos[0]==embd_inp_mem[0]) {
                    embd_inp_mem.erase(embd_inp_mem.begin());
                }
            }

            //append media dummy tokens
            embd_inp_mem.insert(embd_inp_mem.begin(), last_media_mem.begin(), last_media_mem.end());
            if (bos.size() > 0 && embd_inp_mem.size() > 0)
            {
                embd_inp_mem.insert(embd_inp_mem.begin(), bos[0]);  //insert bos at front
            }

             //shorten memory if needed
            if (embd_inp_mem.size() + kcpp_data->n_predict + 4 > nctx)
            {
                int limit = nctx - (kcpp_data->n_predict + 4);
                if (embd_inp_mem.size() > limit) {
                    embd_inp_mem.resize(limit);
                }
            }
        }
    }

    std::vector<int> negprompt_tokens;
    int guidance_n_past = 0;
    if(guidance_ctx)
    {
        llama_memory_clear(llama_get_memory(guidance_ctx),true);
        //prepare negative prompt
        if(negative_prompt!="" && inputs.guidance_scale!=1.0f)
        {
            if(inputs.negative_prompt_full)
            {
                // friend.cpp: the caller wrote the whole comparison prompt (say, the same chat
                // without its character sheets). Used as is: nothing is glued after it, and it
                // takes no room from the real prompt. Keeps the end if it doesn't fit.
                TokenizeString(negative_prompt, guidance_embd, file_format, add_bos_token);
                const int room = nctx - kcpp_data->n_predict - 4;
                if(room > 0 && (int) guidance_embd.size() > room)
                {
                    guidance_embd.erase(guidance_embd.begin(), guidance_embd.end() - room);
                }
            }
            else
            {
                TokenizeString(negative_prompt+"\n", negprompt_tokens, file_format, add_bos_token);
            }
        }
    }
    const bool use_guidance = guidance_ctx && inputs.guidance_scale!=1.0f && (negprompt_tokens.size()>0 || guidance_embd.size()>0);

    AppendDedicatedMemoryAndNegativePrompt(embd_inp, embd_inp_mem, negprompt_tokens, kcpp_data->n_predict, nctx);

    // friend.cpp: the prompt is final, so steer_from can be resolved against it. Steering is
    // bound to seq 0 of every main-model context before anything (CFG included) is decoded.
    if(file_format == FileFormat::GGUF_GENERIC)
    {
        friend_active_scope = friend_adapters::scope_for(friend_active_profile, embd_inp.size());
        for(llama_context * ctx : friend_model_contexts())
        {
            if(!friend_adapters::bind_seq(friend_active_profile, ctx, 0, friend_active_scope.steer_from))
            {
                output.text = nullptr;
                output.status = 0;
                output.prompt_tokens = output.completion_tokens = 0;
                last_stop_reason = stop_reason::ERROR_ENCOUNTERED;
                output.stopreason = last_stop_reason;
                generation_finished = true;
                return output;
            }
        }
    }

    //prepare negative prompt
    if(use_guidance)
    {
        if(!inputs.negative_prompt_full)
        {
            guidance_embd = embd_inp; //clone main prompt
            std::vector<int> bos;
            TokenizeString("", bos, file_format, add_bos_token);
            if (bos.size()>0 && !guidance_embd.empty() && bos[0]==guidance_embd[0]) {
                guidance_embd.erase(guidance_embd.begin());
            }

            // Insert at the beginning of everything. size is already handled
            guidance_embd.insert(guidance_embd.begin(), negprompt_tokens.begin(), negprompt_tokens.end());
        }

        //eval the guidance prompt
        printf("\nPreparing Negative Prompt (%zu tokens)", guidance_embd.size());
        // friend.cpp: in n_batch pieces; one oversized decode aborts
        const int guidance_batch = llama_n_batch(guidance_ctx);
        while(guidance_n_past < (int) guidance_embd.size())
        {
            const int n = std::min(guidance_batch, (int) guidance_embd.size() - guidance_n_past);
            std::vector<int> piece(guidance_embd.begin() + guidance_n_past, guidance_embd.begin() + guidance_n_past + n);
            kcpp_embd_batch batch = kcpp_embd_batch(piece, guidance_n_past, use_mrope, false);
            auto er = llama_decode(guidance_ctx, batch.batch);
            if(er!=0)
            {
                printf("\nProcess Negative Prompt Failed! (code:%d)\n",er);
            }
            guidance_n_past += n;
        }
    }

    // Keep the full prepared prompt length before fast-forwarding removes its cached prefix.
    const size_t full_prompt_token_count = embd_inp.size();

    //determine how much npast we have to rewind from the current state
    std::vector<gpt_vocab::id> embd;

    int last_n_size = kcpp_data->repeat_last_n;
    last_n_tokens.resize(last_n_size);

    std::fill(last_n_tokens.begin(), last_n_tokens.end(), 0);
    n_past = 0;

    if (debugmode==1 && !is_quiet)
    {
        std::string outstr = "";
        printf("\n\n[Debug: Dump %zu Raw Input Tokens]\n",embd_inp.size());
        outstr += get_tok_vec_str(embd_inp);
        printf("%s\n", RemoveBell(outstr).c_str());
    }

    bool is_recurrent = false;
    if(file_format==FileFormat::GGUF_GENERIC)
    {
        const llama_model * mdl = llama_get_model(llama_ctx_v4);
        if(llama_model_is_recurrent(mdl) || llama_model_is_hybrid(mdl))
        {
            is_recurrent = true;
        }
    }
    bool blank_prompt = (addedmemory=="" && kcpp_data->prompt=="");

    // friend.cpp: tiered prompt cache supersedes SmartCache slot switching when enabled
    if(friend_cache_on && file_format==FileFormat::GGUF_GENERIC && !blank_prompt)
    {
        const bool live_can_shift = kcpp_data->use_contextshift && !is_recurrent &&
                                    CanContextShift(current_context_tokens, embd_inp, inputs.max_length, nctx);
        friend_cache_select(embd_inp, is_recurrent, live_can_shift);
    }
    //smart cache logic
    else if(kcpp_data->smartcache && file_format==FileFormat::GGUF_GENERIC)
    {
        bool shiftable = true;
        if(!kcpp_data->use_contextshift || is_recurrent)
        {
            shiftable = false;
        }

        //we handle recurrent models differently since they require a full subset match
        if(is_recurrent)
        {
            bool curr_usable = FullyContainedPrefix(current_context_tokens,embd_inp);
            if(!curr_usable)
            {
                //see if we have any other usable contexts out there
                int bestslot = -1;
                int bestlen = 0;
                int identical_slot = get_identical_existing_slot(); //see if the slot already exists
                // printf("\n\nEMBD_INPUT: %d\n",embd_inp.size());
                // for(int x=0;x<embd_inp.size();++x)
                // {
                //     printf("%d, ",embd_inp[x]);
                // }
                for(int i=0;i<savestate_limit;++i)
                {
                    if(!smartcache_slot_usable(i))
                    {
                        continue;
                    }
                    bool target_usable = FullyContainedPrefix(savestates[i].savestate_context_tokens,embd_inp);
                    // printf("\nSlot %d has %d. Usable: %d = ",i,savestates[i].savestate_context_tokens.size(),target_usable);
                    // for(int x=0;x<savestates[i].savestate_context_tokens.size();++x)
                    // {
                    //     printf("%d, ",savestates[i].savestate_context_tokens[x]);
                    // }
                    if(savestates[i].media_signature!=media_composite_image_signature || savestates[i].kv_key!=friend_active_scope.key)
                    {
                        target_usable = false;
                    }
                    int target_len = savestates[i].savestate_context_tokens.size();
                    if(target_usable && target_len>bestlen)
                    {
                        bestlen = target_len;
                        bestslot = i;
                    }
                }
                if(bestslot!=-1) //found a good slot to load
                {
                    if(smartcache_switch_slot(bestslot) && !is_quiet)
                    {
                        printf("\n[SmartCache RNN Match of %d tokens restored from slot %d]\n",bestlen,bestslot);
                    }
                }
                else
                {
                    if(current_context_tokens.size() > 32) //do not save tiny contexts
                    {
                        if(identical_slot==-1)
                        {
                            int oldest_slot = get_oldest_slot(-1);
                            if(oldest_slot >= 0)
                            {
                                gpttype_save_state_kv(oldest_slot);
                            }
                        }
                        else
                        {
                            if(!is_quiet)
                            {
                                printf("\n[SmartCache RNN No Match, Already saved in slot %d]\n",identical_slot);
                            }
                            touch_slot(identical_slot);
                        }
                    }
                }
            }
        }
        else if(!(shiftable && CanContextShift(current_context_tokens, embd_inp, inputs.max_length, nctx)))   //If CanBeShifted is true, do nothing. Allow shift as normal.
        {
            // If CanBeShifted is false, calculate prefix similarity with current_context_tokens of current context
            // If similarity > similarity_threshold, do nothing. Allow fast forward as normal.
            float similarity = ComputePrefixMatchPercent(current_context_tokens,embd_inp);
            const float similarity_threshold = 0.7f;
            if(similarity < similarity_threshold)
            {
                // Otherwise, for each of the currently used kv state slots, calculate ComputePrefixMatch and CanBeShifted
                // If similarity to any of them > similarity_threshold or CanBeShifted, save current slot and switch to that slot.
                // Whenever loading or saving current slot, simply tag the slot with a timestamp. When running out of slots after all 3 are used, delete the oldest timestamped slot.
                // Slot loading and saving completely reuses gpttype_load_state_kv and gpttype_save_state_kv, nothing else is needed.
                bool foundswap = false;
                int identical_slot = get_identical_existing_slot(); //see if a slot already exists with identical data to current
                for(int i=0;i<savestate_limit;++i)
                {
                    if(!smartcache_slot_usable(i))
                    {
                        continue;
                    }
                    float similaritybeat = ComputePrefixMatchPercent(savestates[i].savestate_context_tokens,embd_inp);
                    if(savestates[i].media_signature!=media_composite_image_signature || savestates[i].kv_key!=friend_active_scope.key)
                    {
                        continue;
                    }
                    if(similaritybeat > similarity_threshold || (shiftable && CanContextShift(savestates[i].savestate_context_tokens, embd_inp, inputs.max_length, nctx)))
                    {
                        foundswap = smartcache_switch_slot(i);
                        if(foundswap && !is_quiet)
                        {
                            printf("\n[SmartCache Match of %.2f restored from slot %d]\n",similaritybeat,i);
                        }
                        break; // a failed restore resets the context for full prompt processing
                    }
                }
                if(!foundswap) //could not match anything, just save kv and continue
                {
                    if(current_context_tokens.size() > 32) //do not save tiny contexts
                    {
                        if(identical_slot==-1)
                        {
                            int oldest_slot = get_oldest_slot(-1);
                            if(oldest_slot >= 0)
                            {
                                gpttype_save_state_kv(oldest_slot);
                            }
                        }
                        else
                        {
                            if(!is_quiet)
                            {
                                printf("\n[SmartCache No Match, Already saved in slot %d]\n",identical_slot);
                            }
                            touch_slot(identical_slot);
                        }
                    }
                }
            }
        }
    }

    // friend.cpp: KV computed under a different LoRA/steering set is not reusable. SmartCache
    // above has already had its chance to stash it (tagged with its own key) or to load a
    // compatible slot; whatever is live now must match the request or be thrown away.
    if(file_format==FileFormat::GGUF_GENERIC && friend_ctx_kv_key != friend_active_scope.key)
    {
        if(!current_context_tokens.empty() && !is_quiet)
        {
            printf("\n[Adapter profile changed, reprocessing context: %s]\n", friend_active_profile.describe().c_str());
        }
        current_context_tokens.clear();
        friend_ctx_kv_key = friend_active_scope.key;
    }
    if(file_format==FileFormat::GGUF_GENERIC)
    {
        // whatever this request evaluates past the limit is steered (truncated at the end)
        friend_ctx_kv_limit = friend_active_scope.limit;
        // ...and nothing past the limit may be reused either: the live context can hold
        // unsteered KV beyond this request's steer point (an earlier plain request on the same
        // transcript), which must be recomputed with steering. Keeping one token past the limit
        // lets fast-forward reuse exactly `limit` (it never reuses the final context token).
        // A recurrent state can't be rolled back, so that starts over.
        const size_t lim = friend_active_scope.limit;
        if(lim != SIZE_MAX && current_context_tokens.size() > lim)
        {
            if(is_recurrent) current_context_tokens.clear();
            else current_context_tokens.resize(std::min(current_context_tokens.size(), lim + 1));
        }
    }

    if (file_format == FileFormat::RWKV_1 || file_format==FileFormat::RWKV_2 || is_recurrent)
    {
        if(!blank_prompt)
        {
            if(kcpp_data->use_fastforward)
            {
                ContextFastForward(current_context_tokens, embd_inp, n_past, last_n_tokens, nctx, smartcontext, false, true, 0, 0);
            }
        }
        if(is_recurrent)
        {
            if(n_past==0)
            {
                llama_memory_clear(llama_get_memory(llama_ctx_v4),true);
                if(draft_ctx)
                {
                    llama_memory_clear(llama_get_memory(draft_ctx),true);
                }
                kcpp_dspark_rewind(0); //friend.cpp
            }
            else
            {
                if(current_context_tokens.size()>0 && last_n_tokens.size()>0)
                {
                    int maxedpos = llama_memory_seq_pos_max(llama_get_memory(llama_ctx_v4),0);
                    if(maxedpos+2==n_past)
                    {
                        //kcpp: a very dirty hack for rnn models. this happens because the very last token of the last turn
                        //does not actually get processed but is still added to current_context_tokens. if the instruct start tag starts with that same token
                        //it might get wrongly fast forwarded and we will get an off by 1 error.
                        //todo: figure out a better way to solve this rubbish
                        int tail = last_n_tokens[last_n_tokens.size()-1];
                        last_n_tokens.pop_back();
                        current_context_tokens.pop_back();
                        n_past -=1;
                        embd_inp.insert(embd_inp.begin(), 1, tail);
                    }
                    else if(maxedpos==n_past)
                    {
                        n_past += 1;
                    }
                    //it is generally preferable to not have the embd_inp array empty unless doing so would cause an error
                    // if(embd_inp.size()==0 && current_context_tokens.size()>0)
                    // {
                    //     embd_inp.push_back(current_context_tokens[current_context_tokens.size()-1]);
                    //     current_context_tokens.pop_back();
                    //     n_past -= 1;
                    // }
                }
            }

        }
    }
    else
    {
        bool triggersc = kcpp_data->use_smartcontext;
        bool triggerff = kcpp_data->use_fastforward;
        std::vector<int> embd_inp_before_fastforward;
        bool attempted_fastforward = false;
        if(!blank_prompt) //special case for blank prompts, no fast forward or shifts
        {
            if(triggerff && kcpp_data->use_contextshift && (file_format == FileFormat::GGUF_GENERIC) && !media_data_changed)
            {
                DoContextShifting(llama_ctx_v4, draft_ctx, current_context_tokens, embd_inp, inputs.max_length, nctx, false);
                triggersc = false;
            }
            if(triggerff)
            {
                embd_inp_before_fastforward = embd_inp;
                attempted_fastforward = true;
                ContextFastForward(current_context_tokens, embd_inp, n_past, last_n_tokens, nctx, smartcontext, triggersc, false, 4, 0);
                if(n_past > 0 && !kcpp_data->swa_full && file_format == FileFormat::GGUF_GENERIC)
                {
                    const auto * model = llama_get_model(llama_ctx_v4);
                    const int swa_window = llama_model_n_swa(model);
                    if(swa_window > 0)
                    {
                        const auto memory = llama_get_memory(llama_ctx_v4);
                        const int swa_pos_min = llama_memory_seq_pos_min(memory, 0);
                        const int swa_pos_max = llama_memory_seq_pos_max(memory, 0);
                        // Chunked attention (Llama 4) only needs history within the current chunk.
                        const bool chunked_swa = model->hparams.swa_type == LLAMA_SWA_TYPE_CHUNKED;
                        const int required_start = chunked_swa ? (n_past / swa_window) * swa_window
                                                               : std::max(0, n_past - (swa_window - 1));
                        if(required_start < n_past &&
                           (swa_pos_min < 0 || swa_pos_min > required_start || swa_pos_max < n_past - 1))
                        {
                            // Replay unchanged tokens before the reuse point, regardless of the new
                            // suffix length. Use the attention window, not padded cache capacity.
                            constexpr float swa_warmup_multiplier = 2.0f;
                            const int warmup_tokens = (int)(swa_window * swa_warmup_multiplier);
                            // Replaying from a chunk boundary avoids missing local dependencies there.
                            const int warmup_start = chunked_swa ? required_start : std::max(0, n_past - warmup_tokens);
                            embd_inp.insert(embd_inp.begin(), current_context_tokens.begin() + warmup_start,
                                            current_context_tokens.begin() + n_past);

                            // Rebuild repetition history at the earlier position; replay adds the rest.
                            std::fill(last_n_tokens.begin(), last_n_tokens.end(), 0);
                            const int history_count = std::min(warmup_start, (int)last_n_tokens.size());
                            std::copy(current_context_tokens.begin() + warmup_start - history_count,
                                      current_context_tokens.begin() + warmup_start,
                                      last_n_tokens.end() - history_count);
                            if(debugmode==1 && !is_quiet)
                            {
                                printf("\nNote: SWA warmup: replaying %d cached tokens from %d to %d (window=%d, available=%d..%d); %s recovery.\n",
                                       n_past - warmup_start, warmup_start, n_past, swa_window, swa_pos_min, swa_pos_max,
                                       chunked_swa ? "chunk-aligned" : "approximate");
                            }
                            n_past = warmup_start;
                        }
                    }
                }
            }
        }
        if(file_format == FileFormat::GGUF_GENERIC)
        {
            if(n_past==0) //force full clear
            {
                llama_memory_clear(llama_get_memory(llama_ctx_v4),true);
            }
            else
            {
                bool kv_trim_ok = llama_memory_seq_rm(llama_get_memory(llama_ctx_v4), 0, n_past, -1);
                if(!kv_trim_ok && attempted_fastforward)
                {
                    llama_memory_clear(llama_get_memory(llama_ctx_v4),true);
                    embd_inp = embd_inp_before_fastforward;
                    n_past = 0;
                    std::fill(last_n_tokens.begin(), last_n_tokens.end(), 0);
                    if(debugmode==1 && !is_quiet)
                    {
                        printf("\nNote: KV cache could not be rewound for prompt reuse; reprocessing full prompt instead.\n");
                    }
                }
            }
            if(draft_ctx)
            {
                if(n_past==0)
                {
                    llama_memory_clear(llama_get_memory(draft_ctx),true);
                }
                else if(!llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, n_past, -1) && attempted_fastforward)
                {
                    llama_memory_clear(llama_get_memory(llama_ctx_v4),true);
                    llama_memory_clear(llama_get_memory(draft_ctx),true);
                    embd_inp = embd_inp_before_fastforward;
                    n_past = 0;
                    std::fill(last_n_tokens.begin(), last_n_tokens.end(), 0);
                    if(debugmode==1 && !is_quiet)
                    {
                        printf("\nNote: Draft KV cache could not be rewound for prompt reuse; reprocessing full prompt instead.\n");
                    }
                }
            }
        }
    }

    bool blasmode = (embd_inp.size() >= 32 && kcpp_backend_check(KCPP_BACKENDS_BLAS) && kcpp_data->n_batch>=32);

    if(current_context_tokens.size()>n_past)
    {
        current_context_tokens.resize(n_past);
    }
    friend_n_past_after_ff = n_past; // friend.cpp: how much of the prompt the cache/fast-forward covered
    // friend.cpp: recurrent models only resume from exact snapshots, so plan checkpoints at
    // conversation-turn boundaries of the part about to be prefilled
    friend_checkpoints.clear();
    if(friend_cache_on && is_recurrent && file_format==FileFormat::GGUF_GENERIC)
    {
        friend_checkpoints = friend_plan_checkpoints(embd_inp, n_past);
    }

    // friend.cpp: prompt reuse for a standalone dspark drafter.
    // Invariant: before the first draft of a generation, dspark's captured target
    // features (drafter KV + staged rows) must cover exactly [0, n_past), i.e. the
    // same prefix as the target KV; the prefill then appends [n_past, ...). All the
    // reuse machinery above (fast-forward, smartcache slot swaps, context shift)
    // only decided how much target KV to keep, so trim dspark to match here. If
    // dspark covers LESS than the target (a restored slot without a drafter
    // snapshot, a context shift, a batch dspark could not capture), the target has
    // to re-decode the hole with capture on: roll the target back to the covered
    // prefix and push those tokens back into the prompt. Recurrent/hybrid targets
    // can usually only roll back a few tokens, so they may fall back to a full
    // reprocess -- slower, but drafting stays correct on every later turn.
    if(draft_is_dspark_standalone && draft_spec && file_format == FileFormat::GGUF_GENERIC)
    {
        int covered = kcpp_dspark_rewind(n_past);
        if(covered >= 0 && covered < n_past)
        {
            if(covered == 0 || !llama_memory_seq_rm(llama_get_memory(llama_ctx_v4), 0, covered, -1))
            {
                llama_memory_clear(llama_get_memory(llama_ctx_v4), true);
                llama_memory_clear(llama_get_memory(draft_ctx), true);
                kcpp_dspark_rewind(0);
                covered = 0;
            }
            if(!is_quiet)
            {
                printf("\n[DSpark drafter only covers %d of %d reused tokens; reprocessing %d tokens to recapture]\n", covered, n_past, n_past - covered);
            }
            const int requeue = std::min<int>(n_past, (int) current_context_tokens.size()) - covered;
            if(requeue > 0)
            {
                embd_inp.insert(embd_inp.begin(), current_context_tokens.begin() + covered, current_context_tokens.begin() + covered + requeue);
                current_context_tokens.resize(covered);
                //mirror ContextFastForward's own undo: it appended one entry per reused token
                const int drop = std::min<int>(requeue, (int) last_n_tokens.size());
                last_n_tokens.erase(last_n_tokens.end() - drop, last_n_tokens.end());
            }
            n_past = covered;
            blasmode = (embd_inp.size() >= 32 && kcpp_backend_check(KCPP_BACKENDS_BLAS) && kcpp_data->n_batch>=32);
        }
    }

    remaining_tokens = kcpp_data->n_predict;
    int input_consumed = 0;
    std::mt19937 rng(kcpp_data->seed);
    std::unique_ptr<KcppTokenRng> rng_source;
    std::unique_ptr<KcppTokenRng> sampler_rng;
    if (kcpp_data->rng_type == LLAMA_RNG_TYPE_LOWBIAS32) {
        rng_source = std::make_unique<KcppLowBias32Rng>(kcpp_data->seed);
    } else if (kcpp_data->blue_noise) {
        rng_source = std::make_unique<KcppMt19937Rng>(rng);
    }
    if (kcpp_data->blue_noise) {
        sampler_rng = std::make_unique<BlueNoiseRng>(*rng_source);
    } else if (rng_source) {
        sampler_rng = std::move(rng_source);
    }

    //do some reservation so we don't have to realloc
    {
        std::lock_guard<std::mutex> lock(concat_output_mtx);
        generated_tokens.reserve(remaining_tokens+16);
    }

    //prepare sampler order
    std::vector<samplers> sampler_order;
    if(inputs.sampler_len<=0) //list by value
    {
        sampler_order = {
            KCPP_SAMPLER_REP_PEN,
            KCPP_SAMPLER_TOP_K,
            KCPP_SAMPLER_TOP_A,
            KCPP_SAMPLER_TFS,
            KCPP_SAMPLER_TYP,
            KCPP_SAMPLER_TOP_P,
            KCPP_SAMPLER_TEMP
        };
    }
    else
    {
        for(int i=0;i<inputs.sampler_len;++i)
        {
            sampler_order.push_back(inputs.sampler_order[i]);
        }
    }

    bool startedsampling = false;
    bool firstdecodedone = false; //we CANNOT use logits if the first decode has not been executed yet.
    bool v3_use_scratch = true; //for normal inference always use scratch
    bool rnn_lifeboat_attempted = false;
    const int rnn_lifeboat_target = (int)((full_prompt_token_count * smartcache_rnn_lifeboat_percent) / 100);
    // Reuse past the target cannot recreate that earlier state; preserve any existing lifeboat.
    const bool rnn_lifeboat_enabled = (kcpp_data->smartcache || friend_cache_on) && is_recurrent // friend.cpp: lifeboats also feed the prompt cache
        && file_format==FileFormat::GGUF_GENERIC
        && full_prompt_token_count >= smartcache_rnn_lifeboat_min_prompt_tokens && n_past <= rnn_lifeboat_target;

    speculative_draft_result draft_results; //only use if drafting was used
    bool draft_used = false;
    int draft_successes = 0;
    int draft_failures = 0;
    int real_n_processed = 0;

    init_time = timer_check();
    timer_start();

    if(file_format == FileFormat::RWKV_1 || file_format==FileFormat::RWKV_2)
    {
        if(n_past==0)
        {
            if(file_format == FileFormat::RWKV_1)
            {
                rwkv_ctx_v2->state_in = nullptr;
            }
            else
            {
                rwkv_ctx_v3->state_in = nullptr;
            }
        }
        else
        {
            if (file_format == FileFormat::RWKV_1)
            {
                rwkv_ctx_v2->state_in = rwkv_ctx_v2->state_out;
            }
            else
            {
                rwkv_ctx_v3->state_in = rwkv_ctx_v3->state_out;
            }

            //if it's empty, push in the final previous token
            if(embd_inp.size()==0 && current_context_tokens.size()>0)
            {
                embd_inp.push_back(current_context_tokens[current_context_tokens.size()-1]);
                current_context_tokens.pop_back();
            }
        }
    }

    if(n_vocab<=0)
    {
        printf("\nWarning! n_vocab is invalid, maybe bad format!");
    }

    if(allow_regular_prints)
    {
        printf("\n");
    }

    if (debugmode==1 && !is_quiet)
    {
        std::string outstr = "";
        // printf("\n[Debug: Dump Forwarded Input Tokens]\n");
        // outstr += get_tok_vec_str(embd_inp);
        // outstr += "\n";
        outstr += "[Debug: embd_inp="+std::to_string(embd_inp.size())+" n_past="+std::to_string(n_past)+" Context Size = " + std::to_string(current_context_tokens.size()) + "]";
        // outstr += "\n";
        // outstr += get_tok_vec_str(current_context_tokens);
        printf("%s\n\n", RemoveBell(outstr).c_str());
    }

    while (remaining_tokens > 0 && !early_abort)
    {
        gpt_vocab::id id = 0;
        // predict
        unsigned int embdsize = embd.size();
        //print progress
        if (!startedsampling)
        {
            real_n_processed = embd_inp.size();
            if(allow_regular_prints)
            {
                printf("\rProcessing Prompt%s (%d / %zu tokens)", (blasmode ? " [BATCH]" : ""), input_consumed, embd_inp.size());
            }
        }
        fflush(stdout);

        if (embdsize > 0)
        {
            bool evalres = false;
            if (file_format == FileFormat::GGML || file_format == FileFormat::GGHF || file_format == FileFormat::GGJT || file_format == FileFormat::GGJT_2)
            {
                evalres = (llama_v2_eval(llama_ctx_v2, embd.data(), embdsize, n_past, GetThreadsToUse(blasmode))==0);
            }
            else if(file_format == FileFormat::GGJT_3)
            {
                evalres = (llama_v3_eval(llama_ctx_v3, embd.data(), embdsize, n_past, GetThreadsToUse(blasmode))==0);
            }
            else if(file_format == FileFormat::GGUF_GENERIC)
            {
                if(use_guidance && embd.size()==1 && startedsampling)
                {
                    //eval for negative prompt
                    kcpp_embd_batch gbatch = kcpp_embd_batch(embd, guidance_n_past, use_mrope, false);
                    auto er = llama_decode(guidance_ctx, gbatch.batch);
                    if(er!=0)
                    {
                        printf("\nGenerate with Negative Prompt Failed! (code:%d)\n",er);
                    }
                    guidance_n_past += 1;
                }
                // friend.cpp: adaptive draft length; k == 0 means this round is a plain decode
                const bool friend_spec_round = embd.size()==1 && draft_ctx!=nullptr && draft_spec!=nullptr && remaining_tokens>1 && grammar==nullptr && startedsampling;
                friend_round_k = (friend_spec_round && friend_draft_adaptive) ? friend_tuner.choose() : speculative_chunk_amt;
                const auto friend_t_plain0 = std::chrono::steady_clock::now();
                if(embd.size()!=1 || draft_ctx==nullptr || draft_spec==nullptr || remaining_tokens<=1 || grammar!=nullptr || startedsampling==false || friend_round_k==0) //for large batch, or if no draft model, PP/TG as usual
                {
                    draft_used = false;
                    kcpp_embd_batch batch = kcpp_embd_batch(embd, n_past, use_mrope, draft_is_mtp);
                    int32_t decode_status = -1;
                    bool skipdecodelater = false;

                    //if running rnn model in smartcache mode, save progress a little bit before the final PP is done
                    //this helps solve token boundary mutation issues
                    if(draft_ctx==nullptr && embd.size()>1 && !startedsampling && input_consumed==embd_inp.size() && input_consumed>64)
                    {
                        if(kcpp_data->smartcache && is_recurrent && file_format==FileFormat::GGUF_GENERIC && current_context_tokens.size() > 32)
                        {
                            if(embd.size()<=48)
                            {
                                //directly snapshot for a small batch
                                smartcache_quick_snapshot();
                            }
                            else
                            {
                                skipdecodelater = true;
                                //decode until nearly done, then snapshot and decode the last 32
                                std::vector<std::vector<gpt_vocab::id>> parts = split_big_vector_in_two(embd,32);
                                int temp_past = n_past;
                                evalres = true;
                                for(int p=0;p<parts.size();++p)
                                {
                                    if(p==parts.size()-1)
                                    {
                                        smartcache_quick_snapshot();
                                    }
                                    std::vector<gpt_vocab::id> chunk = parts[p];
                                    kcpp_embd_batch smallbatch = kcpp_embd_batch(chunk, temp_past, use_mrope, draft_is_mtp);
                                    decode_status = kcpp_decode_main_and_spec(llama_ctx_v4, smallbatch.batch);
                                    if(p==0 && decode_status==1)
                                    {
                                        skipdecodelater = false;
                                        break; //big pp failed
                                    }
                                    evalres = (evalres && (decode_status==0));
                                    temp_past += chunk.size();
                                }
                            }
                        }
                    }

                    // friend.cpp: decode up to each planned checkpoint inside this batch, snapshot, continue
                    // drafters are fine here: each piece goes through kcpp_decode_main_and_spec like any
                    // prefill batch, and friend_cache_capture flushes dspark's staged features first
                    if(!skipdecodelater && friend_cache_on && is_recurrent && !startedsampling && embd.size()>1)
                    {
                        std::vector<int> cuts;
                        for(int cp : friend_checkpoints)
                        {
                            if(cp > n_past && cp < n_past + (int) embd.size())
                            {
                                cuts.push_back(cp);
                            }
                        }
                        if(!cuts.empty())
                        {
                            skipdecodelater = true;
                            evalres = true;
                            cuts.push_back(n_past + (int) embd.size());
                            int temp_past = n_past;
                            for(size_t c = 0; c < cuts.size(); ++c)
                            {
                                std::vector<gpt_vocab::id> chunk(embd.begin() + (temp_past - n_past), embd.begin() + (cuts[c] - n_past));
                                kcpp_embd_batch smallbatch = kcpp_embd_batch(chunk, temp_past, use_mrope, draft_is_mtp);
                                decode_status = kcpp_decode_main_and_spec(llama_ctx_v4, smallbatch.batch);
                                if(decode_status != 0)
                                {
                                    evalres = false;
                                    break;
                                }
                                temp_past = cuts[c];
                                if(c + 1 < cuts.size())
                                {
                                    // the tail checkpoint is generic; everything else is a turn boundary
                                    const bool is_tail = cuts[c] == friend_checkpoints.back() && cuts[c] == friend_n_past_after_ff + (int) embd_inp.size() - 32;
                                    friend_cache_capture(is_tail ? "checkpoint" : "turn", false);
                                }
                            }
                        }
                    }

                    if(!skipdecodelater)
                    {
                        decode_status = kcpp_decode_main_and_spec(llama_ctx_v4, batch.batch);
                        if(decode_status==1 && embd.size()>128)
                        {
                            printf("Couldn't find a big KV slot. Retry with smaller batch size of 128...\n");
                            std::vector<std::vector<gpt_vocab::id>> parts = split_big_vector(embd,128);
                            int temp_past = n_past;
                            evalres = true;
                            for(int p=0;p<parts.size();++p)
                            {
                                std::vector<gpt_vocab::id> chunk = parts[p];
                                kcpp_embd_batch smallbatch = kcpp_embd_batch(chunk, temp_past, use_mrope, draft_is_mtp);
                                int32_t decode_status2 = kcpp_decode_main_and_spec(llama_ctx_v4, smallbatch.batch);
                                if(debugmode==1 && !is_quiet)
                                {
                                    printf("Retry chunk: %zu at %d... status: %s\n",chunk.size(),temp_past,(decode_status2==0?"ok":"fail"));
                                }
                                evalres = (evalres && (decode_status2==0));
                                temp_past += chunk.size();
                            }
                        }
                        else
                        {
                            evalres = (decode_status==0);
                        }
                    }

                    if(friend_spec_round && friend_draft_adaptive)
                    {
                        llama_synchronize(llama_ctx_v4);
                        friend_tuner.record_plain(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - friend_t_plain0).count());
                    }
                } else { //individual tokens AND speculative is used (generation)
                    draft_used = true;
                    draft_results = speculative_decoding_eval_chunk(llama_ctx_v4, embd, n_past);
                    evalres = draft_results.draft_success;
                    if(debugmode==1 && !is_quiet)
                    {
                        if(!evalres)
                        {
                            kcpp_flush_log_output();
                        }
                        std::string draftedtoks = get_tok_vec_str(draft_results.draftids);
                        printf("\nDrafted %d Tokens: [%s]\n",draft_results.drafted_amount,draftedtoks.c_str());
                        fflush(stdout);
                    }
                }
            }
            else if(file_format==FileFormat::RWKV_1 || file_format==FileFormat::RWKV_2)
            {
                if (file_format == FileFormat::RWKV_1)
                {
                    evalres = rwkv_v2_eval(rwkv_ctx_v2, embd[0], rwkv_ctx_v2->state_in, rwkv_ctx_v2->state_out, rwkv_ctx_v2->logits_out);
                    if (evalres && rwkv_vocab.size() <= rwkv_v2_get_logits_buffer_element_count(rwkv_ctx_v2))
                    {
                        memcpy(logits.data(), rwkv_ctx_v2->logits_out, sizeof(float) * rwkv_vocab.size());
                        rwkv_ctx_v2->state_in = rwkv_ctx_v2->state_out;
                    }
                    else
                    {
                        evalres = false;
                    }
                }
                else
                {
                    if(embd.size()>1)
                    {
                        evalres = rwkv_eval_sequence(rwkv_ctx_v3, GetThreadsToUse(blasmode), (uint32_t*)embd.data(), embd.size(), rwkv_ctx_v3->state_in, rwkv_ctx_v3->state_out, rwkv_ctx_v3->logits_out);
                    }
                    else
                    {
                        bool ignoreLogits = (!startedsampling && ((int)embd_inp.size() > input_consumed + 2));
                        evalres = rwkv_eval(rwkv_ctx_v3, GetThreadsToUse(blasmode), embd[0], rwkv_ctx_v3->state_in, rwkv_ctx_v3->state_out, ignoreLogits?nullptr:rwkv_ctx_v3->logits_out);
                    }

                    if (evalres && rwkv_vocab.size() <= rwkv_get_logits_buffer_element_count(rwkv_ctx_v3))
                    {
                        memcpy(logits.data(), rwkv_ctx_v3->logits_out, sizeof(float) * rwkv_vocab.size());
                        rwkv_ctx_v3->state_in = rwkv_ctx_v3->state_out;
                    }
                    else
                    {
                        evalres = false;
                    }
                }
            }
            else if(file_format==FileFormat::GPT2_1)
            {
                evalres = legacy_gpt2_eval(gpt2_ctx_v1, GetThreadsToUse(blasmode), n_past, embd, logits, mem_per_token, file_format);
            }
            else if(file_format==FileFormat::GPT2_2 || file_format==FileFormat::GPT2_3)
            {
                evalres = gpt2_v2_eval(gpt2_ctx_v2, GetThreadsToUse(blasmode), n_past, embd, logits, mem_per_token, file_format);
            }
            else if(file_format==FileFormat::GPT2_4)
            {
                evalres = gpt2_eval(gpt2_ctx_v3, GetThreadsToUse(blasmode), n_past, embd, logits, mem_per_token, v3_use_scratch);
            }
            else if(file_format==FileFormat::NEOX_1 || file_format == FileFormat::NEOX_2 || file_format == FileFormat::NEOX_3 || file_format==FileFormat::NEOX_4 || file_format==FileFormat::NEOX_5)
            {
                evalres = gpt_neox_v2_eval(neox_ctx_v2, GetThreadsToUse(blasmode), n_past, embd, logits, mem_per_token);
            }
            else if(file_format==FileFormat::NEOX_6|| file_format==FileFormat::NEOX_7)
            {
                evalres = gpt_neox_eval(neox_ctx_v3, GetThreadsToUse(blasmode), n_past, embd, logits, mem_per_token, v3_use_scratch);
            }
            else if(file_format==FileFormat::GPTJ_1 || file_format==FileFormat::GPTJ_2)
            {
                evalres = legacy_gptj_eval(gptj_ctx_v1, GetThreadsToUse(blasmode), n_past, embd, logits, mem_per_token, file_format);
            }
            else if(file_format==FileFormat::GPTJ_3 || file_format==FileFormat::GPTJ_4)
            {
                evalres = gptj_v2_eval(gptj_ctx_v2, GetThreadsToUse(blasmode), n_past, embd, logits, mem_per_token);
            }
            else if(file_format==FileFormat::GPTJ_5)
            {
                evalres = gptj_eval(gptj_ctx_v3, GetThreadsToUse(blasmode), n_past, embd, logits, mem_per_token, v3_use_scratch);
            }
            else if(file_format==FileFormat::MPT_1)
            {
                evalres = mpt_eval(mpt_ctx_v3, GetThreadsToUse(blasmode), n_past, embd, logits, false, mem_per_token, v3_use_scratch);
            }
            else
            {
                printf("\nCannot find eval function\n");
            }

            if (!evalres)
            {
                kcpp_flush_log_output();
                fprintf(stderr, "\nFailed to predict at token position %d! Check your context buffer sizes!\n",n_past);
                fflush(stderr);
                media_composite_image_signature = ""; //force invalidate
                output.text = nullptr;
                output.status = 0;
                output.prompt_tokens = output.completion_tokens = 0;
                last_stop_reason = stop_reason::ERROR_ENCOUNTERED;
                output.stopreason = last_stop_reason;
                generation_finished = true;
                return output;
            }
            firstdecodedone = true;
            friend_logits_head_key = friend_active_profile.head_key;
        }

        n_past += embd.size();
        if(rnn_lifeboat_enabled && !rnn_lifeboat_attempted && !startedsampling && n_past >= rnn_lifeboat_target && input_consumed < (int)embd_inp.size())
        {
            // Attempt once per generation, even on failure, to avoid retrying an expensive save every batch.
            rnn_lifeboat_attempted = true;
            int lifeboat_slot = rnn_lifeboat_hard_reserved ? smartcache_quick_snapshot(rnn_lifeboat_slot_idx) : smartcache_quick_snapshot();
            if(lifeboat_slot >= 0 && !is_quiet)
            {
                printf("\n[SmartCache RNN Lifeboat: Saved %zu-token checkpoint into slot %d%s]\n",current_context_tokens.size(),lifeboat_slot,(rnn_lifeboat_hard_reserved ? "" : " (soft)"));
            }
        }
        embd.clear();

        if (!early_abort && (int)embd_inp.size() <= input_consumed) //if decoding was aborted, DO NOT perform any sampling
        {
            // out of user input, sample next token
            const float top_k = kcpp_data->top_k;
            const float top_p = kcpp_data->top_p;
            const float min_p = kcpp_data->min_p;
            const float temp = kcpp_data->temp;
            const float top_a = inputs.top_a;
            const float repeat_penalty = kcpp_data->repeat_penalty;
            const float presence_penalty = kcpp_data->presence_penalty;
            const float typical_p = kcpp_data->typical_p;
            const float tfs_z = kcpp_data->tfs_z;
            const float nsigma = kcpp_data->nsigma;
            const float dynatemp_range = kcpp_data->dynatemp_range;
            const float dynatemp_exponent = kcpp_data->dynatemp_exponent;
            const float smoothing_factor = kcpp_data->smoothing_factor;
            const float smoothing_curve = kcpp_data->smoothing_curve;
            const float adaptive_target = kcpp_data->adaptive_target;
            const float adaptive_decay = kcpp_data->adaptive_decay;

            if (!startedsampling)
            {
                startedsampling = true;
                // friend.cpp: not for standalone dspark -- begin() wipes the features the
                // prefill just staged (and any reused ones). Its state is kept in sync
                // with the target KV by kcpp_dspark_rewind and the prompt-reuse sync instead.
                if(draft_spec && !draft_is_dspark_standalone)
                {
                    llama_tokens prompt_tokens;
                    if(draft_is_mtp)
                    {
                        prompt_tokens.assign(current_context_tokens.begin(), current_context_tokens.end());
                    }
                    common_speculative_begin(draft_spec, 0, prompt_tokens);
                }
                process_time = timer_check();
                timer_start();
                if(allow_regular_prints)
                {
                    printf("\n");
                }

                // friend.cpp: an explicit pin always snapshots the processed prompt; otherwise
                // attention models snapshot when this request just prefilled a lot of tokens
                // (recurrent models checkpoint just below)
                if(friend_cache_on && file_format==FileFormat::GGUF_GENERIC)
                {
                    const bool pin = inputs.cache_pin_label && inputs.cache_pin_label[0];
                    const size_t prefilled = n_past > friend_n_past_after_ff ? (size_t)(n_past - friend_n_past_after_ff) : 0;
                    if(pin)
                    {
                        // under steer_from the processed prompt ends in steered positions:
                        // pin its base prefix once friend_enforce_kv_limit has cut them off
                        if(!friend_cache_capture(inputs.cache_pin_label, true) && friend_ctx_kv_limit != SIZE_MAX)
                        {
                            friend_pending_pin = inputs.cache_pin_label;
                        }
                    }
                    else if(!is_recurrent && prefilled >= friend_cache_capture_tokens && friend_idle_ms <= 0)
                    {
                        // with idle-time snapshots on, this would be redundant: the idle capture of
                        // prompt+response subsumes it, and a diverging next request stashes it anyway
                        friend_cache_capture("prefill", false);
                    }
                }
                 //if running rnn model in smartcache mode, save progress before each gen
                if((kcpp_data->smartcache || friend_cache_on) && is_recurrent && file_format==FileFormat::GGUF_GENERIC && current_context_tokens.size() > 32 && !(inputs.cache_pin_label && inputs.cache_pin_label[0]))
                {
                    if(rnn_reusable_slot_idx!=-1)
                    {
                        smartcache_quick_snapshot(rnn_reusable_slot_idx);
                    }
                    else
                    {
                        smartcache_quick_snapshot();
                    }
                }
            }

            const std::vector<llama_token> eog_tokens = GetEogIDs(file_format,n_vocab);
            float * logitsPtr;
            float lowestLogit = 0;
            int btsize = banned_token_ids.size();
            int tcpreventsize = toolcall_prevented_ids.size();

            //sample pending logits. usually only 1, unless speculative decoding
            int logits_to_sample = 1;
            int logits_sampled = 0;
            bool abort_draft = false;
            int draft_accepted_this_round = 0;
            if(draft_used)
            {
                logits_to_sample = draft_results.drafted_amount + 1;
            }
            while(logits_sampled<logits_to_sample && remaining_tokens>0 && !abort_draft && !early_abort)
            {
                if(logits_sampled>0)
                {
                    //this is not the first loop, so we need to increment some things
                    n_past += 1;
                }
                if(file_format == FileFormat::GGML || file_format == FileFormat::GGHF || file_format == FileFormat::GGJT || file_format == FileFormat::GGJT_2 || file_format == FileFormat::GGJT_3 || file_format == FileFormat::GGUF_GENERIC)
                {
                    if(file_format == FileFormat::GGUF_GENERIC)
                    {
                        if(draft_used)
                        {
                            logitsPtr = draft_results.actual_logits[logits_sampled];
                        }
                        else
                        {
                            logitsPtr = draft_is_mtp ? llama_get_logits_ith(llama_ctx_v4, -1) : llama_get_logits(llama_ctx_v4);
                        }
                    }
                    else if(file_format == FileFormat::GGJT_3)
                    {
                        logitsPtr = llama_v3_get_logits(llama_ctx_v3);
                    }
                    else
                    {
                        logitsPtr = llama_v2_get_logits(llama_ctx_v2);
                    }
                    lowestLogit = LowestLogit(logitsPtr,n_vocab);
                }
                else
                {
                    logitsPtr = logits.data(); //legacy rwkv, neox, gptj etc
                    lowestLogit = LowestLogit(logits);
                }

                if(!firstdecodedone && current_context_tokens.size()>0)
                {
                    if(loaded_latest_logits.size()>0)
                    {
                        if(debugmode==1 && !is_quiet)
                        {
                            printf("\nLoading %d saved logits...\n",loaded_latest_logits.size());
                        }
                        //first decode was not done. this can happen when reloading from a perfectly matched state.
                        //to prevent a catastrophic failure, we must prepare emergency logits for usage
                        logitsPtr = loaded_latest_logits.data();
                        lowestLogit = LowestLogit(logitsPtr,n_vocab);
                    }
                    else
                    {
                        printf("\nNo cached logits and we need them, emergency fallback with degraded quality...\n");
                        embd.clear();
                        embd.push_back(current_context_tokens[current_context_tokens.size()-1]);
                        break;
                    }
                }

                if(file_format == FileFormat::GGUF_GENERIC && use_guidance)
                {
                    sample_guidance(llama_ctx_v4, guidance_ctx, n_vocab, inputs.guidance_scale);
                }

                //handle token bans
                if (!inputs.allow_eos_token && !inputs.bypass_eos_token)
                {
                    // set the logit of the eos token to very low to avoid sampling it
                    for(int i=0;i<eog_tokens.size();++i)
                    {
                         logitsPtr[eog_tokens[i]] = lowestLogit;
                    }
                }
                if(btsize>0)
                {
                    for(int t=0;t<btsize;++t)
                    {
                        logitsPtr[banned_token_ids[t]]=lowestLogit;
                    }
                }
                bool tcpreventtoks = ((kcpp_data->n_predict - remaining_tokens)<3);
                if(tcpreventsize>0 && tcpreventtoks && std::count(concat_output.begin(), concat_output.end(), '[')<=1)
                {
                    for(int t=0;t<tcpreventsize;++t)
                    {
                        logitsPtr[toolcall_prevented_ids[t]]=lowestLogit;
                    }
                }

                //handle temp bans from antislop
                if (antislop_banned_token_ids.find(n_past) != antislop_banned_token_ids.end()) {
                    std::vector<int>& bans = antislop_banned_token_ids[n_past];
                    for(int t=0;t<bans.size();++t)
                    {
                        logitsPtr[bans[t]]=lowestLogit;
                    }
                }

                id = SampleLogits(logitsPtr, nctx, n_vocab, last_n_size, repeat_penalty, kcpp_data->rep_pen_slope, presence_penalty,
                top_k, top_a, top_p, min_p, typical_p, tfs_z, nsigma, temp, rng,
                kcpp_data->mirostat, kcpp_data->mirostat_tau, kcpp_data->mirostat_eta,
                kcpp_data->dry_multiplier, kcpp_data->dry_base,
                kcpp_data->dry_allowed_length, kcpp_data->dry_penalty_last_n, kcpp_data->xtc_threshold, kcpp_data->xtc_probability,
                sampler_order, grammar, dynatemp_range, dynatemp_exponent, smoothing_factor, smoothing_curve, adaptive_target, adaptive_decay,
                thinking_start_sequence, thinking_end_sequence, thinking_end_phrase_toksleft, kcpp_data->reasoning_budget,
                sampler_rng.get());

                if(draft_used)
                {
                    if(logits_sampled < draft_results.drafted_amount)
                    {
                        int32_t draftedid = draft_results.draftids[logits_sampled];
                        if(debugmode==1 && !is_quiet)
                        {
                            std::string drafttok = FileFormatTokenizeID(draftedid, file_format, true);
                            std::string realtok = FileFormatTokenizeID(id, file_format, true);
                            printf("(Draft %d/%d): Predicted=%d (%s), Actual=%d (%s) [%s]\n",(logits_sampled+1),draft_results.drafted_amount,draftedid,drafttok.c_str(),id,realtok.c_str(),(draftedid==id?"PASS":"FAIL"));
                        }
                        if(draftedid!=id) //draft mismatch, abort
                        {
                            draft_failures += 1;
                            abort_draft = true;
                        } else {
                            draft_successes += 1;
                            draft_accepted_this_round += 1;
                        }
                    }
                    else if(debugmode==1 && !is_quiet)
                    {
                        std::string realtok = FileFormatTokenizeID(id, file_format, true);
                        printf("(Draft Bonus): Actual=%d (%s)\n",id,realtok.c_str());
                    }
                }

                if (!last_n_tokens.empty())
                {
                    last_n_tokens.erase(last_n_tokens.begin());
                }
                last_n_tokens.push_back(id);
                current_context_tokens.push_back(id);

                // add it to the context
                embd.clear();
                embd.push_back(id);

                // decrement remaining sampling budget
                --remaining_tokens;

                for (auto eid : embd)
                {
                    std::string tokenizedstr = FileFormatTokenizeID(eid, file_format, inputs.render_special);
                    bool found_eog = std::find(eog_tokens.begin(), eog_tokens.end(), eid) != eog_tokens.end();
                    if(!inputs.render_special && (found_eog || VecContainsIntVal(special_stop_sequence,id))) //extra filter to avoid unwanted special tokens
                    {
                        tokenizedstr = ""; //prevent render
                    }

                    delayed_generated_tokens.push_back(tokenizedstr);
                    while(delayed_generated_tokens.size() > delayed_generated_tokens_limit && delayed_generated_tokens.size() > 0)
                    {
                        concat_output_mtx.lock();
                        generated_tokens.push_back(delayed_generated_tokens[0]);
                        concat_output += delayed_generated_tokens[0];
                        concat_output_mtx.unlock();
                        delayed_generated_tokens.pop_front();
                    }
                }

                if (startedsampling && allow_regular_prints)
                {
                    printf("\rGenerating (%d / %d tokens)", (kcpp_data->n_predict - remaining_tokens), kcpp_data->n_predict);
                    fflush(stdout);
                }
                if(debugmode==1 && !is_quiet && top_picks_history.size()>0)
                {
                    printf(" [");
                    bool firstloop = true;
                    TopPicksData toppick = top_picks_history[top_picks_history.size()-1];
                    std::string topstr = toppick.selected_token;
                    ::utreplace(topstr, "\n", "\\n");
                    printf("(%s <%d> %.2f%%)", RemoveBell(topstr).c_str(), toppick.selected_tokenid, toppick.selected_probability*100);
                    int maxtoshow = (toppick.tokenid.size()>4?4:toppick.tokenid.size()); //hardcode limit even if we have more logprobs_max
                    for (int i=0;i<maxtoshow;++i)
                    {
                        if(toppick.tokenid[i]==toppick.selected_tokenid)
                        {
                            continue;
                        }
                        printf(" ");
                        std::string tokenizedstr = toppick.tokens[i];
                        ::utreplace(tokenizedstr, "\n", "\\n");
                        printf("(%s %.2f%%)", RemoveBell(tokenizedstr).c_str(), toppick.p[i]*100);
                    }
                    printf("]\n");
                }

                //anti slop detection
                if (banned_phrases.size() > 0)
                {
                    std::string scanstr = "";
                    for (int i = 0; i < delayed_generated_tokens.size(); ++i)
                    {
                        scanstr += delayed_generated_tokens[i];
                    }
                    scanstr = toLowerCase(scanstr);
                    for (const auto &matched : banned_phrases)
                    {
                        std::string matched_lower = toLowerCase(matched);
                        if (scanstr.find(matched_lower) != std::string::npos)
                        {
                            //find the position in the string that contains all necessary tokens
                            std::string checkstr = "";
                            int rewind_amt = 0;
                            for (int i = delayed_generated_tokens.size() - 1; i >= 0; --i)
                            {
                                checkstr = delayed_generated_tokens[i] + checkstr;
                                ++rewind_amt;
                                if (toLowerCase(checkstr).find(matched_lower) != std::string::npos)
                                {
                                    break;
                                }
                            }
                            if (rewind_amt > 0 && (current_context_tokens.size() - rewind_amt) > 0)
                            {
                                int last_tok = current_context_tokens[current_context_tokens.size() - rewind_amt];

                                bool rwok = ContextRewind(embd, current_context_tokens, n_past, last_n_tokens, rewind_amt);

                                //immediately terminate drafting if used
                                abort_draft = true;

                                if(rwok)
                                {
                                    delayed_generated_tokens.resize(delayed_generated_tokens.size() - rewind_amt);

                                    // Check if the key exists
                                    int banindex = n_past+1;
                                    if (antislop_banned_token_ids.find(banindex) == antislop_banned_token_ids.end()) {
                                        antislop_banned_token_ids[banindex] = std::vector<int>();
                                    }
                                    std::vector<int>& current_ids = antislop_banned_token_ids[banindex];
                                    current_ids.push_back(last_tok);

                                    if (allow_regular_prints && debugmode == 1)
                                    {
                                        auto match_clean = matched;
                                        replace_all(match_clean, "\n", "\\n");
                                        printf("\n(Banned Phrase Detected: %s - Add ID %d to banlist at index %d, and rewinding %d tokens)\n", match_clean.c_str(), last_tok, banindex, rewind_amt);
                                    }

                                }
                                break;
                            }
                        }
                    }
                }

                if(!early_abort)
                {
                    bool found_eog = std::find(eog_tokens.begin(), eog_tokens.end(), id) != eog_tokens.end();
                    if(!inputs.bypass_eos_token && inputs.allow_eos_token && found_eog)
                    {
                        if(allow_regular_prints)
                        {
                            printf("\n(EOS token triggered! ID:%d)",id);
                        }
                        early_abort = true;
                        last_stop_reason = stop_reason::EOS_TOKEN_HIT;
                    }
                }

                if(!early_abort)
                {
                    for (const auto &matched : special_stop_sequence)
                    {
                        if(id==matched)
                        {
                            if(allow_regular_prints)
                            {
                                printf("\n(Special Stop Token Triggered! ID:%d)",matched);
                            }
                            early_abort = true;
                            last_stop_reason = stop_reason::EOS_TOKEN_HIT;
                            break;
                        }
                    }
                }

                if(!early_abort)
                {
                    for (const auto &matched : stop_sequence)
                    {
                        if (concat_output.find(matched) != std::string::npos)
                        {
                            early_abort = true;
                            if(allow_regular_prints)
                            {
                                auto match_clean = matched;
                                replace_all(match_clean, "\n", "\\n");
                                printf("\n(Stop sequence triggered: %s)", match_clean.c_str());
                            }
                            last_stop_reason = stop_reason::CUSTOM_STOPPER;
                            break;
                        }
                    }
                }

                logits_sampled += 1;
            }

            bool mtp_recovered_from_checkpoint = false;
            if(draft_used && draft_is_mtp && abort_draft && mtp_uses_spec_checkpoint && !mtp_spec_ckpt.empty())
            {
                const size_t replay_count = std::min(draft_results.verify_tokens.size(), (size_t) draft_accepted_this_round + 1);

                mtp_spec_ckpt.load_tgt(llama_ctx_v4, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                if(draft_ctx)
                {
                    mtp_spec_ckpt.load_dft(draft_ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }

                if(replay_count > 0)
                {
                    std::vector<int32_t> replay_tokens(
                        draft_results.verify_tokens.begin(),
                        draft_results.verify_tokens.begin() + replay_count);
                    kcpp_embd_batch replay_batch = kcpp_embd_batch(replay_tokens, draft_results.verify_n_past, use_mrope, true);
                    const int32_t replay_status = kcpp_decode_main_and_spec(llama_ctx_v4, replay_batch.batch);
                    if(replay_status != 0)
                    {
                        printf("\nERROR: MTP speculative checkpoint replay failed! (code:%d)\n", replay_status);
                        output.text = nullptr;
                        output.status = 0;
                        output.prompt_tokens = output.completion_tokens = 0;
                        last_stop_reason = stop_reason::ERROR_ENCOUNTERED;
                        output.stopreason = last_stop_reason;
                        generation_finished = true;
                        return output;
                    }
                    n_past = draft_results.verify_n_past + replay_tokens.size();
                }

                mtp_recovered_from_checkpoint = true;
            }

            if(draft_used && draft_spec)
            {
                common_speculative_accept(draft_spec, 0, draft_accepted_this_round);
                if(friend_draft_adaptive && draft_results.drafted_amount > 0)
                {
                    friend_tuner.record_draft(draft_results.drafted_amount, draft_accepted_this_round, draft_results.draft_ms, draft_results.verify_ms);
                }
            }

            //if we have somehow skipped ahead (e.g drafting), ensure that all tokens after npast are purged
            if (file_format == FileFormat::GGUF_GENERIC && draft_used && !mtp_recovered_from_checkpoint)
            {
                llama_memory_seq_rm(llama_get_memory(llama_ctx_v4), 0, n_past, -1);
                if (draft_ctx) {
                    llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, n_past, -1);
                }
                kcpp_dspark_rewind(n_past); //friend.cpp: drop features of the rejected tail too
            }

            fflush(stdout);
        }
        else if(!early_abort) //do not ingest prompt if aborted!
        {
            // some user input remains from prompt or interaction, forward it to processing
            while ((int)embd_inp.size() > input_consumed)
            {
                int currtoken = embd_inp[input_consumed];
                int curr_media_index = kcpp_media_index_from_token(currtoken);
                if(curr_media_index >= 0) //special media token hit
                {
                    if(!media_embds_built) //this should never happen! however, handle it anyway
                    {
                        PrepareMediaEmbds(nctx, media_intro, media_outro);
                        media_embds_built = true;
                        printf("\nSomehow media embeds was not prepared (maybe no fast forward), rebuilding it...\n");
                    }

                    //if partial batch, dispatch existing first
                    if(embd.size()>0)
                    {
                        break;
                    }
                    else
                    {
                        //batch is empty, do image processing
                        int mediatokenscounted = 0;
                        int mediatokensevaled = 0;
                        int introsize = media_intro.size();
                        int outrosize = media_outro.size();
                        while(input_consumed < embd_inp.size() && embd_inp[input_consumed]==currtoken)
                        {
                            if (!last_n_tokens.empty())
                            {
                                last_n_tokens.erase(last_n_tokens.begin());
                            }
                            last_n_tokens.push_back(currtoken);
                            current_context_tokens.push_back(currtoken);
                            ++input_consumed;
                            ++mediatokenscounted;
                        }
                        bool include_media_header = false;
                        if(curr_media_index == 0 && curr_media_index < (int) media_object_token_counts.size())
                        {
                            include_media_header = (mediatokenscounted == media_object_token_counts[curr_media_index] + introsize + outrosize);
                        }
                        if(curr_media_index < (int) media_objects.size())
                        {
                            //note: no handling for draft_ctx as we don't support vision for it
                            if(include_media_header && introsize>0)
                            {
                                //added at the start of everything
                                kcpp_embd_batch batch = kcpp_embd_batch(media_intro, n_past, use_mrope, false);
                                auto evr = llama_decode(llama_ctx_v4, batch.batch);
                                if(evr!=0)
                                {
                                    printf("\nError when appending media intro: %d\n",evr);
                                }
                                else
                                {
                                    printf("\rProcessing Media Intro (%d tokens)",introsize);
                                }
                                n_past += introsize;
                                mediatokensevaled += introsize;
                            }

                            int start_size = media_objects[curr_media_index].chunk_start_seq.size();
                            if (start_size > 0) {
                                //add a separator between each image
                                kcpp_embd_batch batch = kcpp_embd_batch(media_objects[curr_media_index].chunk_start_seq, n_past, use_mrope, false);
                                auto evr = llama_decode(llama_ctx_v4, batch.batch);
                                if(evr!=0)
                                {
                                    printf("\nError when appending media separator: %d\n",evr);
                                }
                                else
                                {
                                    printf("\rProcessing Media Start Separator (%d tokens)",start_size);
                                }
                                n_past += start_size;
                                mediatokensevaled += start_size;
                            }

                            for(int j=0;j<media_objects[curr_media_index].mediachunks.size();++j)
                            {
                                media_chunk chunk = media_objects[curr_media_index].mediachunks[j];
                                if(allow_regular_prints)
                                {
                                    printf("\rProcessing Media Embedding %d (%d tokens)",(curr_media_index+1), chunk.clp_image_tokens);
                                }
                                bool err = kcpp_eval_media(llama_ctx_v4,chunk,kcpp_data->n_batch,&n_past);
                                mediatokensevaled += chunk.clp_image_tokens;
                                if(!err)
                                {
                                    media_composite_image_signature = ""; //force invalidate
                                    fprintf(stderr, "\nFailed to eval media tokens at %d!\n",n_past);
                                    output.text = nullptr;
                                    output.status = 0;
                                    output.prompt_tokens = output.completion_tokens = 0;
                                    last_stop_reason = stop_reason::ERROR_ENCOUNTERED;
                                    output.stopreason = last_stop_reason;
                                    generation_finished = true;
                                    return output;
                                }
                            }

                            int end_size = media_objects[curr_media_index].chunk_end_seq.size();
                            if (end_size > 0) {
                                //add a separator between each image
                                kcpp_embd_batch batch = kcpp_embd_batch(media_objects[curr_media_index].chunk_end_seq, n_past, use_mrope, false);
                                auto evr = llama_decode(llama_ctx_v4, batch.batch);
                                if(evr!=0)
                                {
                                    printf("\nError when appending media separator: %d\n",evr);
                                }
                                else
                                {
                                    printf("\rProcessing Media End Separator (%d tokens)",end_size);
                                }
                                n_past += end_size;
                                mediatokensevaled += end_size;
                            }
                        }
                        if(include_media_header && media_objects.size()>0 && outrosize>0)
                        {
                            //added after all media but before prompt
                            kcpp_embd_batch batch = kcpp_embd_batch(media_outro, n_past, use_mrope, false);
                            auto evr = llama_decode(llama_ctx_v4, batch.batch);
                            if(evr!=0)
                            {
                                printf("\nError when appending media outro: %d\n",evr);
                            }
                            else
                            {
                                printf("\rProcessing Media Outro (%d tokens)",outrosize);
                            }
                            n_past += outrosize;
                            mediatokensevaled += outrosize;
                        }
                        if(mediatokenscounted!=mediatokensevaled)
                        {
                            media_composite_image_signature = ""; //force invalidate
                            fprintf(stderr, "\nMedia tokens mismatch at %d! (%d vs %d tokens)\n",n_past,mediatokenscounted,mediatokensevaled);
                            output.text = nullptr;
                            output.status = 0;
                            output.prompt_tokens = output.completion_tokens = 0;
                            last_stop_reason = stop_reason::ERROR_ENCOUNTERED;
                            output.stopreason = last_stop_reason;
                            generation_finished = true;
                            return output;
                        }
                    }
                }
                else
                {
                    embd.push_back(currtoken);
                    if (!last_n_tokens.empty())
                    {
                        last_n_tokens.erase(last_n_tokens.begin());
                    }
                    last_n_tokens.push_back(currtoken);
                    current_context_tokens.push_back(currtoken);
                    ++input_consumed;
                    if ((int)embd.size() >= kcpp_data->n_batch)
                    {
                        break;
                    }
                }

            }
        }
    }

    //flush any remaining delayed tokens
    while(delayed_generated_tokens.size() > 0)
    {
        concat_output_mtx.lock();
        generated_tokens.push_back(delayed_generated_tokens[0]);
        concat_output += delayed_generated_tokens[0];
        concat_output_mtx.unlock();
        delayed_generated_tokens.pop_front();
    }

    //if running rnn model in smartcache mode, save progress after each gen
    // if((kcpp_data->smartcache || friend_cache_on) && is_recurrent && file_format==FileFormat::GGUF_GENERIC && current_context_tokens.size() > 32)
    // {
    //     smartcache_quick_snapshot();
    // }

    if(debugmode==1 && !is_quiet && file_format == FileFormat::GGUF_GENERIC)
    {
        printf("\n");
        llama_perf_context_print(llama_ctx_v4);
    }

    gen_time = timer_check();
    float pt1 = (process_time*1000.0/(embd_inp.size()==0?1:embd_inp.size()));
    float processed_tps = (pt1>0?(1000.0/pt1):0);
    int real_n_generated = kcpp_data->n_predict-remaining_tokens;
    float pt2 = (gen_time*1000.0/(real_n_generated<=0?1:real_n_generated));
    float generated_tps = (pt2>0?(1000.0/pt2):0);
    float total_time = (init_time + process_time + gen_time);
    printf("\n[%s] CtxLimit:%d/%d, Init:%.2fs, Processed:%d in %.2fs (%.2fT/s), Generated:%d/%d in %.2fs (%.2fT/s), Total:%.2fs",
    get_timestamp_str().c_str(),(int)current_context_tokens.size(),(int)nctx, init_time, real_n_processed, process_time, processed_tps, real_n_generated, kcpp_data->n_predict, gen_time, generated_tps, total_time);

    if(debugmode==1 && !is_quiet && (draft_successes+draft_failures)>0)
    {
        printf("\n(Draft Results - Success:%d, Failure:%d)",draft_successes,draft_failures);
    }
    if(check_slowness && generated_tps<2.0f && real_n_generated>1)
    {
        check_slowness = false;
        if(!is_quiet)
        {
            printf("\n======\nNote: Your generation speed appears rather slow. You can try relaunching KoboldCpp with the high priority toggle (or --highpriority) to see if it helps.\n======\n");
        }
    }
    fflush(stdout);
    output.status = 1;
    int finaltokcount = (int)current_context_tokens.size()-real_n_generated;
    output.prompt_tokens = (finaltokcount<0?0:finaltokcount);
    output.completion_tokens = real_n_generated;
    output.stopreason = last_stop_reason;
    last_eval_time = pt2;
    last_process_time = pt1;
    last_token_count = real_n_generated;
    last_input_count = (finaltokcount<0?0:finaltokcount);
    last_seed = kcpp_data->seed;
    last_draft_failed = draft_failures;
    last_draft_success = draft_successes;
    total_gens += 1;
    concat_output_mtx.lock();
    concat_output_reader_copy_res = concat_output;
    concat_output_mtx.unlock();
    output.text = concat_output_reader_copy_res.c_str();
    generation_finished = true;
    return output;
}

size_t gpttype_calc_new_state_kv()
{
    if(kcpp_data==nullptr)
    {
        return 0;
    }
    if(file_format == FileFormat::GGUF_GENERIC)
    {
        size_t s1 = llama_state_get_size(llama_ctx_v4);
        if(draft_ctx)
        {
            size_t s2 = llama_state_get_size(draft_ctx);
            s1 += s2;
        }
        return s1;
    }
    return 0;
}
size_t gpttype_calc_old_state_kv(int slot)
{
    return savestates[slot].current_savestate_size + savestates[slot].current_draft_savestate_size;
}
size_t gpttype_calc_old_state_tokencount(int slot)
{
    return savestates[slot].savestate_context_tokens.size();
}
size_t gpttype_calc_new_state_tokencount()
{
    return current_context_tokens.size();
}
size_t gpttype_save_state_kv(int slot)
{
    if(kcpp_data==nullptr || !smartcache_slot_in_range(slot))
    {
        return 0;
    }
    if(file_format == FileFormat::GGUF_GENERIC)
    {
        auto & state = savestates[slot];
        // Invalidate before reusing buffers. Publish the sizes only after the entire save succeeds.
        state.current_savestate_size = 0;
        state.current_draft_savestate_size = 0;
        state.savestate_context_tokens.clear();
        state.latest_logits.clear();
        state.media_signature.clear();
        state.last_used = 0;
        state.current_savestate_buffer.clear();
        state.current_draft_savestate_buffer.clear();

        try {
            auto save_context = [](llama_context * ctx, std::vector<uint8_t> & buffer) -> size_t {
                const size_t size = llama_state_get_size(ctx);
                if(size == 0)
                {
                    return 0;
                }
                if(buffer.capacity() < size + 512)
                {
                    buffer = std::vector<uint8_t>(size + 512);
                }
                else
                {
                    buffer.resize(size + 512);
                }
                return llama_state_get_data(ctx, buffer.data(), size) == size ? size : 0;
            };
            const size_t main_size = save_context(llama_ctx_v4, state.current_savestate_buffer);
            if(main_size == 0)
            {
                fprintf(stderr, "KV Save State %d: Target save failed; snapshot invalidated.\n", slot);
                return 0;
            }
            if(draft_ctx && draft_is_dspark_standalone && draft_spec)
            {
                // friend.cpp: dspark keeps not-yet-drafted target features outside the
                // drafter KV; commit them so the drafter snapshot covers the same
                // prefix as the target snapshot (restored via friend_resync on load).
                common_speculative_friend_flush(draft_spec, 0);
            }
            const size_t draft_size = draft_ctx ? save_context(draft_ctx, state.current_draft_savestate_buffer) : 0;
            if(draft_ctx && draft_size == 0)
            {
                fprintf(stderr, "KV Save State %d: Draft save failed; snapshot invalidated.\n", slot);
                return 0;
            }

            float * lgptr = (draft_is_mtp ? llama_get_logits_ith(llama_ctx_v4, -1) : llama_get_logits(llama_ctx_v4));
            if(lgptr == nullptr)
            {
                fprintf(stderr, "KV Save State %d: No logits; snapshot invalidated.\n", slot);
                return 0;
            }
            state.latest_logits.assign(lgptr,lgptr+n_vocab);
            state.savestate_context_tokens = current_context_tokens;
            state.media_signature = media_composite_image_signature;
            state.kv_key = friend_ctx_kv_key;              // friend.cpp: LoRA/steering identity of this KV
            state.logits_head_key = friend_logits_head_key; // friend.cpp: head that produced latest_logits
            int maxedpos = llama_memory_seq_pos_max(llama_get_memory(llama_ctx_v4),0);
            //kcpp: so maxedpos appears to always be equal to ctx tokens - 2, if savestate_ctx_tokens > maxedpos + 2 then trim excess
            if(maxedpos > 0 && savestates[slot].savestate_context_tokens.size() > maxedpos + 2)
            {
                //dirty hack for the memory actually being off, correct the state
                if(debugmode==1 && !is_quiet)
                {
                    printf("\nSaveState inconsistency fix, trimming from %d to %d\n",savestates[slot].savestate_context_tokens.size(),maxedpos+2);
                }
                while(savestates[slot].savestate_context_tokens.size() > maxedpos+2)
                {
                    savestates[slot].savestate_context_tokens.pop_back();
                }
            }
            state.current_savestate_size = main_size;
            state.current_draft_savestate_size = draft_size;
            touch_slot(slot);
            printf("\nKV Save State %d: Created SaveState of %zu tokens, costing %zu MB.\n",slot,state.savestate_context_tokens.size(),main_size/(1024*1024));
            if(draft_ctx)
            {
                printf("\nKV Save State %d: Created DraftSaveState of %zu tokens, costing %zu MB.\n",slot,state.savestate_context_tokens.size(),draft_size/(1024*1024));
            }
            return main_size + draft_size;
        } catch (const std::bad_alloc&) {
            state.savestate_context_tokens.clear();
            state.latest_logits.clear();
            state.media_signature.clear();
            fprintf(stderr, "KV Save State %d: Allocation failed; snapshot invalidated.\n", slot);
            return 0;
        }
    }
    return 0;
}
bool gpttype_load_state_kv(int slot)
{
    if(kcpp_data==nullptr || !smartcache_slot_usable(slot))
    {
        return false;
    }
    if(file_format == FileFormat::GGUF_GENERIC)
    {
        auto & state = savestates[slot];
        auto failed_restore = [&]() {
            state.current_savestate_size = 0;
            state.current_draft_savestate_size = 0;
            state.savestate_context_tokens.clear();
            state.latest_logits.clear();
            state.media_signature.clear();
            state.last_used = 0;
            llama_memory_clear(llama_get_memory(llama_ctx_v4),true);
            if(draft_ctx)
            {
                llama_memory_clear(llama_get_memory(draft_ctx),true);
            }
            n_past = 0;
            current_context_tokens.clear();
            loaded_latest_logits.clear();
            smartcontext.clear();
            std::fill(last_n_tokens.begin(), last_n_tokens.end(), 0);
            fprintf(stderr, "KV Load SaveState %d: Restore failed; context reset for full prompt processing.\n", slot);
            return false;
        };
        try
        {
            // Allocate metadata before mutating live memory; commit it only after both restores succeed.
            auto restored_tokens = state.savestate_context_tokens;
            auto restored_logits = state.latest_logits;
            llama_memory_clear(llama_get_memory(llama_ctx_v4),true);
            if(llama_state_set_data(llama_ctx_v4, state.current_savestate_buffer.data(), state.current_savestate_size) != state.current_savestate_size)
            {
                return failed_restore();
            }
            if(draft_ctx)
            {
                llama_memory_clear(llama_get_memory(draft_ctx),true);
                if(llama_state_set_data(draft_ctx, state.current_draft_savestate_buffer.data(), state.current_draft_savestate_size) != state.current_draft_savestate_size)
                {
                    return failed_restore();
                }
            }
            if(draft_is_dspark_standalone && draft_spec)
            {
                // friend.cpp: the staged features belong to the context being replaced.
                // Re-derive dspark's covered prefix from the restored drafter KV (or start
                // from nothing if this slot has no drafter snapshot); any shortfall versus
                // the target is re-primed by the prompt-reuse sync before the prefill.
                if(state.current_draft_savestate_size>0)
                {
                    common_speculative_friend_resync(draft_spec, 0);
                }
                else
                {
                    llama_memory_clear(llama_get_memory(draft_ctx),true);
                    common_speculative_friend_rewind(draft_spec, 0, 0);
                }
            }
            current_context_tokens = std::move(restored_tokens);
            loaded_latest_logits = std::move(restored_logits);
            friend_ctx_kv_key = state.kv_key; // friend.cpp: the restored KV's adapter identity
            // friend.cpp: stored logits are only valid for the head that produced them
            loaded_latest_logits_head_key = state.logits_head_key;
            if(loaded_latest_logits_head_key != friend_active_profile.head_key)
            {
                loaded_latest_logits.clear();
            }
            printf("\nKV Load SaveState %d: Restored KV with %zu tokens.\n", slot,current_context_tokens.size());
            if(draft_ctx)
            {
                printf("\nKV Load DraftSaveState %d: Restored KV with %zu tokens.\n", slot,current_context_tokens.size());
            }
            touch_slot(slot);
            return true;
        } catch (const std::bad_alloc&) {
            return failed_restore();
        }
    }
    return false;
}
bool gpttype_clear_state_kv(bool shrink)
{
    if(kcpp_data==nullptr)
    {
        return false;
    }
    if(file_format == FileFormat::GGUF_GENERIC)
    {
        for(int slot=0;slot<savestate_limit;++slot)
        {
            if (!savestates[slot].current_savestate_buffer.empty()) {
                printf("\nKV Clear SaveState %d: Freed %zu MB.\n",slot, savestates[slot].current_savestate_size / (1024 * 1024));
                savestates[slot].current_savestate_buffer.clear();
                if(shrink)
                {
                    savestates[slot].current_savestate_buffer.shrink_to_fit();
                }
                savestates[slot].savestate_context_tokens.clear();
                savestates[slot].current_savestate_size = 0;
                savestates[slot].media_signature = "";
                // Failed saves/restores can leave a draft buffer with an invalidated size.
                if(!savestates[slot].current_draft_savestate_buffer.empty())
                {
                    savestates[slot].current_draft_savestate_buffer.clear();
                    if(shrink)
                    {
                        savestates[slot].current_draft_savestate_buffer.shrink_to_fit();
                    }
                    savestates[slot].current_draft_savestate_size = 0;
                }
                savestates[slot].last_used = 0;
            }
        }
        return true;
    }
    return false;
}
void touch_slot(int slot) //update the slot's last used time and nothing else
{
    auto timenow = std::chrono::system_clock::now();
    auto timestamp = std::chrono::duration_cast<std::chrono::seconds>(timenow.time_since_epoch()).count();
    savestates[slot].last_used = timestamp;
}
int get_identical_existing_slot() //returns slot number of slot containing exactly the same data, or -1 if nothing
{
    int64_t slotage = INT64_MAX; // Initialize with maximum possible value
    int slotid = -1;
    int currctxsize = current_context_tokens.size();
    for(int i=0;i<savestate_limit;++i)
    {
        if(smartcache_slot_usable(i) && savestates[i].savestate_context_tokens.size() == currctxsize && savestates[i].media_signature==media_composite_image_signature && savestates[i].kv_key==friend_ctx_kv_key) // friend.cpp: same adapter identity
        {
            bool is_identical = true;
            const auto& slot_tokens = savestates[i].savestate_context_tokens;
            for (size_t j = 0; j < currctxsize; ++j)
            {
                if (slot_tokens[j] != current_context_tokens[j])
                {
                    is_identical = false;
                    break;
                }
            }

            if (is_identical)
            {
                slotid = i;
                break;
            }
        }
    }
    return slotid;
}

int get_oldest_slot(int excludeSlotId)
{
    int64_t slotage = INT64_MAX; // Initialize with maximum possible value
    int slotid = -1;
    for(int i=0;i<savestate_limit;++i)
    {
        if(i==excludeSlotId || (rnn_lifeboat_hard_reserved && i==rnn_lifeboat_slot_idx))
        {
            continue;
        }
        if(savestates[i].last_used <= slotage)
        {
            slotage = savestates[i].last_used;
            slotid = i;
        }
    }
    return slotid;
}


// --- friend.cpp: continuation scoring (/api/extra/score) ---------------------------------
// Request JSON (built by koboldcpp.py):
//   {"prompt": "...", "continuations": ["\nKiko:", [128000, 42], ...], "adapter_profile": "<spec>"}
// A string continuation is tokenized on its own (no BOS) and appended to the prompt's tokens,
// so pick prompt/continuation boundaries the tokenizer doesn't merge across (e.g. end the
// prompt with "\n" and start the continuation with the name); token-id arrays are taken as-is.
// Response: {"prompt_tokens", "cached_tokens", "results": [{"continuation", "tokens", "pieces",
// "logprobs", "sum"}], "seconds"} or {"error": "..."}.
//
// The prompt's KV is reused (and left behind for reuse) exactly as for a generation with the
// same prompt and profile -- retained batch slots, shared sequences, the prompt cache, the
// live single-user context -- so a score after (or before) a generation on the same
// transcript only evaluates what differs. The continuations' own KV never outlives the call.
static bool friend_score_parse(const nlohmann::json & req, std::vector<std::string> & texts,
                               std::vector<std::vector<llama_token>> & conts, std::string & err)
{
    if(!req.contains("continuations") || !req["continuations"].is_array() || req["continuations"].empty())
    {
        err = "'continuations' must be a non-empty list";
        return false;
    }
    if(req["continuations"].size() > 256)
    {
        err = "at most 256 continuations per request";
        return false;
    }
    for(const auto & c : req["continuations"])
    {
        std::vector<llama_token> toks;
        if(c.is_string())
        {
            std::vector<int> t;
            TokenizeString(c.get<std::string>(), t, file_format, false);
            toks.assign(t.begin(), t.end());
            texts.push_back(c.get<std::string>());
        }
        else if(c.is_array())
        {
            for(const auto & v : c)
            {
                if(!v.is_number_integer() || v.get<long long>() < 0 || v.get<long long>() >= n_vocab)
                {
                    err = "token-id continuations must hold valid token ids";
                    return false;
                }
                toks.push_back((llama_token) v.get<int>());
            }
            std::string joined;
            for(llama_token t : toks) joined += FileFormatTokenizeID(t, file_format, true);
            texts.push_back(joined);
        }
        else
        {
            err = "each continuation must be a string or a list of token ids";
            return false;
        }
        if(toks.empty())
        {
            err = "a continuation tokenized to nothing";
            return false;
        }
        conts.push_back(std::move(toks));
    }
    return true;
}

// Tokenize a prompt the way a generation request would (same format adjustments, BOS and
// memory handling), so scoring and generation agree on tokens and therefore on KV reuse.
static std::vector<llama_token> friend_tokenize_like_generation(std::string prompt)
{
    std::string memory;
    ApplyPromptFormatAdjustments(memory, prompt);
    std::vector<int> toks, mem;
    TokenizeString(prompt, toks, file_format, add_bos_token);
    if(toks.empty()) TokenizeString("", toks, file_format, add_bos_token);
    if(!memory.empty()) TokenizeString(memory, mem, file_format, add_bos_token);
    AppendDedicatedMemoryAndNegativePrompt(toks, mem, std::vector<int>(), 0, kcpp_data->n_ctx);
    return std::vector<llama_token>(toks.begin(), toks.end());
}

static std::string friend_score_batch(const nlohmann::json & req_json, const friend_adapters::profile & profile,
                                      std::vector<std::string> texts, std::vector<std::vector<llama_token>> conts)
{
    nlohmann::json out;
    int request_id = -1;
    {
        std::lock_guard<std::mutex> lock(batch_mutex);
        auto req = std::make_unique<BatchGenerateRequest>();
        req->prompt_tokens = friend_tokenize_like_generation(req_json.value("prompt", ""));
        size_t longest = 0;
        for(const auto & c : conts) longest = std::max(longest, c.size());
        if(req->prompt_tokens.size() + longest > (size_t) kcpp_data->n_ctx)
        {
            out["error"] = "prompt + continuation (" + std::to_string(req->prompt_tokens.size() + longest) +
                           " tokens) exceeds the context size (" + std::to_string(kcpp_data->n_ctx) + ")";
            return out.dump();
        }
        req->id = batch_next_request_id++;
        req->score = true;
        req->score_conts = conts;
        req->priority = req_json.value("priority", 0);
        req->profile = profile;
        req->scope.key = profile.kv_key;
        req->profile_key = profile.lora_key + "|" + profile.head_key;
        req->lane = batch_choose_lane_locked(profile);
        req->max_length = 1;
        req->temperature = 0.0f;
        req->sampler_order = {KCPP_SAMPLER_REP_PEN, KCPP_SAMPLER_TOP_K, KCPP_SAMPLER_TOP_A, KCPP_SAMPLER_TFS,
                              KCPP_SAMPLER_TYP, KCPP_SAMPLER_TOP_P, KCPP_SAMPLER_TEMP};
        ++batch_metrics.submitted;
        request_id = req->id;
        batch_mark_waiting_locked(*req);
        batch_requests.emplace_back(std::move(req));
        batch_waiting.push_back(request_id);
        batch_start_worker_locked();
        batch_cv.notify_all();
    }
    std::unique_lock<std::mutex> lock(batch_mutex);
    batch_cv.wait(lock, [request_id](){
        BatchGenerateRequest * r = batch_find_request_locked(request_id);
        return !r || !batch_is_live_state(r->state);
    });
    BatchGenerateRequest * r = batch_find_request_locked(request_id);
    if(!r)
    {
        out["error"] = "score request vanished";
        return out.dump();
    }
    if(!r->score_json.empty())
    {
        try { out = nlohmann::json::parse(r->score_json); } catch(...) { out["error"] = "internal: bad score result"; }
    }
    else
    {
        out["error"] = r->state == BatchState::ABORTED ? "score request aborted" : "score request failed";
    }
    if(out.contains("results"))
    {
        for(size_t j = 0; j < out["results"].size() && j < texts.size(); ++j) out["results"][j]["continuation"] = texts[j];
    }
    out["prompt_tokens"] = r->prompt_token_count;
    out["cached_tokens"] = r->reused_prompt_token_count;
    out["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - r->submitted_time).count();
    const int id = r->id;
    lock.unlock();
    gpttype_batch_generate_release(id);
    return out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

// Single-user mode: the same thing on seq 0 of the main context, under the legacy guard,
// reusing (and leaving behind) the live context and the prompt cache like gpttype_generate.
static std::string friend_score_legacy(const nlohmann::json & req_json, const friend_adapters::profile & prof,
                                       std::vector<std::string> texts, std::vector<std::vector<llama_token>> conts)
{
    FriendGenMarker friend_gen_marker;
    BatchLegacyGuard batch_legacy_guard;
    FriendSteerTailGuard friend_steer_tail_guard;
    nlohmann::json out;
    const auto t0 = std::chrono::steady_clock::now();
    if(!friend_adapters::apply(prof, friend_model_contexts()))
    {
        out["error"] = "could not apply the adapter profile";
        return out.dump();
    }
    friend_active_profile = prof;
    const std::vector<llama_token> embd_inp = friend_tokenize_like_generation(req_json.value("prompt", ""));
    const int P = (int) embd_inp.size();
    size_t longest = 0;
    for(const auto & c : conts) longest = std::max(longest, c.size());
    if(P + longest > (size_t) kcpp_data->n_ctx)
    {
        out["error"] = "prompt + continuation exceeds the context size";
        return out.dump();
    }
    friend_active_scope = friend_adapters::scope_for(prof, embd_inp.size());
    for(llama_context * ctx : friend_model_contexts())
    {
        if(!friend_adapters::bind_seq(prof, ctx, 0, friend_active_scope.steer_from))
        {
            out["error"] = "could not bind steering";
            return out.dump();
        }
    }
    const llama_model * mdl = llama_get_model(llama_ctx_v4);
    const bool recurrent = llama_model_is_recurrent(mdl) || llama_model_is_hybrid(mdl);
    const std::vector<int> embd_int(embd_inp.begin(), embd_inp.end());
    if(friend_cache_on)
    {
        friend_cache_select(embd_int, recurrent, false);
    }
    if(friend_ctx_kv_key != friend_active_scope.key)
    {
        current_context_tokens.clear();
        friend_ctx_kv_key = friend_active_scope.key;
    }
    friend_ctx_kv_limit = friend_active_scope.limit;

    // reuse the live prefix, but always re-decode at least the last prompt token for its logits
    llama_memory_t mem = llama_get_memory(llama_ctx_v4);
    const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
    size_t keep = std::min(current_context_tokens.size(), (size_t) (pmax + 1));
    std::vector<int> live(current_context_tokens.begin(), current_context_tokens.begin() + keep);
    keep = recurrent ? (friend_cache::is_prefix(live, embd_int) ? keep : 0) : friend_cache::lcp(live, embd_int);
    if(keep > (size_t) P - 1) keep = recurrent ? 0 : (size_t) P - 1;
    if(keep > friend_active_scope.limit) keep = recurrent ? 0 : friend_active_scope.limit; // steered from there on
    // friend.cpp (X36): the token record says these `keep` tokens are in the KV, but on a
    // sliding-window model the window layers may have let go of what precedes the cut (see
    // friend_swa_window_cached). This check was missing here (gpttype_generate has had its
    // own): scoring a prompt that was a prefix of a longer context decoded its last token
    // with no window at all, and every later score under that prefix reused the damage.
    bool window_reread = false;
    if(!recurrent && !friend_swa_window_cached(llama_ctx_v4, 0, keep))
    {
        if(!is_quiet)
        {
            printf("\n[Score: the sliding-window cache no longer covers the %d tokens before token %zu (it starts at %d), reading the prompt from the start]\n",
                   (int) llama_model_n_swa(mdl), keep, (int) llama_memory_seq_pos_min(mem, 0));
        }
        window_reread = true;
        keep = 0;
    }
    bool ok = llama_memory_seq_rm(mem, 0, (llama_pos) keep, -1) &&
              (!draft_ctx || llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, (llama_pos) keep, -1));
    if(!ok)
    {
        keep = 0;
        llama_memory_seq_rm(mem, 0, -1, -1);
        if(draft_ctx) llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, -1, -1);
    }
    kcpp_dspark_rewind((int) keep);
    current_context_tokens.assign(embd_int.begin(), embd_int.begin() + keep);
    n_past = (int) keep;
    const int cap = std::max(1, kcpp_data->n_batch);
    for(int pos = (int) keep; pos < P; pos += cap)
    {
        const int n = std::min(cap, P - pos);
        std::vector<int> chunk(embd_int.begin() + pos, embd_int.begin() + pos + n);
        kcpp_embd_batch batch = kcpp_embd_batch(chunk, pos, use_mrope, draft_is_mtp);
        if(kcpp_decode_main_and_spec(llama_ctx_v4, batch.batch) != 0)
        {
            current_context_tokens.clear();
            llama_memory_seq_rm(mem, 0, -1, -1);
            n_past = 0;
            out["error"] = "prompt decode failed";
            return out.dump();
        }
        current_context_tokens.insert(current_context_tokens.end(), chunk.begin(), chunk.end());
        n_past = pos + n;
    }
    friend_logits_head_key = prof.head_key;
    const float * lg = llama_get_logits_ith(llama_ctx_v4, -1);
    std::vector<float> first(lg, lg + n_vocab);
    std::vector<std::vector<float>> lps;
    std::string err;
    const auto t1 = std::chrono::steady_clock::now();
    ok = friend_score_eval(llama_ctx_v4, 0, P, {}, conts, first, prof, friend_active_scope.steer_from, lps, err);
    friend_stale_logits_at = (size_t) P; // the context's logits now belong to a continuation
    if(!ok)
    {
        current_context_tokens.clear();
        llama_memory_seq_rm(mem, 0, -1, -1);
        n_past = 0;
        out["error"] = err;
        return out.dump();
    }
    // Stage one undecoded token after the prompt, the state an ordinary generation leaves
    // behind (its last sampled token is never decoded): ContextFastForward never reuses the
    // final context token, so without it the next generation would recompute prompt token
    // P-1 in a tiny batch, which is not bit-identical to the prefill's KV. Under steer_from the
    // tail guard trims this back to the steer point the same way.
    current_context_tokens.push_back(conts.front().front());
    out["results"] = friend_score_results_json(texts, conts, lps);
    out["prompt_tokens"] = P;
    out["cached_tokens"] = keep;
    if(window_reread) out["window_reread"] = true; // X36: cached_tokens is 0 for this reason, not for a cache miss
    out["continuation_seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    out["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string gpttype_friend_score(const std::string & request_json)
{
    nlohmann::json out;
    if(kcpp_data == nullptr || file_format != FileFormat::GGUF_GENERIC || !llama_ctx_v4)
    {
        out["error"] = "scoring needs a loaded GGUF model";
        return out.dump();
    }
    nlohmann::json req;
    try { req = nlohmann::json::parse(request_json); } catch (const std::exception & e) {
        out["error"] = std::string("bad JSON: ") + e.what();
        return out.dump();
    }
    if(!req.contains("prompt") || !req["prompt"].is_string())
    {
        out["error"] = "'prompt' must be a string";
        return out.dump();
    }
    friend_adapters::profile profile;
    std::string err;
    const std::string spec = req.value("adapter_profile", "");
    if(!friend_adapters::parse_profile(spec.c_str(), profile, err))
    {
        out["error"] = err;
        return out.dump();
    }
    std::vector<std::string> texts;
    std::vector<std::vector<llama_token>> conts;
    if(!friend_score_parse(req, texts, conts, err))
    {
        out["error"] = err;
        return out.dump();
    }
    if(gpttype_batch_generate_enabled() && kcpp_data->use_contextshift == false)
    {
        return friend_score_batch(req, profile, texts, conts);
    }
    return friend_score_legacy(req, profile, texts, conts);
}


// --- friend.cpp: residual-stream readout (/api/extra/activations) ------------------------
// Request JSON (built by koboldcpp.py):
//   {"prompt": "...", "layers": [12, 16], "pool": "last"|"mean"|"range"|"tokens",
//    "range": [start, end], "adapter_profile": "<spec>"}
// Returns l_out -- the residual stream at the end of block L, after any steering, i.e. the
// same point /api/extra/steer/build measures and a control vector is added -- per requested
// layer: "last" = the final prompt token, "mean" = mean over all tokens, "range" = mean over
// tokens [start, end) (Python-style negatives count from the end), "tokens" = one vector per
// token of the range (at most 256 tokens). Layers use control-vector numbering (block index,
// 0..n_layer-1); default all.
//
// It runs in a short-lived side context on the loaded model, like the steering builder, so the
// serving contexts and their KV are untouched. LoRA and steering fields (steer_from included)
// apply there, so this also shows what a dose does to the hidden states. The prompt is always
// evaluated from scratch: the prompt cache's KV doesn't carry hidden states.
struct friend_act_capture {
    int n_layer = 0, n_embd = 0;
    std::vector<uint8_t> want;              // per layer
    int64_t chunk_pos = 0;                  // absolute position of this ubatch's first row
    std::vector<int64_t> out_pos;           // absolute positions of this ubatch's output rows
    int64_t r0 = 0, r1 = 0;                 // pooled range [r0, r1)
    bool per_token = false;
    std::vector<std::vector<double>> sum;   // per layer: running sum over the range
    std::vector<std::vector<float>> rows;   // per layer: per-token rows (pool "tokens")
    std::vector<int64_t> counted;           // per layer: rows summed
    std::vector<float> scratch;
};

static bool friend_act_eval_cb(ggml_tensor * t, bool ask, void * ud)
{
    auto * st = (friend_act_capture *) ud;
    if(strncmp(t->name, "l_out-", 6) != 0) return !ask;
    const int il = atoi(t->name + 6);
    const bool wanted = il >= 0 && il < st->n_layer && st->want[il];
    if(ask) return wanted;
    if(!wanted || t->type != GGML_TYPE_F32 || t->ne[0] != st->n_embd || !ggml_is_contiguous(t)) return true;
    const int64_t n_rows = ggml_nrows(t);
    if(n_rows <= 0) return true;
    st->scratch.resize((size_t) n_rows * st->n_embd);
    ggml_backend_tensor_get(t, st->scratch.data(), 0, ggml_nbytes(t));
    // most archs cut the last layer down to the output rows; those were chosen to be
    // exactly the rows in range (or the last token), in order
    const bool pruned = n_rows == (int64_t) st->out_pos.size() && il == st->n_layer - 1;
    for(int64_t r = 0; r < n_rows; ++r)
    {
        const int64_t pos = pruned ? st->out_pos[r] : st->chunk_pos + r;
        if(pos < st->r0 || pos >= st->r1) continue;
        const float * row = st->scratch.data() + r * st->n_embd;
        if(st->per_token)
        {
            st->rows[il].insert(st->rows[il].end(), row, row + st->n_embd);
        }
        else
        {
            for(int j = 0; j < st->n_embd; ++j) st->sum[il][j] += row[j];
        }
        st->counted[il]++;
    }
    return true;
}

std::string gpttype_friend_activations(const std::string & request_json)
{
    nlohmann::json out;
    if(kcpp_data == nullptr || file_format != FileFormat::GGUF_GENERIC || !llama_ctx_v4)
    {
        out["error"] = "activations need a loaded GGUF model";
        return out.dump();
    }
    nlohmann::json req;
    try { req = nlohmann::json::parse(request_json); } catch (const std::exception & e) {
        out["error"] = std::string("bad JSON: ") + e.what();
        return out.dump();
    }
    if(!req.contains("prompt") || !req["prompt"].is_string())
    {
        out["error"] = "'prompt' must be a string";
        return out.dump();
    }
    friend_adapters::profile prof;
    std::string err;
    if(!friend_adapters::parse_profile(req.value("adapter_profile", "").c_str(), prof, err))
    {
        out["error"] = err;
        return out.dump();
    }
    llama_model * model = const_cast<llama_model *>(llama_get_model(llama_ctx_v4));
    const int n_layer = llama_model_n_layer(model), n_embd = llama_model_n_embd(model);
    std::vector<llama_token> toks;
    {
        std::lock_guard<std::mutex> lock(batch_mutex); // tokenize like a generation, under the same lock the worker holds
        toks = friend_tokenize_like_generation(req["prompt"].get<std::string>());
    }
    const int64_t P = (int64_t) toks.size();
    if(P == 0 || P > kcpp_data->n_ctx)
    {
        out["error"] = "prompt is empty or longer than the context size";
        return out.dump();
    }

    friend_act_capture st;
    st.n_layer = n_layer;
    st.n_embd = n_embd;
    st.want.assign(n_layer, 0);
    std::vector<int> layers;
    if(req.contains("layers") && req["layers"].is_array() && !req["layers"].empty())
    {
        for(const auto & v : req["layers"])
        {
            if(!v.is_number_integer() || v.get<int>() < 0 || v.get<int>() >= n_layer)
            {
                out["error"] = "layers must be block indices 0.." + std::to_string(n_layer - 1);
                return out.dump();
            }
            if(!st.want[v.get<int>()]) layers.push_back(v.get<int>());
            st.want[v.get<int>()] = 1;
        }
    }
    else
    {
        for(int il = 0; il < n_layer; ++il) { layers.push_back(il); st.want[il] = 1; }
    }
    const std::string pool = req.value("pool", "last");
    if(pool != "last" && pool != "mean" && pool != "range" && pool != "tokens")
    {
        out["error"] = "pool must be last, mean, range or tokens";
        return out.dump();
    }
    st.r0 = 0; st.r1 = P;
    if(pool == "last") st.r0 = P - 1;
    if((pool == "range" || pool == "tokens") && req.contains("range"))
    {
        const auto & rg = req["range"];
        if(!rg.is_array() || rg.size() != 2 || !rg[0].is_number_integer() || !rg[1].is_number_integer())
        {
            out["error"] = "range must be [start, end]";
            return out.dump();
        }
        auto fix = [&](int64_t v) { return std::clamp(v < 0 ? P + v : v, (int64_t) 0, P); };
        st.r0 = fix(rg[0].get<int64_t>());
        st.r1 = fix(rg[1].get<int64_t>());
    }
    if(st.r1 <= st.r0)
    {
        out["error"] = "the token range is empty";
        return out.dump();
    }
    st.per_token = pool == "tokens";
    if(st.per_token && st.r1 - st.r0 > 256)
    {
        out["error"] = "pool 'tokens' returns at most 256 tokens; narrow the range";
        return out.dump();
    }
    st.sum.assign(n_layer, std::vector<double>(st.per_token ? 0 : n_embd, 0.0));
    st.rows.assign(n_layer, {});
    st.counted.assign(n_layer, 0);

    const auto t0 = std::chrono::steady_clock::now();
    const int ub = (int) std::min<int64_t>(512, P);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (((P + 16 + 255) / 256) * 256);
    cp.n_batch = ub;
    cp.n_ubatch = ub;       // one decode == one ubatch, so the callback knows its positions
    cp.n_seq_max = 1;
    cp.cb_eval = friend_act_eval_cb;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if(!ctx)
    {
        out["error"] = "could not create the readout context";
        return out.dump();
    }
    llama_set_n_threads(ctx, std::max(1, kcpp_data->n_threads), std::max(1, kcpp_data->n_blasthreads));
    bool ok = true;
    {
        // Bound directly rather than through friend_adapters::apply: this context is private
        // and short-lived, so it stays out of the registry's per-context bookkeeping, and the
        // head (irrelevant to the residual stream) is never touched -- on archs with a
        // model-wide head that would race the serving contexts. The lock keeps a concurrent
        // /api/extra/steer/build from swapping a vector out mid-compose.
        std::lock_guard<std::mutex> lock(batch_mutex);
        auto & r = friend_adapters::reg();
        std::vector<llama_adapter_lora *> adapters;
        std::vector<float> scales;
        for(const auto & [i, sc] : prof.loras) { adapters.push_back(r.loras[i].adapter); scales.push_back(sc); }
        if(!adapters.empty()) ok = llama_set_adapters_lora(ctx, adapters.data(), adapters.size(), scales.data()) == 0;
        if(ok && prof.steered())
        {
            const auto scope = friend_adapters::scope_for(prof, (size_t) P);
            const std::vector<float> cv = friend_adapters::compose_cvec(prof);
            ok = llama_set_seq_cvec(ctx, 0, cv.data(), cv.size(), n_embd, scope.steer_from) == 0;
        }
    }
    // the last block only computes output rows: make those exactly the rows the pool needs
    const bool need_last_layer = st.want[n_layer - 1];
    for(int64_t pos = 0; ok && pos < P; pos += ub)
    {
        const int n = (int) std::min<int64_t>(ub, P - pos);
        common_batch batch(ctx);
        st.chunk_pos = pos;
        st.out_pos.clear();
        for(int i = 0; i < n; ++i)
        {
            const int64_t ap = pos + i;
            const bool output = need_last_layer && ap >= st.r0 && ap < st.r1;
            if(output) st.out_pos.push_back(ap);
            batch_add_token(batch, toks[ap], (llama_pos) ap, 0, output);
        }
        if(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
        {
            ok = false;
            err = "decode failed";
        }
    }
    llama_free(ctx);
    if(!ok)
    {
        out["error"] = err.empty() ? "could not apply the adapter profile" : err;
        return out.dump();
    }
    nlohmann::json data = nlohmann::json::object();
    for(int il : layers)
    {
        const int64_t expect = st.r1 - st.r0;
        if(st.counted[il] != expect)
        {
            out["error"] = "layer " + std::to_string(il) + " output (l_out) was not observable for this architecture";
            return out.dump();
        }
        if(st.per_token)
        {
            nlohmann::json rows = nlohmann::json::array();
            for(int64_t r = 0; r < expect; ++r)
                rows.push_back(std::vector<float>(st.rows[il].begin() + r * n_embd, st.rows[il].begin() + (r + 1) * n_embd));
            data[std::to_string(il)] = rows;
        }
        else
        {
            std::vector<float> v(n_embd);
            for(int j = 0; j < n_embd; ++j) v[j] = (float) (st.sum[il][j] / (double) expect);
            data[std::to_string(il)] = v;
        }
    }
    out["layers"] = data;
    out["n_tokens"] = P;
    out["n_embd"] = n_embd;
    out["pool"] = pool;
    out["range"] = {st.r0, st.r1};
    out["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

// --- friend.cpp: prompt cache management API ---------------------------------------------
std::string gpttype_friend_cache_list_json()
{
    size_t n = 0, ram = 0, disk = 0;
    friend_cache::global().stats(n, ram, disk);
    nlohmann::json j;
    j["enabled"] = friend_cache_on;
    j["recurrent"] = friend_cache_recurrent;
    j["entries"] = n;
    j["ram_bytes"] = ram;
    j["disk_bytes"] = disk;
    j["items"] = nlohmann::json::array();
    for(const auto & it : friend_cache::global().list())
    {
        j["items"].push_back({
            {"id", it.id}, {"tokens", it.n_tokens}, {"bytes", it.bytes}, {"ram_bytes", it.ram}, {"disk_bytes", it.disk},
            {"resident", it.resident},
            {"on_disk", it.on_disk}, {"pinned", it.pinned}, {"label", it.label}, {"adapters", it.kv_key},
            {"idle", it.age},
        });
    }
    return j.dump();
}
size_t gpttype_friend_cache_clear(bool include_pinned)
{
    return friend_cache::global().clear(include_pinned);
}
bool gpttype_friend_cache_pin(uint64_t id, bool pinned)
{
    return friend_cache::global().set_pinned(id, pinned);
}

// --- friend.cpp: steering vector builder ---------------------------------------------------
// Request JSON:
//   {"name": "excited", "positive": ["<prompt>", ...], "negative": ["<prompt>", ...],
//    "method": "mean"|"pca", "pool": "last"|"mean", "layers": [start, end],
//    "normalize": false, "save": true}
// Prompts are raw text (apply the chat template client-side). The vector is registered in
// the live cvec pool immediately and, if --cvec-dir is set and save is true, written there.
std::string gpttype_friend_build_steering(const std::string & request_json)
{
    nlohmann::json out;
    out["ok"] = false;
    if(kcpp_data == nullptr || file_format != FileFormat::GGUF_GENERIC || !llama_ctx_v4)
    {
        out["error"] = "steering vectors need a loaded GGUF model";
        return out.dump();
    }
    nlohmann::json req;
    try { req = nlohmann::json::parse(request_json); } catch (const std::exception & e) {
        out["error"] = std::string("bad JSON: ") + e.what();
        return out.dump();
    }
    const std::string name = req.value("name", "");
    const bool name_ok = !name.empty() && std::all_of(name.begin(), name.end(), [](char c){
        return std::isalnum((unsigned char) c) || c == '_' || c == '.' || c == '-'; });
    if(!name_ok)
    {
        out["error"] = "name must match [A-Za-z0-9_.-]+";
        return out.dump();
    }

    friend_steering::spec sp;
    sp.method    = req.value("method", "mean");
    sp.pool      = req.value("pool", "last");
    sp.normalize = req.value("normalize", false);
    sp.n_threads = std::max(1, kcpp_data->n_threads);
    if(req.contains("layers") && req["layers"].is_array() && req["layers"].size() == 2)
    {
        sp.layer_start = req["layers"][0].get<int>();
        sp.layer_end   = req["layers"][1].get<int>();
    }
    const size_t max_tokens = (size_t) std::min(kcpp_data->n_ctx, 8192);
    auto tokenize_all = [&](const char * key, std::vector<std::vector<llama_token>> & dst) -> bool {
        if(!req.contains(key) || !req[key].is_array())
        {
            out["error"] = std::string("'") + key + "' must be a list of prompts";
            return false;
        }
        for(const auto & item : req[key])
        {
            if(!item.is_string())
            {
                out["error"] = std::string("'") + key + "' entries must be strings";
                return false;
            }
            std::vector<int> toks;
            TokenizeString(item.get<std::string>(), toks, file_format, add_bos_token);
            if(toks.empty() || toks.size() > max_tokens)
            {
                out["error"] = std::string("a '") + key + "' prompt is empty or longer than " + std::to_string(max_tokens) + " tokens";
                return false;
            }
            dst.emplace_back(toks.begin(), toks.end());
        }
        return true;
    };
    if(!tokenize_all("positive", sp.positive) || !tokenize_all("negative", sp.negative))
    {
        return out.dump();
    }

    friend_steering::result res;
    {
        // same serialization as a generation: no batch decode may run on the model meanwhile
        BatchLegacyGuard guard;
        const auto t0 = std::chrono::steady_clock::now();
        res = friend_steering::build(llama_get_model(llama_ctx_v4) ? const_cast<llama_model *>(llama_get_model(llama_ctx_v4)) : nullptr, sp);
        out["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    if(!res.ok)
    {
        out["error"] = res.error;
        return out.dump();
    }

    std::string path;
    if(req.value("save", true) && !friend_cvec_dir.empty())
    {
        std::error_code ec;
        std::filesystem::create_directories(friend_cvec_dir, ec);
        path = (std::filesystem::path(friend_cvec_dir) / (name + ".gguf")).string();
        char arch[64] = {0};
        llama_model_meta_val_str(llama_get_model(llama_ctx_v4), "general.architecture", arch, sizeof(arch));
        if(!friend_steering::write_gguf(path, res, arch))
        {
            out["error"] = "could not write " + path;
            return out.dump();
        }
    }
    std::string err;
    if(!friend_adapters::upsert_cvec(name, path, res.data, err))
    {
        out["error"] = err;
        return out.dump();
    }
    out["ok"] = true;
    out["name"] = name;
    out["path"] = path;
    out["n_layer"] = res.n_layer;
    out["n_embd"] = res.n_embd;
    out["positive"] = sp.positive.size();
    out["negative"] = sp.negative.size();
    out["layer_norms"] = res.layer_norms;
    out["separation"] = res.separation;
    // the layer where the two sets separate best is a good hint for a "layers" range
    int best = 0;
    for(size_t i = 1; i < res.separation.size(); ++i) if(res.separation[i] > res.separation[best]) best = (int) i;
    out["best_layer"] = best + 1;
    out["layers"] = { res.band_start, res.band_end };
    if(req.value("return_vector", false))
    {
        // friend.cpp: the applied per-layer vectors (control-vector numbering); layers outside
        // the band are all zero and left out
        nlohmann::json vecs = nlohmann::json::object();
        for(int il = res.band_start; il <= res.band_end; ++il)
        {
            const float * v = res.data.data() + (size_t) (il - 1) * res.n_embd;
            vecs[std::to_string(il)] = std::vector<float>(v, v + res.n_embd);
        }
        out["vectors"] = vecs;
    }
    printf("\nfriend: built steering vector '%s' from %zu/%zu examples in %.1fs (best separation at layer %d)%s\n",
           name.c_str(), sp.positive.size(), sp.negative.size(), out["seconds"].get<double>(), best + 1,
           path.empty() ? " [memory only]" : (" -> " + path).c_str());
    return out.dump();
}

// Safe to scrape concurrently with generation; no llama state reads are needed.
std::string gpttype_friend_metrics() {
    std::lock_guard<std::mutex> lock(batch_mutex);
    std::lock_guard<std::mutex> cache_lock(multimodal_cache_mutex);
    size_t waiting = 0, running = 0;
    std::vector<size_t> lane_running(batch_lanes.size(), 0);
    size_t kv_pages_used = 0, kv_pages_capacity = 0;
    batch_metrics.kv_page_queries = 0;
    batch_metrics.kv_page_hits = 0;
    batch_metrics.kv_page_evictions = 0;
    for(const auto & req : batch_requests) {
        if(!req) continue;
        if(req->state == BatchState::WAITING) ++waiting;
        else if(req->state == BatchState::PREFILL || req->state == BatchState::GENERATING) {
            ++running;
            if(req->lane >= 0 && (size_t) req->lane < lane_running.size()) ++lane_running[req->lane];
        }
    }
    for(const auto & lane : batch_lanes) {
        kv_pages_used += lane->pages.used();
        kv_pages_capacity += lane->pages.capacity();
        batch_metrics.kv_page_queries += lane->pages.queries();
        batch_metrics.kv_page_hits += lane->pages.hits();
        batch_metrics.kv_page_evictions += lane->pages.evictions();
    }
    std::string result = batch_metrics.render(waiting, running, batch_paused_bytes, lane_running,
                                              kv_pages_used, kv_pages_capacity);
    result += "# TYPE friend_multimodal_encoder_cache_hits_total counter\nfriend_multimodal_encoder_cache_hits_total " + std::to_string(multimodal_cache_hits) + "\n";
    result += "# TYPE friend_multimodal_encoder_cache_misses_total counter\nfriend_multimodal_encoder_cache_misses_total " + std::to_string(multimodal_cache_misses) + "\n";
    result += "# TYPE friend_multimodal_encoder_cache_evictions_total counter\nfriend_multimodal_encoder_cache_evictions_total " + std::to_string(multimodal_cache_evictions) + "\n";
    result += "# TYPE friend_multimodal_encoder_cache_entries gauge\nfriend_multimodal_encoder_cache_entries " + std::to_string(multimodal_cache.size()) + "\n";
    result += "# TYPE friend_multimodal_encoder_cache_bytes gauge\nfriend_multimodal_encoder_cache_bytes " + std::to_string(multimodal_cache_bytes) + "\n";
    return result;
}

std::string gpttype_friend_requests() {
    std::lock_guard<std::mutex> lock(batch_mutex);
    nlohmann::json result = nlohmann::json::array();
    const char * names[] = {"waiting", "prefill", "generating", "paused", "finished", "failed", "aborted"};
    for(const auto & req : batch_requests) {
        if(!req) continue;
        result.push_back({{"id", req->id}, {"lane", req->lane}, {"state", names[(int) req->state]},
            {"tokens", req->completion_token_count}, {"paused_bytes", req->paused_kv.size()},
            {"profile", req->profile_key}, {"kv_blocks", req->kv_blocks.hashes.size()},
            {"preempted", req->preempted},
            {"pause_count", req->pause_count}, {"preemptions", req->preemption_count},
            {"paused_seconds", req->paused_seconds},
            {"pause_requested", req->pause_requested}});
    }
    return result.dump();
}

bool gpttype_friend_request_control(int id, bool pause) {
    std::lock_guard<std::mutex> lock(batch_mutex);
    auto * req = batch_find_request_locked(id);
    if(!req || !batch_is_live_state(req->state)) return false;
    if(pause) {
        req->pause_requested = req->state != BatchState::PAUSED;
    } else {
        req->pause_requested = false;
        if(req->state == BatchState::PAUSED) {
            req->state = BatchState::WAITING;
            // A waiting request may still have a stale queue entry from before pause.
            batch_waiting.erase(std::remove(batch_waiting.begin(), batch_waiting.end(), id), batch_waiting.end());
            batch_mark_waiting_locked(*req);
            batch_waiting.push_back(id);
        }
    }
    batch_cv.notify_all();
    return true;
}
