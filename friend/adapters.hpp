#pragma once
// friend.cpp: per-request adapter profiles.
//
// A *profile* is what a single request asks the model to "be": a mix of LoRA adapters
// with scales, a mix of control (steering) vectors with strengths, and optionally a
// swapped LM head. Everything is preloaded at startup into named pools; switching
// between profiles per request is then just pointer/scale changes, no file IO.
//
// Cost model, so callers can make sane scheduling decisions:
//   - LoRA set change   -> llama re-reserves its scheduler on the next decode (ms-scale)
//                          and INVALIDATES KV computed under a different set
//   - control vectors   -> same as LoRA (re-reserve + KV invalidation)
//   - neuron doses      -> folded into the control vector, so same as cvecs
//   - head swap         -> graph rebuild only; KV stays valid (only logits change)
// So `profile::kv_key` covers LoRA + cvec + neurons only, and caches must key on it; the head is
// tracked separately in `profile::head_key`.
//
// Steering (cvecs + neuron doses) is applied per *sequence* (llama_set_seq_cvec), not per
// context: requests that differ only in steering share a decode, and a dose change is a
// table write instead of a scheduler re-reserve. `profile::lora_key` is therefore the part
// that still forces one-profile-per-decode (LoRA is context-wide in llama), and
// `profile::steer_key` the part that rides along per sequence.
//
// steer_from ("F <n>"): apply the steering only to positions >= n of the sequence (n < 0
// counts back from the end of the prompt; -1 = the last prompt token, so every generated
// token is sampled from steered logits). Positions before it are evaluated exactly as the
// unsteered profile would (llama_seq_cvec adds a literal 0.0f there), so that prompt KV is
// keyed and cached under `base_kv_key` -- the same key a request without steering uses --
// and survives dose changes. See kv_scope below for the cache rules.
//
// Wire format (built by koboldcpp.py, which validates names first):
//   pools : one entry per line, fields separated by '\t'
//           lora: "name\tpath\tdefault_scale"   (default_scale 0 = off unless requested)
//           cvec: "name\tpath"
//           head: "name\tpath"
//   profile spec: entries separated by ';', fields by ' ' (names are [A-Za-z0-9_.-]+)
//           "lora_explicit"      the request specified its LoRA set (even if empty),
//                                replacing the default-on adapters
//           "L <name> <scale>"   LoRA
//           "C <name> <strength>" control vector
//           "H <name>"           head
//           "F <n>"              steer_from: steer only positions >= n (n < 0: from the end
//                                of the prompt). Not part of any key, see kv_scope.
//           "N <layer> <neuron> <dose>"  neuron steering: add `dose` to residual-stream
//                                channel `neuron` (0..n_embd-1) at the output of block
//                                `layer` (1..n_layer-1, control-vector numbering; block 0
//                                has no cvec slot in llama). Composed into the same
//                                per-layer bias tensor as "C" entries, so it costs nothing
//                                extra at decode time and works on every architecture
//                                that already supports control vectors.

#include "llama.h"
#include "vendor/hash/hash.h"
#include "llama-ext.h"
#include "common/common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace friend_adapters {

// Content identity of an adapter, folded into profile::kv_key. Names alone aren't enough:
// rebuilding "excited" or swapping a LoRA file under the same name must not let the prompt
// cache reuse KV computed with the old weights (including across restarts, via the disk tier).
inline std::string content_hash(const void * data, size_t n) {
    return hash_sha256_hex(data, n);
}

inline std::string file_ident(const std::string & path) {
    std::error_code ec;
    const auto size  = std::filesystem::file_size(path, ec);
    const auto mtime = std::filesystem::last_write_time(path, ec).time_since_epoch().count();
    const std::string key = path + "|" + std::to_string((unsigned long long) size) + "|" + std::to_string((long long) mtime);
    return content_hash(key.data(), key.size());
}

struct lora_entry {
    std::string name;
    std::string path;
    std::string ident;
    llama_adapter_lora * adapter = nullptr;
    float default_scale = 0.0f;
};

struct cvec_entry {
    std::string name;
    std::string path;   // "" for a vector built at runtime and not saved
    std::string ident;
    std::vector<float> data; // n_embd * n_layer_data, layer 1 at offset 0 (common_control_vector format)
};

struct head_entry {
    std::string name;
    std::string path;
    llama_adapter_head * head = nullptr;
};

// One neuron-steering term. Ordered by (layer, neuron) so profiles canonicalise.
struct neuron_dose {
    int32_t layer  = 0;
    int32_t neuron = 0;
    float   dose   = 0.0f;
};

struct profile {
    std::vector<std::pair<int, float>> loras; // (pool index, scale), sorted, non-zero only
    std::vector<std::pair<int, float>> cvecs; // (pool index, strength), sorted, non-zero only
    std::vector<neuron_dose> neurons;         // sorted by (layer, neuron), merged, non-zero only
    int head = -1;                            // pool index, -1 = model's own head

    bool has_steer_from = false;              // friend.cpp: "F" entry present
    int32_t steer_from = 0;                   // as given; resolve with kv_scope()

    std::string cache_salt; // SHA-256 namespace supplied by the request
    std::string execution_key; // adapter identity without cache namespace
    std::string kv_key;   // canonical LoRA+cvec identity; "" = plain base model
    std::string head_key; // "" = base head
    std::string lora_key;    // LoRA part of execution_key: what still needs a decode of its own
    std::string steer_key;   // cvec + neuron part: bound per sequence, batches freely
    std::string base_kv_key; // kv_key without the steering: identity of unsteered positions

    bool steered() const { return !cvecs.empty() || !neurons.empty(); }

    // human-readable for logs
    std::string describe() const {
        std::string s = kv_key.empty() ? "base" : kv_key;
        if (!head_key.empty()) {
            s += " head=" + head_key;
        }
        return s;
    }
};

struct registry {
    llama_model * model = nullptr;
    int32_t n_embd = 0;
    int32_t n_layer = 0;

    std::vector<lora_entry> loras;
    std::vector<cvec_entry> cvecs;
    std::vector<head_entry> heads;

    // what is currently applied to each context, so switching to the same profile is free
    std::map<const llama_context *, std::string> applied_lora;
    std::map<const llama_context *, std::string> applied_cvec; // context-wide vector (legacy; kept empty)
    std::map<std::pair<const llama_context *, llama_seq_id>, std::string> applied_seq; // bind_seq state
};

inline registry & reg() {
    static registry r;
    return r;
}

inline std::vector<const llama_adapter_head *> head_ptrs() {
    std::vector<const llama_adapter_head *> out;
    out.reserve(reg().heads.size());
    for (const auto & entry : reg().heads) {
        out.push_back(entry.head);
    }
    return out;
}

inline std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream is(s);
    while (std::getline(is, cur, sep)) {
        if (!cur.empty() && cur.back() == '\r') {
            cur.pop_back();
        }
        if (!cur.empty()) {
            out.push_back(cur);
        }
    }
    return out;
}

inline std::string fmt_scale(float v) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

// Load every pool. Returns false (after printing why) on any failure: a missing adapter
// is a configuration error the user must see at startup, not a silent no-op later.
inline bool load_pools(llama_model * model, const char * lora_pool, const char * cvec_pool, const char * head_pool) {
    auto & r = reg();
    r.model   = model;
    r.n_embd  = llama_model_n_embd(model);
    r.n_layer = llama_model_n_layer(model);

    for (const auto & line : split(lora_pool ? lora_pool : "", '\n')) {
        const auto f = split(line, '\t');
        if (f.size() < 2) {
            fprintf(stderr, "friend: malformed lora pool entry '%s'\n", line.c_str());
            return false;
        }
        lora_entry e;
        e.name = f[0];
        e.path = f[1];
        e.default_scale = f.size() > 2 ? std::stof(f[2]) : 0.0f;
        e.ident = file_ident(e.path);
        printf("\nfriend: loading LoRA '%s' from %s (default scale %s)\n", e.name.c_str(), e.path.c_str(), fmt_scale(e.default_scale).c_str());
        e.adapter = llama_adapter_lora_init(model, e.path.c_str());
        if (!e.adapter) {
            fprintf(stderr, "friend: failed to load LoRA '%s'\n", e.name.c_str());
            return false;
        }
        r.loras.push_back(std::move(e));
    }

    for (const auto & line : split(cvec_pool ? cvec_pool : "", '\n')) {
        const auto f = split(line, '\t');
        if (f.size() < 2) {
            fprintf(stderr, "friend: malformed cvec pool entry '%s'\n", line.c_str());
            return false;
        }
        cvec_entry e;
        e.name = f[0];
        e.path = f[1];
        printf("\nfriend: loading control vector '%s' from %s\n", e.name.c_str(), e.path.c_str());
        common_control_vector_data cv = common_control_vector_load({ { 1.0f, e.path } }, r.n_layer);
        if (cv.n_embd == -1) {
            fprintf(stderr, "friend: failed to load control vector '%s'\n", e.name.c_str());
            return false;
        }
        if (cv.n_embd != r.n_embd) {
            fprintf(stderr, "friend: control vector '%s' has n_embd %d, model has %d\n", e.name.c_str(), cv.n_embd, r.n_embd);
            return false;
        }
        e.data = std::move(cv.data);
        e.ident = content_hash(e.data.data(), e.data.size() * sizeof(float));
        r.cvecs.push_back(std::move(e));
    }

    for (const auto & line : split(head_pool ? head_pool : "", '\n')) {
        const auto f = split(line, '\t');
        if (f.size() < 2) {
            fprintf(stderr, "friend: malformed head pool entry '%s'\n", line.c_str());
            return false;
        }
        head_entry e;
        e.name = f[0];
        e.path = f[1];
        printf("\nfriend: loading LM head '%s' from %s\n", e.name.c_str(), e.path.c_str());
        e.head = llama_adapter_head_init(model, e.path.c_str());
        if (!e.head) {
            fprintf(stderr, "friend: failed to load head '%s'\n", e.name.c_str());
            return false;
        }
        r.heads.push_back(std::move(e));
    }

    return true;
}

// Add or replace a control vector at runtime (e.g. freshly built by /api/extra/steer/build).
// Replacing changes its ident, so KV cached under the old vector is never reused and every
// context re-applies it on the next request.
inline bool upsert_cvec(const std::string & name, const std::string & path, std::vector<float> data, std::string & err) {
    auto & r = reg();
    if (!r.model) {
        err = "no model loaded";
        return false;
    }
    if (data.empty() || data.size() % (size_t) r.n_embd != 0) {
        err = "control vector size does not match the model";
        return false;
    }
    cvec_entry e;
    e.name  = name;
    e.path  = path;
    e.ident = content_hash(data.data(), data.size() * sizeof(float));
    e.data  = std::move(data);
    for (auto & old : r.cvecs) {
        if (old.name == name) {
            old = std::move(e);
            return true;
        }
    }
    r.cvecs.push_back(std::move(e));
    return true;
}

inline void free_pools() {
    auto & r = reg();
    if (r.model) {
        llama_model_set_head(r.model, nullptr);
    }
    for (auto & h : r.heads) {
        llama_adapter_head_free(h.head);
    }
    // LoRA adapters are owned by the model and freed with it
    r = registry();
}

template <typename T>
static int find_by_name(const std::vector<T> & pool, const std::string & name) {
    for (size_t i = 0; i < pool.size(); ++i) {
        if (pool[i].name == name) {
            return (int) i;
        }
    }
    return -1;
}

// Identity of a profile's neuron doses (part of kv_key and of the applied-cvec key).
// Many doses make for a long string; keys are only compared and hashed, so that's fine.
inline std::string neuron_key(const profile & p) {
    std::string k;
    for (const auto & n : p.neurons) {
        k += "N:" + std::to_string(n.layer) + ":" + std::to_string(n.neuron) + "@" + fmt_scale(n.dose) + ";";
    }
    return k;
}

// Canonicalise: drop zero weights, sort, compute keys.
inline void finalize(profile & p) {
    auto & r = reg();
    auto canon = [](std::vector<std::pair<int, float>> & v) {
        v.erase(std::remove_if(v.begin(), v.end(), [](const auto & e) { return e.second == 0.0f; }), v.end());
        std::sort(v.begin(), v.end());
        // merge duplicates by summing (a request may list the same adapter twice)
        std::vector<std::pair<int, float>> merged;
        for (const auto & e : v) {
            if (!merged.empty() && merged.back().first == e.first) {
                merged.back().second += e.second;
            } else {
                merged.push_back(e);
            }
        }
        v.swap(merged);
    };
    canon(p.loras);
    canon(p.cvecs);

    // neurons: same treatment, keyed on (layer, neuron)
    {
        auto & v = p.neurons;
        std::sort(v.begin(), v.end(), [](const neuron_dose & a, const neuron_dose & b) {
            return a.layer != b.layer ? a.layer < b.layer : a.neuron < b.neuron;
        });
        std::vector<neuron_dose> merged;
        for (const auto & e : v) {
            if (!merged.empty() && merged.back().layer == e.layer && merged.back().neuron == e.neuron) {
                merged.back().dose += e.dose;
            } else {
                merged.push_back(e);
            }
        }
        // drop zeros *after* merging, so {+2, -2} on the same neuron cancels to nothing
        merged.erase(std::remove_if(merged.begin(), merged.end(), [](const neuron_dose & e) { return e.dose == 0.0f; }), merged.end());
        v.swap(merged);
    }

    std::string lk, sk;
    for (const auto & [i, s] : p.loras) {
        lk += "L:" + r.loras[i].name + "#" + r.loras[i].ident + "@" + fmt_scale(s) + ";";
    }
    for (const auto & [i, s] : p.cvecs) {
        sk += "C:" + r.cvecs[i].name + "#" + r.cvecs[i].ident + "@" + fmt_scale(s) + ";";
    }
    sk += neuron_key(p);
    const std::string salt = p.cache_salt.empty() ? "" : "S:" + p.cache_salt + ";";
    p.lora_key = lk;
    p.steer_key = sk;
    p.execution_key = lk + sk;
    p.kv_key = p.execution_key + salt;
    p.base_kv_key = lk + salt;
    p.head_key = p.head >= 0 ? r.heads[p.head].name : "";
}

// friend.cpp: which KV a request may read from and publish to the caches.
//
// A request's sequence holds positions [0, limit) computed under `key`. Without steer_from
// that is the whole sequence under kv_key (limit = SIZE_MAX). With steer_from resolved to
// F > 0, positions [0, F) are bit-identical to the unsteered profile's, so they are keyed
// base_kv_key and may be shared with any request of that base profile; positions >= F
// carry this request's dose and are never published: retained slots are truncated to F,
// the prompt cache never stores a state that reaches past F, and other sequences only
// share cells below F. A steered tail is therefore never reused, not even by a request
// with the same dose -- doses change every turn in the workload this exists for, and a
// rule with no exceptions is one that stays correct.
struct kv_scope {
    std::string key;
    size_t limit = SIZE_MAX;
    llama_pos steer_from = 0; // first steered position (0 = all, or no steering at all)
    bool split() const { return limit != SIZE_MAX; }
};

inline kv_scope scope_for(const profile & p, size_t n_prompt) {
    kv_scope sc;
    sc.key = p.kv_key;
    if (!p.steered() || !p.has_steer_from) {
        return sc;
    }
    long long f = p.steer_from < 0 ? (long long) n_prompt + p.steer_from : (long long) p.steer_from;
    f = std::max(0LL, std::min(f, (long long) n_prompt));
    if (f == 0) {
        return sc; // everything steered: an ordinary steered request
    }
    sc.key = p.base_kv_key;
    sc.limit = (size_t) f;
    sc.steer_from = (llama_pos) f;
    return sc;
}

inline profile default_profile() {
    auto & r = reg();
    profile p;
    for (size_t i = 0; i < r.loras.size(); ++i) {
        if (r.loras[i].default_scale != 0.0f) {
            p.loras.emplace_back((int) i, r.loras[i].default_scale);
        }
    }
    finalize(p);
    return p;
}

// spec == nullptr or "" means "defaults". Unknown names are an error.
inline bool parse_profile_impl(const char * spec, profile & out, std::string & err) {
    auto & r = reg();
    out = profile();
    bool explicit_lora = false;
    std::vector<std::pair<int, float>> loras;

    for (const auto & entry : split(spec ? spec : "", ';')) {
        const auto f = split(entry, ' ');
        if (f.empty()) {
            continue;
        }
        if (f[0] == "lora_explicit") {
            explicit_lora = true;
        } else if (f[0] == "S" && f.size() == 2 && f[1].size() == 64 &&
                   f[1].find_first_not_of("0123456789abcdef") == std::string::npos) {
            out.cache_salt = f[1];
        } else if (f[0] == "L" && f.size() == 3) {
            const int i = find_by_name(r.loras, f[1]);
            if (i < 0) { err = "unknown lora '" + f[1] + "'"; return false; }
            loras.emplace_back(i, std::stof(f[2]));
        } else if (f[0] == "C" && f.size() == 3) {
            const int i = find_by_name(r.cvecs, f[1]);
            if (i < 0) { err = "unknown control vector '" + f[1] + "'"; return false; }
            out.cvecs.emplace_back(i, std::stof(f[2]));
        } else if (f[0] == "N" && f.size() == 4) {
            neuron_dose n;
            n.layer  = std::stoi(f[1]);
            n.neuron = std::stoi(f[2]);
            n.dose   = std::stof(f[3]);
            // koboldcpp.py checks the format; only C++ knows the model's shape
            if (n.layer < 1 || n.layer >= r.n_layer) {
                err = "neuron steering layer " + f[1] + " out of range (valid: 1.." + std::to_string(r.n_layer - 1) + ")";
                return false;
            }
            if (n.neuron < 0 || n.neuron >= r.n_embd) {
                err = "neuron steering index " + f[2] + " out of range (valid: 0.." + std::to_string(r.n_embd - 1) + ")";
                return false;
            }
            if (!std::isfinite(n.dose)) {
                err = "neuron steering dose for " + f[1] + ":" + f[2] + " must be finite";
                return false;
            }
            out.neurons.push_back(n);
        } else if (f[0] == "F" && f.size() == 2) {
            out.has_steer_from = true;
            out.steer_from = std::stoi(f[1]);
        } else if (f[0] == "H" && f.size() == 2) {
            const int i = find_by_name(r.heads, f[1]);
            if (i < 0) { err = "unknown head '" + f[1] + "'"; return false; }
            out.head = i;
        } else {
            err = "malformed adapter profile entry '" + entry + "'";
            return false;
        }
    }

    if (explicit_lora) {
        out.loras = loras;
    } else {
        out.loras = default_profile().loras;
    }
    finalize(out);
    return true;
}

inline bool parse_profile(const char * spec, profile & out, std::string & err) {
    try {
        return parse_profile_impl(spec, out, err);
    } catch (const std::exception & e) { // std::stof / std::stoi on a malformed number
        err = std::string("malformed adapter profile: ") + e.what();
        return false;
    }
}

// Composite steering vector for a profile: sum of strength * direction, plus each neuron
// dose at its (layer, channel). Always covers every cvec slot (layers 1..n_layer-1):
// llama_set_adapter_cvec only overwrites the layers the buffer reaches, so a shorter
// buffer would leave a previous profile's values live in the remaining layers.
inline std::vector<float> compose_cvec(const profile & p) {
    auto & r = reg();
    const size_t full = (size_t) r.n_embd * (size_t) std::max(r.n_layer - 1, 0);
    std::vector<float> data(full, 0.0f);
    for (const auto & [i, s] : p.cvecs) {
        const auto & src = r.cvecs[i].data;
        const size_t n = std::min(src.size(), data.size());
        for (size_t j = 0; j < n; ++j) {
            data[j] += s * src[j];
        }
    }
    for (const auto & nd : p.neurons) {
        // layer 1 lives at offset 0 (common_control_vector layout); range-checked in parse
        data[(size_t) (nd.layer - 1) * r.n_embd + nd.neuron] += nd.dose;
    }
    return data;
}

// Apply a profile's context-wide parts (LoRA set, head) to every context that runs on the
// registry's model (main, guidance, MTP draft...). Contexts on *other* models (a separate
// draft model) must not be passed. Steering is NOT applied here: it is per sequence, see
// bind_seq. Must be called between decodes. Returns false if llama rejected something.
inline bool apply(const profile & p, const std::vector<llama_context *> & ctxs) {
    auto & r = reg();
    if (!r.model) {
        return true; // no GGUF model / pools never loaded
    }

    // LoRA set; applied per context only when it changed, since it forces a scheduler
    // re-reserve inside llama
    std::string lora_key;
    for (const auto & [i, s] : p.loras) {
        lora_key += r.loras[i].name + "#" + r.loras[i].ident + "@" + fmt_scale(s) + ";";
    }

    for (llama_context * ctx : ctxs) {
        if (!ctx) {
            continue;
        }
        auto it_l = r.applied_lora.find(ctx);
        if (it_l == r.applied_lora.end() || it_l->second != lora_key) {
            std::vector<llama_adapter_lora *> adapters;
            std::vector<float> scales;
            for (const auto & [i, s] : p.loras) {
                adapters.push_back(r.loras[i].adapter);
                scales.push_back(s);
            }
            if (llama_set_adapters_lora(ctx, adapters.data(), adapters.size(), scales.data()) != 0) {
                fprintf(stderr, "friend: failed to apply LoRA set '%s'\n", lora_key.c_str());
                return false;
            }
            r.applied_lora[ctx] = lora_key;
        }

        // The context-wide control vector is never used any more (steering is per sequence);
        // clear it if something else ever set it, so it can't add on top of bind_seq's.
        auto it_c = r.applied_cvec.find(ctx);
        if (it_c != r.applied_cvec.end() && !it_c->second.empty()) {
            if (llama_set_adapter_cvec(ctx, nullptr, 0, r.n_embd, -1, -1) != 0) {
                return false;
            }
            it_c->second.clear();
        }
    }

    // Supported architectures keep the head on each context. This lets another
    // context sharing the same model decode with a different head at the same time.
    // Other architectures still use the model-wide compatibility path.
    llama_adapter_head * head = p.head >= 0 ? r.heads[p.head].head : nullptr;
    bool context_local = !ctxs.empty();
    for (llama_context * ctx : ctxs) {
        if (!ctx) continue;
        const int32_t rc = llama_set_adapter_head(ctx, head);
        if (rc == -2) {
            context_local = false;
            break;
        }
        if (rc != 0) {
            fprintf(stderr, "friend: failed to bind head '%s' to context\n", p.head_key.c_str());
            return false;
        }
    }
    if (context_local) {
        if (llama_model_get_head(r.model) && llama_model_set_head(r.model, nullptr) != 0) {
            return false;
        }
    } else if (llama_model_set_head(r.model, head) != 0) {
        fprintf(stderr, "friend: failed to apply head '%s'\n", p.head_key.c_str());
        return false;
    }
    return true;
}

// friend.cpp: bind a profile's steering to one sequence of one context, from position
// `from` on (0 = the whole sequence). A profile without steering removes the binding.
// Bindings are tracked per (context, sequence), so rebinding the same steering is free;
// a different dose is a ~n_layer * n_embd floats table write, no scheduler work.
// Must be called between decodes, before the sequence's tokens are decoded.
inline bool bind_seq(const profile & p, llama_context * ctx, llama_seq_id seq, llama_pos from) {
    auto & r = reg();
    if (!r.model || !ctx) {
        return true;
    }
    const std::string key = p.steered() ? p.steer_key + "@" + std::to_string(from) : std::string();
    auto & have = r.applied_seq[{ctx, seq}];
    if (have == key) {
        return true;
    }
    int32_t rc;
    if (key.empty()) {
        rc = llama_set_seq_cvec(ctx, seq, nullptr, 0, r.n_embd, 0);
    } else {
        const std::vector<float> data = compose_cvec(p);
        rc = llama_set_seq_cvec(ctx, seq, data.data(), data.size(), r.n_embd, from);
    }
    if (rc != 0) {
        fprintf(stderr, "friend: failed to bind steering '%s' to sequence %d\n", p.steer_key.c_str(), (int) seq);
        have = "?"; // unknown state: force a rebind next time
        return false;
    }
    have = key;
    return true;
}

// Forget per-context bookkeeping (call when a context is freed/recreated).
inline void forget_context(const llama_context * ctx) {
    reg().applied_lora.erase(ctx);
    reg().applied_cvec.erase(ctx);
    auto & seqs = reg().applied_seq;
    for (auto it = seqs.begin(); it != seqs.end();) {
        it = it->first.first == ctx ? seqs.erase(it) : std::next(it);
    }
}

} // namespace friend_adapters
