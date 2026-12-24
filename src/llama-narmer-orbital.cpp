#include "llama-narmer-orbital.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

static uint32_t orbital_getenv_u32(const char * name, uint32_t fallback) {
    const char * val = std::getenv(name);
    if (!val || !val[0]) {
        return fallback;
    }
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(val, &end, 10);
    return (end == val) ? fallback : static_cast<uint32_t>(parsed);
}

llama_narmer_orbital_config llama_narmer_orbital_config::from_env(bool narmer_enabled) {
    llama_narmer_orbital_config cfg;
    const char * en = std::getenv("LLAMA_NARMER_TIER2");
    if (en && en[0]) {
        cfg.enabled = (std::strcmp(en, "0") != 0 && std::strcmp(en, "false") != 0);
    } else {
        cfg.enabled = narmer_enabled;
    }
    cfg.recalled_cap = orbital_getenv_u32("LLAMA_NARMER_RECALLED", cfg.recalled_cap);
    cfg.max_records  = orbital_getenv_u32("LLAMA_NARMER_RECALL_K", cfg.max_records);
    cfg.max_chars    = orbital_getenv_u32("LLAMA_NARMER_CHUNK_CHARS", cfg.max_chars);
    return cfg;
}

static bool is_stopword(const std::string & t) {
    static const std::unordered_set<std::string> stops = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "can", "will", "just",
        "what", "when", "where", "which", "who", "how", "why", "does", "did", "into",
        "about", "than", "then", "them", "they", "their", "there", "here", "also",
        "some", "such", "only", "more", "most", "very", "been", "being", "its", "our",
    };
    return t.size() <= 2 || stops.count(t) != 0;
}

static bool is_identifier_like(const std::string & raw) {
    bool has_digit = false;
    bool has_under = false;
    bool has_upper_after_lower = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (std::isdigit(c)) has_digit = true;
        if (c == '_' || c == '-' || c == ':') has_under = true;
        if (i > 0 && std::isupper(c) && std::islower(static_cast<unsigned char>(raw[i - 1]))) {
            has_upper_after_lower = true;
        }
    }
    return has_digit || has_under || has_upper_after_lower;
}

static void push_lower(std::vector<std::string> & out, const std::string & s, bool skip_stop) {
    if (s.empty()) return;
    std::string low;
    low.reserve(s.size());
    for (unsigned char c : s) {
        low.push_back(static_cast<char>(std::tolower(c)));
    }
    if (!skip_stop || !is_stopword(low)) {
        out.push_back(std::move(low));
    }
}

// Extract normalized terms, including camelCase / snake_case sub-tokens.
static std::vector<std::string> tokenize_terms(const std::string & text, bool skip_stop, std::vector<bool> * out_ident = nullptr) {
    std::vector<std::string> terms;
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        while (i < n && !std::isalnum(static_cast<unsigned char>(text[i])) && text[i] != '_') {
            ++i;
        }
        const size_t start = i;
        while (i < n && (std::isalnum(static_cast<unsigned char>(text[i])) || text[i] == '_')) {
            ++i;
        }
        if (i <= start) continue;

        const std::string raw = text.substr(start, i - start);
        const bool ident = is_identifier_like(raw);
        const size_t before = terms.size();
        push_lower(terms, raw, skip_stop);
        if (out_ident && terms.size() > before) {
            out_ident->push_back(ident);
        }

        // split snake_case / camelCase sub-tokens for identifier recall
        if (ident && raw.size() >= 4) {
            std::string cur;
            for (size_t k = 0; k < raw.size(); ++k) {
                const unsigned char c = static_cast<unsigned char>(raw[k]);
                if (c == '_') {
                    if (cur.size() >= 3) {
                        const size_t b = terms.size();
                        push_lower(terms, cur, skip_stop);
                        if (out_ident && terms.size() > b) out_ident->push_back(false);
                    }
                    cur.clear();
                    continue;
                }
                if (k > 0 && std::isupper(c) && std::islower(static_cast<unsigned char>(raw[k - 1])) && cur.size() >= 3) {
                    const size_t b = terms.size();
                    push_lower(terms, cur, skip_stop);
                    if (out_ident && terms.size() > b) out_ident->push_back(false);
                    cur.clear();
                }
                cur.push_back(static_cast<char>(c));
            }
            if (cur.size() >= 3 && cur.size() < raw.size()) {
                const size_t b = terms.size();
                push_lower(terms, cur, skip_stop);
                if (out_ident && terms.size() > b) out_ident->push_back(false);
            }
        }
    }
    return terms;
}

static float jaccard_sim(const std::vector<std::string> & a, const std::vector<std::string> & b) {
    if (a.empty() || b.empty()) return 0.0f;
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            ++inter;
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    const size_t uni = a.size() + b.size() - inter;
    return uni ? static_cast<float>(inter) / static_cast<float>(uni) : 0.0f;
}

llama_narmer_orbital::llama_narmer_orbital(const llama_narmer_orbital_config & cfg) : cfg(cfg) {}

void llama_narmer_orbital::clear() {
    chunks.clear();
    inv_index.clear();
    total_term_len = 0;
}

void llama_narmer_orbital::index_chunk(const std::string & text, const std::string & breadcrumb, uint64_t pos_start) {
    if (text.empty()) return;

    const std::string combined = breadcrumb.empty() ? text : (breadcrumb + "\n" + text);
    auto terms = tokenize_terms(combined, true);
    if (terms.empty()) return;

    const uint32_t doc_id = static_cast<uint32_t>(chunks.size());
    std::unordered_map<std::string, uint16_t> tf_map;
    for (const auto & t : terms) {
        if (tf_map[t] < 65535u) {
            tf_map[t] += 1u;
        }
    }

    llama_narmer_chunk c;
    c.id         = doc_id;
    c.pos_start  = pos_start;
    c.breadcrumb = breadcrumb;
    c.text       = text;
    c.est_toks   = static_cast<uint32_t>((text.size() + 1u) / 2u);
    c.term_len   = static_cast<uint32_t>(terms.size());
    c.unique_terms.reserve(tf_map.size());

    for (const auto & [term, tf] : tf_map) {
        inv_index[term].push_back({ doc_id, tf });
        c.unique_terms.push_back(term);
    }
    std::sort(c.unique_terms.begin(), c.unique_terms.end());

    total_term_len += c.term_len;
    chunks.push_back(std::move(c));
}

size_t llama_narmer_orbital::ingest_text(const std::string & text, uint64_t base_token_pos, uint64_t total_tokens_in_text) {
    if (text.empty()) return 0;

    const size_t start_count = chunks.size();
    const size_t text_len    = text.size();
    const size_t max_chars   = std::max<size_t>(128u, cfg.max_chars);

    std::string cur_breadcrumb;
    std::string buf;
    size_t buf_start_char = 0;

    auto flush = [&](size_t end_char) {
        if (buf.empty()) return;
        const uint64_t pos_est = base_token_pos + (text_len ? (buf_start_char * total_tokens_in_text) / text_len : 0);
        index_chunk(buf, cur_breadcrumb, pos_est);
        buf.clear();
        buf_start_char = end_char;
    };

    size_t line_start = 0;
    while (line_start < text_len) {
        size_t nl = text.find('\n', line_start);
        if (nl == std::string::npos) {
            nl = text_len;
        }
        const size_t line_end = (nl < text_len) ? (nl + 1) : nl;
        const std::string line = text.substr(line_start, line_end - line_start);

        // detect structural breadcrumbs (git diffs, file headers, markdown headings)
        if (line.rfind("diff --git ", 0) == 0 || line.rfind("+++ b/", 0) == 0) {
            flush(line_start);
            std::string hdr = line;
            while (!hdr.empty() && (hdr.back() == '\n' || hdr.back() == '\r')) hdr.pop_back();
            cur_breadcrumb = "[File: " + hdr + "]";
        } else if (line.size() >= 3 && line[0] == '#' && (line[1] == ' ' || line[1] == '#')) {
            flush(line_start);
            std::string hdr = line;
            while (!hdr.empty() && (hdr.back() == '\n' || hdr.back() == '\r')) hdr.pop_back();
            cur_breadcrumb = "[Section: " + hdr + "]";
        }

        if (!buf.empty() && buf.size() + line.size() > max_chars) {
            flush(line_start);
        }

        // handle very long single lines
        if (line.size() > max_chars) {
            size_t off = 0;
            while (off < line.size()) {
                const size_t step = std::min(max_chars, line.size() - off);
                buf_start_char = line_start + off;
                buf = line.substr(off, step);
                flush(line_start + off + step);
                if (step == line.size() - off) break;
                off += step - std::min<size_t>(cfg.overlap_chars, step / 2);
            }
        } else {
            if (buf.empty()) {
                buf_start_char = line_start;
            }
            buf += line;
        }

        line_start = line_end;
    }

    flush(text_len);
    return chunks.size() - start_count;
}

std::string llama_narmer_orbital::recall_block(const std::string & query_text, uint32_t max_tokens) const {
    if (chunks.empty() || query_text.empty()) {
        return "";
    }

    const uint32_t budget = max_tokens > 0 ? max_tokens : cfg.recalled_cap;
    if (budget == 0) {
        return "";
    }

    std::vector<bool> q_ident;
    auto q_terms = tokenize_terms(query_text, true, &q_ident);
    if (q_terms.empty()) {
        return "";
    }

    const float N     = static_cast<float>(chunks.size());
    const float avgdl = std::max(1.0f, static_cast<float>(total_term_len) / N);

    // deduplicate query terms while keeping max ident boost
    std::unordered_map<std::string, float> q_boost;
    for (size_t i = 0; i < q_terms.size(); ++i) {
        const float b = (i < q_ident.size() && q_ident[i]) ? 2.0f : 1.0f;
        auto it = q_boost.find(q_terms[i]);
        if (it == q_boost.end() || b > it->second) {
            q_boost[q_terms[i]] = b;
        }
    }

    std::unordered_map<uint32_t, float> scores;
    for (const auto & [term, boost] : q_boost) {
        auto it = inv_index.find(term);
        if (it == inv_index.end()) continue;
        const float df  = static_cast<float>(it->second.size());
        const float idf = std::log((N - df + 0.5f) / (df + 0.5f) + 1.0f);
        for (const auto & p : it->second) {
            const float dl = static_cast<float>(chunks[p.doc_id].term_len);
            const float tf = static_cast<float>(p.tf);
            const float denom = tf + cfg.bm25_k1 * (1.0f - cfg.bm25_b + cfg.bm25_b * (dl / avgdl));
            scores[p.doc_id] += boost * idf * (tf * (cfg.bm25_k1 + 1.0f)) / std::max(denom, 1e-6f);
        }
    }

    if (scores.empty()) {
        return "";
    }

    // build candidate pool (top 64)
    std::vector<std::pair<uint32_t, float>> cands;
    cands.reserve(scores.size());
    for (const auto & kv : scores) {
        cands.push_back(kv);
    }
    std::sort(cands.begin(), cands.end(), [](const auto & a, const auto & b) {
        return a.second > b.second;
    });
    if (cands.size() > 64u) {
        cands.resize(64u);
    }

    // bigram phrase bonus on top candidates
    if (q_terms.size() >= 2) {
        std::vector<std::string> bigrams;
        for (size_t i = 0; i + 1 < q_terms.size(); ++i) {
            bigrams.push_back(q_terms[i] + " " + q_terms[i + 1]);
        }
        for (auto & [doc_id, sc] : cands) {
            std::string low_doc = chunks[doc_id].text;
            std::transform(low_doc.begin(), low_doc.end(), low_doc.begin(), [](unsigned char ch) {
                return static_cast<char>(std::tolower(ch));
            });
            for (const auto & bg : bigrams) {
                if (low_doc.find(bg) != std::string::npos) {
                    sc += 0.45f;
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const auto & a, const auto & b) {
            return a.second > b.second;
        });
    }

    const float max_score = std::max(1e-6f, cands[0].second);

    // MMR diversity selection within token budget
    std::vector<uint32_t> selected;
    std::vector<uint8_t>  used(cands.size(), 0);
    uint32_t used_tokens = 0;

    while (selected.size() < cfg.max_records && used_tokens < budget) {
        int   best_idx = -1;
        float best_val = -1e9f;

        for (size_t i = 0; i < cands.size(); ++i) {
            if (used[i]) continue;
            const uint32_t doc_id = cands[i].first;
            const uint32_t est    = std::max<uint32_t>(16u, chunks[doc_id].est_toks + 12u);
            if (!selected.empty() && used_tokens + est > budget) {
                continue;
            }

            float max_sim = 0.0f;
            for (uint32_t sid : selected) {
                max_sim = std::max(max_sim, jaccard_sim(chunks[doc_id].unique_terms, chunks[sid].unique_terms));
            }
            const float norm_sc = cands[i].second / max_score;
            const float mmr     = cfg.mmr_lambda * norm_sc - (1.0f - cfg.mmr_lambda) * max_sim;
            if (mmr > best_val) {
                best_val = mmr;
                best_idx = static_cast<int>(i);
            }
        }

        if (best_idx < 0) {
            break;
        }
        used[best_idx] = 1;
        const uint32_t doc_id = cands[best_idx].first;
        selected.push_back(doc_id);
        used_tokens += std::max<uint32_t>(16u, chunks[doc_id].est_toks + 12u);
    }

    if (selected.empty()) {
        return "";
    }

    // sort selected passages chronologically
    std::sort(selected.begin(), selected.end(), [&](uint32_t a, uint32_t b) {
        return chunks[a].pos_start < chunks[b].pos_start;
    });

    std::string out;
    out.reserve(budget * 4u + 64u);
    out += "\n[Recalled context]\n";
    for (uint32_t doc_id : selected) {
        const auto & c = chunks[doc_id];
        if (!c.breadcrumb.empty()) {
            out += c.breadcrumb;
            out += "\n";
        }
        out += c.text;
        if (!out.empty() && out.back() != '\n') {
            out += "\n";
        }
        out += "---\n";
    }
    out += "[/Recalled context]\n";
    return out;
}
