#include "q4_tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QTOK_MAGIC 0x4B4F5451U /* "QTOK" */

/* Open-addressing hash tables for fast O(1) piece lookup and BPE merge rank lookup */
typedef struct {
    uint64_t key;       /* FNV-1a hash or packed (left<<32|right) */
    uint32_t val;       /* token_id or merge_rank */
    uint32_t merged_id; /* used in merge table */
    uint8_t  used;
} q4_ht_slot_t;

struct q4_tokenizer {
    uint32_t        n_vocab;
    uint32_t        n_merges;
    uint32_t        vocab_bytes;
    const uint32_t *offsets;
    const uint16_t *lengths;
    const uint8_t  *types;
    const char     *arena;

    /* String -> token ID hash table */
    q4_ht_slot_t *str_ht;
    uint32_t      str_mask;

    /* (left_id, right_id) -> (rank, merged_id) hash table */
    q4_ht_slot_t *merge_ht;
    uint32_t      merge_mask;

    /* Special tokens list for greedy prefix matching during encode */
    uint32_t *special_ids;
    uint32_t  n_special;

    /* GPT-2 byte-level BPE mapping: raw byte (0..255) <-> UTF-8 encoded Unicode glyph */
    char     byte_to_utf8[256][4];
    uint8_t  byte_to_utf8_len[256];
    int16_t  unicode_to_byte[512]; /* codepoint U+0000..U+01FF -> raw byte 0..255 or -1 */
    int32_t  byte_tok_id[256];     /* raw byte -> single-token ID */
};

static uint64_t fnv1a(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static uint32_t next_pow2(uint32_t x) {
    uint32_t p = 1;
    while (p < x) p <<= 1;
    return p;
}

/* Standard GPT-2 / Qwen byte-to-unicode table */
static void init_gpt2_byte_tables(q4_tokenizer_t *tok) {
    for (int i = 0; i < 512; i++) tok->unicode_to_byte[i] = -1;
    int extra = 256;
    for (int b = 0; b < 256; b++) {
        int cp;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp = b;
        } else {
            cp = extra++;
        }
        tok->unicode_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) {
            tok->byte_to_utf8[b][0] = (char)cp;
            tok->byte_to_utf8_len[b] = 1;
        } else {
            tok->byte_to_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            tok->byte_to_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            tok->byte_to_utf8_len[b] = 2;
        }
    }
}

q4_tokenizer_t *q4_tok_init(const void *tok_blob, size_t tok_size) {
    if (!tok_blob || tok_size < sizeof(q4_tok_header_t)) return NULL;
    const uint8_t *p = (const uint8_t *)tok_blob;
    q4_tok_header_t hdr;
    memcpy(&hdr, p, sizeof(hdr));
    if (hdr.magic != QTOK_MAGIC) {
        fprintf(stderr, "q4_tok_init: invalid magic 0x%08x\n", hdr.magic);
        return NULL;
    }

    q4_tokenizer_t *tok = (q4_tokenizer_t *)calloc(1, sizeof(q4_tokenizer_t));
    if (!tok) return NULL;
    tok->n_vocab     = hdr.n_vocab;
    tok->n_merges    = hdr.n_merges;
    tok->vocab_bytes = hdr.vocab_bytes;

    size_t off = sizeof(q4_tok_header_t);
    tok->offsets = (const uint32_t *)(p + off); off += (size_t)hdr.n_vocab * sizeof(uint32_t);
    tok->lengths = (const uint16_t *)(p + off); off += (size_t)hdr.n_vocab * sizeof(uint16_t);
    tok->types   = (const uint8_t  *)(p + off); off += (size_t)hdr.n_vocab;
    off = (off + 3U) & ~3U;
    const q4_tok_merge_t *merges = (const q4_tok_merge_t *)(p + off);
    off += (size_t)hdr.n_merges * sizeof(q4_tok_merge_t);
    tok->arena = (const char *)(p + off);

    /* Build string -> ID hash table */
    uint32_t str_cap = next_pow2(hdr.n_vocab * 2 + 16);
    tok->str_ht = (q4_ht_slot_t *)calloc(str_cap, sizeof(q4_ht_slot_t));
    tok->str_mask = str_cap - 1;

    uint32_t n_sp = 0;
    for (uint32_t id = 0; id < hdr.n_vocab; id++) {
        const char *s = tok->arena + tok->offsets[id];
        uint16_t len = tok->lengths[id];
        uint64_t h = fnv1a(s, len);
        uint32_t slot = (uint32_t)h & tok->str_mask;
        while (tok->str_ht[slot].used) {
            slot = (slot + 1) & tok->str_mask;
        }
        tok->str_ht[slot].used = 1;
        tok->str_ht[slot].key  = h;
        tok->str_ht[slot].val  = id;
        if (tok->types[id] == 3 && len > 0) n_sp++;
    }

    /* Collect special tokens sorted longest-first for greedy matching */
    tok->special_ids = (uint32_t *)malloc((n_sp + 1) * sizeof(uint32_t));
    tok->n_special = 0;
    for (uint32_t id = 0; id < hdr.n_vocab; id++) {
        if (tok->types[id] == 3 && tok->lengths[id] > 0) {
            tok->special_ids[tok->n_special++] = id;
        }
    }
    /* Insertion sort special tokens descending by length (usually < 40 special tokens) */
    for (uint32_t i = 1; i < tok->n_special; i++) {
        uint32_t id = tok->special_ids[i];
        uint16_t l = tok->lengths[id];
        uint32_t j = i;
        while (j > 0 && tok->lengths[tok->special_ids[j - 1]] < l) {
            tok->special_ids[j] = tok->special_ids[j - 1];
            j--;
        }
        tok->special_ids[j] = id;
    }

    /* Build BPE merge hash table */
    uint32_t m_cap = next_pow2(hdr.n_merges * 2 + 16);
    tok->merge_ht = (q4_ht_slot_t *)calloc(m_cap, sizeof(q4_ht_slot_t));
    tok->merge_mask = m_cap - 1;
    for (uint32_t r = 0; r < hdr.n_merges; r++) {
        uint64_t k = ((uint64_t)merges[r].left_id << 32) | (uint64_t)merges[r].right_id;
        uint32_t slot = (uint32_t)mix64(k) & tok->merge_mask;
        while (tok->merge_ht[slot].used) {
            if (tok->merge_ht[slot].key == k) break;
            slot = (slot + 1) & tok->merge_mask;
        }
        if (!tok->merge_ht[slot].used) {
            tok->merge_ht[slot].used = 1;
            tok->merge_ht[slot].key = k;
            tok->merge_ht[slot].val = r;
            tok->merge_ht[slot].merged_id = merges[r].merged_id;
        }
    }

    init_gpt2_byte_tables(tok);
    for (int b = 0; b < 256; b++) {
        tok->byte_tok_id[b] = q4_tok_find(tok, tok->byte_to_utf8[b], tok->byte_to_utf8_len[b]);
    }
    return tok;
}

void q4_tok_free(q4_tokenizer_t *tok) {
    if (!tok) return;
    free(tok->str_ht);
    free(tok->merge_ht);
    free(tok->special_ids);
    free(tok);
}

int32_t q4_tok_find(const q4_tokenizer_t *tok, const char *str, size_t len) {
    uint64_t h = fnv1a(str, len);
    uint32_t slot = (uint32_t)h & tok->str_mask;
    while (tok->str_ht[slot].used) {
        if (tok->str_ht[slot].key == h) {
            uint32_t id = tok->str_ht[slot].val;
            if (tok->lengths[id] == len && memcmp(tok->arena + tok->offsets[id], str, len) == 0) {
                return (int32_t)id;
            }
        }
        slot = (slot + 1) & tok->str_mask;
    }
    return -1;
}

int q4_tok_is_special(const q4_tokenizer_t *tok, int32_t id) {
    if (!tok || id < 0 || (uint32_t)id >= tok->n_vocab) return 0;
    return tok->types[id] == 3;
}

static int lookup_merge(const q4_tokenizer_t *tok, uint32_t left, uint32_t right, uint32_t *rank, uint32_t *merged) {
    uint64_t k = ((uint64_t)left << 32) | (uint64_t)right;
    uint32_t slot = (uint32_t)mix64(k) & tok->merge_mask;
    while (tok->merge_ht[slot].used) {
        if (tok->merge_ht[slot].key == k) {
            *rank = tok->merge_ht[slot].val;
            *merged = tok->merge_ht[slot].merged_id;
            return 1;
        }
        slot = (slot + 1) & tok->merge_mask;
    }
    return 0;
}

/* Encode a single pre-tokenized chunk via byte-level BPE */
static int bpe_encode_chunk(const q4_tokenizer_t *tok, const uint8_t *bytes, size_t len, int32_t *out, int max_out) {
    if (len == 0) return 0;
    /* Fast path: check if entire GPT-2 encoded chunk is already a single vocab token */
    if (len <= 128) {
        char gbuf[256];
        size_t glen = 0;
        for (size_t i = 0; i < len; i++) {
            uint8_t l = tok->byte_to_utf8_len[bytes[i]];
            memcpy(gbuf + glen, tok->byte_to_utf8[bytes[i]], l);
            glen += l;
        }
        int32_t direct = q4_tok_find(tok, gbuf, glen);
        if (direct >= 0) {
            if (max_out > 0) out[0] = direct;
            return 1;
        }
    }

    int32_t *syms = (int32_t *)malloc(len * sizeof(int32_t));
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        int32_t id = tok->byte_tok_id[bytes[i]];
        if (id >= 0) syms[n++] = id;
    }

    /* Iteratively merge lowest-rank adjacent pair */
    while (n >= 2) {
        uint32_t best_rank = 0xFFFFFFFFU;
        uint32_t best_merged = 0;
        size_t   best_pos = (size_t)-1;
        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t rank, merged;
            if (lookup_merge(tok, (uint32_t)syms[i], (uint32_t)syms[i + 1], &rank, &merged)) {
                if (rank < best_rank) {
                    best_rank = rank;
                    best_merged = merged;
                    best_pos = i;
                }
            }
        }
        if (best_pos == (size_t)-1) break;
        syms[best_pos] = (int32_t)best_merged;
        memmove(syms + best_pos + 1, syms + best_pos + 2, (n - best_pos - 2) * sizeof(int32_t));
        n--;
    }

    int count = (int)((n < (size_t)max_out) ? n : (size_t)max_out);
    memcpy(out, syms, (size_t)count * sizeof(int32_t));
    free(syms);
    return count;
}

static int is_ascii_letter(uint8_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int is_ascii_digit(uint8_t c)  { return (c >= '0' && c <= '9'); }
static int is_utf8_cont(uint8_t c)    { return (c & 0xC0) == 0x80; }
static int is_letter_byte(uint8_t c)  { return is_ascii_letter(c) || c >= 0x80; }

/* Qwen2/Qwen4 style pre-tokenizer: splits contractions, words (with optional leading space),
 * single digits (Qwen splits digits 1-by-1!), newlines, spaces, and punctuation. */
static size_t next_qwen_chunk(const uint8_t *s, size_t pos, size_t len) {
    if (pos >= len) return pos;
    uint8_t c = s[pos];

    /* English contractions: 's 't 're 've 'm 'll 'd */
    if (c == '\'' && pos + 1 < len) {
        uint8_t c1 = (uint8_t)tolower(s[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2;
        if (pos + 2 < len) {
            uint8_t c2 = (uint8_t)tolower(s[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return pos + 3;
            }
        }
    }

    /* Single digit (Qwen regex \p{N} splits every digit individually!) */
    if (is_ascii_digit(c)) return pos + 1;

    /* Newlines (\r|\n)+ */
    if (c == '\r' || c == '\n') {
        size_t p = pos + 1;
        while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
        return p;
    }

    /* Optional leading space + letters, or pure whitespace run */
    if (c == ' ') {
        if (pos + 1 < len && is_letter_byte(s[pos + 1])) {
            size_t p = pos + 2;
            while (p < len && (is_letter_byte(s[p]) || is_utf8_cont(s[p]))) p++;
            return p;
        }
        /* Pure space run (keep last space for following word if any) */
        size_t p = pos + 1;
        while (p < len && s[p] == ' ') p++;
        if (p > pos + 1 && p < len && s[p] != '\r' && s[p] != '\n') {
            return p - 1;
        }
        return p;
    }

    /* Letters / UTF-8 word */
    if (is_letter_byte(c)) {
        size_t p = pos + 1;
        while (p < len && (is_letter_byte(s[p]) || is_utf8_cont(s[p]))) p++;
        return p;
    }

    /* Punctuation / symbols (consume non-alnum, non-space run up to trailing newline) */
    size_t p = pos + 1;
    while (p < len && !is_letter_byte(s[p]) && !is_ascii_digit(s[p]) &&
           s[p] != ' ' && s[p] != '\r' && s[p] != '\n' && s[p] != '\'') {
        p++;
    }
    return p;
}

int q4_tok_encode(const q4_tokenizer_t *tok, const char *text, int32_t *out_ids, int max_tokens) {
    if (!tok || !text || !out_ids || max_tokens <= 0) return 0;
    const size_t len = strlen(text);
    const uint8_t *s = (const uint8_t *)text;
    size_t pos = 0;
    int out_n = 0;

    while (pos < len && out_n < max_tokens) {
        /* 1. Check special tokens first (longest match) */
        int matched_sp = 0;
        if (s[pos] == '<') {
            for (uint32_t i = 0; i < tok->n_special; i++) {
                uint32_t sid = tok->special_ids[i];
                uint16_t slen = tok->lengths[sid];
                if (pos + slen <= len && memcmp(text + pos, tok->arena + tok->offsets[sid], slen) == 0) {
                    out_ids[out_n++] = (int32_t)sid;
                    pos += slen;
                    matched_sp = 1;
                    break;
                }
            }
        }
        if (matched_sp) continue;

        /* 2. Find next special token boundary so pre-tokenizer never crosses it */
        size_t limit = len;
        for (size_t k = pos + 1; k < len; k++) {
            if (s[k] == '<') {
                for (uint32_t i = 0; i < tok->n_special; i++) {
                    uint32_t sid = tok->special_ids[i];
                    uint16_t slen = tok->lengths[sid];
                    if (k + slen <= len && memcmp(text + k, tok->arena + tok->offsets[sid], slen) == 0) {
                        limit = k;
                        break;
                    }
                }
                if (limit != len) break;
            }
        }

        size_t next = next_qwen_chunk(s, pos, limit);
        if (next <= pos) next = pos + 1;
        out_n += bpe_encode_chunk(tok, s + pos, next - pos, out_ids + out_n, max_tokens - out_n);
        pos = next;
    }
    return out_n;
}

int q4_tok_decode_piece(const q4_tokenizer_t *tok, int32_t id, char *out_buf, int buf_size) {
    if (!tok || id < 0 || (uint32_t)id >= tok->n_vocab || buf_size <= 0) return 0;
    const uint8_t *s = (const uint8_t *)(tok->arena + tok->offsets[id]);
    const size_t len = tok->lengths[id];

    /* Special tokens print verbatim (or caller checks q4_tok_is_special) */
    if (tok->types[id] == 3) {
        int n = (int)((len < (size_t)buf_size) ? len : (size_t)buf_size);
        memcpy(out_buf, s, (size_t)n);
        return n;
    }

    /* Reverse GPT-2 byte-level unicode encoding back to raw UTF-8 bytes */
    int out_n = 0;
    size_t i = 0;
    while (i < len && out_n < buf_size) {
        uint32_t cp = 0;
        size_t adv = 1;
        if (s[i] < 0x80) {
            cp = s[i];
        } else if ((s[i] & 0xE0) == 0xC0 && i + 1 < len) {
            cp = ((uint32_t)(s[i] & 0x1F) << 6) | (uint32_t)(s[i + 1] & 0x3F);
            adv = 2;
        } else if ((s[i] & 0xF0) == 0xE0 && i + 2 < len) {
            cp = ((uint32_t)(s[i] & 0x0F) << 12) | ((uint32_t)(s[i + 1] & 0x3F) << 6) | (uint32_t)(s[i + 2] & 0x3F);
            adv = 3;
        } else if ((s[i] & 0xF8) == 0xF0 && i + 3 < len) {
            cp = ((uint32_t)(s[i] & 0x07) << 18) | ((uint32_t)(s[i + 1] & 0x3F) << 12) |
                 ((uint32_t)(s[i + 2] & 0x3F) << 6) | (uint32_t)(s[i + 3] & 0x3F);
            adv = 4;
        } else {
            out_buf[out_n++] = (char)s[i++];
            continue;
        }

        if (cp < 512 && tok->unicode_to_byte[cp] >= 0) {
            out_buf[out_n++] = (char)tok->unicode_to_byte[cp];
        } else {
            for (size_t k = 0; k < adv && out_n < buf_size; k++) {
                out_buf[out_n++] = (char)s[i + k];
            }
        }
        i += adv;
    }
    return out_n;
}
