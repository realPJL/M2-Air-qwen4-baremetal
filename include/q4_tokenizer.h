#ifndef Q4_TOKENIZER_H
#define Q4_TOKENIZER_H

#include "q4_format.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_tokenizer q4_tokenizer_t;

/* Initialize tokenizer directly from the mmap'd tokenizer blob inside model.q4bin */
q4_tokenizer_t *q4_tok_init(const void *tok_blob, size_t tok_size);
void            q4_tok_free(q4_tokenizer_t *tok);

/* Encode UTF-8 text (handling special tokens like <|im_start|>, <|im_end|>) into token IDs.
 * Returns number of tokens written (up to max_tokens). */
int q4_tok_encode(const q4_tokenizer_t *tok, const char *text, int32_t *out_ids, int max_tokens);

/* Decode a single token ID into raw UTF-8 bytes. Returns byte length written (not NUL-terminated unless space allows). */
int q4_tok_decode_piece(const q4_tokenizer_t *tok, int32_t id, char *out_buf, int buf_size);

/* Find token ID by exact string match, or -1 if not found */
int32_t q4_tok_find(const q4_tokenizer_t *tok, const char *str, size_t len);

/* Returns 1 if token is a control/special token (type == 3) */
int q4_tok_is_special(const q4_tokenizer_t *tok, int32_t id);

#ifdef __cplusplus
}
#endif

#endif /* Q4_TOKENIZER_H */
