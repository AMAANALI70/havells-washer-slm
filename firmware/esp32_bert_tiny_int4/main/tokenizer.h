#pragma once

#include "bert_tiny_config.h"

/* ASCII input only. Returns sequence length or -1 for unsupported input. */
int tokenizer_encode(const char *text, int *out_ids, int *out_mask, int max_len);
int tokenizer_lookup(const char *token);
const char *tokenizer_id_to_token(int token_id);
