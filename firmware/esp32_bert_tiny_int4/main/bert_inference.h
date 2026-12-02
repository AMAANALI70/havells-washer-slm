#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "bert_tiny_config.h"

/* Scratch footprint is about 45 KiB at sequence length 16. */
typedef struct {
    float hidden[BERT_MAX_SEQ_LEN][BERT_HIDDEN_SIZE];
    float q[BERT_MAX_SEQ_LEN][BERT_HIDDEN_SIZE];
    float k[BERT_MAX_SEQ_LEN][BERT_HIDDEN_SIZE];
    float v[BERT_MAX_SEQ_LEN][BERT_HIDDEN_SIZE];
    float attention[BERT_NUM_HEADS][BERT_MAX_SEQ_LEN][BERT_MAX_SEQ_LEN];
    float attention_out[BERT_MAX_SEQ_LEN][BERT_HIDDEN_SIZE];
    float ffn_row[BERT_FFN_SIZE];
    float pooled[BERT_HIDDEN_SIZE];
    int input_ids[BERT_MAX_SEQ_LEN];
    int attention_mask[BERT_MAX_SEQ_LEN];
    int seq_len;
} BertContext;

_Static_assert(sizeof(BertContext) < 65536, "BERT scratch context must stay below 64 KiB");

/* Runs the pretrained encoder and pooler. There is no classification head. */
bool bert_infer(BertContext *ctx, const uint8_t *flash_weights, size_t model_bytes);
