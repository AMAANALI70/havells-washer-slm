#pragma once

/* Pretrained prajjwal1/bert-tiny, full vocabulary, short ESP32 inference window. */
#define BERT_HIDDEN_SIZE 128
#define BERT_NUM_LAYERS 2
#define BERT_NUM_HEADS 2
#define BERT_HEAD_DIM 64
#define BERT_FFN_SIZE 512
#define BERT_VOCAB_SIZE 30522
#define BERT_MAX_SEQ_LEN 16

#define TOKEN_PAD_ID 0
#define TOKEN_UNK_ID 100
#define TOKEN_CLS_ID 101
#define TOKEN_SEP_ID 102
