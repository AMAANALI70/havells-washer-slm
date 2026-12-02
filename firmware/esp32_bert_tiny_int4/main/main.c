/* ESP32-WROOM-32 pretrained BERT-tiny INT4 inference demonstration. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "bert_inference.h"
#include "bert_weights.h"
#include "tokenizer.h"

static const char *TAG = "BERT_ESP32";
extern const uint8_t bert_weights_start[] asm("_binary_bert_tiny_int4_bin_start");
extern const uint8_t bert_weights_end[] asm("_binary_bert_tiny_int4_bin_end");

static const char * const examples[] = {
    "start cotton wash at 40 degrees",
    "pause the cycle",
    "set spin speed to 1200 rpm",
};

static void memory_report(const char *stage)
{
    ESP_LOGI(TAG, "%s: free heap=%u B, largest 8-bit block=%u B", stage,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT),
             (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
}

void app_main(void)
{
    size_t model_bytes = (size_t)(bert_weights_end - bert_weights_start);
    ESP_LOGI(TAG, "ESP32 pretrained BERT-tiny; model=%u B; context=%u B",
             (unsigned)model_bytes, (unsigned)sizeof(BertContext));
    if (model_bytes != BERT_BINARY_BYTES) {
        ESP_LOGE(TAG, "Embedded model length differs from generated descriptor");
        return;
    }
    memory_report("before allocation");
    BertContext *ctx = heap_caps_malloc(sizeof(BertContext), MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
    if (!ctx) {
        ESP_LOGE(TAG, "Cannot allocate BERT context in internal RAM");
        return;
    }
    memory_report("after allocation");
    for (size_t example = 0; example < sizeof(examples) / sizeof(examples[0]); ++example) {
        memset(ctx, 0, sizeof(*ctx));
        const char *sentence = examples[example];
        ctx->seq_len = tokenizer_encode(sentence, ctx->input_ids,
                                        ctx->attention_mask, BERT_MAX_SEQ_LEN);
        if (ctx->seq_len < 0) {
            ESP_LOGE(TAG, "Tokenizer rejected: %s", sentence);
            continue;
        }
        ESP_LOGI(TAG, "Text: %s", sentence);
        for (int i = 0; i < BERT_MAX_SEQ_LEN; ++i)
            ESP_LOGI(TAG, "token[%d]=%d mask=%d", i, ctx->input_ids[i], ctx->attention_mask[i]);
        int64_t start = esp_timer_get_time();
        bool ok = bert_infer(ctx, bert_weights_start, model_bytes);
        uint32_t elapsed_us = (uint32_t)(esp_timer_get_time() - start);
        if (!ok) {
            ESP_LOGE(TAG, "Model input or binary descriptor invalid");
            continue;
        }
        ESP_LOGI(TAG, "encoder and pooler time: %u us", (unsigned)elapsed_us);
        for (int i = 0; i < 8; ++i)
            ESP_LOGI(TAG, "pooled[%d]=%.7f", i, ctx->pooled[i]);
        memory_report("after inference");
    }
    free(ctx);
    memory_report("after release");
    ESP_LOGI(TAG, "Pretrained encoder demo complete; no command head is present");
}
