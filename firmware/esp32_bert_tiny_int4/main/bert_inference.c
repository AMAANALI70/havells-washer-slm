#include "bert_inference.h"
#include "bert_weights.h"
#include "int4_ops.h"
#include <math.h>

static const uint8_t *tensor_bytes(const uint8_t *model, BertTensorId id)
{
    return model + kBertTensors[id].offset;
}

static void unpack(const uint8_t *model, BertTensorId id, float *output)
{
    const BertTensor *tensor = &kBertTensors[id];
    int4_unpack_dequantize(tensor_bytes(model, id), tensor->count, tensor->scale, output);
}

static void linear(const uint8_t *model, BertTensorId weight_id, const float *bias,
                   const float *input, float *output, int in_size, int out_size)
{
    int4_linear_forward(tensor_bytes(model, weight_id), bias, input, output,
                        in_size, out_size, kBertTensors[weight_id].scale);
}

static void layer_norm(float *row, const float *gamma, const float *beta)
{
    float mean = 0.0f;
    for (int i = 0; i < BERT_HIDDEN_SIZE; ++i) mean += row[i];
    mean /= BERT_HIDDEN_SIZE;
    float variance = 0.0f;
    for (int i = 0; i < BERT_HIDDEN_SIZE; ++i) {
        float delta = row[i] - mean;
        variance += delta * delta;
    }
    variance /= BERT_HIDDEN_SIZE;
    float inverse = 1.0f / sqrtf(variance + 1e-12f);
    for (int i = 0; i < BERT_HIDDEN_SIZE; ++i)
        row[i] = (row[i] - mean) * inverse * gamma[i] + beta[i];
}

static float gelu(float x)
{
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

static void embed(BertContext *ctx, const uint8_t *model)
{
    float word[BERT_HIDDEN_SIZE], position[BERT_HIDDEN_SIZE];
    float segment[BERT_HIDDEN_SIZE], gamma[BERT_HIDDEN_SIZE], beta[BERT_HIDDEN_SIZE];
    unpack(model, TENSOR_EMBED_TYPE, segment); /* segment ID zero */
    unpack(model, TENSOR_EMBED_NORM_W, gamma);
    unpack(model, TENSOR_EMBED_NORM_B, beta);
    const size_t row_bytes = BERT_HIDDEN_SIZE / 2;
    for (int pos = 0; pos < ctx->seq_len; ++pos) {
        size_t word_offset = (size_t)ctx->input_ids[pos] * row_bytes;
        size_t pos_offset = (size_t)pos * row_bytes;
        int4_unpack_dequantize(tensor_bytes(model, TENSOR_EMBED_WORD) + word_offset,
                               BERT_HIDDEN_SIZE, kBertTensors[TENSOR_EMBED_WORD].scale, word);
        int4_unpack_dequantize(tensor_bytes(model, TENSOR_EMBED_POS) + pos_offset,
                               BERT_HIDDEN_SIZE, kBertTensors[TENSOR_EMBED_POS].scale, position);
        for (int i = 0; i < BERT_HIDDEN_SIZE; ++i)
            ctx->hidden[pos][i] = word[i] + position[i] + segment[i];
        layer_norm(ctx->hidden[pos], gamma, beta);
    }
}

static void softmax(float *scores, int count)
{
    float peak = scores[0];
    for (int i = 1; i < count; ++i) if (scores[i] > peak) peak = scores[i];
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        scores[i] = expf(scores[i] - peak);
        sum += scores[i];
    }
    for (int i = 0; i < count; ++i) scores[i] /= sum;
}

static void attention(BertContext *ctx, const uint8_t *model, int layer)
{
    BertTensorId q = layer ? TENSOR_L1_ATTN_Q_W : TENSOR_L0_ATTN_Q_W;
    BertTensorId qb = layer ? TENSOR_L1_ATTN_Q_B : TENSOR_L0_ATTN_Q_B;
    BertTensorId k = layer ? TENSOR_L1_ATTN_K_W : TENSOR_L0_ATTN_K_W;
    BertTensorId kb = layer ? TENSOR_L1_ATTN_K_B : TENSOR_L0_ATTN_K_B;
    BertTensorId v = layer ? TENSOR_L1_ATTN_V_W : TENSOR_L0_ATTN_V_W;
    BertTensorId vb = layer ? TENSOR_L1_ATTN_V_B : TENSOR_L0_ATTN_V_B;
    BertTensorId o = layer ? TENSOR_L1_ATTN_O_W : TENSOR_L0_ATTN_O_W;
    BertTensorId ob = layer ? TENSOR_L1_ATTN_O_B : TENSOR_L0_ATTN_O_B;
    float q_bias[BERT_HIDDEN_SIZE], k_bias[BERT_HIDDEN_SIZE];
    float v_bias[BERT_HIDDEN_SIZE], o_bias[BERT_HIDDEN_SIZE];
    float projected[BERT_HIDDEN_SIZE];
    unpack(model, qb, q_bias);
    unpack(model, kb, k_bias);
    unpack(model, vb, v_bias);
    unpack(model, ob, o_bias);
    for (int pos = 0; pos < ctx->seq_len; ++pos) {
        linear(model, q, q_bias, ctx->hidden[pos], ctx->q[pos], BERT_HIDDEN_SIZE, BERT_HIDDEN_SIZE);
        linear(model, k, k_bias, ctx->hidden[pos], ctx->k[pos], BERT_HIDDEN_SIZE, BERT_HIDDEN_SIZE);
        linear(model, v, v_bias, ctx->hidden[pos], ctx->v[pos], BERT_HIDDEN_SIZE, BERT_HIDDEN_SIZE);
    }
    for (int head = 0; head < BERT_NUM_HEADS; ++head) {
        int base = head * BERT_HEAD_DIM;
        for (int query = 0; query < ctx->seq_len; ++query) {
            float *scores = ctx->attention[head][query];
            for (int key = 0; key < ctx->seq_len; ++key) {
                float dot = 0.0f;
                for (int d = 0; d < BERT_HEAD_DIM; ++d)
                    dot += ctx->q[query][base + d] * ctx->k[key][base + d];
                scores[key] = ctx->attention_mask[key] ?
                              dot * (1.0f / sqrtf((float)BERT_HEAD_DIM)) : -1e9f;
            }
            softmax(scores, ctx->seq_len);
            for (int d = 0; d < BERT_HEAD_DIM; ++d) {
                float value = 0.0f;
                for (int key = 0; key < ctx->seq_len; ++key)
                    value += scores[key] * ctx->v[key][base + d];
                ctx->attention_out[query][base + d] = value;
            }
        }
    }
    for (int pos = 0; pos < ctx->seq_len; ++pos) {
        linear(model, o, o_bias, ctx->attention_out[pos], projected,
               BERT_HIDDEN_SIZE, BERT_HIDDEN_SIZE);
        for (int i = 0; i < BERT_HIDDEN_SIZE; ++i)
            ctx->hidden[pos][i] += projected[i];
    }
}

static void feed_forward(BertContext *ctx, const uint8_t *model, int layer)
{
    BertTensorId w1 = layer ? TENSOR_L1_FFN1_W : TENSOR_L0_FFN1_W;
    BertTensorId b1 = layer ? TENSOR_L1_FFN1_B : TENSOR_L0_FFN1_B;
    BertTensorId w2 = layer ? TENSOR_L1_FFN2_W : TENSOR_L0_FFN2_W;
    BertTensorId b2 = layer ? TENSOR_L1_FFN2_B : TENSOR_L0_FFN2_B;
    float bias1[BERT_FFN_SIZE], bias2[BERT_HIDDEN_SIZE];
    float projected[BERT_HIDDEN_SIZE];
    unpack(model, b1, bias1);
    unpack(model, b2, bias2);
    for (int pos = 0; pos < ctx->seq_len; ++pos) {
        linear(model, w1, bias1, ctx->hidden[pos], ctx->ffn_row,
               BERT_HIDDEN_SIZE, BERT_FFN_SIZE);
        for (int i = 0; i < BERT_FFN_SIZE; ++i) ctx->ffn_row[i] = gelu(ctx->ffn_row[i]);
        linear(model, w2, bias2, ctx->ffn_row, projected,
               BERT_FFN_SIZE, BERT_HIDDEN_SIZE);
        for (int i = 0; i < BERT_HIDDEN_SIZE; ++i)
            ctx->hidden[pos][i] += projected[i];
    }
}

static void encoder_layer(BertContext *ctx, const uint8_t *model, int layer)
{
    BertTensorId aw = layer ? TENSOR_L1_ATTN_NORM_W : TENSOR_L0_ATTN_NORM_W;
    BertTensorId ab = layer ? TENSOR_L1_ATTN_NORM_B : TENSOR_L0_ATTN_NORM_B;
    BertTensorId fw = layer ? TENSOR_L1_FFN_NORM_W : TENSOR_L0_FFN_NORM_W;
    BertTensorId fb = layer ? TENSOR_L1_FFN_NORM_B : TENSOR_L0_FFN_NORM_B;
    float gamma[BERT_HIDDEN_SIZE], beta[BERT_HIDDEN_SIZE];
    attention(ctx, model, layer);
    unpack(model, aw, gamma);
    unpack(model, ab, beta);
    for (int pos = 0; pos < ctx->seq_len; ++pos) layer_norm(ctx->hidden[pos], gamma, beta);
    feed_forward(ctx, model, layer);
    unpack(model, fw, gamma);
    unpack(model, fb, beta);
    for (int pos = 0; pos < ctx->seq_len; ++pos) layer_norm(ctx->hidden[pos], gamma, beta);
}

bool bert_infer(BertContext *ctx, const uint8_t *model, size_t model_bytes)
{
    if (!ctx || !model || model_bytes != BERT_BINARY_BYTES ||
        ctx->seq_len < 2 || ctx->seq_len > BERT_MAX_SEQ_LEN) return false;
    for (int i = 0; i < ctx->seq_len; ++i)
        if (ctx->input_ids[i] < 0 || ctx->input_ids[i] >= BERT_VOCAB_SIZE) return false;
    for (int i = 0; i < TENSOR_COUNT; ++i) {
        const BertTensor *tensor = &kBertTensors[i];
        if ((size_t)tensor->offset + (tensor->count + 1u) / 2u > model_bytes) return false;
    }
    embed(ctx, model);
    for (int layer = 0; layer < BERT_NUM_LAYERS; ++layer) encoder_layer(ctx, model, layer);
    float bias[BERT_HIDDEN_SIZE];
    unpack(model, TENSOR_POOLER_B, bias);
    linear(model, TENSOR_POOLER_W, bias, ctx->hidden[0], ctx->pooled,
           BERT_HIDDEN_SIZE, BERT_HIDDEN_SIZE);
    for (int i = 0; i < BERT_HIDDEN_SIZE; ++i) ctx->pooled[i] = tanhf(ctx->pooled[i]);
    return true;
}
