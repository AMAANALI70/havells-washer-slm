/* ASCII BERT BasicTokenizer + greedy WordPiece for the full pretrained vocab. */
#include "tokenizer.h"
#include "tokenizer_vocab.h"
#include <ctype.h>
#include <string.h>

#define TEXT_BUFFER_BYTES 512
#define WORD_BUFFER_BYTES 128

int tokenizer_lookup(const char *token) { return vocab_lookup(token); }
const char *tokenizer_id_to_token(int id) { return vocab_id_to_token(id); }

static int wordpiece(const char *word, int *ids, int capacity)
{
    int length = (int)strlen(word);
    if (length > 100) { ids[0] = TOKEN_UNK_ID; return 1; }
    int count = 0;
    int start = 0;
    while (start < length) {
        int matched = 0;
        for (int end = length; end > start; --end) {
            char candidate[WORD_BUFFER_BYTES + 2];
            int prefix = start ? 2 : 0;
            if (prefix) { candidate[0] = '#'; candidate[1] = '#'; }
            memcpy(candidate + prefix, word + start, (size_t)(end - start));
            candidate[prefix + end - start] = '\0';
            int id = vocab_lookup(candidate);
            if (id != TOKEN_UNK_ID) {
                if (count >= capacity) { ids[0] = TOKEN_UNK_ID; return 1; }
                ids[count++] = id;
                start = end;
                matched = 1;
                break;
            }
        }
        if (!matched) { ids[0] = TOKEN_UNK_ID; return 1; }
    }
    return count;
}

static void append_word(const char *word, int *out_ids, int *count, int limit)
{
    int pieces[WORD_BUFFER_BYTES];
    int n = wordpiece(word, pieces, WORD_BUFFER_BYTES);
    for (int i = 0; i < n && *count < limit; ++i)
        out_ids[1 + (*count)++] = pieces[i];
}

int tokenizer_encode(const char *text, int *out_ids, int *out_mask, int max_len)
{
    if (!text || !out_ids || !out_mask || max_len < 2 || max_len > BERT_MAX_SEQ_LEN)
        return -1;
    size_t text_len = strlen(text);
    if (text_len >= TEXT_BUFFER_BYTES) return -1;
    char word[WORD_BUFFER_BYTES];
    int word_len = 0;
    int count = 0;
    int limit = max_len - 2;
    for (size_t i = 0; i <= text_len; ++i) {
        unsigned char ch = (unsigned char)text[i];
        if (ch >= 128) return -1; /* Unicode normalization is not implemented. */
        if (ch && isalnum(ch)) {
            if (word_len >= WORD_BUFFER_BYTES - 1) return -1;
            word[word_len++] = (char)tolower(ch);
            continue;
        }
        if (word_len) {
            word[word_len] = '\0';
            append_word(word, out_ids, &count, limit);
            word_len = 0;
        }
        if (ch && !isspace(ch) && count < limit) {
            char punctuation[2] = {(char)ch, '\0'};
            out_ids[1 + count++] = vocab_lookup(punctuation);
        }
    }
    int seq_len = count + 2;
    out_ids[0] = TOKEN_CLS_ID;
    out_ids[1 + count] = TOKEN_SEP_ID;
    for (int i = 0; i < seq_len; ++i) out_mask[i] = 1;
    for (int i = seq_len; i < max_len; ++i) {
        out_ids[i] = TOKEN_PAD_ID;
        out_mask[i] = 0;
    }
    return seq_len;
}
