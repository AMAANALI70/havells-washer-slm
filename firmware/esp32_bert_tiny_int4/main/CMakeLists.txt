idf_component_register(
    SRCS
        "main.c"
        "int4_ops.c"
        "bert_inference.c"
        "tokenizer.c"
        "tokenizer_vocab.c"
        "servo_indicator.c"
    INCLUDE_DIRS
        "."
    EMBED_FILES "bert_tiny_int4.bin"
    PRIV_REQUIRES esp_driver_ledc esp_driver_gpio esp_timer
)
