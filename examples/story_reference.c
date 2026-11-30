// Included after a pinned llama2.c runtime with activation quantization enabled.
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    Transformer model;
    Tokenizer tokenizer;
    build_transformer(&model, argv[1]);
    build_tokenizer(&tokenizer, argv[2], model.config.vocab_size);
    char line[2048], combined[2048];
    int prefix[2048], sequence[2048];
    while (fgets(line, sizeof(line), stdin)) {
        char *answer = strchr(line, '\t');
        if (answer == NULL || strchr(answer, '\n') == NULL) return 3;
        *answer++ = '\0';
        answer[strcspn(answer, "\n")] = '\0';
        if (snprintf(combined, sizeof(combined), "%s%s", line, answer) >= sizeof(combined) - 2) return 4;
        int pre_count, count;
        encode(&tokenizer, line, 1, 0, prefix, &pre_count);
        encode(&tokenizer, combined, 1, 0, sequence, &count);
        if (count <= pre_count || count > model.config.seq_len ||
            memcmp(sequence, prefix, pre_count * sizeof(int))) return 5;
        double total = 0.0;
        for (int pos = 0; pos < count - 1; pos++) {
            float *lg = forward(&model, sequence[pos], pos);
            if (pos + 1 < pre_count) continue;
            float maxval = lg[0];
            for (int k = 1; k < model.config.vocab_size; k++) maxval = fmaxf(maxval, lg[k]);
            double sum = 0.0;
            for (int k = 0; k < model.config.vocab_size; k++) sum += exp((double)lg[k] - maxval);
            total += lg[sequence[pos + 1]] - maxval - log(sum);
        }
        printf("%.12g", total);
        for (int i = 0; i < count; i++) printf(" %d", sequence[i]);
        putchar('\n');
    }
    free_tokenizer(&tokenizer);
    free_transformer(&model);
    return 0;
}
