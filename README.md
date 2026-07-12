# Single Codebook Tokenizers
## Summary
  ┌─────────────────────────┬────────┬───────────┬─────────┬───────────┬───────────┐
  │          Name           │ Input  │  Output   │   TPS   │ Book size │ Available │
  ├─────────────────────────┼────────┼───────────┼─────────┼───────────┼───────────┤
  │ WavTokenizer            │ 24 kHz │ 24 kHz    │ 40 / 75 │ 4,096     │ Yes       │
  ├─────────────────────────┼────────┼───────────┼─────────┼───────────┼───────────┤
  │ XCodec2-25TPS-24k       │ 16 kHz │ 24 kHz    │ 25      │ 65,536    │ Yes       │
  ├─────────────────────────┼────────┼───────────┼─────────┼───────────┼───────────┤
  │ Qwen-TTS-Tokenizer-25Hz │ 16 kHz │ 24 kHz ⚠️ │ 25      │ 32,768    │ No        │
  └─────────────────────────┴────────┴───────────┴─────────┴───────────┴───────────┘

## WavTokenizer
| Checkpoint | YAML |
|-|-|
| WavTokenizer_small_600_24k_4096.ckpt | wavtokenizer_smalldata_frame40_3s_nq1_code4096_dim512_kmeans200_attn.yaml |
| WavTokenizer_small_320_24k_4096.ckpt | wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml | 
