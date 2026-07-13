```
source WavTokenizer/.venv/bin/activate
```

```
python WavTokenizer/encode.py --input-dir /home/duyn/ActableDuy/datasets/libritts/dev-clean --output-dir WavTokenizer/outputs/libritts-40tps/valid --config WavTokenizer/hf_repo/wavtokenizer_smalldata_frame40_3s_nq1_code4096_dim512_kmeans200_attn.yaml --ckpt WavTokenizer/hf_repo/WavTokenizer_small_600_24k_4096.ckpt

python WavTokenizer/encode.py --input-dir /home/duyn/ActableDuy/datasets/libritts/test-clean --output-dir WavTokenizer/outputs/libritts-40tps/test --config WavTokenizer/hf_repo/wavtokenizer_smalldata_frame40_3s_nq1_code4096_dim512_kmeans200_attn.yaml --ckpt WavTokenizer/hf_repo/WavTokenizer_small_600_24k_4096.ckpt

python WavTokenizer/encode.py --input-dir /home/duyn/ActableDuy/datasets/libritts/train-clean-360 --output-dir WavTokenizer/outputs/libritts-40tps/train --config WavTokenizer/hf_repo/wavtokenizer_smalldata_frame40_3s_nq1_code4096_dim512_kmeans200_attn.yaml --ckpt WavTokenizer/hf_repo/WavTokenizer_small_600_24k_4096.ckpt
```

```
python WavTokenizer/decode.py --input-dir WavTokenizer/outputs/libritts-40tps/test --output-dir WavTokenizer/outputs/audios  --config WavTokenizer/hf_repo/wavtokenizer_smalldata_frame40_3s_nq1_code4096_dim512_kmeans200_attn.yaml --ckpt WavTokenizer/hf_repo/WavTokenizer_small_600_24k_4096.ckpt

python WavTokenizer/decode.py --input-dir /home/duyn/ActableDuy/flow-language-model/generated_tokens --output-dir WavTokenizer/outputs/generated  --config WavTokenizer/hf_repo/wavtokenizer_smalldata_frame40_3s_nq1_code4096_dim512_kmeans200_attn.yaml --ckpt WavTokenizer/hf_repo/WavTokenizer_small_600_24k_4096.ckpt

python WavTokenizer/decode.py --input-dir /home/duyn/ActableDuy/flow-language-model/generated_tokens --output-dir WavTokenizer/outputs/generated  --config WavTokenizer/hf_repo/wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml --ckpt WavTokenizer/hf_repo/WavTokenizer_small_320_24k_4096.ckpt
```