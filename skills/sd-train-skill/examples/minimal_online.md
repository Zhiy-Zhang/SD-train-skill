# Minimal Online Example

```bash
SKILL=/ossfs/workspace/SD-train-skill/skills/sd-train-skill
python $SKILL/scripts/orchestrate.py setup \
  --specforge-path /ossfs/workspace/SpecForge \
  --target-model-path meta-llama/Llama-3.1-8B-Instruct \
  --data-path /ossfs/workspace/SpecForge/cache/dataset/sharegpt_train.jsonl \
  --output-dir /ossfs/workspace/SpecForge/outputs/llama3-eagle3-skill \
  --mode online \
  --num-gpus 8 \
  --tp-size 1 \
  --chat-template llama3 \
  --max-length 4096 \
  --ttt-length 7
```

Review `summary.md`, then run the generated `run_train.sh` when ready.
