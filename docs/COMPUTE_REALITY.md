# Compute reality and scaling strategy

A frontier-level model requires vastly more compute, data, engineering, and evaluation than a small phone-managed project. Free notebook GPU access is quota-limited and may disappear; it is useful for prototypes, not a dependable frontier-training plan.

## Practical stages

1. **Phone-only management:** edit code in Acode or GitHub Mobile; review commits and monitor experiments.
2. **Free/low-cost prototype compute:** use an available notebook GPU for short experiments, subject to provider limits.
3. **Research-scale training:** estimate GPU-hours, memory, storage, and data throughput before committing to a run.
4. **Large-scale training:** requires sustained accelerator clusters, distributed training engineering, reliable storage, and substantial funding or institutional access.

## Non-negotiable measurements

For every run, record:
- model parameter count;
- training tokens and dataset version;
- accelerator type and count;
- peak memory and tokens/second;
- wall-clock time and estimated accelerator-hours;
- optimizer, learning-rate schedule, batch size, context length;
- training and validation loss;
- evaluation results and checkpoint identifier.

## Important distinction

A small model can be genuinely trained from scratch and still be far below GPT-Ada. A larger parameter count does not guarantee better coding ability. Data quality, training compute, architecture, inference-time tools, and evaluation all matter.
