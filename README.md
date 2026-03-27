# LLM Fine-Tuning Decision Framework

> A practical guide for engineering teams deciding when, how, and whether to fine-tune large language models for production use cases.

## The Fine-Tuning Decision Tree

Most teams jump to fine-tuning too early. Before committing GPU hours and engineering time, work through this framework:

```
Does your use case need it?
 - "The model doesn't know about our domain" -> Try RAG first
 - "The model's tone/format is wrong" -> Try system prompts + few-shot
 - "The model can't do this task at all" -> Fine-tuning candidate
 - "We need lower latency/cost" -> Fine-tune a smaller model
```

## When RAG Beats Fine-Tuning

Retrieval-augmented generation handles 80% of "the model doesn't know X" problems. Fine-tuning bakes knowledge into weights, but knowledge goes stale. RAG keeps knowledge fresh.

| Signal | Use RAG | Use Fine-Tuning |
|--------|---------|-----------------|
| Knowledge updates frequently | Yes | No |
| Need to cite sources | Yes | No |
| Domain-specific behavior/tone | No | Yes |
| Structured output format | No | Yes |
| Cost-sensitive at scale | No | Yes |
| Need both | Combine: fine-tune + RAG | |

For a deeper look at production ML patterns, see our [machine learning solutions overview](https://shift-ai.cloud/machine-learning-solutions/) — we have shipped dozens of RAG systems and the architectural patterns are remarkably consistent across industries.

## Fine-Tuning Methods Compared

### Full Fine-Tuning
- **What**: Update all model weights
- **When**: You have 100K+ examples, need maximum performance, and have the GPU budget
- **Cost**: High ($500-5000+ per training run on cloud GPUs)
- **Risk**: Catastrophic forgetting if dataset is not diverse enough

### LoRA (Low-Rank Adaptation)
- **What**: Train small adapter matrices, freeze base weights
- **When**: Best default choice for most teams. 1K-50K examples.
- **Cost**: 10-20% of full fine-tuning cost
- **Risk**: Slight performance gap vs full fine-tuning on very specialized tasks

### QLoRA
- **What**: LoRA on quantized (4-bit) base model
- **When**: Limited GPU memory. Single GPU training.
- **Cost**: Can fine-tune 70B parameter models on a single A100
- **Risk**: Quantization adds about 1-2% quality loss

### Prompt Tuning / Prefix Tuning
- **What**: Learn soft prompts prepended to input
- **When**: Quick experiments, multiple tasks on same base model
- **Cost**: Minimal, only trains a few thousand parameters
- **Risk**: Performance ceiling lower than LoRA

## The Data Quality Checklist

Fine-tuning is only as good as your data. Before starting:

- [ ] **Volume**: Minimum 500 high-quality examples (1000+ preferred for LoRA)
- [ ] **Diversity**: Cover edge cases, not just the happy path
- [ ] **Format**: Input/output pairs match your production format exactly
- [ ] **Deduplication**: Remove near-duplicates (they cause overfitting)
- [ ] **Validation split**: Hold out 10-20% for evaluation
- [ ] **Human review**: At least 100 examples manually verified by domain experts
- [ ] **Negative examples**: Include examples of what the model should NOT do

## Evaluation Framework

Don't just eyeball outputs. Set up automated evaluation before training:

```python
EVAL_DIMENSIONS = {
    "accuracy": "Does the output contain correct information?",
    "format": "Does it follow the required output schema?",
    "tone": "Does it match the target voice/style?",
    "safety": "Does it avoid harmful/incorrect content?",
    "latency": "Is inference time within SLA?"
}
```

### Key Metrics by Task Type

| Task Type | Primary Metric | Secondary |
|-----------|---------------|-----------|
| Classification | F1 Score | Precision/Recall per class |
| Extraction | Exact Match | Partial match score |
| Generation | LLM-as-Judge | ROUGE-L, human preference |
| Code | Pass@k | Compilation rate |
| Summarization | ROUGE-L | Factual consistency (NLI) |

## Production Deployment Patterns

### A/B Testing
Always deploy fine-tuned models alongside the base model. Route 10% of traffic to the fine-tuned version and compare task success rate, user satisfaction, latency and cost.

### Shadow Mode
Run the fine-tuned model in parallel without serving results. Log outputs for offline comparison. Zero risk to users.

### Canary Deployment
Start with low-risk use cases (internal tools, draft generation) before high-stakes production traffic.

## Cost Modeling

Before committing to fine-tuning, model the full cost:

```
Training Cost = (GPU hours x spot price) x number of experiments
Inference Cost = (tokens/request x price/token) x requests/day x 30
Base Model Cost = Same calculation with base model pricing
Break-even = Training Cost / (Base Model Cost - Inference Cost) per month
```

Most fine-tuning projects need 3-6 experiments to converge. Budget accordingly.

## Common Pitfalls

1. **Overfitting to training distribution** — Model performs perfectly on eval set but fails on real-world edge cases. Fix: diverse training data + held-out test set from production logs.

2. **Training on outputs of a stronger model** — Fine-tuning GPT-3.5 on GPT-4 outputs works for format/style but does not transfer reasoning ability. The student can mimic the teacher's answers but not the teacher's thinking.

3. **Ignoring base model updates** — You fine-tune on a specific version, then the provider releases a new base. Your fine-tuned model is now frozen on the old version. Plan for re-training cadence.

4. **No rollback plan** — Always maintain the ability to revert to base model + prompts. Fine-tuning should improve on a solid prompt baseline, not replace it.

## When to Call in Help

Fine-tuning is deceptively simple to start and surprisingly hard to get right at production quality. If you are spending more than 2 weeks on data preparation or more than 5 training runs without convergence, it is worth talking to specialists.

At ShiftAI, we have helped teams across industries navigate the [AI training and enablement journey](https://shift-ai.cloud/ai-training-enablement/) — from data curation through production deployment. The most common pattern we see: teams that could have shipped in 2 weeks with expert guidance instead spend 3 months learning the same lessons the hard way.

## Resources

- [Hugging Face PEFT Library](https://github.com/huggingface/peft) — LoRA, QLoRA, prefix tuning implementations
- [OpenAI Fine-Tuning Guide](https://platform.openai.com/docs/guides/fine-tuning)
- [Axolotl](https://github.com/OpenAccess-AI-Collective/axolotl) — Easy fine-tuning for multiple architectures

---

*Built by [ShiftAI](https://shift-ai.cloud/) — AI consulting and implementation for teams that ship.*
