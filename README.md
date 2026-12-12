# CMPE 258 Project: Component-Typed Model Merging for a Hybrid Attention-SSM Model

**Course:** CMPE 258, Deep Learning, Fall 2026, Prof. Kaikai Liu  
**Team:** Hriday Ampavatina, Pramod Yadav

We test whether merging two fine-tuned copies of a hybrid language model works better when its attention and
state-space parts get separate merge coefficients. Model merging builds one model from several fine-tuned experts by
adding each expert's task vector [4], the change fine-tuning made to the base model's weights, back onto the base
model with a tuned coefficient. Falcon-H1 [1] runs an attention block and a Mamba-2 state-space (SSM) block side by side
inside each of its 36 decoder layers. A rule that picks one coefficient per layer, such as LiNeS [2], therefore has to
scale both blocks of a layer the same way. A study of Falcon-H1's caches [3] found that exact retrieval goes through
attention, while the recurrent state of the SSM shapes how an answer is phrased. We fine-tune Falcon-H1-0.5B-Base into
a retrieval expert and a format-following expert and check whether their skills sit in different parts of their task
vectors (E1). We then compare merging with one coefficient per component type against merging with one global
coefficient, with coefficients that change with depth, and with TIES [5], giving every method the same number of tuned
coefficients (E2). Fine-tuning didn't keep the two skills in separate parts of the layer, and the component-typed rule
merges about as well as a depth-wise rule with the same number of coefficients.

## Team and experiments

Each of us owns one experiment, and both experiments train their experts with the same script and settings and
score every model with the same code.

| Experiment | Owner | What it does | Code | Results |
|---|---|---|---|---|
| E1 Experts and the go/no-go gate | Hriday Ampavatina | Builds the two tasks, fine-tunes a retrieval expert and a format expert on three seeds, removes the attention, SSM or MLP part of each task vector to find which part carries each skill, and writes the component-typed merge rule | `hybrid_merge/tasks.py`, `hybrid_merge/components.py`, `scripts/train.py`, `scripts/gate.py` | `results/gate` |
| E2 Merge comparison | Pramod Yadav | Writes the depth-wise and TIES merge baselines, retrains the experts and a jointly trained reference, and tunes and scores every merge method at matched free-scalar count | `hybrid_merge/baselines.py`, `scripts/merge.py` | `results/merge` |
| Report figures and inference | Hriday Ampavatina | Draws the report's figures as vector PDFs, runs the paired t-tests, and merges two experts with any rule to answer new items | `scripts/figures.py`, `scripts/infer.py` | `results/figures` |
| Shared | Both | Model loading, the memory fix for the Mamba-2 scan, scoring, the merge rules and their interface, tables and figures | `hybrid_merge/model.py`, `hybrid_merge/ssd.py`, `hybrid_merge/evaluate.py`, `hybrid_merge/merge.py`, `scripts/compare.py` | `results/tables.md`, `results/figures` |

## Repository layout

| Path | What it holds |
|---|---|
| `hybrid_merge/` | The package, with the tasks, model loading, the Mamba-2 scan fix, scoring, the component labels and every merge rule |
| `scripts/` | `train.py` fine-tunes an expert or the joint model, `gate.py` runs E1, `merge.py` runs E2, `infer.py` answers items with a merged model, and `compare.py` and `figures.py` write the tables and figures |
| `results/gate`, `results/merge` | Every score, best setting and search record as JSON, plus each expert's training log and settings |
| `results/tables.md`, `results/figures` | The tables and figures in the report, generated from the JSON files |
| `docs/proposal` | The September proposal, kept as submitted |

## Tasks

Both tasks ask for six-digit access codes from made-up sentences such as "The access code for the payroll office in
Glenford is 222961.", so they share their text and differ only in the skill they need. The retrieval task puts 64 such
sentences, about 1,390 tokens, before a question about one of them. The answer starts with the matching sentence
("Answer: The access code for the payroll office in Glenford is"), so the model only has to look the code up. Without
that start, the base model keeps listing sentences, and a retrieval expert would mostly learn how to answer. The format
task gives one sentence and asks for its code in one of four forms, as digits separated by spaces, after "CODE:",
inside square brackets, or in pairs separated by periods ("38.27.19"). A third set, the combined items, adds a format
instruction to a retrieval prompt, so one answer needs both skills, and these are used only to score merged models.
A retrieval answer counts as correct when its first six digits are the right code, and a format or combined answer
counts only when it matches the requested string exactly.
RULER [9] and IFEval [10] check long-context lookup and instruction following the same way, with generated text and
answers a program can verify. The 40 town names are split 24, 8 and 8 between training, validation and test, so no
test town appears in training. Each expert trains on 1,000 generated items, and every model is scored on the same 256
test items per task.

## Experts

Each expert is Falcon-H1-0.5B-Base fully fine-tuned for one epoch on its task, with AdamW at a learning rate of 2e-5,
a cosine schedule, batch 4 and the loss on the answer tokens only. Weights stay in float32 during training with
bfloat16 compute, because a bfloat16 weight moves in steps larger than one update at this learning rate. The
embeddings, output layer and final norm stay frozen, so each task vector is entirely in the 36 decoder layers. Those
layers hold 454.3M weights, with 47.2M (10.4 percent) in attention, 180.5M (39.7 percent) in the SSM, 226.5M (49.9
percent) in the MLP and 0.07M in norms.

Without the mamba-ssm kernels, the Mamba-2 scan in transformers 5.6.1 falls back to plain PyTorch, and that fallback
multiplies before it sums, so eight 1,000-token prompts build one float32 tensor of about 14 GB.
`hybrid_merge/ssd.py` computes the same sums with einsum. In float32, its logits match the original's to within 6e-5
and every predicted token agrees, and 64 retrieval prompts take about 5 seconds where 32 took about 7 minutes before.
Every run uses this code path, so no result depends on which kernels a machine has.

## Go/no-go gate (E1)

For each expert and seed, we remove one part of its task vector, add the rest to the base model, and measure how much
of the expert's gain over the base model on its own task is lost. The parts are attention, the SSM, the MLP, and a
random set of whole SSM weight tensors with as many weights as attention. The gate passes on a seed when removing
attention costs the retrieval expert more of its gain than removing the SSM does, and removing the SSM costs the format
expert more than removing attention does. We fixed this rule in `scripts/gate.py` before running it. The SSM part is
3.8 times larger than the attention part, so a difference that came only from the number of weights removed would
make removing the SSM worse for both experts, which can't produce this crossover. The attention-sized SSM removal
gives the same comparison at an equal number of weights. A follow-up, outside the rule, adds only one part of a task
vector to the base model, which shows whether that part is enough by itself.

## Merge methods and matched free-scalar count (E2)

Every merge method turns k tuned numbers, its free scalars, into a coefficient for each weight tensor in the 36 layers
and adds the two experts' task vectors to the base model with those coefficients. TIES [5] first trims each task
vector to its largest entries and keeps only the entries whose sign agrees across the experts.

| Method | k | Coefficient of a tensor in layer l | Settings tried |
|---|---|---|---|
| Global | 1 | One coefficient for every tensor | 5 |
| Component-typed | 2 | One for attention, one for the SSM, MLP and norms | 25 |
| Depth-wise, LiNeS [2] | 2 | One at layer 0 and one at layer 35, linear in between | 25 |
| TIES [5] | 2 | One coefficient, after trimming to a tuned density | 25 |
| Component-typed | 3 | One for attention, one for the SSM, one for the MLP and norms | 125 |
| Depth-wise, three blocks | 3 | One each for layers 0 to 11, 12 to 23 and 24 to 35 | 125 |

The code enforces the matched free-scalar count. Two methods are compared only when they have the same k. Every scalar
is searched over the same five values (0.25, 0.5, 0.75, 1.0 and 1.25, with five densities from 0.1 to 0.8 for TIES),
and every combination is tried, so a method with k scalars gets 5^k settings. Every setting is scored on the same
validation items (16 retrieval, 16 format and 64 combined) with the same score, and only the best one is scored on
256 test items of each kind. A method that tries more settings has more chances to fit the validation items by luck,
which is another reason to compare methods only at equal k. The score is the mean of the retrieval, format and
combined accuracies. The combined items carry most of the comparison, because they need both experts' skills in one
answer and neither expert can give that answer alone. The base model, each expert alone and a model trained on both
tasks together are reported as references.

## Results

Test accuracy in percent on 256 test items per task, mean ± standard deviation over seeds 0, 1 and 2.

### Experts and the gate (E1)

| Model | Retrieval | Format |
|---|---|---|
| Base model | 72.3 | 0.0 |
| Retrieval expert | 99.2 ± 0.8 | 0.0 ± 0.0 |
| Format expert | 63.4 ± 2.6 | 99.6 ± 0.4 |

The retrieval expert goes from 72.3 to 99.2 percent and the format expert from 0 to 99.6 percent. The format expert's
retrieval falls to 63.4 percent at the same time, which means its task vector costs some retrieval on its own. The
gate fails on all three seeds. Removing any one part of a task vector leaves both skills in place, and each expert
loses at most 5.6 percent of its gain, except on seed 2, where removing the SSM part takes the retrieval expert below
the base model. Keeping one part alone gives the same picture. Attention alone, with 10.4 percent of the weights,
formats 100 percent of answers, and so do the SSM alone and the MLP alone. On seeds 0 and 1, any one part alone also
keeps at least 87.3 percent of the retrieval gain, and on seed 2 only the SSM part does. The format skill is in every
part of the layer on every seed, so no part carries the retrieval skill without it, and the gate needs the two skills in
separate parts. `results/tables.md` has the value for every seed, and `results/figures/gate.png` shows every model's
accuracy. By Prof. Liu's rule, the wider merging grid doesn't run. The comparison of the merge rules he named (E2) still
runs, because it asks whether separate coefficients help on the combined items, where one answer needs both skills.

### Merge comparison (E2)

| Model | k | Retrieval | Format | Combined |
|---|---|---|---|---|
| Global | 1 | 99.9 ± 0.2 | 100.0 ± 0.0 | 44.3 ± 8.6 |
| Component-typed | 2 | 99.6 ± 0.7 | 100.0 ± 0.0 | 47.7 ± 5.8 |
| Depth-wise, LiNeS | 2 | 99.2 ± 0.4 | 99.6 ± 0.7 | 46.6 ± 7.9 |
| TIES | 2 | 99.2 ± 0.8 | 99.7 ± 0.5 | 31.9 ± 7.8 |
| Component-typed | 3 | 99.6 ± 0.4 | 100.0 ± 0.0 | 45.8 ± 9.6 |
| Depth-wise, three blocks | 3 | 99.5 ± 0.6 | 99.6 ± 0.7 | 46.5 ± 6.8 |
| Base model | | 71.9 | 0.0 | 0.0 |
| Retrieval expert | | 99.9 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Format expert | | 60.3 ± 2.8 | 99.9 ± 0.2 | 28.9 ± 9.5 |
| Trained on both tasks | | 99.2 ± 0.7 | 100.0 ± 0.0 | 19.5 ± 16.6 |

The component-typed rule does about as well as a depth-wise rule with the same number of coefficients. Every merge
keeps both skills on the separate tasks, with at least 98.4 percent retrieval and 98.8 percent format accuracy on
every seed, so the combined items decide the comparison. At k = 2, the component-typed rule gets 47.7 percent of
combined items right and LiNeS gets 46.6 percent. The component-typed rule is ahead on two seeds and behind on the
third, and no gap is larger than 3.5 points, or 9 of 256 items. At k = 3, the three depth blocks get 46.5 percent and
the component-typed rule 45.8 percent, with one seed going each way and one tie. All four of these
rules beat one global coefficient (44.3 percent) on every seed, by 0.4 to 6.6 points. TIES falls 10.5 to 16.0 points
below it on every seed. A third coefficient doesn't help either kind of rule.

The search does give attention and the SSM different coefficients. At k = 3, every component-typed setting that ties
for the best validation score on any seed sets attention to 0.25 or 0.5 and the SSM to 1.0 or 1.25. That split
doesn't beat a depth-wise rule on test, which fits the gate result that the format skill is in every part of the layer.

Every merge, TIES included, gets more combined items right than the model trained on both tasks, on every seed. That
model finds the right code on at least 99.2 percent of combined items but gets the exact requested answer on an
average of 19.5 percent of them. E2 retrained the experts on an RTX 4090 with the same script, and they reach 99.9
percent on their own tasks. The base model's retrieval is 71.9 percent here and 72.3 percent in E1, because bfloat16
results move a little with how a batch is padded. `results/tables.md` has every seed's value and best setting, and
`results/figures/merge.png` shows each method's combined accuracy.

## Setup, training, evaluation and inference

Training and evaluation need one CUDA GPU with at least 16 GB of memory. `RUNS` is any local folder, and the task
vectors it holds (0.9 GB each) stay out of git.

```bash
pip install -r requirements.txt
```

Training fine-tunes a retrieval expert, a format expert and a jointly trained model on each seed.

```bash
for s in 0 1 2; do for t in retrieval format both; do
  python scripts/train.py --task $t --seed $s --out RUNS/${t}_s$s
done; done
```

Evaluation runs the gate (E1) and the merge comparison (E2), which write the JSON files in `results`, and then turns
those files into `results/tables.md` and the figures.

```bash
python scripts/gate.py --runs RUNS --out results/gate
python scripts/merge.py --runs RUNS --out results/merge
python scripts/compare.py
python scripts/figures.py
```

For inference, `infer.py` merges one seed's two experts with any rule and scalars and answers test items, or a prompt
of your own passed with `--prompt`. The first command below uses the component-typed rule at the setting E2's search
chose for seed 0, and the second adds both task vectors at full strength.

```bash
python scripts/infer.py --runs RUNS --seed 0 --method component2 --scalars 0.25 0.75 --task combined --n 8
python scripts/infer.py --runs RUNS --seed 0 --method global --scalars 1.0 --task combined --n 8
```

## Report map

| In the report | Code | Data |
|---|---|---|
| Table I and Fig. 1, the merge rules | `hybrid_merge/merge.py` and `hybrid_merge/baselines.py`, drawn by `scripts/figures.py` | |
| Fig. 2, the gate | `scripts/figures.py` | `results/gate/metrics.json` |
| Table II and Fig. 3, test accuracy | `scripts/compare.py` and `scripts/figures.py` | `results/merge/*.json` |
| Table III, combined accuracy by format | `scripts/compare.py` | `results/merge/*.json` |
| Paired t-tests | printed by `scripts/figures.py` | `results/merge/*.json` |
| Training and search minutes | | `results/*/experts/*/meta.json` and `minutes` in `results/merge/*.json` |

## The September proposal

Our proposal from September 8 is kept as submitted in `docs/proposal`. Prof. Liu's feedback on September 20 said its
experimental grid was too large for one semester. He suggested making the component-type question the core, with
Falcon-H1-0.5B, two deliberately different experts and a few merge baselines (global, depth-wise, component-typed and
one established method such as TIES). He also asked for the attention-against-SSM ablation as a true go/no-go gate, an
exact definition of matched free-scalar count and softer claims, and the project now follows all of it. The
component-restricted training recipes, the state-drift penalty, merging the SSM's decay parameters in their natural
space, the pure-attention Qwen control and the Sens-Merging [8] baseline are extensions we didn't run.

The proposal also said that every published merging method scales task vectors by depth or by tensor magnitude. Our
survey didn't check every method, so we now make a narrower claim. A rule that sets one coefficient per layer, such as
LiNeS, can't scale the attention and SSM blocks of a Falcon-H1 layer differently. Recent work on Falcon-H1's
components removes them at inference [6] or places LoRA adapters by component type [7], and neither merges experts.
The project trains models, two experts per seed and a jointly trained reference. Merging the experts gives one model
for both tasks, and it's cheaper than training that model jointly, because merging takes seconds and no gradient steps.

## References

1. J. Zuo et al., "Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance," arXiv:2507.22448.
2. K. Wang et al., "LiNeS: Post-training Layer Scaling Prevents Forgetting and Enhances Model Merging," ICLR 2025, arXiv:2410.17146.
3. K. Afendulev et al., "What Attention Recalls and Recurrence Controls in Hybrid Language Models," Findings of EMNLP 2026, arXiv:2609.04434.
4. G. Ilharco et al., "Editing Models with Task Arithmetic," ICLR 2023, arXiv:2212.04089.
5. P. Yadav et al., "TIES-Merging: Resolving Interference When Merging Models," NeurIPS 2023, arXiv:2306.01708.
6. H. Borobia et al., "Component Ablation for Efficient Hybrid Language Model Architectures: Performance, Resilience, and Compression Implications," arXiv:2603.22473.
7. H. Borobia et al., "Where Should LoRA Go? Component-Type Placement in Hybrid Language Models," arXiv:2604.22127.
8. S. Liu et al., "Sens-Merging: Sensitivity-Guided Parameter Balancing for Merging Large Language Models," Findings of ACL 2025, arXiv:2502.12420.
9. C.-P. Hsieh et al., "RULER: What's the Real Context Size of Your Long-Context Language Models?," COLM 2024, arXiv:2404.06654.
10. J. Zhou et al., "Instruction-Following Evaluation for Large Language Models," arXiv:2311.07911.
