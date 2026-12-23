# Reproducing the paper

Install the package, unpack the weights bundle into `artifacts/` and prepare the data
([DATA.md](DATA.md)). Every command takes `--data`, `--artifacts`, `--results`, `--benchmark` and
`--backbone`; without the last two it covers the settings of the paper. Settings are independent, so
they can run on different GPUs:

```bash
wefix run --benchmark urbancars --backbone ViT-B-16/openai ViT-B-16/laion2b_s34b_b88k
```

`wefix report` averages whatever is in `results/`. The values in the paper are in `expected/`.

## Tables and figures

Times are per setting (one backbone on one benchmark) on an A100 with the bundle. They depend
mostly on the backbone and on the speed of the disk that holds the images.

| Paper | Command | Time |
|---|---|---|
| Tab. 1, Supp. Tabs. 7 to 9: CLIP, WeFix, WeFix+ | `wefix run` | 1 to 5 min |
| Tab. 1, Supp. Tabs. 7 to 9: comparison methods | `wefix baseline` | 3 to 10 min |
| Tab. 2: face retrieval | `wefix retrieve` | 35 to 65 min per backbone |
| Tab. 3: ablation | `wefix study ablation` | 1 to 13 min |
| Fig. 3: saliency | `wefix explain saliency --benchmark waterbirds --backbone ViT-L-14/laion2b_s32b_b82k` | 2 min |
| Supp. Tab. 5: subclass names from the LLM | `wefix study subclass_names` | 3 to 65 min |
| Supp. Tab. 10: ViT-H/14 and MobileCLIP2-L/14 | `wefix run --backbone ViT-H-14/laion2b_s32b_b79k MobileCLIP2-L-14/dfndr2b`, and the same with `baseline` | 6 to 75 min |
| Supp. Tab. 11: words of other methods | `wefix study word_lists` | 1 to 6 min |
| Supp. Tabs. 12 and 13: other prompts, other LLM, no LLM | `wefix study descriptions` | 1 to 11 min |
| Supp. Tab. 14: selected words | `wefix explain words` | seconds |
| Supp. Tab. 15: concepts of the top components | `wefix explain components` | 9 to 18 min |
| Supp. Tab. 16, Figs. 6 to 8: images along the direction | `wefix explain images` | 15 s |
| Supp. Fig. 4a to d: hyperparameters | `wefix study hyperparameters` | 3 to 56 min |
| Supp. Fig. 4e: number of layers | `wefix study layers` | 2 to 20 min |
| Supp. Fig. 5: all budgets | `wefix study budgets` | 1 to 7 min |
| Supp. B.6: one budget rule per backbone | `wefix study shared_budget` | 8 to 76 min per backbone |

The studies that rank words again (`ablation`, `descriptions`, `subclass_names`, `hyperparameters`,
`layers`) need the word directions of the whole vocabulary. They are in the optional archive
`WeFix_word_shifts.tar.gz` (3.1 GB), which unpacks over `artifacts/`. Without it they are computed on
first use, which takes 2 to 27 minutes per setting.

Compare with the paper:

```bash
wefix report --compare expected/classification.csv
```

This lists every setting whose worst-group accuracy or accuracy differs by more than 0.06 points.
The 95% intervals of the supplement resample test images within groups, paired between methods; see
`wefix.evaluation.PairedBootstrap`, which takes the predictions saved as `test_logits` next to each result.

`expected/retrieval.csv` and `expected/studies.csv` hold the values of Tab. 2 and of the studies.

## From scratch

To recompute everything instead of using the bundle, point `--artifacts` to an empty folder and
download `cc3m` and `conceptnet` ([DATA.md](DATA.md)). The stages below are the inputs of the
commands above.

| Stage | Command | Notes |
|---|---|---|
| Fine-tuned models | `wefix finetune` | LoRA, 10 epochs; 4 minutes for CelebA with ViT-B/32 |
| Class descriptions | `wefix describe` | Qwen3-8B, 1,000 per class |
| Other description prompts | `wefix describe --prompt cupl` | see `wefix describe --help` |
| Subclass names | `wefix describe --names anchored` | Supp. Tab. 5 |
| Mistral-7B | `wefix describe --llm mistralai/Mistral-7B-Instruct-v0.3 --tag scene_mistral` | Supp. Tab. 13 |
| Text means, word directions, reference constants | computed by `wefix run` | saved in `--artifacts` |

Retraining gives a statistically equivalent adapter, not an identical one, because the random
initialization of the LoRA matrices depends on the random state. A retrained CelebA ViT-B/32
(OpenAI) reached the worst-group accuracy of the one in the paper, 67.2. With the package
versions of the paper and an A100, `wefix describe` regenerated the paper's text word for word in
our check (40 descriptions per bird class); other GPUs or versions can sample other text. Use the bundle to obtain the paper's exact
numbers.

## Comparison methods

The comparison methods are reimplemented in `src/wefix/baselines/` and evaluated under the paper's
protocol. Parts of some methods need other models, human or LLM judgments, or long training. For
these the bundle holds the outputs that the paper used:

| Method | Frozen input in the bundle | Rerun by `wefix baseline` |
|---|---|---|
| B2T | keywords found by the authors' code from captions | keyword choice and debiased classifier |
| DIAL+ | sparse autoencoders trained on CC3M | feature choice and edit |
| TextSpan | attention heads chosen from their text descriptions | mean ablation |
| SITH | components chosen by an LLM judge | edit |
| RoboShot | insights from an LLM (in `src/wefix/assets/`) | projection |
| TTR | selected setting per backbone; `--search-ttr` repeats the search | test-time edit |
| Orth-Cali, PRISM-mini, TIE* | none | everything |

## Details that the paper abbreviates

- **WeFix+ images.** The tables use the unlabeled *training* images of each benchmark (4,795 for
  Waterbirds, 8,000 for CelebA and UrbanCars).
- **WeFix+ write gate.** It is squared in the tables (`WeFixPlusScorer.write_power = 2`). Power 1, as
  in the text, gives the same average (68.0).
- **Alignment.** The scores average the centered cosine over both signs of a singular vector
  (`ComponentMap.alignment`), which is proportional to the paper's closed form when the vector is
  nearly orthogonal to the mean image.
- **Word directions.** They are averaged over all four CelebA subclasses, 20 of the 200 bird species
  and 40 of the 196 car models, drawn once with a fixed seed.
- **Random components (Tab. 3).** They are drawn from the heads that WeFix selects. When these heads
  hold too few other components, fewer are removed than WeFix removes.
- **Whole heads (Tab. 3).** The number of removed heads matches the size of the WeFix edit.
- **Shared budget (Supp. B.6).** The rule is chosen among 420 combinations of a budget rule and a
  replacement rule, by mean validation worst-group accuracy.
- **Concept names (Supp. Tab. 15).** The decoded vectors are centered on the mean task image, while
  the scores are centered on the mean CC3M image.
- **Near ties.** The budget is the best of seven on validation, and two budgets can be almost tied.
  Another GPU or library version can then change the choice and the test value of that setting.
