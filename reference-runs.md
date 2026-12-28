# Reference runs · open after making a prediction

[Lab log](journal.md) · [Copying](labs/03-decoder.md) · [Text](labs/04-bytes.md)

These are local measurements from the supplied implementation on CPU with Python 3.9.13, NumPy 1.26.4 and PyTorch 2.4.1+cpu. All twelve reference checks passed. Use the numbers as a point of comparison. Different software versions, initialization order or document edits can change them.

## Copy four digits

```powershell
python experiment.py --steps 0
python experiment.py --steps 12 --seed 7
python experiment.py --steps 12 --seed 11
python experiment.py --steps 12 --seed 19
python experiment.py --steps 120 --seed 7
```

Each entry gives **bits per digit / exact match** for the same 64 held-out prompts. The first metric supplies previous answer digits. The second generates the whole answer from scratch.

| Updates | Seed | Single | Shared | Untied |
|---:|---:|---:|---:|---:|
| 0 | 7 | 2.2659 / 0% | 2.2527 / 0% | 2.2527 / 0% |
| 12 | 7 | 1.2715 / 17.2% | 1.1663 / 18.8% | 1.1586 / 18.8% |
| 12 | 11 | 1.3122 / 10.9% | 1.1883 / 20.3% | 1.1884 / 18.8% |
| 12 | 19 | 1.1812 / 17.2% | 1.0931 / 14.1% | 1.0858 / 14.1% |
| 120 | 7 | 0.0025 / 100% | 0.0024 / 100% | 0.0024 / 100% |

Notice seed 19 at step 12. The shared model has lower loss than the single model and fewer exactly correct sequences. A small improvement in probabilities across many predictions can coexist with a few more wrong argmax decisions. The full run saturates the metric. It cannot settle whether loops generally help.

At step 120 the bigram reached 2.0000 bits per digit and 25% teacher-forced accuracy. Changing the source while retaining the original answers pushed the shared model's loss up to 10.708 bits per digit. This is evidence that the model uses the source.

## Predict bytes

```powershell
python text_lab.py --steps 1200 --seed 7
```

The supplied documents gave 37,394 training bytes and 6,080 scored validation bytes. The smoothed bigram received 4.050 bits per byte.

| Updates | 0 | 100 | 300 | 400 | 800 | 1,200 |
|---|---:|---:|---:|---:|---:|---:|
| Shared decoder, bits/byte | 8.134 | 4.487 | 4.056 | 4.005 | 3.749 | 3.501 |

The first recorded checkpoint beating the bigram was 400. After 1,200 updates the samples still consisted mostly of fragments. The model has seen $1200\times8\times64=614{,}400$ training targets sampled with replacement. The small corpus and single validation chapter limit the conclusion. A useful follow-up is to repeat across seeds and reserve a separate document before choosing the training duration.
