# Fresh held-out test set — how to collect it

**Why:** the v10 test split has been used to compare several models, and Claude wrote both the 170-sentence real-wording set and all the training augmentation. A deployment decision needs sentences that **no model or augmentation has been shaped around**.

**Who writes them:** people other than Claude. You, your teammate, family or colleagues. Several writers is better than one.

## Rules for writers

1. **Don't look at the v10 dataset, the augmentation files or the real-wording set first.** Write the way you would actually talk to a washer.
2. **One request per line in `fresh_test_sentences.csv`**, with columns `id,sentence,writer,notes`. `notes` is optional, for example "I meant select only".
3. **Write naturally:** contractions, "°C" or "degrees", rpm, filler, Hinglish, and small typos are all fine if that's how you'd type or speak.
4. **Aim for about 200 sentences.** Rough spread:

| Kind of request | Target |
|---|---|
| Start a wash with a programme or settings | 50 |
| Choose / select a programme **without** starting | 25 |
| Stop, pause, cancel, resume, start a new cycle | 25 |
| Change one setting (temperature, spin, water, time, soak, dry, rinse, delay) | 30 |
| Turn functions on/off (child lock, steam, prewash, extra rinse …) | 15 |
| Questions (time left, status, which programme) | 10 |
| Things the washer must **not** do: power on/off, other devices, timers or schedules, two programmes at once, impossible values | 30 |
| Anything else you'd really say | 15 |

## After collection

1. Claude labels each sentence in the v10 schema, and a human reviews the labels. Disagreements are noted, never silently fixed.
2. The file is frozen, together with its SHA-256.
3. Each candidate model (V10.1, V10.4, V10.5 and the best seed) is scored **once**, through the full pipeline including the gate. The deployment model is chosen on this set's safety first, then accuracy.
4. **Never train on or tune against this set.**
