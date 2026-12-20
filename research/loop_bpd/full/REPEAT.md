# Additional descriptive control

The development run showed 23 changed answers on 575 usable hint pairs.
Before scoring the held-out rows, add one exact repeat of hint A for each
of the 288 held-out cases after the main run. Use a separate collection,
the same temperature, order randomization, response parsing and length
rules. Compare A versus B with A versus repeated A on the same usable
triples. Report both raw change counts and the cases where only one
comparison changed. This is a stability diagnostic, added after observing
development results. Do not replace any primary response, change the BPD
encoding, select new prompts, or assume independent errors. Equal observed
rates could be consistent with sampling or serving variation. There is no
equivalence test.
