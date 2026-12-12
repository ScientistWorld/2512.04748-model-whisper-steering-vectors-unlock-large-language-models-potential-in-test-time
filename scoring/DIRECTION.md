# Direction

Improve what a compact input prefix can do for a frozen math model under greedy decoding, using
only the unlabeled problems: better unlabeled adaptation signals (e.g. beyond plain output-entropy
minimisation), self-generated pseudo-supervision, initialisation, optimisation schedules or early
stopping chosen without test labels, more robust training across seeds, or smaller prefixes with
the same gain. Gains should hold on the development split and exceed the seed-to-seed spread of the
reference (about 4 pp of accuracy). Supervised training on MATH500 answers, unfreezing the model, or
changing the decoding are out of scope.
