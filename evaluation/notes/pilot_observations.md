# Preliminary metric observations

Historical experiment record. This file describes the early metric pilots or Qwen/Codex baselines. For current experiments and commands, see the [evaluation guide](../README.md) and [protocol](../eval_protocol.md). Saved scores and qualitative findings below refer to those earlier runs.

Three examples from the Life Scenarios evaluation split were scored with `Unbabel/wmt22-comet-da` and `Unbabel/wmt22-cometkiwi-da`. These are exploratory checks, not a validation study. Candidate paraphrases and deliberately erroneous translations were written by the assistant and have not undergone independent Cantonese review.

COMET uses source, candidate, and reference. In the first smoke test, the reference was also supplied as the candidate; those scores do not represent model translation quality. A follow-up compared distinct candidate paraphrases against deliberate errors:

| ID | Source | Reference | Paraphrase (COMET) | Error (COMET) |
|---|---|---|---|---|
| 1 | 呢个礼拜末有咩节目啊？ | 这个周末有什么安排啊？ | 周末你有什么计划？ (0.927) | 这个周末没有任何安排。 (0.841) |
| 2 | 听日会落雨，记得带遮啊！ | 明天会下雨，记得带伞啊！ | 明天要下雨，别忘了带伞！ (0.953) | 明天不会下雨，不用带伞。 (0.866) |
| 3 | 你好似瘦咗啲㖞！ | 你好像瘦了点哦！ | 你好像比以前瘦了一点！ (0.943) | 你好像胖了很多哦！ (0.946) |

COMET ranked the paraphrase higher for two of three examples and ranked the reversed meaning slightly higher in the third. COMETKiwi received only the source and candidate. On the first test, reference translations scored 0.719, 0.588, and 0.778, while the corresponding errors scored 0.403, 0.410, and 0.736. These numbers do not establish an absolute quality threshold.

For the planned evaluation, retain COMET as supplementary evidence alongside reference overlap and human error analysis. COMETKiwi is excluded from the formal metric set following this preliminary observation. Both findings require caution because the sample is tiny and was not independently annotated.
