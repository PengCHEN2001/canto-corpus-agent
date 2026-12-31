# Translation baseline error analysis

Historical experiment record. This file describes the early metric pilots or Qwen/Codex baselines. For current experiments and commands, see the [evaluation guide](../README.md) and [protocol](../eval_protocol.md). Saved scores and qualitative findings below refer to those earlier runs.

We used GPT to help inspect the Cantonese sources, reference translations, and outputs from Qwen3-8B-4bit and GPT-6 Luna on the same 200-sentence test set. We selected examples from both models' low COMET scores and also looked for clear errors among higher-scoring translations. We judged each example against its source and kept cases that illustrate a distinct issue or a misleading score. These examples are for designing the agent. They do not measure error rates and have yet to be independently reviewed by a Cantonese speaker.

## Qwen3-8B-4bit

| ID | Cantonese source or excerpt | Model output or excerpt (COMET) | Finding |
|---|---|---|---|
| 808 | 七点十个字太迟嘞，到时仲要买飞……七点八个字啦！ | Qwen: 七点十个字太迟了，到时候还要买飞……七点八个字啦！ (0.619) | Leaves the Cantonese forms for 7:50, 7:40, and buying tickets untranslated. |
| 844 | 听日几号啊？ | Qwen: 今天几号啊？ (0.945) | Changes tomorrow to today despite the high score. |
| 169 | 呢件马甲系唔系羽绒嘅，轻唔轻身？ | Qwen: 这件马甲不是羽绒的，轻不轻便？ (0.940) | Turns a yes/no question into a negative assertion. |
| 726 | 靓女，今晚赏唔赏面食个饭啊？ | Qwen: 靓女，今晚想吃面食吗？ (0.776) | Misreads an invitation to dinner as a question about eating flour-based food. |

## GPT-6 Luna

| ID | Cantonese source or excerpt | Model output or excerpt (COMET) | Finding |
|---|---|---|---|
| 344 | 买食材用咗两个字 | Qwen: 买食材用了一个字 (0.765). GPT: 买食材花了二十分钟 (0.911). | The duration is ten minutes. The corpus reference also gives a different value, thirty minutes. |
| 880 | 我知喇，实系女朋友。 | GPT: 我知道了，原来是女朋友。 (0.932) | Turns a confident inference into a discovery. “肯定是女朋友” is closer. |
| 565 | 聚会去餐厅有冇地铁到㗎啫。 | GPT: 去聚会的餐厅有地铁直达吗？ (0.857) | “直达” can suggest that no transfer is needed. The source only asks whether the restaurant can be reached by metro. |
| 814 | 千二蚊。 | GPT: 一千二百元。 (0.846) | The amount agrees with the reference, 1200元. Keep this as an example of a correct translation with a lower score. |

In these time expressions, one 字 represents five minutes. [粵語辭叢, 字](https://jyutjyu.com/word/%E5%AD%97)

## Error categories and checks for the agent

Across the two baselines, we grouped the errors we observed into four areas for the agent to check when reviewing a draft translation.

| Error category | What the agent should check | Illustrative IDs |
| --- | --- | --- |
| Time expressions and quantities | Verify dates, clock times, durations, and amounts against the Cantonese source. | 808, 844, 344 |
| Questions and negation | Preserve whether the source asks a question or makes a statement, and whether it affirms or denies something. | 169 |
| Cantonese vocabulary and idioms | Interpret colloquial expressions in context and check that they are rendered naturally in Standard Written Chinese. | 808, 726 |
| Omissions and additions | Check that important details are preserved and that any added information is supported by the source. | 565 |

During the agent evaluation, compare the initial and revised translations against the Cantonese source. Record both corrected errors and new errors introduced during revision. Cases such as ID 814 can help check whether review preserves a correct draft.
