# Sentence-pair evaluation rubric

Status: draft for pilot calibration. Score each dimension independently from 1 to 5. Use the complete scale; do not assume generated text is correct. Base each rating only on the supplied topic and sentence pair. For uncertainty, use the best-supported score and explain it briefly.

## Cantonese authenticity

Assess whether the source is natural written colloquial Cantonese, including vocabulary, grammar, and particles. Do not penalize conventional spelling variation by itself.

| Score | Criteria |
|---|---|
| 5 | Natural, idiomatic Cantonese throughout. |
| 4 | Clearly Cantonese and natural overall, with a minor awkward expression. |
| 3 | Understandable Cantonese with noticeable awkwardness or mixed written-Chinese phrasing. |
| 2 | Substantial unnatural or non-Cantonese wording; intended meaning is still partly recoverable. |
| 1 | Not recognizable as usable colloquial Cantonese, or unintelligible. |

## Topic relevance

Judge the source sentence against the assigned topic, allowing reasonable indirect connections.

| Score | Criteria |
|---|---|
| 5 | Clearly and directly fits the topic. |
| 4 | Fits the topic with a minor contextual inference. |
| 3 | Plausibly related but generic or only indirectly connected. |
| 2 | Weak or strained connection. |
| 1 | Unrelated to the topic. |

## Semantic adequacy

Compare the Cantonese source and Chinese translation, preserving propositions, participants, polarity, numbers, tense or aspect where expressed, and intent. Equivalent wording is acceptable.

| Score | Criteria |
|---|---|
| 5 | Preserves all meaningful content and intent. |
| 4 | Preserves the main meaning; only a minor nuance is missing or altered. |
| 3 | Main message remains identifiable, but a meaningful detail is omitted or inaccurate. |
| 2 | Major error or omission changes an important part of the message. |
| 1 | Fundamental meaning is reversed, unrelated, or unrecoverable. |

## Chinese fluency

Assess the translation as Standard Written Chinese independently of whether it matches the source. If colloquial Cantonese vocabulary or grammar is left untranslated in the Chinese target, lower this score even when the target is understandable. Do not penalize established names or ordinary shared Chinese words merely because they also occur in Cantonese.

| Score | Criteria |
|---|---|
| 5 | Natural, grammatical written Chinese throughout. |
| 4 | Fluent overall with a minor awkwardness. |
| 3 | Understandable but noticeably awkward or with some nonstandard wording. |
| 2 | Multiple problems impede reading, although some meaning can be recovered. |
| 1 | Incomprehensible or not usable as Standard Written Chinese. |

## Calibration examples

- Topic dining; source “今晚去食飯啦。”; translation “今晚去吃饭吧。” A natural source and fluent, matching translation should score highly on all four dimensions.
- Same source and topic; translation “今晚不用吃饭。” The reversed meaning should receive semantic adequacy 1 or 2 even if the Chinese is fluent.
- Topic travel; source “我今日喺屋企煮飯。”; translation “我今天在家做饭。” The pair may be fluent and faithful, while topic relevance is low.

Examples illustrate interpretation rather than defining an automatic scoring key. Human Cantonese review is required before using this rubric for formal conclusions.
