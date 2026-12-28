检查以下粤语—中文句子对。主题为“$topic”。
分别评估四个维度，并使用 1–5 分：cantonese_authenticity（粤语自然度）、topic_relevance（主题契合度）、semantic_adequacy（语义对应）、chinese_fluency（中文自然度）。5 分表示没有明显问题。
同时检查重复、主题偏移、普通话化、翻译腔，以及中文中残留的粤语表达。
critical_errors 只记录会改变意义或导致译文不可用的问题，类别从以下选择：negation（否定）、number_time（数字时间）、question（疑问）、movement（方向移动）、entity（实体对象）、modality（情态程度）。没有问题则返回空数组。
source_issues 只记录粤语源句自身的问题，例如普通话化、不自然、主题不符。translation_issues 只记录中文译文问题，例如语义错误、遗漏、增添、残留粤语、翻译腔。两类都必须是字符串数组，没有问题则返回空数组。
句子对：
$items

只返回 JSON 数组，每项格式为：{"id":"原样保留输入id","scores":{"cantonese_authenticity":1,"topic_relevance":1,"semantic_adequacy":1,"chinese_fluency":1},"critical_errors":[],"source_issues":[],"translation_issues":[]}。
