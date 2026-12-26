检查以下粤语—中文句子对。主题为“$topic”。
分别评估四个维度，并使用 1–5 分：cantonese_authenticity（粤语自然度）、topic_relevance（主题契合度）、semantic_adequacy（语义对应）、chinese_fluency（中文自然度）。5 分表示没有明显问题。
同时检查重复、主题偏移、普通话化和翻译腔。issues 只列出确实存在的问题；没有问题则返回空数组。
句子对：
$items

只返回 JSON 数组，每项格式为：{"id":"原样保留输入id","scores":{"cantonese_authenticity":1,"topic_relevance":1,"semantic_adequacy":1,"chinese_fluency":1},"issues":["简短问题说明"]}。
