# 取材与数据组织

所有训练对话均为创作，未附原著、现代译文或外部私人聊天。继承对话的原始文件和行号见 index.jsonl。保留的文学对照来自 [v0.2.0 章节索引](../versions/v0.2.0/sources.jsonl)，同组的两个开头及三条不同后续归在一起。新写的 stories.txt 记录书名、段落线索和换到当代后的五轮私聊，原文不进入模型输入。书目配额统计的是监督回复数，不是独立场景数。

|作品|回复|新取材或继承线索|
|---|---:|---|
|红楼梦|40|第三十二回及[第四十五回](https://zh.wikisource.org/wiki/紅樓夢/第045回)的体谅、关心、试探|
|小妇人|35|[英文文本](https://www.gutenberg.org/ebooks/514)，新增第四、六章|
|傲慢与偏见|30|[英文文本](https://www.gutenberg.org/ebooks/1342)，新增第十九章|
|简·爱|25|[英文文本](https://www.gutenberg.org/ebooks/1260)，第四、十二、二十三、二十四、三十五章|
|玩偶之家|20|[英文文本](https://www.gutenberg.org/ebooks/2542)，三幕中的隐瞒、分歧和自主决定|
|苦恼|15|[英文文本](https://www.ibiblio.org/eldritch/ac/jr/045.htm)，倾诉、倾听与被打断|
|心|15|[青空文库](https://www.aozora.gr.jp/cards/000148/files/773_14560.html)，信任、家人和旧友|
|地下室手记|10|继承[第二部](https://www.gutenberg.org/ebooks/600)两个情境|
|故乡|10|继承[旧邻相认与重逢](https://zh.wikisource.org/wiki/故鄉)两个情境|

care.txt 是 30 段日常陪伴对话，facts.txt 是 10 组记忆题，每组分别替换明确否定、忘记、听说、亲历和证据纠正五种前提。每个新场景只在一个集合中使用。日常 250 条沿用 v0.2.0，通用及人格各取初版 50 条，另有上版 150 条关系和经历对照并入人格类。认知含 v0.2.0 的 100 条人格与记忆专项，类别并不互斥，统计按主要训练目的归类。validation.txt 与 test.txt 的波浪号表示只替换该字段，末两列是匹配的参考回答。
