import os
import jieba
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# 读取景点文本
with open("data/whut_attractions.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 手动切分文本：按段落（以【】开头）
chunks = []
current_chunk = ""
for line in text.splitlines():
    line = line.strip()
    if not line:
        continue
    if line.startswith("【"):
        if current_chunk:
            chunks.append(current_chunk)
        current_chunk = line
    else:
        current_chunk += "\n" + line
if current_chunk:
    chunks.append(current_chunk)

# 对过长的段落进一步切分（不超过300字）
final_chunks = []
for chunk in chunks:
    if len(chunk) > 300:
        parts = chunk.replace("。", "。\n").split("\n")
        sub = ""
        for part in parts:
            if len(sub) + len(part) < 300:
                sub += part
            else:
                if sub:
                    final_chunks.append(sub)
                sub = part
        if sub:
            final_chunks.append(sub)
    else:
        final_chunks.append(chunk)

print(f"已将文本切分为 {len(final_chunks)} 个片段")

# ---------- 关键修改：先分词，再用空格拼接 ----------
tokenized_chunks = []
for chunk in final_chunks:
    words = jieba.cut(chunk)
    tokenized_chunks.append(" ".join(words))

# 使用默认的空白分词器（因为我们已经手动分词并用空格分隔了）
vectorizer = TfidfVectorizer(lowercase=False)
tfidf_matrix = vectorizer.fit_transform(tokenized_chunks)

# 保存到 whut_tfidf 文件夹
os.makedirs("whut_tfidf", exist_ok=True)
with open("whut_tfidf/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("whut_tfidf/matrix.pkl", "wb") as f:
    pickle.dump(tfidf_matrix, f)
with open("whut_tfidf/chunks.pkl", "wb") as f:
    pickle.dump(final_chunks, f)   # 保存原始文本（未分词的）

print("✅ TF-IDF 向量库构建完成，保存在 whut_tfidf 文件夹")