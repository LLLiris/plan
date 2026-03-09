"""临时脚本：检查 ChromaDB 中各 collection 的字段值分布"""
import chromadb, json, sys
from collections import Counter

client = chromadb.PersistentClient(path="data/chroma")

# ---- activities ----
print("=" * 60)
print("ACTIVITIES")
print("=" * 60)
col = client.get_collection("activities")
result = col.get(include=["metadatas", "documents"])
print(f"Total rows: {len(result['ids'])}")

type_counter = Counter()
status_counter = Counter()
terminal_counter = Counter()
for m in result["metadatas"]:
    type_counter[str(m.get("type", ""))] += 1
    status_counter[str(m.get("status", ""))] += 1
    terminal_counter[str(m.get("terminal", ""))] += 1

print("\n[type] distribution:")
for k, v in type_counter.most_common():
    print(f"  {k}: {v}")

print("\n[status] distribution:")
for k, v in status_counter.most_common():
    print(f"  {k}: {v}")

print("\n[terminal] distribution:")
for k, v in terminal_counter.most_common():
    print(f"  {k}: {v}")

# 每个 type 打印 2 个文档样例
for t in sorted(type_counter.keys()):
    print(f"\n--- Sample docs for type={t} ---")
    cnt = 0
    for i, m in enumerate(result["metadatas"]):
        if str(m.get("type", "")) == t and cnt < 2:
            print(result["documents"][i][:400])
            print()
            cnt += 1

# ---- privileges ----
print("\n" + "=" * 60)
print("PRIVILEGES")
print("=" * 60)
col2 = client.get_collection("privileges")
result2 = col2.get(include=["metadatas", "documents"])
print(f"Total rows: {len(result2['ids'])}")

deftype_counter = Counter()
subtype_counter = Counter()
is_actual_counter = Counter()
freq_counter = Counter()
for m in result2["metadatas"]:
    deftype_counter[str(m.get("definition_type", ""))] += 1
    subtype_counter[str(m.get("subtype", ""))] += 1
    is_actual_counter[str(m.get("is_actual_goods", ""))] += 1
    freq_counter[str(m.get("frequency", ""))] += 1

print("\n[definition_type] distribution:")
for k, v in deftype_counter.most_common():
    print(f"  {k}: {v}")

print("\n[subtype] distribution:")
for k, v in subtype_counter.most_common():
    print(f"  {k}: {v}")

print("\n[is_actual_goods] distribution:")
for k, v in is_actual_counter.most_common():
    print(f"  {k}: {v}")

print("\n[frequency] distribution:")
for k, v in freq_counter.most_common():
    print(f"  {k}: {v}")

# 每个 definition_type 打印 1 个样例
for t in sorted(deftype_counter.keys()):
    print(f"\n--- Sample doc for definition_type={t} ---")
    for i, m in enumerate(result2["metadatas"]):
        if str(m.get("definition_type", "")) == t:
            print(result2["documents"][i][:400])
            break

# ---- products ----
print("\n" + "=" * 60)
print("PRODUCTS (meta_product)")
print("=" * 60)
col3 = client.get_collection("products")
result3 = col3.get(include=["metadatas", "documents"], limit=5)
print(f"Sample (first 5):")
for i, doc in enumerate(result3["documents"][:5]):
    print(doc[:300])
    print()

# ---- notices ----
print("\n" + "=" * 60)
print("NOTICES")
print("=" * 60)
col4 = client.get_collection("notices")
result4 = col4.get(include=["metadatas", "documents"], limit=5)
print(f"Sample (first 5):")
for i, doc in enumerate(result4["documents"][:5]):
    print(doc[:300])
    print()

# ---- stores ----
print("\n" + "=" * 60)
print("STORES")
print("=" * 60)
col5 = client.get_collection("stores")
result5 = col5.get(include=["metadatas", "documents"], limit=5)
print(f"Sample (first 5):")
for i, doc in enumerate(result5["documents"][:5]):
    print(doc[:300])
    print()
