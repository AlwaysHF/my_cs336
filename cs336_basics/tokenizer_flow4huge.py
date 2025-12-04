
import regex as re
import heapq
from collections import Counter, defaultdict
import tqdm

import json

def save_tokenizer(vocab, merges, vocab_path, merges_path):
    """
    将 vocab 和 merges 保存到磁盘。
    使用 latin-1 编码将 bytes 转换为 str，以避免 JSON 和文件写入错误。
    """
    
    # 1. 保存 Vocab (JSON)
    # 格式: { "0": "\u0000", ..., "256": "th", ... }
    # key 是 ID (转为str), value 是 Token内容 (bytes -> latin-1 str)
    vocab_str = {
        str(token_id): token_bytes.decode("latin-1") 
        for token_id, token_bytes in vocab.items()
    }
    
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab_str, f, indent=2, ensure_ascii=False)
    
    # 2. 保存 Merges (JSON) - [核心修改]
    # 将 [(b'a', b'b'), ...] 转换为 [["a", "b"], ...]
    merges_str = [
        (p1.decode("latin-1"), p2.decode("latin-1"))
        for p1, p2 in merges
    ]
    
    # 写入 JSON，这样 [" ", "t"] 会被完美保存，不会变成模糊的空格
    with open(merges_path, "w", encoding="utf-8") as f:
        json.dump(merges_str, f,indent=2, ensure_ascii=False)

class HeapItem:
    def __init__(self, freq, pair, pair_byte_tuple):
        self.freq = freq
        self.pair = pair       # (id1, id2)
        self.pair_byte_tuple = pair_byte_tuple # 真实的字节内容 b'...'

    def __lt__(self, other):
        # 1. 频率不同：频率高的算"小" (优先弹出)
        if self.freq != other.freq:
            return self.freq > other.freq
        # 2. 频率相同：比较字节元组的字典序，大的算"小" (优先弹出)
        # Python 的元组比较会自动处理：先比第一个元素，相同再比第二个
        return self.pair_byte_tuple > other.pair_byte_tuple

def tokenizer(input_path: str, vocab_size: int, special_tokens: list[str]):
    # 1. 准备正则
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    compiled_pat = re.compile(PAT)
    
    if special_tokens:
        special_pattern = re.compile("(" + "|".join(re.escape(k) for k in special_tokens) + ")")
    else:
        special_pattern = None

    # 2. 流式读取与统计 (内存安全的核心)
    word_counts = Counter()
    
    with open(input_path, "r", encoding="utf-8") as f:
        # Python 的文件对象迭代器是惰性的，一次只读一行
        for line in f:
            if not line: continue
            
            # 如果这一行包含特殊 token，先切开
            if special_pattern:
                parts = special_pattern.split(line)
            else:
                parts = [line]
                
            for part in parts:
                # 跳过特殊 token（它们不参与 BPE 训练，最后单独加）
                if part in special_tokens or not part:
                    continue
                
                # 对这一小段文本进行正则分词
                tokens = compiled_pat.findall(part)
                
                # 直接统计到 Counter，不保存原始文本
                for t in tokens:
                    word_counts[tuple(t.encode("utf-8"))] += 1
    word_num_list = [[word_tuple, count] for word_tuple, count in word_counts.items()]

    #在dict1统计所有相邻字母的数量，生成有序的数据结构tree
    #最大堆存储：（字节对）：数量
    #记录：（字节对）：{含有他的word的“key”}
    tuple_loc_dict=defaultdict(dict)
    tuple_sum_dict=dict()
    for i,(word,num) in enumerate(word_num_list):
        if len(word)<=1:
            continue
        for l, r in zip(word[:-1], word[1:]):
            new_twins=(l,r)
            #记录分布
            if(i in tuple_loc_dict[new_twins]):
                tuple_loc_dict[new_twins][i]+=num
            else:
                tuple_loc_dict[new_twins][i]=num
            #记录总数
            num_add=tuple_sum_dict.get(new_twins,0)+num
            tuple_sum_dict[new_twins]=num_add
    merges=list()
    vocab={i: bytes([i]) for i in range(256)}
    
    #给最大堆排序
    sorted_tuple = list()
    for tp, num in tuple_sum_dict.items():
        # 获取真实字节用于比较
        tp_bytes = (vocab[tp[0]] , vocab[tp[1]])
        heapq.heappush(sorted_tuple, HeapItem(num, tp, tp_bytes))

    #按sorted_word_tuple里的数量大小顺序融合，融合后根据word_dict和tuple_idx_dict修改sorted_word_tuple
    i=0
    num_merges=vocab_size- 256 - len(special_tokens)
    pbar = tqdm.tqdm(total=num_merges, desc="Training BPE")
    while i < num_merges:
        if not sorted_tuple:
            break
        item = heapq.heappop(sorted_tuple)
        twins_sum = item.freq       # 直接获取正数频率
        twins = item.pair

        
        if (twins not in tuple_sum_dict)or(twins_sum!=tuple_sum_dict[twins] ):
            continue

        new_id=256+i
        i+=1
        pbar.update(1)
        p0_id, p1_id = twins
        # 2. 获取对应的字节串 (这就是题目要的 bytes)
        p0_bytes = vocab[p0_id]
        p1_bytes = vocab[p1_id]
        
        # 3. 记录 Merge (题目要求 tuple[bytes, bytes])
        merges.append((p0_bytes, p1_bytes))
        
        # 4. 生成新字节串并注册 
        vocab[new_id] = p0_bytes + p1_bytes

        for word_id,twins_num_in_word in tuple_loc_dict[twins].items():
            #寻找l
            (word,word_num) = word_num_list[word_id]          
            for l in range(0,len(word)-1):
                if (l<len(word)-1)and(word[l]==twins[0])and(word[l+1]==twins[1]):
                    #合并

                    #更新两个表
                    if l>0:
                        old_twins=(word[l-1],word[l])
                        tuple_sum_dict[old_twins]-=word_num
                        if tuple_sum_dict[old_twins]==0:
                            del tuple_sum_dict[old_twins]
                        else:
                            count = tuple_sum_dict[old_twins]
                            pair_bytes = (vocab[old_twins[0]] , vocab[old_twins[1]])
                            heapq.heappush(sorted_tuple, HeapItem(count, old_twins, pair_bytes))

                        tuple_loc_dict[old_twins][word_id]-=word_num
                        if tuple_loc_dict[old_twins][word_id]==0:
                            del tuple_loc_dict[old_twins][word_id]


                        new_twins=(word[l-1],new_id)
                        num_add=tuple_sum_dict.get(new_twins,0)+word_num
                        tuple_sum_dict[new_twins]=num_add
                        pair_bytes = (vocab[new_twins[0]] , vocab[new_twins[1]])
                        heapq.heappush(sorted_tuple, HeapItem(num_add, new_twins, pair_bytes))
                        if(word_id in tuple_loc_dict[new_twins]):
                            tuple_loc_dict[new_twins][word_id]+=word_num
                        else:
                            tuple_loc_dict[new_twins][word_id]=word_num

                    if l<len(word)-2:
                        old_twins=((word[l+1],word[l+2]))
                        tuple_sum_dict[old_twins]-=word_num
                        if tuple_sum_dict[old_twins]==0:
                            del tuple_sum_dict[old_twins]
                        else:
                            count = tuple_sum_dict[old_twins]
                            pair_bytes = (vocab[old_twins[0]] , vocab[old_twins[1]])
                            heapq.heappush(sorted_tuple, HeapItem(count, old_twins, pair_bytes))

                        tuple_loc_dict[old_twins][word_id]-=word_num
                        if tuple_loc_dict[old_twins][word_id]==0:
                            del tuple_loc_dict[old_twins][word_id]


                        new_twins=((new_id,word[l+2]))
                        num_add=tuple_sum_dict.get(new_twins,0)+word_num
                        tuple_sum_dict[new_twins]=num_add
                        pair_bytes = (vocab[new_twins[0]] , vocab[new_twins[1]])
                        heapq.heappush(sorted_tuple, HeapItem(num_add, new_twins, pair_bytes))
                        
                        if(word_id in tuple_loc_dict[new_twins]):
                            tuple_loc_dict[new_twins][word_id]+=word_num
                        else:
                            tuple_loc_dict[new_twins][word_id]=word_num

                    word=word_merge(word,l,new_id)
                word_num_list[word_id]=(word,word_num)
        del tuple_sum_dict[twins]
        del tuple_loc_dict[twins]
    pbar.close()
    for st in special_tokens:
        vocab[len(vocab)] = st.encode("utf-8")

    return vocab,merges

def word_merge(word:tuple,l:int,id:int):
    return word[:l] + (id,) + word[l+2:]

if __name__ == "__main__":
    #tokenizer("assignment1-basics/data/TinyStoriesV2-GPT4-train.txt",10000,["<|endoftext|>"])
    vocab, merges = tokenizer("data/TinyStoriesV2-GPT4-train.txt",10000,["<|endoftext|>"])
    #vocab, merges = tokenizer("data/test.txt",10000,["<|endoftext|>"])
    merges_file_name="CN_merges"
    vocabs_file_name="CN_vocabs"
    save_tokenizer(vocab, merges, f"outputs/{vocabs_file_name}.json", f"outputs/{merges_file_name}.json")
    #tokenizer("assignment1-basics/data/test.txt",262,["<|endoftext|>"])