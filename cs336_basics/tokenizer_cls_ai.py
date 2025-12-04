

import json
import regex as re
from typing import Iterable, Iterator
import numpy as np
from tqdm import tqdm


class tokenizer :
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab=vocab
        self.merges=merges
        self.special_tokens=special_tokens
        self.encoder = {v: k for k, v in self.vocab.items()}
        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}

    #ai的思路是在word里找最优先合并的，太对了
    def _bpe(self, token_bytes):
        """
        高效版 BPE 合并逻辑
        使用 bpe_ranks 字典查找优先级，而不是遍历列表。
        """
        # 将字节元组转为单字节列表
        word = [bytes([b]) for b in token_bytes]

        while len(word) > 1:
            # 1. 找出所有相邻对
            pairs = [(word[i], word[i+1]) for i in range(len(word)-1)]
            
            # 2. 找出这些对中，优先级最高（rank值最小）的一对
            # self.bpe_ranks 是你在 __init__ 里建好的 {pair: index} 字典
            #如找不到就赋值无穷
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float('inf')))
            
            # 如果这一对不在规则里，说明没法再合并了，停止
            if bigram not in self.bpe_ranks:
                break
            
            # 3. 执行合并
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                # 找到匹配的对，合并
                if i < len(word) - 1 and word[i] == first and word[i+1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            
        return tuple(word)
    
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        # --- 步骤 1: 读取 Vocab ---
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            raw_vocab = json.load(f)
        
        vocab = {
            int(token_id): token_str.encode("latin-1") 
            for token_id, token_str in raw_vocab.items()
        }

        # --- 步骤 2: 读取 Merges (JSON) --- [核心修改]
        with open(merges_filepath, "r", encoding="utf-8") as f:
            raw_merges = json.load(f)
        
        # 将字符串列表 [["a", "b"], ...] 转回字节元组 [(b'a', b'b'), ...]
        merges = [
            (p1.encode("latin-1"), p2.encode("latin-1"))
            for p1, p2 in raw_merges
        ]

        return cls(vocab, merges, special_tokens)
    
    def encode(self, text: str) -> list[int]:
        
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        compiled_pat = re.compile(PAT)
        
        #融合
        tokens_list=list()
        if self.special_tokens:
            sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
            special_pat = re.compile("(" + "|".join(re.escape(k) for k in sorted_specials) + ")")
            chunks = special_pat.split(text)
            for chunk in chunks:
                if chunk in self.special_tokens:
                    special_token_bytes = chunk.encode("utf-8")
                    tokens_list.append([special_token_bytes])
                else:
                    tokens = compiled_pat.findall(chunk)
                    
                    #遍历token，token是一个词
                    for token in tokens:
                        # 2. 转字节元组
                        token_bytes = tuple(token.encode("utf-8"))
                        
                        # 3. [修改] 调用高效版 BPE
                        merged_tokens = self._bpe(token_bytes)
                        
                        # 4. 加入列表 (merged_tokens 已经是合并好的字节元组了)
                        tokens_list.append(merged_tokens)               
        else:
            tokens = compiled_pat.findall(text)
            #遍历token，token是一个词
            for token in tokens:
                # 2. 转字节元组
                token_bytes = tuple(token.encode("utf-8"))
                
                # 3. [修改] 调用高效版 BPE
                merged_tokens = self._bpe(token_bytes)
                
                # 4. 加入列表 (merged_tokens 已经是合并好的字节元组了)
                tokens_list.append(merged_tokens) 
 
        #编码
        token_id_list=list()
        #token_list里的每一个token，在cocab找对应的id，加入token_id_list
        for tokens in tokens_list:
            for token in tokens:
                token_id_list.append(self.encoder[token])
        return token_id_list

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        对输入的字符串流进行流式编码。
        输入：一个字符串迭代器（例如文件句柄或字符串列表）。
        输出：一个整数 ID 生成器。
        """
        for text_chunk in iterable:
            # 复用已有的 encode 方法对每一块文本进行编码
            chunk_ids = self.encode(text_chunk)
            
            # 将得到的 ID 列表逐个 yield 出去
            for token_id in chunk_ids:
                yield token_id

    def decode(self, ids: list[int]) -> str:

        # 1. 收集所有字节
        byte_parts = []
        for token_id in ids:
            if token_id in self.vocab:
                byte_parts.append(self.vocab[token_id])
            else:
                byte_parts.append(b'\xef\xbf\xbd') # 或者插入 b'\xef\xbf\xbd' (Replacement Character)
        
        # 2. 拼接成完整的字节串
        full_bytes = b"".join(byte_parts)
        
        # 3. 一次性解码，保证都是合法的utf8字节，使用 'replace' 处理非法序列
        return full_bytes.decode("utf-8", errors="replace")


if __name__ =="__main__":
    tokenizer=tokenizer.from_files("outputs/vocabs.json","outputs/merges.json")
    FILE_PATH="/home/always/ai/DeepLearning/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt"
    with open(FILE_PATH, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)

    with open(FILE_PATH) as f:
        ids = []
        for line in tqdm(f, total=total_lines, desc="Encoding TinyStories"):
            if not line: continue
            ids.extend(tokenizer.encode(line))
    arr = np.array(ids, dtype=np.uint16)
    np.save("/home/always/ai/DeepLearning/assignment1-basics/outputs/tiny_story_encoded.npy", arr)
