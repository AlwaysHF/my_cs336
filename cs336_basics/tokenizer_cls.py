

import json
import regex as re
from typing import Iterable, Iterator


class tokenizer :
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab=vocab
        self.merges=merges
        self.special_tokens=special_tokens
        self.encoder = {v: k for k, v in self.vocab.items()}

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
                        #遍历merge，规则
                        token_bytes = [bytes([b]) for b in token.encode("utf-8")]
                        token_temp = list()
                        
                        for merge in self.merges:
                            #在token里找有没有merge，有就融合
                            l=0
                            while l<len(token_bytes)-1:
                                twins = (token_bytes[l],token_bytes[l+1])
                                #融合逻辑改变token_merged
                                if twins ==merge:
                                    token_temp.append(twins[0]+twins[1])
                                    l+=1 
                                else:
                                    token_temp.append(token_bytes[l])
                                l+=1 
                                
                            if l==len(token_bytes)-1:
                                token_temp.append(token_bytes[-1])
                            token_bytes=token_temp
                            token_temp=list()
                                      
                        tokens_list.append(token_bytes)#融合好的token放在里面               
        else:
            tokens = compiled_pat.findall(text)
            #遍历token，token是一个词
            for token in tokens:
                #遍历merge，规则
                token_bytes = [bytes([b]) for b in token.encode("utf-8")]
                token_temp = list()
                
                for merge in self.merges:
                    #在token里找有没有merge，有就融合
                    l=0
                    while l<len(token_bytes)-1:
                        twins = (token_bytes[l],token_bytes[l+1])
                        #融合逻辑改变token_merged
                        if twins ==merge:
                            token_temp.append(twins[0]+twins[1])
                            l+=1 
                        else:
                            token_temp.append(token_bytes[l])
                        l+=1 
                    if l==len(token_bytes)-1:
                        token_temp.append(token_bytes[-1])
                    token_bytes=token_temp
                    token_temp=list()
                                
                tokens_list.append(token_bytes)#融合好的token放在里面
 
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
    text="add what you need right here,hello the good one"
    tokens_id=tokenizer.encode(text)
    text_decoder =tokenizer.decode(tokens_id)
    assert text==text_decoder