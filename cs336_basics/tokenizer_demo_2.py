
import regex as re
import heapq
from collections import Counter, defaultdict

def tokenizer(input_path:str,vocab_size:int,special_tokens:list[str]):
    
    with open(input_path,"r", encoding="utf-8")as f:
        #读取文件，得到巨大的字符串
        text = f.read()

    #去除special_tokens
    special_tokens_pattern = "(" + "|".join(re.escape(k) for k in special_tokens) + ")"
    text_chunks = re.split(special_tokens_pattern, text)
    
    #使用regex，分割得到巨大的list
    #预分割，将每一个词语分割出来
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    word_list=list()
    for chunk in text_chunks:
        if chunk in special_tokens:
            continue
        word_list.extend(re.findall(PAT, chunk))
    #统计list里相同成员的数量，生成dict1，分割成字节
    word_num_list = [(tuple(w.encode("utf-8")), cnt) for w, cnt in Counter(word_list).items()]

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
    sorted_tuple=list()
    for tp,num in tuple_sum_dict.items():
        heapq.heappush(sorted_tuple, (-num,-tp[0],-tp[1], tp))

    #按sorted_word_tuple里的数量大小顺序融合，融合后根据word_dict和tuple_idx_dict修改sorted_word_tuple
    i=0
    while i < vocab_size-255:
        if not sorted_tuple:
            break
        peak_tuple = heapq.heappop(sorted_tuple)
        #(-num,(byte,byte))把它命名为256+i
        twins_sum=-peak_tuple[0]
        twins=peak_tuple[3]

        
        if (twins not in tuple_sum_dict)or(twins_sum!=tuple_sum_dict[twins] ):
            continue

        new_id=256+i
        i+=1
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
                            heapq.heappush(sorted_tuple, (-tuple_sum_dict[old_twins],-old_twins[0],-old_twins[1] ,old_twins))

                        tuple_loc_dict[old_twins][word_id]-=word_num
                        if tuple_loc_dict[old_twins][word_id]==0:
                            del tuple_loc_dict[old_twins][word_id]


                        new_twins=(word[l-1],new_id)
                        num_add=tuple_sum_dict.get(new_twins,0)+word_num
                        tuple_sum_dict[new_twins]=num_add
                        heapq.heappush(sorted_tuple, (-tuple_sum_dict[new_twins],-new_twins[0],-new_twins[1] ,new_twins))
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
                            heapq.heappush(sorted_tuple, (-tuple_sum_dict[old_twins], -old_twins[0],-old_twins[1] ,old_twins))

                        tuple_loc_dict[old_twins][word_id]-=word_num
                        if tuple_loc_dict[old_twins][word_id]==0:
                            del tuple_loc_dict[old_twins][word_id]


                        new_twins=((new_id,word[l+2]))
                        num_add=tuple_sum_dict.get(new_twins,0)+word_num
                        tuple_sum_dict[new_twins]=num_add
                        heapq.heappush(sorted_tuple, (-tuple_sum_dict[new_twins], -new_twins[0],-new_twins[1],new_twins))

                        if(word_id in tuple_loc_dict[new_twins]):
                            tuple_loc_dict[new_twins][word_id]+=word_num
                        else:
                            tuple_loc_dict[new_twins][word_id]=word_num

                    word=word_merge(word,l,new_id)
                word_num_list[word_id]=(word,word_num)
        del tuple_sum_dict[twins]
        del tuple_loc_dict[twins]
        

    return vocab,merges

def word_merge(word:tuple,l:int,id:int):
    return word[:l] + (id,) + word[l+2:]

if __name__ == "__main__":
    #tokenizer("assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt",1000,["<|endoftext|>"])
    tokenizer("assignment1-basics/data/test.txt",257,["<|endoftext|>"])