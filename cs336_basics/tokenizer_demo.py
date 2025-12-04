
import regex as re
import heapq
from collections import Counter, defaultdict

def tokenizer(input_path:str,vocab_size:int,special_tokens:list[str]):
    
    with open(input_path,"r", encoding="utf-8")as f:
        #读取文件，得到巨大的字符串
        text = f.read(4096)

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
    word_dict = {tuple(w.encode("utf-8")): cnt for w, cnt in Counter(word_list).items()}

    #在dict1统计所有相邻字母的数量，生成有序的数据结构tree
    #最大堆存储：（字节对）：数量
    #记录：（字节对）：{含有他的word的“key”}
    tuple_num_dict=dict()
    tuple_idx_dict=defaultdict(set)
    for word,num in word_dict.items():
        if len(word)<=1:
            continue
        for l, r in zip(word[:-1], word[1:]):
            tuple_num_dict[(l,r)] = tuple_num_dict.get((l,r),0)+num
            tuple_idx_dict[(l,r)].add(word)
    #给最大堆排序
    sorted_tuple=list()
    for tp,num in tuple_num_dict.items():
        heapq.heappush(sorted_tuple, (-num, tp))



    #按sorted_word_tuple里的数量大小顺序融合，融合后根据word_dict和tuple_idx_dict修改sorted_word_tuple
    for i in range(vocab_size):
        peak_tuple = heapq.heappop(sorted_tuple)
        #(-num,(byte,byte))把它命名为256+i
        tuple_num=-peak_tuple[0]
        tuple_word=peak_tuple[1]

        new_id=256+i
        if tuple_num!=tuple_num_dict[tuple_word]:
            i-=1
            continue
        for word in tuple_idx_dict[tuple_word]:
            #merge(word,tuple_word)
            #寻找l
            num_word=word_dict[word]
            
            for l in range(0,len(word)-1):
                if (l<len(word)-1)and(word[l]==tuple_word[0])and(word[l+1]==tuple_word[1]):
                    #合并
                    #更新两个表
                    if l>0:
                        tuple_num_dict[(word[l-1],word[l])]-=num_word
                        heapq.heappush (sorted_tuple,(-tuple_num_dict[(word[l-1],word[l])],(word[l-1],word[l])))

                        tuple_num_dict[(word[l-1],new_id)]=tuple_num_dict.get((word[l-1],new_id),0)+num_word
                        heapq.heappush (sorted_tuple,(-tuple_num_dict[(word[l-1],new_id)],(word[l-1],new_id)))
                    if l+2<len(word):
                        tuple_num_dict[(word[l+1],word[l+2])]-=num_word
                        heapq.heappush (sorted_tuple,(-tuple_num_dict[(word[l+1],word[l+2])],(word[l+1],word[l+2])))
                        tuple_num_dict[(new_id,word[l+2])]=tuple_num_dict.get((new_id,word[l+2]),0)+num_word
                        heapq.heappush (sorted_tuple,(-tuple_num_dict[(new_id,word[l+2])],(new_id,word[l+2])))
                    word=word_merge(word,l,new_id)
            #更新id表和word表
            word_dict[word]=num_word#不能删，别的字节对还会使用，因为我们没有更新反向序号表，用之前记录的数字不会错
            
        del tuple_idx_dict[tuple_word]
        

    merges=list()#就是sorted_word_tuple里面的key
    vocab=dict()#根据merges分配序号

    return vocab,merges

def word_merge(word:tuple,l:int,id:int):
    return word[:l] + (id,) + word[l+2:]




if __name__ == "__main__":
    tokenizer("assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt",1000,["<|endoftext|>"])