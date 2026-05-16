

def align_pair(s1, s2):
    """
    核心基础函数：使用编辑距离动态规划对齐两个字符串
    输入：两个字符串 s1, s2
    输出：对齐后的两个字符列表（用 '-' 表示插入/删除的空字符）
    """
    m, n = len(s1), len(s2)
    
    # 1. 构建 DP 动态规划表 (编辑距离)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = i  # 初始化：s1 全删除
    for j in range(n + 1): dp[0][j] = j  # 初始化：s2 全插入

    # 2. 填充 DP 表
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[i][j] = min(
                dp[i-1][j] + 1,      # 删除 s1 的一个字符
                dp[i][j-1] + 1,      # 插入 s2 的一个字符
                dp[i-1][j-1] + cost  # 替换或匹配
            )

    # 3. 回溯 DP 表，生成对齐结果
    i, j = m, n
    a1, a2 = [], []
    while i > 0 or j > 0:
        # 情况1：字符匹配，或执行替换
        if i > 0 and j > 0 and s1[i-1] == s2[j-1]:
            a1.append(s1[i-1])
            a2.append(s2[j-1])
            i -= 1; j -= 1
        # 情况2：从 s1 删除（即 s2 插入 '-'）
        elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
            a1.append(s1[i-1])
            a2.append('-')
            i -= 1
        # 情况3：向 s1 插入（即 s2 取字符）
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
            a1.append('-')
            a2.append(s2[j-1])
            j -= 1
        # 情况4：强制替换（兜底）
        else:
            a1.append(s1[i-1])
            a2.append(s2[j-1])
            i -= 1; j -= 1

    # 回溯是倒序的，反转回来
    return a1[::-1], a2[::-1]

def align_three_asr_results(s1, s2, s3):
    """
    核心流程函数：渐进式对齐 3 个 ASR 结果
    思路：先对齐前两个，再将对齐结果与第三个对齐，最终生成等长的 3 路对齐序列
    """
    # 第一步：对齐 ASR1 和 ASR2
    a1, a2 = align_pair(s1, s2)
    
    # 第二步：将 "已对齐的 ASR1" 与 ASR3 对齐
    a1_str = ''.join(a1)  # 把列表转回字符串（保留 '-'）
    a1_aligned, a3_aligned = align_pair(a1_str, s3)

    # print(a1_aligned,a3_aligned)
    # assert 1==0
    # 第三步：同步调整 ASR2 的对齐，使其与新的 ASR1 长度一致，原始下面的做法是新的a1_aligned和原来的长度不一致，导致需要对a2_aligned 进行填充
    if len(a1_aligned) == len(a2):
        a2_aligned = a2
    else:
        a2_aligned = []
        ptr_original_a1 = 0  # 指向原始 a1 的指针,注意这里是指向a1的指针
        for char in a1_aligned:
            if char == '-':
                # 如果是新插入的空字符，ASR2 对应位置也填空,这里需要确认如何是新插入的!
                a2_aligned.append('-') #
            else:
                # 否则取原始 ASR2 对应位置的字符
                a2_aligned.append(a2[ptr_original_a1])
                ptr_original_a1 += 1
        
        #print(a2,a2_aligned)
        #assert 1==0
    # 再一次对齐可能会导致对齐结果再一次变更？
    # a1_str = ''.join(a1_aligned)
    # a1_aligned, a2_aligned = align_pair(a1_str,s2)
            
    return a1_aligned, a2_aligned, a3_aligned

def rover_vote(aligned1, aligned2, aligned3):
    """
    核心投票函数：对等长的 3 路对齐结果进行逐位置投票
    投票策略：
    1. 少数服从多数
    2. 平票时优先选择非空字符 ('-')
    3. 再次平票时优先选择靠前的 ASR 结果
    """
    assert len(aligned1) == len(aligned2) == len(aligned3), "对齐后长度必须一致"
    
    final_result = []
    un_agree_num = 0 #如果当前不一致的字符个数占据率整体序列的10%，那么过滤该样本
    invalid_agree_num = 0 #'-' 的占比
    length_seq = len(aligned1)
    for c1, c2, c3 in zip(aligned1, aligned2, aligned3):
        # 统计该位置各字符的票数
        vote_counts = defaultdict(int)
        vote_counts[c1] += 1
        vote_counts[c2] += 1
        vote_counts[c3] += 1
        
        # # 选出得票最高的字符
        # max_count = -1
        # best_char = ''
        # # 按 ASR1->ASR2->ASR3 顺序遍历，保证平票时的优先级
        # for char in [c1, c2, c3]:
        #     if vote_counts[char] > max_count:
        #         max_count = vote_counts[char]
        #         best_char = char
        #     elif vote_counts[char] == max_count:
        #         # 平票时：如果当前最佳是空字符，且新字符非空，则替换
        #         if best_char == '-' and char != '-':
        #             best_char = char
        
        # # 只有当最佳字符不是空字符时才加入最终结果
        # if best_char != '-':
        #     final_result.append(best_char)

        ######投票逻辑修改#######
        best_char = ''
        if len(vote_counts) == 3:
            ##3个模型的结果都不一致
            un_agree_num += 1
            best_char = c1
        elif len(vote_counts) <= 2:
            ##有达成一致的
            best_char = max(vote_counts, key=vote_counts.get)
        else:
            raise ValueError(f"Error happend!")

        if best_char != '-' and best_char != ' ':
            final_result.append(best_char)
        else:
            invalid_agree_num +=1 
    
    ##判断如果当前不一致的结果占比大于10%,那么就丢弃
    if length_seq <=1 or (un_agree_num / length_seq) > 0.1 or (invalid_agree_num / length_seq) > 0.5:
        return "" #返回空字符串
    else:
        return ''.join(final_result)
    
def rover_pipeline(asr_1, asr_2, asr_3, debug=False):
    """
    ROVER 完整流水线封装（直接调用此函数即可）
    输入：3 个 ASR 模型的字符串结果
    输出：ROVER 融合后的最终字符串
    """
    # asr_1 = asr_1.lower()
    # asr_2 = asr_2.lower()
    # asr_3 = asr_3.lower()
    # 1. 多序列对齐
    aligned_1, aligned_2, aligned_3 = align_three_asr_results(asr_1, asr_2, asr_3)

    # 2. 调试模式：打印对齐过程
    if debug:
        print("-" * 50)
        print("[调试信息] 对齐后的序列：")
        print(f"ASR1 对齐: {''.join(aligned_1)}")
        print(f"ASR2 对齐: {''.join(aligned_2)}")
        print(f"ASR3 对齐: {''.join(aligned_3)}")
        print("-" * 50)
    
    # 3. 投票生成结果
    return rover_vote(aligned_1, aligned_2, aligned_3)

def main():
    rover_pipeline(str1,str2,str3)


if __name__ == "__main__":
    main()
