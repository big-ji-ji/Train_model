import json
# 返回的字符串包含有关异常的详细信息
import traceback
import numpy as np
# tqdm进度条
from tqdm import tqdm
from datasets import load_dataset

"""
pip install protobuf==3.20.0 transformers==4.27.1 icetk cpm_kernels  
pip install peft==0.11.1
"""
from transformers import AutoTokenizer
# todo 导入配置
from glm_config import *


def convert_example_chatglm(
        examples: dict,
        tokenizer,
        max_source_seq_len: int,
        max_target_seq_len: int,
):
    """"""
    """
    将样本数据转换为Prompt-tuning模型接收的输入数据。
    参数:
        examples (dict): 训练数据样本, e.g. -> 
            {
                "text": [
                            '{"context": "年基准利率4.35%。从实际看...", "target": "2017年银行贷款基准利率"}',
                            ...
                ]
            }
        max_source_seq_len (int): prompt最大长度
        max_target_seq_len (int): 答案最大长度
    返回值:
        dict (str: np.array) -> tokenized_output = {
                            'input_ids': [[1525, 10, ...], [758, 2345, ...]],
                            'labels': [[822, 10, ...], [125, 58...]]
                        }
    """
    # 提前创建输出结果
    tokenized_output = {
        'input_ids': [],
        'labels': []
    }
    # 设定最大句子长度
    max_seq_length = max_source_seq_len + max_target_seq_len + 1  # 此处自定义即可
    # 遍历样本数据
    for example in examples['text']:
        try:
            # TODO loads()作用是解析json字符串为字典
            example = json.loads(example)
            context = example["context"]
            target = example["target"]
            # print(f'context-->\n{context}') # Instruction: 你现在是一个...。Input:句子中...。Answer:
            # print(f'context2len-->{len(context)}') # 123
            # print(f'target-->\n{target}') # [{"predicate": "主演", "object_type": "人物", "subject_type": "影视作品", "object": "周星驰", "subject": "喜剧之王"}]
            # print("*"*80)

            # todo 对prompt输入进行编码
            prompts_ids = tokenizer.encode(
                text=context,
                add_special_tokens=False  # 默认不添加特殊字符
            )
            # print(f'prompts_ids--》{prompts_ids},\n{len(prompts_ids)}') # ..., 61
            # print('-------------------------------------------------------------')
            # todo 对target目标文本输入进行编码
            target_ids = tokenizer.encode(
                text=target,
                add_special_tokens=False
            )
            # print(f'target_ids--》{target_ids},\n{len(target_ids)}') # ... ,41
            # print('[37010, 12, 5, 76331, 83362]-->', tokenizer.convert_ids_to_tokens([37010, 12, 5, 76331, 83362]))
            # print("*" * 80)

            # todo 对prompt输入判断如果超过设置的最大长度截断
            if len(prompts_ids) >= max_source_seq_len:
                prompts_ids = prompts_ids[:max_source_seq_len - 1] # source 需要留一个 [gMASK] token 在结尾
            # todo 对target如果超过设置的最大长度截断
            if len(target_ids) >= max_target_seq_len - 1:
                target_ids = target_ids[:max_target_seq_len - 2] # # target 需要留一个 <sop> 在开头和一个 <eop> token 在结尾
            # print(f'new_prompts_ids--》{prompts_ids},\n{len(prompts_ids)}') # ...,29
            # print(f'new_target_ids--》{target_ids},\n{len(target_ids)}') # ...,18
            # print('*' * 80)

            # todo 将输入和target合并作为ChatGLM-6B模型的输入（结合glm架构图去理解）
            input_ids = tokenizer.build_inputs_with_special_tokens(prompts_ids, target_ids)  # 底层拼接source_ids + [gMASK] + <sop> + target_ids + <eop>
            # print(f'input_ids-->{input_ids},\n{len(input_ids)}') # ...,50

            # 计算需要填充的长度，用于将序列补齐到最大序列长度
            # 通过最大序列长度减去当前输入序列的长度来确定需要填充的token数量
            pad_len = max_seq_length - len(input_ids) # 50 - 50 = 0
            # todo 填充input_ids
            pad_input_ids = input_ids + [tokenizer.pad_token_id] * pad_len   # pad_token_id: 3

            # todo 查找bos_token_id的位置
            context_length = input_ids.index(tokenizer.bos_token_id)  # bos 在 target 的第一位 30
            # print(f'context_length-->{context_length}') # 30
            # todo  从 bos 开始到后面所有的 target 到 eos 都为 label
            labels = [-100] * context_length + input_ids[context_length:]  # 注意: input_ids和labels的长度一致且要错位
            # todo 填充labels
            pad_labels = labels + [-100] * pad_len
            # TODO 构建输出结果
            # print(f'input_ids--->{pad_input_ids}')
            # print(f'labels--->{pad_labels}')
            tokenized_output['input_ids'].append(pad_input_ids)
            tokenized_output['labels'].append(pad_labels)
        except:
            print(f'"{example}" -> {traceback.format_exc()}')
            continue

    # 将字典中的每个值转换为numpy数组格式
    for k, v in tokenized_output.items():
        tokenized_output[k] = np.array(v)
    # TODO 返回结果
    return tokenized_output


def get_max_length(
        tokenizer,
        dataset_file: str
):
    """
    测试数据集最大的输入/输出tokens是多少。
    Args:
        dataset_file (str): _description_
    """
    source_seq_len_list = []
    target_seq_len_list = []
    with open(dataset_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f.readlines()):
            line = json.loads(line)
            # print(f'line---->{line}')
            source_len = tokenizer.encode(line['context'])
            # print(f'source_len--》{source_len}')
            source_seq_len_list.append(len(source_len))

            target_len = tokenizer.encode(line['target'])
            # print(f'target_len-->{target_len}')
            target_seq_len_list.append(len(target_len))
    # print(len(source_seq_len_list)) # 902
    # print(len(target_seq_len_list)) # 902
    print(
        f"【Source Sequence】 Max: {max(source_seq_len_list)}, Min: {min(source_seq_len_list)},Avg: {int(sum(source_seq_len_list) / len(source_seq_len_list))}, Middle: {sorted(source_seq_len_list)[int(len(source_seq_len_list) / 2)]}.")
    print(
        f"【Target Sequence】 Max: {max(target_seq_len_list)}, Min: {min(target_seq_len_list)},Avg: {int(sum(target_seq_len_list) / len(target_seq_len_list))}, Middle: {sorted(target_seq_len_list)[int(len(target_seq_len_list) / 2)]}.")


if __name__ == '__main__':
    # 配置参数
    pc = ProjectConfig()
    # todo 创建数据集
    train_dataset = load_dataset('text', data_files={'train': pc.train_path})
    # print(train_dataset) # 902条数据
    # print(train_dataset['train']["text"])
    # print('*'*80)

    # todo 加载模型
    # trust_remote_code=True 的作用是允许从 Hugging Face 模型仓库加载和执行远程代码。
    tokenizer = AutoTokenizer.from_pretrained(pc.pre_model, trust_remote_code=True)

    # todo 获取最大长度
    get_max_length(tokenizer, pc.train_path)

    # # todo 数据处理
    # tokenized_output = convert_example_chatglm(examples=train_dataset['train'],
    #                                            tokenizer=tokenizer,
    #                                            max_source_seq_len=30, # 后续改为300
    #                                            max_target_seq_len=20) # 后续改为200
    # print(len(tokenized_output["input_ids"][2]))
    # print(len(tokenized_output["labels"][2]))


