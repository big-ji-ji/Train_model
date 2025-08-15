# coding:utf-8

from torch.utils.data import DataLoader
from transformers import default_data_collator
from data_preprocess import *
from glm_config import *
from functools import partial

pc = ProjectConfig()  # 实例化项目配置文件


def get_data():
    # 加载数据集
    dataset = load_dataset('text', data_files={'train': pc.train_path,
                                               'dev': pc.dev_path})
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(pc.pre_model, trust_remote_code=True)
    # 数据处理
    new_func = partial(convert_example_chatglm,
                       tokenizer=tokenizer,
                       max_source_seq_len=pc.max_source_seq_len,
                       max_target_seq_len=pc.max_target_seq_len
                       )
    # map()对样本依次处理
    dataset = dataset.map(new_func, batched=True)
    train_dataset = dataset["train"]  # 902
    dev_dataset = dataset["dev"] # 122
    train_dataloader = DataLoader(train_dataset,
                                  shuffle=True,
                                  collate_fn=default_data_collator,
                                  batch_size=pc.batch_size)
    dev_dataloader = DataLoader(dev_dataset,
                                collate_fn=default_data_collator,
                                batch_size=pc.batch_size)
    # TODO 返回结果
    return train_dataloader, dev_dataloader


if __name__ == '__main__':
    # 获取数据加载器
    train_dataloader, dev_dataloader = get_data()
    print(len(train_dataloader))
    print(len(dev_dataloader))
    # 查看数据
    for i, value in enumerate(train_dataloader):
        print(i)
        print(value)
        print(value['input_ids'].shape)
        print(value['labels'].shape)
        break
