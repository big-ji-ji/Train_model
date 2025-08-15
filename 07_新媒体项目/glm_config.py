# -*- coding:utf-8 -*-
import torch


class ProjectConfig(object):
    def __init__(self):
        # 定义是否使用GPU
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        # 项目根路径
        self.root = r'F:\深圳AI\A01_大模型\大模型_学生端\02_代码\llm_project\07_新媒体项目'
        # 定义ChatGLM-6B模型的路径: 不要有中文路径
        self.pre_model = r'F:\chatglm-6b'
        # 定义训练数据的路径
        self.train_path = self.root + '/data/mixed_train_dataset.jsonl'
        # 定义验证集的路径
        self.dev_path = self.root + '/data/mixed_dev_dataset.jsonl'
        # 一个批次多少样本
        self.batch_size = 2  # todo 注意:设置小点,否则容易内存溢出
        # 训练几轮
        self.epochs = 2
        # 学习率
        self.learning_rate = 3e-5
        # 权重衰减系数
        self.weight_decay = 0
        # 学习率预热占总步数比例
        self.warmup_ratio = 0.06
        # context文本的输入长度限制
        self.max_source_seq_len = 100  # 根据数据自定义修改
        # target文本长度限制
        self.max_target_seq_len = 100  # 根据数据自定义修改
        # 每隔多少步打印日志
        self.logging_steps = 10
        # 每隔多少步保存
        self.save_freq = 200

        # todo 是否使用P-Tuing方法微调
        self.use_ptuning = False
        # 如果你使用了P-Tuing，要定义伪tokens的长度
        self.pre_seq_len = 200
        # 默认为False,即p-tuning V1,如果为True，即p-tuning-v2
        self.prefix_projection = False
        # todo 是否使用LoRA方法微调
        self.use_lora = True
        # 秩:8,16,32...
        self.lora_rank = 8
        self.lora_alpha = 32  # 缩放系数
        self.lora_dropout = 0.1

        # todo 保存模型的路径
        self.save_dir = self.root + '/checkpoints'


if __name__ == '__main__':
    pc = ProjectConfig()
    print(pc.pre_model)
