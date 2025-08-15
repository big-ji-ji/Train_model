import os
import time
# peft第三方库：含有P-Tuning、LoRA等微调方法
import peft
# autocast是PyTorch中一种混合精度的技术，可在保持数值精度的情况下提高训练速度和减少显存占用。
# 该方法混合精度训练，如果在CPU环境中不起任何作用
from torch.cuda.amp import autocast as autocast
from tqdm import tqdm
from transformers import AutoTokenizer, AutoConfig, AutoModel, get_scheduler
from utils.common_utils import *
from glm_config import *
from torch.optim import AdamW
from data_handle.data_loader import get_data

pc = ProjectConfig()

def evaluate_model(model, dev_dataloader):
    """
    在测试集上评估当前模型的训练效果。
    参数:
        model: 当前模型
        data_loader: 测试集的dataloader
    """
    # todo 模型评估模式
    model.eval()
    loss_list = []
    # todo 禁用梯度:好处是节省内存,提高推理速度和减少显存占用
    with torch.no_grad():
        for batch in dev_dataloader:
            if pc.use_lora:
                with autocast():
                    loss = model(
                        input_ids=batch['input_ids'].to(dtype=torch.long, device=pc.device),
                        labels=batch['labels'].to(dtype=torch.long, device=pc.device)
                    ).loss
            else:
                loss = model(
                    input_ids=batch['input_ids'].to(dtype=torch.long, device=pc.device),
                    labels=batch['labels'].to(dtype=torch.long, device=pc.device)
                ).loss
            # 添加损失到列表中
            loss_list.append(float(loss.cpu().detach()))
    # todo 再切换回去模型训练模式
    model.train()
    return sum(loss_list) / len(loss_list)


def model2train():
    # 自动加载配置
    config = AutoConfig.from_pretrained(pc.pre_model, trust_remote_code=True)
    # print(f'config-->{config}')

    # 如果使用ptuning微调手段,默认False
    if pc.use_ptuning:
        config.pre_seq_len = pc.pre_seq_len
        # 可以指定是P-tuning-V1(默认)或者V2
        config.prefix_projection = pc.prefix_projection

    # 加载预训练模型ChatGLM-6B
    model = AutoModel.from_pretrained(pc.pre_model,
                                      config=config,
                                      trust_remote_code=True)
    if pc.use_ptuning: # 默认False
        # 精度保证：prefix encoder 作为可训练的前缀参数，需要更高的数值精度来保证训练效果
        model.transformer.prefix_encoder.float() # 将前缀编码层转换为float32
    # print(f'model-->{model}')
    # 了解下模型参数
    # for name, prameters in model.named_parameters():
    #     print(f'prameters类型--》{prameters.dtype}') # float16/32
    #     print("*"*80)
    # TODO model.half()将模型数据类型从默认的float32精度转换为更低的float16精度，减少内存
    model = model.half()
    # ChatGLM-6B 是一个大模型，直接训练需要大量显存，通过梯度检查点技术可以显著降低显存需求
    # TODO 启用梯度检查点技术：这是一种内存优化技术，用于减少训练过程中的显存占用
    model.gradient_checkpointing_enable()
    # TODO 启用输入梯度计算：确保模型输入层的梯度能够被正确计算和传播
    model.enable_input_require_grads()
    # TODO 禁用缓存，减少内存
    model.config.use_cache = False


    # TODO 如果使用lora方法微调,默认使用lora方法
    if pc.use_lora:
        # TODO 调用工具类: 将模型的输出数据类型转换为float32(确保)
        model.lm_head = CastOutputToFloat(model.lm_head)
        peft_config = peft.LoraConfig(
            task_type=peft.TaskType.CAUSAL_LM, # 传统的语言模型
            inference_mode=False, # 推理时为True，比如决定是否使用dropout
            r=pc.lora_rank, # 低秩矩阵维度
            lora_alpha=pc.lora_alpha, # 缩放系数
            lora_dropout=pc.lora_dropout,
        )
        # print(f'peft_config--》{peft_config}')
        # 获取参数高效微调后的模型
        model = peft.get_peft_model(model, peft_config)

    # 把上述优化后的模型添加指定设备中
    model = model.to(pc.device)
    # TODO 打印模型参数: 61.77亿个参数,只有0.0594%的参数参与训练，这是LoRA等参数高效微调方法的典型特征
    model.print_trainable_parameters()

    # 准备优化器
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": pc.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    #
    optimizer = AdamW(optimizer_grouped_parameters, lr=pc.learning_rate)
    # 注意:如果你在训练的时候，出现loss为None，这个时候，换一下AdamW的来源
    # optimizer = AdamW(optimizer_grouped_parameters, lr=pc.learning_rate)

    # TODO 准备数据
    train_dataloader, dev_dataloader = get_data()

    # TODO 学习率预热
    # 根据训练轮数计算最大训练步数，以便于scheduler动态调整lr
    num_update_steps_per_epoch = len(train_dataloader)
    # 指定总的训练步数，它会被学习率调度器用来确定学习率的变化规律，确保学习率在整个训练过程中得以合理地调节
    max_train_steps = pc.epochs * num_update_steps_per_epoch
    # todo 预热阶段的训练步数
    warm_steps = int(pc.warmup_ratio * max_train_steps)
    # 创建学习率调度器
    lr_scheduler = get_scheduler(
        name='linear',
        optimizer=optimizer,
        num_warmup_steps=warm_steps,
        num_training_steps=max_train_steps,
    )
    # TODO 开始训练
    # 定义训练的一些参数变量
    loss_list = []
    tic_train = time.time()
    global_step, best_eval_loss = 0, float('inf')
    print("开始训练")
    # todo 外层循环，用于迭代训练轮数
    for epoch in range(1, pc.epochs + 1):
        # todo 内层循环，用于迭代训练数据
        for batch in tqdm(train_dataloader):
            # TODO 如果使用了lora方法微调,可以使用autocast()技术
            if pc.use_lora:
                # TODO torch.cuda.amp.autocast是PyTorch中一种混合精度(FP16和FP32)的技术（仅在GPU上训练时可使用）
                with autocast():
                    # 模型前向传播,直接获取损失
                    loss = model.forward(
                        input_ids=batch['input_ids'].to(dtype=torch.long, device=pc.device),
                        labels=batch['labels'].to(dtype=torch.long, device=pc.device)
                    ).loss
            else:
                loss = model(
                    input_ids=batch['input_ids'].to(dtype=torch.long, device=pc.device),
                    labels=batch['labels'].to(dtype=torch.long, device=pc.device)
                ).loss
            # 存储批损失到列表中
            loss_list.append(float(loss.cpu().detach()))
            # 累加全局步数
            global_step += 1

            # 梯度清零
            optimizer.zero_grad()
            # 反向传播
            loss.backward()
            # 参数更新
            optimizer.step() # 更新权重参数
            lr_scheduler.step() # 更新lr超参数

            # TODO 打印训练日志
            if global_step % pc.logging_steps == 0:
                # 记录时间
                time_diff = time.time() - tic_train
                # 计算平均损失
                loss_avg = sum(loss_list) / len(loss_list)
                # 开始格式化打印
                print("global step %d ( %02.2f%% ) , epoch: %d, loss: %.5f, speed: %.2f step/s, ETA: %s"
                      % (
                          global_step,
                          global_step / max_train_steps * 100,
                          epoch,
                          loss_avg,
                          pc.logging_steps / time_diff,
                          second2time(int(max_train_steps - global_step) / (pc.logging_steps / time_diff))
                      ))
                # 新的开始时间
                tic_train = time.time()
            # TODO 验证模型并保存
            if global_step % pc.save_freq == 0:
                # todo 调用模型验证方法
                eval_loss = evaluate_model(model, dev_dataloader)

                print("Evaluation Loss: %.5f" % (eval_loss))
                # 判断
                if eval_loss < best_eval_loss:
                    print(
                        f"Min eval loss has been updated: {best_eval_loss:.5f} --> {eval_loss:.5f}"
                    )
                    best_eval_loss = eval_loss
                    cur_save_dir = os.path.join(pc.save_dir, "model_best")
                    # todo 保存模型和tokenizer
                    save_model(model, cur_save_dir)
                    tokenizer = AutoTokenizer.from_pretrained(pc.pre_model, trust_remote_code=True)
                    tokenizer.save_pretrained(cur_save_dir)
                    print(f'Best model has saved at {cur_save_dir}.')
                tic_train = time.time()


if __name__ == '__main__':
    # 开始训练模型
    model2train()