import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers.modeling_outputs import BaseModelOutput

# from utils.custom_modeling_t5 import Custom_T5ForConditionalGeneration
# 修改的模型
from transformers import T5Config, T5Tokenizer, T5ForConditionalGeneration
from transformers import BertModel, BertTokenizer, BertConfig

import tqdm
import time
import os

def bert_to_t5_config(bertconfig,t5config,cls_token_id,sep_token_id):
    """
    输入bert config和t5 config，根据bert config对t5config进行修改，后续通过t5 config来初始化Custom_T5ForConditionalGeneration
    241111新增：因为后续加了其他的bert模型，而且BertConfig中不包含special token的id(只有cls没有其他),需要从tokenizer获取，所以输入参数新增cls，sep的编号
    """
    # 这部分是把BertConfig的部分给T5Config
    # model
    t5config.num_decoder_layers = bertconfig.num_hidden_layers# 之前一直忽略，旧版本transformers的特性,害
    t5config.num_layers = bertconfig.num_hidden_layers # 同步层数
    t5config.vocab_size = bertconfig.vocab_size # 同步词表大小
    
    # t5config.eos_token_id = 103 # [SEP]当eos
    # t5config.decoder_start_token_id = 102 # [CLS]当sos
    # 因为后续加了其他的bert模型，所以需要这样修改
    # 11.23,去掉试试看！
    t5config.eos_token_id = sep_token_id
    # t5config.decoder_start_token_id = cls_token_id

    # Attention
    t5config.num_heads = bertconfig.num_attention_heads# 头数量
    t5config.d_model = bertconfig.hidden_size

    # FFN
    t5config.feed_forward_proj = "gelu" # bert用gelu
    t5config.d_ff = bertconfig.intermediate_size # ffn层hidden_size
    
    # LN
    t5config.dropout_rate = bertconfig.hidden_dropout_prob

def share_weight(bert_model, t5_model, num_layers, nosharelayers):
    """
    输入bert模型和t5模型，在函数里会把bert的参数赋值给t5，实现在后续的训练中共享参数
    nosharelayers: int, 开头和结尾有多少层不需要共享,0表示全部共享（这部分做了实验后效果不太好，所以这个参数暂时用不到）
    """
    # 首先共享lmhead和embedding层
    t5_model.lm_head.weight = bert_model.embeddings.word_embeddings.weight

    start_layer = 0 + nosharelayers
    end_layer = num_layers - nosharelayers

    for i in range(start_layer, end_layer): # 修改共享的机制
        # 这样是为了变化encoder的不同层
        # ==========bert
        # encoder.layer.0.attention.self.query.weight torch.Size([768, 768])
        # encoder.layer.0.attention.self.query.bias torch.Size([768])
        # encoder.layer.0.attention.self.key.weight torch.Size([768, 768])
        # encoder.layer.0.attention.self.key.bias torch.Size([768])
        # encoder.layer.0.attention.self.value.weight torch.Size([768, 768])
        # encoder.layer.0.attention.self.value.bias torch.Size([768])
        # encoder.layer.0.attention.output.dense.weight torch.Size([768, 768])
        # encoder.layer.0.attention.output.dense.bias torch.Size([768])
        # encoder.layer.0.attention.output.LayerNorm.weight torch.Size([768])
        # encoder.layer.0.attention.output.LayerNorm.bias torch.Size([768])
        # encoder.layer.0.intermediate.dense.weight torch.Size([3072, 768])
        # encoder.layer.0.intermediate.dense.bias torch.Size([3072])
        # encoder.layer.0.output.dense.weight torch.Size([768, 3072])
        # encoder.layer.0.output.dense.bias torch.Size([768])
        # encoder.layer.0.output.LayerNorm.weight torch.Size([768])
        # encoder.layer.0.output.LayerNorm.bias torch.Size([768])
        # ==========t5
        # decoder.block.0.layer.0.SelfAttention.q.weight torch.Size([768, 768])
        # decoder.block.0.layer.0.SelfAttention.q.bias torch.Size([768])
        # decoder.block.0.layer.0.SelfAttention.k.weight torch.Size([768, 768])
        # decoder.block.0.layer.0.SelfAttention.k.bias torch.Size([768])
        # decoder.block.0.layer.0.SelfAttention.v.weight torch.Size([768, 768])
        # decoder.block.0.layer.0.SelfAttention.v.bias torch.Size([768])
        # decoder.block.0.layer.0.SelfAttention.o.weight torch.Size([768, 768])
        # decoder.block.0.layer.0.SelfAttention.o.bias torch.Size([768])
        # decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight torch.Size([32, 12])
        # decoder.block.0.layer.0.layer_norm.LayerNorm.weight torch.Size([768])
        # decoder.block.0.layer.0.layer_norm.LayerNorm.bias torch.Size([768])
        # decoder.block.0.layer.1.EncDecAttention.q.weight torch.Size([768, 768])
        # decoder.block.0.layer.1.EncDecAttention.q.bias torch.Size([768])
        # decoder.block.0.layer.1.EncDecAttention.k.weight torch.Size([768, 768])
        # decoder.block.0.layer.1.EncDecAttention.k.bias torch.Size([768])
        # decoder.block.0.layer.1.EncDecAttention.v.weight torch.Size([768, 768])
        # decoder.block.0.layer.1.EncDecAttention.v.bias torch.Size([768])
        # decoder.block.0.layer.1.EncDecAttention.o.weight torch.Size([768, 768])
        # decoder.block.0.layer.1.EncDecAttention.o.bias torch.Size([768])
        # decoder.block.0.layer.1.layer_norm.LayerNorm.weight torch.Size([768])
        # decoder.block.0.layer.1.layer_norm.LayerNorm.bias torch.Size([768])
        # decoder.block.0.layer.2.DenseReluDense.wi.weight torch.Size([3072, 768])
        # decoder.block.0.layer.2.DenseReluDense.wo.weight torch.Size([768, 3072])
        # decoder.block.0.layer.2.layer_norm.LayerNorm.weight torch.Size([768])
        # decoder.block.0.layer.2.layer_norm.LayerNorm.bias torch.Size([768])

        # =========================这里share param
        # qkvo
        t5_model.decoder.block[i].layer[0].SelfAttention.q.weight = bert_model.encoder.layer[i].attention.self.query.weight
        t5_model.decoder.block[i].layer[0].SelfAttention.k.weight = bert_model.encoder.layer[i].attention.self.key.weight
        t5_model.decoder.block[i].layer[0].SelfAttention.v.weight = bert_model.encoder.layer[i].attention.self.value.weight
        t5_model.decoder.block[i].layer[0].SelfAttention.o.weight = bert_model.encoder.layer[i].attention.output.dense.weight
        # bias
        t5_model.decoder.block[i].layer[0].SelfAttention.q.bias = bert_model.encoder.layer[i].attention.self.query.bias
        t5_model.decoder.block[i].layer[0].SelfAttention.k.bias = bert_model.encoder.layer[i].attention.self.key.bias
        t5_model.decoder.block[i].layer[0].SelfAttention.v.bias = bert_model.encoder.layer[i].attention.self.value.bias
        t5_model.decoder.block[i].layer[0].SelfAttention.o.bias = bert_model.encoder.layer[i].attention.output.dense.bias
        
        # qkvo ln
        t5_model.decoder.block[i].layer[0].layer_norm.LayerNorm.weight = bert_model.encoder.layer[0].attention.output.LayerNorm.weight
        t5_model.decoder.block[i].layer[0].layer_norm.LayerNorm.bias = bert_model.encoder.layer[0].attention.output.LayerNorm.bias

        # ffn
        t5_model.decoder.block[0].layer[2].DenseReluDense.wi.weight = bert_model.encoder.layer[i].intermediate.dense.weight
        t5_model.decoder.block[0].layer[2].DenseReluDense.wo.weight = bert_model.encoder.layer[i].output.dense.weight
        
        # ffn ln
        t5_model.decoder.block[i].layer[2].layer_norm.LayerNorm.weight = bert_model.encoder.layer[0].output.LayerNorm.weight
        t5_model.decoder.block[i].layer[2].layer_norm.LayerNorm.bias = bert_model.encoder.layer[0].output.LayerNorm.bias

def share_weight_t5(t5_model,  num_layers, nosharelayers):
    """
    t5模型share encoder和decoder的部分参数
    和share_weight的区别在不用bias
    """
    # encoder.block.0.layer.0.SelfAttention.q.weight torch.Size([768, 768])
    # encoder.block.0.layer.0.SelfAttention.k.weight torch.Size([768, 768])
    # encoder.block.0.layer.0.SelfAttention.v.weight torch.Size([768, 768])
    # encoder.block.0.layer.0.SelfAttention.o.weight torch.Size([768, 768])
    # encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight torch.Size([32, 12])
    # encoder.block.0.layer.0.layer_norm.weight torch.Size([768])
    # encoder.block.0.layer.1.DenseReluDense.wi.weight torch.Size([3072, 768])
    # encoder.block.0.layer.1.DenseReluDense.wo.weight torch.Size([768, 3072])
    # encoder.block.0.layer.1.layer_norm.weight torch.Size([768])

    # lmhead和embedding层已经默认共享的

    start_layer = 0 + nosharelayers
    end_layer = num_layers - nosharelayers

    for i in range(start_layer, end_layer): # 修改共享的机制
        # qkvo
        t5_model.decoder.block[i].layer[0].SelfAttention.q.weight = t5_model.encoder.block[i].layer[0].SelfAttention.q.weight
        t5_model.decoder.block[i].layer[0].SelfAttention.k.weight = t5_model.encoder.block[i].layer[0].SelfAttention.k.weight
        t5_model.decoder.block[i].layer[0].SelfAttention.v.weight = t5_model.encoder.block[i].layer[0].SelfAttention.v.weight
        t5_model.decoder.block[i].layer[0].SelfAttention.o.weight = t5_model.encoder.block[i].layer[0].SelfAttention.o.weight
        # bia
        
        # qkvo ln
        t5_model.decoder.block[i].layer[0].layer_norm.weight = t5_model.encoder.block[i].layer[0].layer_norm.weight

        # ffn
        t5_model.decoder.block[0].layer[2].DenseReluDense.wi.weight = t5_model.encoder.block[i].layer[1].DenseReluDense.wi.weight
        t5_model.decoder.block[0].layer[2].DenseReluDense.wo.weight = t5_model.encoder.block[i].layer[1].DenseReluDense.wo.weight

def print_param_name():
    # 加载bert和t5模型  
    bert_model = BertModel.from_pretrained("/mnt/shared-storage-user/dnacoding/protein-text-dual-learn/dual_t5_workspace/hf_weights/scibert_scivocab_uncased")
    # t5_model = Custom_T5ForConditionalGeneration.from_pretrained("/mnt/shared-storage-user/dnacoding/protein-text-dual-learn/dual_t5_workspace/hf_weights/t5-base")

    # # 打印所有的weights！
    print("==========bert===========")
    for name, param in bert_model.named_parameters():
        print(name, param.size())
    
    print("==========t5===========")
    for name, param in t5_model.named_parameters():
        print(name, param.size())

def test_share():
    # 先载入两个config
    bertconfig = BertConfig.from_pretrained("/mnt/shared-storage-user/dnacoding/protein-text-dual-learn/dual_t5_workspace/hf_weights/scibert_scivocab_uncased")
    t5config = T5Config.from_pretrained("/mnt/shared-storage-user/dnacoding/protein-text-dual-learn/dual_t5_workspace/hf_weights/t5-base")
    bert_to_t5_config(bertconfig, t5config) # 统一一些设置

    # 载入模型
    bert_model = BertModel.from_pretrained("/mnt/shared-storage-user/dnacoding/protein-text-dual-learn/dual_t5_workspace/hf_weights/scibert_scivocab_uncased")
    # t5_model = Custom_T5ForConditionalGeneration(t5config)

    # share weight
    share_weight(bert_model, t5_model)

    print("success!")


def test_share_t5():
    t5config = T5Config.from_pretrained("/mnt/shared-storage-user/dnacoding/protein-text-dual-learn/dual_t5_workspace/hf_weights/t5-base")
    t5_model = T5ForConditionalGeneration(t5config)
    share_weight_t5(t5_model)

    print("success!")
    
    
if __name__ == '__main__':
    # print_param_name()
    # test_share()
    test_share_t5()