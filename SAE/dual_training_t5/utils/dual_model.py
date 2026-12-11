import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers.modeling_outputs import BaseModelOutput

from transformers import T5Model, T5ForConditionalGeneration
from transformers import T5Config
from transformers import T5Tokenizer
from transformers import BertConfig, BertModel, BertTokenizer

# from utils.custom_modeling_t5 import Custom_T5ForConditionalGeneration
from utils.share_weight import bert_to_t5_config,share_weight,share_weight_t5

import tqdm
import time
import os

class DUALMODEL(nn.Module):
    """
        为了之后更灵活一点，inference的代码也分成Encode和Decode来做
        比如之后要做protein2text，则依次调用encode_p和decode_t
    """
    def __init__(self, args):
        super().__init__()

        # args
        self.args = args

        # 尽管是在dataloader中做tokenize，但是为了后面的inference方便一点，还是在模型中也进行定义
        # tokenizer
        # Protein tokenizer : prot t5
        if args.p_bert_hf_path != None:# 这种情况用protbert的tokenizer
            self.protein_tokenizer = BertTokenizer.from_pretrained(args.p_bert_hf_path) # vocabsize(prot_bert)是30
        elif args.p_hf_path != None: # 还是直接从路径读取比较方便，hf老是443
            self.protein_tokenizer = T5Tokenizer.from_pretrained(args.p_hf_path, do_lower_case=False)
        elif args.p_model_type == "train_from_scratch": # 如果是train_from_scratch的话就用prot-t5的tokenizer
            # self.protein_tokenizer = T5Tokenizer.from_pretrained("/mnt/shared-storage-user/dnacoding/protein-text-dual-learn/dual_t5_workspace/hf_weights/prot_t5_xl_uniref50", do_lower_case=False)
            self.protein_tokenizer = T5Tokenizer.from_pretrained("/mnt/shared-storage-user/dnacoding/protein-text-dual-learn/dual_t5_workspace/hf_weights/prot_t5_xl_uniref50", do_lower_case=False)
        else: 
            self.protein_tokenizer = T5Tokenizer.from_pretrained(args.p_model_type, do_lower_case=False) 
            # 这种直接用模型名称自动去下载到.cache/huggingface的方法很慢，之后还是尽量用第一种方法从指定路径导入，提前用huggingface_cli下载好

        # Text tokenizer : T5 base
        # 增加条件判断，是否使用pubmedbert作为text_tokenizer
        if args.t_bert_hf_path != None:
            self.text_tokenizer = BertTokenizer.from_pretrained(args.t_bert_hf_path)
            # 导入 pubmedbert/scibert 的tokenizer
        elif args.t_hf_path != None:
            self.text_tokenizer = T5Tokenizer.from_pretrained(args.t_hf_path)
        elif args.t_model_type == "train_from_scratch":
            # self.text_tokenizer = T5Tokenizer.from_pretrained('google-t5/t5-base')
            # 默认使用T5base的tokenizer
            self.text_tokenizer = T5Tokenizer.from_pretrained('/mnt/shared-storage-user/dnacoding/protein-text-dual-learn/dual_t5_workspace/hf_weights/t5-base')
        else:
            self.text_tokenizer = T5Tokenizer.from_pretrained(args.t_model_type)

        # configs= T5Config.from_pretrained("t5-base")
        configs = T5Config.from_json_file("t5config.json") # t5-base configs
        configs.vocab_size = self.text_tokenizer.vocab_size# 修改config的vocab_size
        # text vocab size
        print(f"text vocab:{self.text_tokenizer.vocab_size}")

        # 使用T5 base同款config从头开始训练
        if args.t_bert_hf_path != None:
            self.t_bert_encoder = BertModel.from_pretrained(args.t_bert_hf_path) # 从本地导入

            if args.text_share_param == True:
                # 按照bert的config创建一个T5
                bert_config = BertConfig.from_pretrained(args.t_bert_hf_path)
                t5_config = T5Config.from_json_file("t5config.json")
                # 迁移参数
                bert_to_t5_config(bertconfig = bert_config, 
                                  t5config = t5_config,
                                  cls_token_id = self.text_tokenizer.cls_token_id,
                                  sep_token_id = self.text_tokenizer.sep_token_id
                                  )
                # 创建t5
                # self.t_t5_model = Custom_T5ForConditionalGeneration(t5_config)
                # 共享参数
                share_weight(bert_model = self.t_bert_encoder,
                             t5_model = self.t_t5_model,
                             num_layers = t5_config.num_layers,
                             nosharelayers = args.text_noshare_layer)
                # 释放t5的encoder显存
                del self.t_t5_model.encoder

            else: # 先前的代码，不做参数共享
                # 11.23:全都不要了试试
                # 这里默认的"eos_token_id": 1，需要修改为SciBERT的[SEP]，编号103
                # configs.eos_token_id = 103 # [SEP]
                configs.eos_token_id = self.text_tokenizer.sep_token_id # 11.24 仅保留对eos的修改，sos就保持原本不变（T5自动添加pad token作为sos）
                # d_model也需要和bert的hidden_size统一
                # configs.d_model = self.t_bert_encoder.hidden_size # 虽然应该都是768，但考虑到方便后续更换别的bert
                # BertModel没有hidden_size，这个是BertConfig的属性

                # 后续还发现一个bug，start token ids
                # configs.decoder_start_token_id = 102 # [CLS]
                # configs.decoder_start_token_id = self.text_tokenizer.cls_token_id # 1111修改，适配不同bert！

                bert_config = BertConfig.from_pretrained(args.t_bert_hf_path)
                configs.d_model = bert_config.hidden_size# 11.22新增，因为加了protbert，不share的情况，dmodel应该是1024

                # 这样就载入一个BERT加上一个train from scratch的T5模型
                self.t_t5_model = T5ForConditionalGeneration(configs)
                del self.t_t5_model.encoder# 释放用不到的t5_model.encoder占用的显存

                # 实现bert embedding和t5 lmhead share weight
                if self.args.share_lm_head:
                    self.t_t5_model.lm_head.weight = self.t_bert_encoder.embeddings.word_embeddings.weight

        elif args.t_model_type == "train_from_scratch":
            if self.args.t_t5config_path != None: # 1128新增，尝试更大的T5模型
                configs = T5Config.from_json_file(self.args.t_t5config_path)
            self.t_t5_model = T5ForConditionalGeneration(configs) # 这样的话EOS还是在1
            # 这种情况下用的是t5base的tokenizer，所以也不需要做多余修改
            # 共享参数的情况
            if args.text_share_param:
                share_weight_t5(t5_model = self.t_t5_model,
                                num_layers = configs.num_layers,
                                nosharelayers = args.text_noshare_layer)

        # elif args.t_model_type == "Rostlab/prot_t5_base_mt_uniref50":
        #     # 调用ProtT5报错说是TF的checkpoint
        #     # If you tried to load a PyTorch model from a TF 2.0 checkpoint, please set from_tf=True.
        #     self.t_t5_model = T5ForConditionalGeneration.from_pretrained("Rostlab/prot_t5_base_mt_uniref50", from_tf=True)
        #     self.t_t5_encoder = self.t_t5_model.get_encoder()

        else: 
            # https://huggingface.co/docs/transformers/v4.44.2/en/main_classes/model#transformers.PreTrainedModel.from_pretrained
            # cache_dir (Union[str, os.PathLike], optional) — Path to a directory in which a downloaded pretrained model configuration should be cached if the standard cache should not be used.
            if args.t_hf_path != None:
                # 如果t_cache_dir不为None，则从指定cache dir导入
                self.t_t5_model = T5ForConditionalGeneration.from_pretrained(args.t_hf_path)
            else:
                self.t_t5_model = T5ForConditionalGeneration.from_pretrained(args.t_model_type)
        

        if args.t_bert_hf_path == None: # 如果不用bert的话，encoder就用t5 encoder
            self.t_t5_encoder = self.t_t5_model.get_encoder() # get_encoder在transformers t5源码有，实现是直接return self.encoder


        configs = T5Config.from_json_file("t5config.json") # t5-base configs
        configs.vocab_size = self.text_tokenizer.vocab_size# 修改config的vocab_size
        # text vocab size
        print(f"protein vocab:{self.protein_tokenizer.vocab_size}")
        # protein
        # 这里一开始没注意，写if判断的时候，这个用bert的情况需要优先去判断！
        if args.p_bert_hf_path != None: # 新增蛋白质模态使用prot bert的情况
            # TODO：tokenizer也需要做统一
            self.p_bert_encoder = BertModel.from_pretrained(args.p_bert_hf_path) # 从本地导入

            if args.protein_share_param == True:
                # 按照bert的config创建一个T5
                bert_config = BertConfig.from_pretrained(args.p_bert_hf_path)
                t5_config = T5Config.from_json_file("t5config.json")

                # 迁移参数
                bert_to_t5_config(bertconfig = bert_config, 
                                  t5config = t5_config,
                                  cls_token_id = self.protein_tokenizer.cls_token_id,
                                  sep_token_id = self.protein_tokenizer.sep_token_id)
                # 创建t5
                # self.p_t5_model = Custom_T5ForConditionalGeneration(t5_config)
                # 共享参数
                # print(f"check t5 config layer! = {t5_config.num_layers}")# for debug
                # 如果是protbert的话是30layer没问题，会不会是encoder decoder层数不一样？
                
                # 检查一下层数权重,感谢这个bug，让我发现前面的问题。。。------25.1.10
                # print(t5_config)
                # print(self.p_t5_model)
                # print(self.p_bert_encoder)
                
                
                share_weight(bert_model = self.p_bert_encoder,
                             t5_model = self.p_t5_model,
                             num_layers = t5_config.num_layers,
                             nosharelayers = args.protein_noshare_layer)
                # 释放t5的encoder显存
                del self.p_t5_model.encoder
            
            # 用protbert但是不share参数的情况
            else: # 先前的代码，不做参数共享
                # 这里值的注意的是protbert的special token和普通的bert不一样，因为词表的大小只有30
                # configs.eos_token_id = 103 # [SEP]
                # configs.decoder_start_token_id = 102 # [CLS]

                # for debug
                print(f"default start token ids:{configs.decoder_start_token_id}")
                
                # 11.23:全都不要了试试
                configs.eos_token_id = self.protein_tokenizer.sep_token_id # 11.24 仅保留对eos的修改，sos就保持原本不变（T5自动添加pad token作为sos）
                # configs.decoder_start_token_id = self.protein_tokenizer.cls_token_id

                bert_config = BertConfig.from_pretrained(args.p_bert_hf_path)
                configs.d_model = bert_config.hidden_size# 11.22新增，因为加了protbert，不share的情况，dmodel应该是1024
                
                # 这样就载入一个BERT加上一个train from scratch的T5模型
                self.p_t5_model = T5ForConditionalGeneration(configs)
                del self.p_t5_model.encoder# 释放用不到的t5_model.encoder占用的显存

                # for debug
                # print(f"lmhead_shape = {self.p_t5_model.lm_head.weight.shape} ; embedding_shape = {self.p_bert_encoder.embeddings.word_embeddings.weight.shape}")

                # 实现bert embedding和t5 lmhead share weight
                if self.args.share_lm_head:
                    self.p_t5_model.lm_head.weight = self.p_bert_encoder.embeddings.word_embeddings.weight
                # 在用protbert的时候，这里会出问题：
                # 因为protbert是1024的embed_dim,这个t5是

        elif args.p_model_type == "train_from_scratch":
            # 需要重新载入一次config，不然会和前面的冲突啊，毕竟这里protein用的是prott5-xl的tokenizer!
            configs_p = T5Config.from_json_file("t5config.json") # t5-base configs

            if self.args.p_t5config_path != None: # 1128新增，尝试更大的T5模型
                configs_p = T5Config.from_json_file(self.args.p_t5config_path)


            # 应该不需要修改eos和sos，看了一下prott5和t5base这两个是相同的
            configs_p.vocab_size = self.protein_tokenizer.vocab_size # 也需要修改vocab size！！
            # 250815 这里由于transformers版本变动，我需要手动修改vocabsize为128，不然就是28大小了
            print("[Note]force set protein vocab size to 128(due to the version change of transformers)")
            configs_p.vocab_size = 128 # 直接写死128，prott5的vocab size
        
            self.p_t5_model = T5ForConditionalGeneration(configs_p)

            # 这里新增share_param的情况
            if args.protein_share_param:

                share_weight_t5(t5_model = self.p_t5_model,
                                num_layers = configs_p.num_layers,
                                nosharelayers = args.protein_noshare_layer)
                # 这里的修改还是比较方便的，只是共享参数，后面的inference代码也不需要做修改。

        else:
            if args.p_hf_path != None:
                self.p_t5_model = T5ForConditionalGeneration.from_pretrained(args.p_hf_path)
            else:
                self.p_t5_model = T5ForConditionalGeneration.from_pretrained(args.p_model_type)
        
        if args.p_bert_hf_path == None:
            self.p_t5_encoder = self.p_t5_model.get_encoder()

        # 加了一对projection layer, 让不同hidden_dim的T5可以这样互相交换着使用Encoder Decoder
        self.t_model_dim = self.t_t5_model.model_dim
        self.p_model_dim = self.p_t5_model.model_dim
        # print model_dim
        print(f"text model_dim:{self.t_model_dim}")
        print(f"protein model_dim:{self.p_model_dim}")

        # 12.2 --share_fc,控制线性层是否互为转置
        if self.args.share_fc:
            self.fc_p2t = nn.Linear(self.p_model_dim, self.t_model_dim, bias=False)
            self.fc_t2p = nn.Linear(self.t_model_dim, self.p_model_dim, bias=False)
            # 共享的情况要debias
            self.fc_t2p.weight = nn.Parameter(self.fc_p2t.weight.T.contiguous()) # 不contiguous会报错
            
        else:
            self.fc_p2t = nn.Linear(self.p_model_dim, self.t_model_dim)
            self.fc_t2p = nn.Linear(self.t_model_dim, self.p_model_dim)


    def forward(self, batch_input):
        '''
        function:
            功能
                相当于在两个预训练的T5模型基础上，交换了他们的encoder和decoder。
                进行dual training，返回两个分开的损失，后续一些联合的损失需要在外面计算

            备注
                支持对text和seq用不同hidden_dim的模型
                原本打算在forward里面现场做tokenize，但是动态生成出来的seq_ids会放在cpu上，
                并且为了节省时间，把这一部分代码移动到了dataloader中先处理成ids
        input: 
            batch_input = {
                "protein_sequence": protein_sequence,
                "text_sequence": text_sequence,
                "protein_ids": protein_ids,
                "text_ids": text_ids,
                "protein_mask": self.protein_mask,
                "text_mask": text_mask
            }
        output: 
            text2seq loss, seq2text loss

        '''

        # for debug
        # print(f"check_protein_batch_input:{batch_input['protein_ids']}")


        # ================TEXT : text2seq
        # encoder forward
        # text_ids => last hidden state

        if self.args.t_bert_hf_path != None: # 文本用BERT Encoder
            outputs = self.t_bert_encoder(batch_input['text_ids'],
                                          attention_mask=batch_input['text_mask'])
            last_hidden_state = outputs.last_hidden_state # output应该是BaseModelOutput类，获取他的last hidden state

        else:
            outputs = self.t_t5_encoder(input_ids=batch_input['text_ids'], 
                                        attention_mask=batch_input['text_mask'])
            last_hidden_state = outputs.last_hidden_state # 512 768

        # mean pooling
        # 按照proteinDT的方法，取一个1d feature做conditional generation。
        # last hidden state => 1d feature
        # 这里注意要用mask，做平均的时候要忽略pad token
        if self.args.use_mean_pooling or self.args.text_pooling:
            if self.args.t_bert_hf_path != None:# 这里特殊情况，用BERT的CLS Pooling
                text_feature = last_hidden_state[:, 0, :] # bs,768 获取cls token
                text_feature = text_feature.unsqueeze(1) # bs,768 => bs,1,768

            else:
                attention_mask = batch_input['text_mask']
                masked_last_hidden_state = last_hidden_state * attention_mask.unsqueeze(-1)
                text_feature = masked_last_hidden_state.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True) # bs,seq_len,768 => bs,768
                text_feature = text_feature.unsqueeze(1) # bs,768 => bs,1,768

            # linear用来适配不同hidden_size的T5模型
            # 后续可以替换成mutan之类的东西
            seq_condition = self.fc_t2p(text_feature) # bs,1,768 => bs,1,768


        # 第二种选择，直接把text_encoder的输出给protein_decoder
        else:
            text_feature = last_hidden_state # bs,seq_len,768
            seq_condition = self.fc_t2p(text_feature) # bs,seq_len,768
            # 相当于对每个token embedding都做了一次linear变换，得到新的embedding

        # print(f"check seq_condition.shape:{seq_condition.shape}") # prot t5 xl：torch.Size([4, 512, 1024])

        # decoder forward
        # 1dfeature => seq
        # 处理一下pad tokens
        protein_labels = batch_input['protein_ids'].masked_fill(batch_input['protein_mask']==0, -100)
        
        # print(protein_labels) # 看看是不是label这里超过了index?好像还真是
        # tensor([[ 283,  584,  391,  ..., -100, -100, -100],
        # [ 283,  350,  445,  ..., -100, -100, -100]], device='cuda:0')

        model_outputs = self.p_t5_model(encoder_outputs=(seq_condition, ), labels=protein_labels)
        # 这里要看一下官方文档的T5ForConditionalGeneration的forward函数
        # https://huggingface.co/docs/transformers/v4.44.2/en/model_doc/t5#transformers.T5Model
        # labels (torch.LongTensor of shape (batch_size,), optional) — Labels for computing the sequence classification/regression loss. 
        # Indices should be in [-100, 0, ..., config.vocab_size - 1]. 
        # All labels set to -100 are ignored (masked), the loss is only computed for labels in [0, ..., config.vocab_size]
        # 也就是说labels里面的pad token要用value=-100来表示mask掉。
        loss_p = model_outputs.loss


        # ================PROTEIN : seq2text
        # encoder forward
        # text_ids => last hidden state
        if self.args.p_bert_hf_path != None: # 文本用BERT Encoder
            outputs = self.p_bert_encoder(batch_input['protein_ids'],
                                          attention_mask=batch_input['protein_mask'])
            last_hidden_state = outputs.last_hidden_state # output应该是BaseModelOutput类，获取他的last hidden state

        else:    
            outputs = self.p_t5_encoder(input_ids=batch_input['protein_ids'], attention_mask=batch_input['protein_mask'])
            last_hidden_state = outputs.last_hidden_state

        # mean pooling
        # last hidden state => 1d feature
        # 这里注意要用mask，做平均的时候要忽略pad token
        if self.args.use_mean_pooling or self.args.protein_pooling:
            if self.args.p_bert_hf_path != None:
                seq_feature = last_hidden_state[:, 0, :] # bs,768 获取cls token
                seq_feature = seq_feature.unsqueeze(1) # bs,768 => bs,1,768
            
            else:
                attention_mask = batch_input['protein_mask']
                masked_last_hidden_state = last_hidden_state * attention_mask.unsqueeze(-1)
                seq_feature = masked_last_hidden_state.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)
                seq_feature = seq_feature.unsqueeze(1) # bs,768 => bs,1,768
                # fc
            
            text_condition = self.fc_p2t(seq_feature)

        else:
            seq_feature = last_hidden_state
            text_condition = self.fc_p2t(seq_feature)

        # decoder forward
        # 1dfeature => text
        # 处理一下pad tokens
        text_labels = batch_input['text_ids'].masked_fill(batch_input['text_mask']==0, -100) # 11.24 pad token和-100还是有本质区别，
        
        model_outputs = self.t_t5_model(encoder_outputs=(text_condition, ), labels=text_labels)
        # labels中的eos可能需要手动添加？
        loss_t = model_outputs.loss

        return loss_p, loss_t

    def load_from_pretrain(self, path): # 从单个文件中导入
        state_dict = torch.load(path, weights_only=True)
        # state_dict = torch.load(path, map_location='cpu')

        # debug
        # print("state_dict:")
        # for key in state_dict.keys():
        #     print(key)
        # 这里打印发现都多一个module.前缀，导致之后读入statedict的时候和key不匹配
        # GPT如果你在打印的键中发现多了 module. 前缀，通常是因为你在使用 torch.nn.DataParallel 或 torch.nn.parallel.DistributedDataParallel 时保存的模型。这种情况下，模型的参数会被包装在 module 中。

        # 去掉这部分前缀呢
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace('module.', '')  # 去掉前缀
            new_state_dict[new_key] = value

        self.load_state_dict(new_state_dict)
        print(f"load pretrained model from {path}")

    def inference_t2p(self, batch_input, use_greedy = False, num_return_sequences = 1):
        # 先encode
        # 也针对bert encoder的情况做了修改
        # 增加了新的参数num_returned_sequences,这样湿实验的时候可以多sample几条多做筛选优中选优（
        if self.args.t_bert_hf_path != None:
            outputs = self.t_bert_encoder(batch_input['text_ids'],
                                          attention_mask=batch_input['text_mask'])
            last_hidden_state = outputs.last_hidden_state

        else:
            outputs = self.t_t5_encoder(input_ids=batch_input['text_ids'], 
                                        attention_mask=batch_input['text_mask'])
            last_hidden_state = outputs.last_hidden_state

        if self.args.use_mean_pooling or self.args.text_pooling:
            if self.args.t_bert_hf_path != None:# 这里特殊情况，用BERT的CLS Pooling
                text_feature = last_hidden_state[:, 0, :] # bs,768 获取cls token
                text_feature = text_feature.unsqueeze(1) # bs,768 => bs,1,768
            else:
                attention_mask = batch_input['text_mask']
                masked_last_hidden_state = last_hidden_state * attention_mask.unsqueeze(-1)
                text_feature = masked_last_hidden_state.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True) # bs,seq_len,768 => bs,768
                text_feature = text_feature.unsqueeze(1) # bs,768 => bs,1,768

            seq_condition = self.fc_t2p(text_feature) # bs,1,768 => bs,1,768

        else:
            text_feature = last_hidden_state # bs,seq_len,768
            seq_condition = self.fc_t2p(text_feature) # bs,seq_len,768

        # 这里要把condition转换成BaseModelOutput，因为在generate里面会调用encoder_output.last_hidden_state
        seq_condition = BaseModelOutput(last_hidden_state = seq_condition)
        if use_greedy == False:
            # 7.22:更换新版transfomrers和peft，这时候需要对num_beams和num_return_sequences取max
            # 因为新版transformer要求generate的num_beams大于等于num_return_sequences
            num_beams = max(self.args.num_beams, num_return_sequences)
            output_ids = self.p_t5_model.generate(
                encoder_outputs=seq_condition, 
                max_length=512, # 这里控制生成长度,尝试生成1024
                temperature=self.args.temperature,
                top_k=self.args.top_k,
                top_p=self.args.top_p,
                repetition_penalty=1.0,
                num_beams=num_beams,
                do_sample=True,
                num_return_sequences=num_return_sequences,
            )
            # transformers : generate
            # https://huggingface.co/docs/transformers/v4.25.1/en/main_classes/text_generation#transformers.GenerationMixin
        else: # 在eval的情况下用greedy去生成
            # hf doc : greedy decoding by calling greedy_search() if num_beams=1 and do_sample=False.
            output_ids = self.p_t5_model.generate( # 这里我默认做
                encoder_outputs=seq_condition, 
                max_length=512,
                repetition_penalty=1.0,
                num_beams=1,
                do_sample=False,
                num_return_sequences=1,
            )

        # 11.18修改
        # debug
        # print(output_ids)
        # print(output_ids[0])
        # output_protein = self.protein_tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        # 注意如果这里的num_return_sequences是不等于1的话，output_ids的shape是[batch_size, num_return_sequences,seq_len]
        output_protein = self.protein_tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        return output_protein, output_ids
    
    def inference_p2t(self, batch_input, use_greedy = False):

        if self.args.p_bert_hf_path != None:
            outputs = self.p_bert_encoder(batch_input['protein_ids'],
                                          attention_mask=batch_input['protein_mask'])
            last_hidden_state = outputs.last_hidden_state
        else:
            outputs = self.p_t5_encoder(input_ids=batch_input['protein_ids'], attention_mask=batch_input['protein_mask'])
            last_hidden_state = outputs.last_hidden_state

        if self.args.use_mean_pooling or self.args.protein_pooling:
            if self.args.p_bert_hf_path != None:
                seq_feature = last_hidden_state[:, 0, :] # bs,768 获取cls token
                seq_feature = seq_feature.unsqueeze(1) # bs,768 => bs,1,768
            
            else:
                attention_mask = batch_input['protein_mask']
                masked_last_hidden_state = last_hidden_state * attention_mask.unsqueeze(-1)
                seq_feature = masked_last_hidden_state.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)
                seq_feature = seq_feature.unsqueeze(1) # bs,768 => bs,1,768
            
            # fc
            text_condition = self.fc_p2t(seq_feature)

        else:
            seq_feature = last_hidden_state
            text_condition = self.fc_p2t(seq_feature)

        # 这里要把condition转换成BaseModelOutput，因为在generate里面会调用encoder_output.last_hidden_state
        text_condition = BaseModelOutput(last_hidden_state = text_condition)
        
        # for debug:
        # print(f"text_condition_shape : {last_hidden_state.shape}")

        if use_greedy == False:
            output_ids = self.t_t5_model.generate(
                encoder_outputs=text_condition, 
                max_length=512,
                temperature=self.args.temperature,
                top_k=self.args.top_k,
                top_p=self.args.top_p,
                repetition_penalty=1.0,
                num_beams=self.args.num_beams,
                do_sample=True,
                num_return_sequences=1,
            )
        else:
            output_ids = self.t_t5_model.generate(
                encoder_outputs=text_condition, 
                max_length=512,
                repetition_penalty=1.0,
                num_beams=1,
                do_sample=False,
                num_return_sequences=1,
            )

        # debug
        # print(output_ids)
        # print(output_ids[0])
        # 可能是这的问题，之前都是单条输入所以没问题
        # output_text = self.text_tokenizer.decode(output_ids[0], skip_special_tokens=True)
        output_text = self.text_tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        return output_text, output_ids


    def p2t(self, protein_sequence, accelerator, use_greedy = False):
        # 没办法呀，必须传入accelerator，用来获取device
        """
            输入一个batch的序列[[],[]]
            输出也要是一个list[[],[]]
            像之前普通的inference输入就是ids
        """
        # tokenize
        protein_input = self.protein_tokenizer(protein_sequence, return_tensors="pt",
                                                padding='max_length', 
                                                truncation=True, 
                                                max_length=512)

        batch_input = {
            "protein_ids": protein_input['input_ids'].squeeze(0), # [1,512] to [512],
            "protein_mask": protein_input['attention_mask'].squeeze(0),
        }

        # 移动到accelerator.device上！
        batch_input = {key: value.unsqueeze(0).to(accelerator.device) if torch.is_tensor(value) else value for key, value in batch_input.items()}

        # tokenize后传入inference
        text,ids = self.inference_p2t(batch_input, use_greedy = use_greedy)
        print(ids)
        return text
    
    def t2p(self, text_sequence, accelerator, use_greedy = False):
        # 没办法呀，必须传入accelerator，用来获取device
        text_input = self.text_tokenizer(text_sequence, return_tensors="pt",
                                             padding='max_length', 
                                             truncation=True, 
                                             max_length=512)
        
        # 处理成batch_input输入格式
        batch_input = {
            "text_ids": text_input['input_ids'].squeeze(0),
            "text_mask": text_input['attention_mask'].squeeze(0)
        }

        # 目前还是只能输入单条序列，如果是一组的话会出问题。
        # print("text_shape")
        # print(batch_input['text_ids'].shape)
        # print(batch_input['text_mask'].shape)

        # 移动到accelerator.device上！
        batch_input = {key: value.unsqueeze(0).to(accelerator.device) if torch.is_tensor(value) else value for key, value in batch_input.items()}

        protein,ids = self.inference_t2p(batch_input,use_greedy = use_greedy)
        return protein


if __name__ == '__main__':
    pass