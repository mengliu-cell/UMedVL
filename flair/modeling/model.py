import os
import torch
import torchvision
from transformers import AutoModel, AutoTokenizer, logging
logging.set_verbosity_error()
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class FLAIRModel(torch.nn.Module):

    def __init__(self, vision_type='resnet_v1', bert_type='emilyalsentzer/Bio_ClinicalBERT', vision_pretrained=True, proj_dim=512, proj_bias=False, logit_scale_init_value=0.07, from_checkpoint=True, weights_path=None, out_path=None, image_size=512, caption='A fundus photograph of [CLS]', projection=True, norm_features=True, text_model_path=None):
        super().__init__()
        self.vision_type = vision_type
        self.bert_type = bert_type
        self.vision_pretrained = vision_pretrained
        self.proj_dim = proj_dim
        self.proj_bias = proj_bias
        self.logit_scale_init_value = logit_scale_init_value
        self.from_checkpoint = from_checkpoint
        self.weights_path = weights_path
        self.out_path = out_path
        self.image_size = image_size
        self.caption = caption
        self.projection = projection
        self.norm_features = norm_features
        self.vision_model = VisionModel(vision_type=self.vision_type, pretrained=self.vision_pretrained, proj_dim=self.proj_dim, proj_bias=self.proj_bias, projection=self.projection, norm=self.norm_features)
        self.text_model = TextModel(bert_type=self.bert_type, proj_dim=self.proj_dim, proj_bias=self.proj_bias, projection=self.projection, norm=self.norm_features, bert_type_local=text_model_path)
        self.logit_scale = torch.nn.Parameter(torch.log(torch.tensor(1 / self.logit_scale_init_value)))
        if from_checkpoint:
            self.load_from_pretrained(self.weights_path)
        self.to(device)

    def load_from_pretrained(self, weights_path=None):
        if weights_path is None:
            raise ValueError('Provide the local FLAIR checkpoint path')
        state_dict = torch.load(weights_path, weights_only=True, map_location='cpu')
        self.load_state_dict(state_dict, strict=False)
        print('load model weight from:', weights_path)

class VisionModel(torch.nn.Module):

    def __init__(self, vision_type='resnet', pretrained=True, proj_dim=512, proj_bias=False, projection=True, norm=True):
        super().__init__()
        self.proj_dim = proj_dim
        if vision_type not in ['resnet_v1', 'resnet_v2', 'efficientnet']:
            print('Vision model should be one of resnet/efficientnet... using resnet.')
            vision_type = 'resnet_v1'
        if vision_type == 'resnet_v1' or vision_type == 'resnet_v2':
            if vision_type == 'resnet_v1':
                weights = 'IMAGENET1K_V1' if pretrained else None
            elif vision_type == 'resnet_v2':
                weights = 'IMAGENET1K_V2' if pretrained else None
            else:
                weights = 'IMAGENET1K_V1' if pretrained else None
            print('Pretrained weights: ' + str(weights))
            self.model = torchvision.models.resnet50()
            self.vision_dim = 2048
            self.model.fc = torch.nn.Identity()
        elif vision_type == 'efficientnet':
            weights = 'IMAGENET1K_V1' if pretrained else None
            self.model = torchvision.models.efficientnet_b7(weights=weights)
            self.vision_dim = 2096
        if projection:
            self.out_dim = self.proj_dim
        else:
            self.out_dim = self.vision_dim
        self.projection_head_vision = ProjectionLayer(layer=torch.nn.Linear(self.vision_dim, self.proj_dim, bias=proj_bias), projection=projection, norm=norm)

    def forward(self, pixel_values):
        embed = self.model(pixel_values)
        embed = self.projection_head_vision(embed)
        return embed

class TextModel(torch.nn.Module):

    def __init__(self, bert_type='emilyalsentzer/Bio_ClinicalBERT', bert_type_local=None, proj_dim=512, proj_bias=False, projection=True, norm=True):
        super().__init__()
        bert_type_local = bert_type_local or bert_type
        self.tokenizer = AutoTokenizer.from_pretrained(bert_type_local, local_files_only=True)
        self.tokenizer.model_max_length = 77
        self.model = AutoModel.from_pretrained(bert_type_local, output_hidden_states=True, local_files_only=True)
        self.projection_head_text = ProjectionLayer(layer=torch.nn.Linear(768, proj_dim, bias=proj_bias), projection=projection, norm=norm)

    def tokenize(self, prompts_list):
        text_tokens = self.tokenizer(prompts_list, truncation=True, padding=True, return_tensors='pt')
        return text_tokens

    def forward(self, input_ids, attention_mask):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_states = torch.stack([output['hidden_states'][1], output['hidden_states'][2], output['hidden_states'][-1]])
        embed = last_hidden_states.permute(1, 0, 2, 3).mean(2).mean(1)
        embed = self.projection_head_text(embed)
        return embed

class ProjectionLayer(torch.nn.Module):

    def __init__(self, layer, projection=True, norm=True):
        super().__init__()
        self.apply_projection = projection
        self.norm_modality = bool(projection * norm)
        self.norm_projection = norm
        self.projection = layer

    def forward(self, x):
        if self.norm_modality:
            x = x / x.norm(dim=-1, keepdim=True)
        if self.apply_projection:
            x = self.projection(x)
            if self.norm_projection:
                x = x / x.norm(dim=-1, keepdim=True)
        return x
