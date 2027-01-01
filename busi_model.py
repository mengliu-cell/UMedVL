import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
import config_busi as config
from flair.modeling.model import FLAIRModel
from train_hq.segment_anything_training.build_sam import build_sam_vit_b
from train_hq.hq_decoder import MaskDecoderHQ

def cross_modal_uncertainty(logits_per_image):
    if logits_per_image.ndim != 2 or logits_per_image.shape[0] == 0 or logits_per_image.shape[0] != logits_per_image.shape[1]:
        raise ValueError('Expected a non-empty (batch_size, batch_size) similarity matrix')
    alpha_img = F.softplus(logits_per_image.float()) + 1
    alpha_text = alpha_img.transpose(0, 1)
    num_candidates = logits_per_image.shape[0]
    uncertainty_img = num_candidates / alpha_img.sum(dim=1, keepdim=True)
    uncertainty_text = num_candidates / alpha_text.sum(dim=1, keepdim=True)
    return (uncertainty_img, uncertainty_text)

class LoRAFLAIR(nn.Module):

    def __init__(self, logit_scale_init_value=0.07, lora_rank=4, flair_weight_path=None, text_model_path=None):
        super().__init__()
        self.logit_scale_init_value = logit_scale_init_value
        self.logit_scale = torch.nn.Parameter(torch.log(torch.tensor(1 / self.logit_scale_init_value)))
        weight_path = flair_weight_path or config.FLAIR_WEIGHT_PATH
        base_model = FLAIRModel(weights_path=weight_path, from_checkpoint=True, text_model_path=text_model_path or config.TEXT_MODEL_PATH)
        self.vision_model = base_model.vision_model
        for param in self.vision_model.parameters():
            param.requires_grad = False
        conv2d_names = []
        for name, module in self.vision_model.named_modules():
            if isinstance(module, nn.Conv2d):
                conv2d_names.append(name)
        lora_config = LoraConfig(r=lora_rank, lora_alpha=16, target_modules=conv2d_names, lora_dropout=0.1, bias='none')
        self.vision_model = get_peft_model(self.vision_model, lora_config)
        self.text_model = base_model.text_model
        self.img_classifier = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 3), nn.ReLU()).cuda()
        self.text_classifier = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 3), nn.ReLU()).cuda()

    def forward(self, image, text):
        text_input_ids, text_attention_mask = self.preprocess_text(text)
        text_input_ids, text_attention_mask = (text_input_ids.cuda(), text_attention_mask.cuda())
        img_embeds = self.vision_model(image)
        text_embeds = self.text_model(text_input_ids, text_attention_mask)
        logits_cls_img = self.img_classifier(img_embeds + text_embeds)
        logits_cls_text = self.text_classifier(text_embeds + img_embeds)
        logits_per_image = self.compute_logits(img_embeds, text_embeds)
        probs = logits_per_image.softmax(dim=-1)
        return (probs, logits_per_image, logits_cls_img, logits_cls_text, img_embeds, text_embeds)

    def compute_logits(self, img_emb, text_emb):
        self.logit_scale.data = torch.clamp(self.logit_scale.data, 0, 4.6052)
        logit_scale = self.logit_scale.exp()
        logits_per_text = torch.matmul(text_emb, img_emb.t()) * logit_scale
        return logits_per_text.t()

    def preprocess_text(self, text):
        text_tokens = self.text_model.tokenize(text)
        input_ids = text_tokens['input_ids'].cuda().to(torch.long)
        attention_mask = text_tokens['attention_mask'].cuda().to(torch.long)
        return (input_ids, attention_mask)

class CLS_SEG_Model(torch.nn.Module):

    def __init__(self, flair_weight_path=None, sam_checkpoint=None, text_model_path=None):
        super().__init__()
        self.loraflair = LoRAFLAIR(flair_weight_path=flair_weight_path, text_model_path=text_model_path)
        self.sam_model = build_sam_vit_b(checkpoint=sam_checkpoint or config.SAM_CHECKPOINT)
        for name, param in self.sam_model.image_encoder.named_parameters():
            if 'lora' not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True
        self.mask_decoder_hq = MaskDecoderHQ(model_type='vit_b', seg_class=config.SEG_CLASS)
        self.conv = torch.nn.Conv2d(1027, 3, kernel_size=1)

    def forward(self, image, text, batched_input):
        probs, logits_per_image, logits_cls_img, logits_cls_text, img_embeds, text_embeds = self.loraflair(image, text)
        concat_features = self.concat_features(image, img_embeds, text_embeds)
        batched_input_list = [{'image': concat_features[i].cuda(), 'texts': batched_input['texts'][i], 'cls_label': batched_input['cls_label'][i].cuda(), 'boxes': None, 'original_size': batched_input['image'][i].shape[-2:], 'item_name': batched_input['item_name'][i]} for i in range(len(batched_input['item_name']))]
        with torch.no_grad():
            batched_output, interm_embeddings = self.sam_model(batched_input=batched_input_list, multimask_output=True)
        batch_len = len(batched_output)
        encoder_embedding = torch.cat([batched_output[i_l]['encoder_embedding'] for i_l in range(batch_len)], dim=0)
        image_pe = [batched_output[i_l]['image_pe'] for i_l in range(batch_len)]
        sparse_embeddings = [batched_output[i_l]['sparse_embeddings'] for i_l in range(batch_len)]
        dense_embeddings = [batched_output[i_l]['dense_embeddings'] for i_l in range(batch_len)]
        masks_hq = self.mask_decoder_hq(image_embeddings=encoder_embedding, image_pe=image_pe, sparse_prompt_embeddings=sparse_embeddings, dense_prompt_embeddings=dense_embeddings, multimask_output=True, hq_token_only=True, interm_embeddings=interm_embeddings)
        return (probs, logits_per_image, logits_cls_img, logits_cls_text, masks_hq)

    def concat_features(self, image, img_embedding, text_embedding):
        img_embedding = img_embedding.reshape(image.shape[0], 512, 1, 1).expand(-1, -1, image.shape[-2], image.shape[-1])
        text_embedding = text_embedding.reshape(image.shape[0], 512, 1, 1).expand(-1, -1, image.shape[-2], image.shape[-1])
        merged = torch.cat([image, img_embedding, text_embedding], dim=1)
        output = self.conv(merged)
        output = F.normalize(output, p=2, dim=1)
        return output
