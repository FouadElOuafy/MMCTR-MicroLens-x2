
import torch
from torch import nn
from fuxictr.pytorch.layers import MLP_Block, CrossNetV2
from .DIN import DIN


class DIN_DCN(DIN):
    def __init__(self, feature_map, model_id="DIN_DCN", gpu=-1,
                 dnn_hidden_units=[512, 128, 64], dnn_activations="ReLU",
                 net_dropout=0, batch_norm=False, learning_rate=1e-3,
                 num_cross_layers=3, **kwargs):
        super().__init__(feature_map, model_id=model_id, gpu=gpu,
                         dnn_hidden_units=dnn_hidden_units,
                         dnn_activations=dnn_activations,
                         net_dropout=net_dropout, batch_norm=batch_norm,
                         learning_rate=learning_rate, **kwargs)
        input_dim = feature_map.sum_emb_out_dim() + self.item_info_dim
        self.crossnet = CrossNetV2(input_dim, num_cross_layers)
        self.dnn = MLP_Block(input_dim=input_dim, output_dim=None,
                             hidden_units=dnn_hidden_units,
                             hidden_activations=dnn_activations,
                             output_activation=None,
                             dropout_rates=net_dropout, batch_norm=batch_norm)
        self.fc = nn.Linear(input_dim + dnn_hidden_units[-1], 1)
        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        self.model_to_device()

    def forward(self, inputs):
        batch_dict, item_dict, mask = self.get_inputs(inputs)
        emb_list = []
        if batch_dict:
            emb_list.append(self.embedding_layer(batch_dict, flatten_emb=True))
        item_feat_emb = self.embedding_layer(item_dict, flatten_emb=True)
        item_feat_emb = item_feat_emb.view(mask.shape[0], -1, self.item_info_dim)
        target_emb = item_feat_emb[:, -1, :]
        sequence_emb = item_feat_emb[:, 0:-1, :]
        pooling_emb = self.attention_layers(target_emb, sequence_emb, mask)
        emb_list += [target_emb, pooling_emb]
        x = torch.cat(emb_list, dim=-1)
        out = torch.cat([self.crossnet(x), self.dnn(x)], dim=-1)
        y_pred = self.output_activation(self.fc(out))
        return {"y_pred": y_pred}
