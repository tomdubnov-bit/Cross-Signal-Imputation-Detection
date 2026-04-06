from typing import Optional
import math

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.nn.modules import MultiheadAttention, Linear, Dropout, BatchNorm1d, TransformerEncoderLayer

def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    raise ValueError("activation should be relu/gelu, not {}".format(activation))

class LearnablePositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout=0.1, max_len=1000):
        super(LearnablePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        # Each position gets its own embedding
        # Since indices are always 0 ... max_len, we don't have to do a look-up
        self.pe = nn.Parameter(torch.empty(max_len, 1, d_model))  # requires_grad automatically set to True
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x):
        """Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [sequence length, batch size, embed dim]
            output: [sequence length, batch size, embed dim]
        """

        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)
    
class TransformerBatchNormEncoderLayer(nn.modules.Module):
    r"""This transformer encoder layer block is made up of self-attn and feedforward network.
    It differs from TransformerEncoderLayer in torch/nn/modules/transformer.py in that it replaces LayerNorm
    with BatchNorm.
    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or gelu (default=relu).
    """

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super(TransformerBatchNormEncoderLayer, self).__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = Linear(d_model, dim_feedforward)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model)

        self.norm1 = BatchNorm1d(d_model, eps=1e-5)  # normalizes each feature across batch samples and time steps
        self.norm2 = BatchNorm1d(d_model, eps=1e-5)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super(TransformerBatchNormEncoderLayer, self).__setstate__(state)

    def forward(self, src: Tensor, src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None, **kwargs) -> Tensor:
        r"""Pass the input through the encoder layer.
        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
        Shape:
            see the docs in Transformer class.
        """
        src2 = self.self_attn(src, src, src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)  # (seq_len, batch_size, d_model)
        src = src.permute(1, 2, 0)  # (batch_size, d_model, seq_len)
        src = self.norm1(src)
        src = src.permute(2, 0, 1)  # restore (seq_len, batch_size, d_model)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)  # (seq_len, batch_size, d_model)
        src = src.permute(1, 2, 0)  # (batch_size, d_model, seq_len)
        src = self.norm2(src)
        src = src.permute(2, 0, 1)  # restore (seq_len, batch_size, d_model)
        return src
    
class DualBranchTransformer(nn.Module):

    def __init__(self, cont_window, disc_window, n_cont, n_disc, 
                 d_model, n_heads, num_layers_cont, num_layers_disc,
                 dim_feedforward, dropout=.1, activation='relu', norm='BatchNorm'):
        super(DualBranchTransformer, self).__init__()

        self.d_model = d_model
        self.disc_seq_len = disc_window - 1

        #Continuous Branch
        self.project_cont = nn.Linear(n_cont, d_model)
        self.pos_enc_cont = LearnablePositionalEncoding(d_model, dropout=dropout, max_len=cont_window)

        if norm == 'BatchNorm':
            cont_layer = TransformerBatchNormEncoderLayer(d_model, n_heads, dim_feedforward, dropout, activation)
        else:
            cont_layer = TransformerEncoderLayer(d_model, n_heads, dim_feedforward, dropout, activation=activation)
        self.encoder_cont = nn.TransformerEncoder(cont_layer, num_layers_cont)

        #Discrete Branch
        self.project_disc = nn.Linear(n_disc, d_model)
        self.pos_enc_disc = LearnablePositionalEncoding(d_model, dropout=dropout, max_len=disc_window)

        if norm == 'BatchNorm':
            disc_layer = TransformerBatchNormEncoderLayer(d_model, n_heads, dim_feedforward, dropout, activation)
        else:
            disc_layer = TransformerEncoderLayer(d_model, n_heads, dim_feedforward, dropout, activation=activation)
        self.encoder_disc = nn.TransformerEncoder(disc_layer, num_layers_disc)

        #Cross Attention
        #Continuous queries attend to discrete keys/values
        self.cross_attn_cont = MultiheadAttention(d_model, n_heads, dropout=dropout)
        #Discrete queries attend to continuous keys/values
        self.cross_attn_disc = MultiheadAttention(d_model, n_heads, dropout=dropout)

        #Output Heads
        self.act = _get_activation_fn(activation)
        self.output_cont = nn.Linear(d_model, n_cont)
        self.output_disc = nn.Linear(d_model, n_disc)
        self.k1 = nn.Parameter(torch.tensor(0.191173))
        self.k2 = nn.Parameter(torch.tensor(0.471988))
        self.k3 = nn.Parameter(torch.tensor(0.471988))

    def forward(self, cont_input, disc_input):
        cont = cont_input.permute(2, 0, 1)
        cont = self.project_cont(cont) * math.sqrt(self.d_model)
        cont = self.pos_enc_cont(cont)
        cont = self.encoder_cont(cont)

        disc = disc_input.permute(2, 0, 1)
        disc = self.project_disc(disc) * math.sqrt(self.d_model)
        disc = self.pos_enc_disc(disc)
        disc = self.encoder_disc(disc)

        #Cross attention on overlap region
        cont_overlap = cont[-self.disc_seq_len:]
        cont_enhanced, _ = self.cross_attn_cont(query=cont_overlap, key=disc, value=disc)
        cont_enhanced = cont_overlap + cont_enhanced

        disc_enhanced, _ = self.cross_attn_disc(query=disc, key=cont_overlap, value=cont_overlap)
        disc_enhanced = disc + disc_enhanced

        #Output heads
        cont_out = self.act(cont_enhanced)
        cont_out = self.output_cont(cont_out)
        cont_out = cont_out.permute(1, 2, 0)

        disc_out = self.act(disc_enhanced)
        disc_out = self.output_disc(disc_out)
        disc_out = disc_out.permute(1, 2, 0)

        return torch.cat([cont_out, disc_out], dim=1)

class TSTransformerEncoder(nn.Module):

    def __init__(self, window_size, feat_dim, d_model, n_heads, num_layers, dim_feedforward, dim_output, dropout=0.1,
                 pos_encoding='fixed', activation='gelu', norm='BatchNorm', freeze=False):
        super(TSTransformerEncoder, self).__init__()

        self.max_len = window_size
        self.d_model = d_model
        self.n_heads = n_heads
        
        self.project_inp = nn.Linear(feat_dim, d_model)
        self.pos_enc = LearnablePositionalEncoding(d_model, dropout=dropout*(1.0 - freeze), max_len=window_size)

        if norm == 'LayerNorm':
            encoder_layer = TransformerEncoderLayer(d_model, self.n_heads, dim_feedforward, dropout*(1.0 - freeze), activation=activation)
        else:
            encoder_layer = TransformerBatchNormEncoderLayer(d_model, self.n_heads, dim_feedforward, dropout*(1.0 - freeze), activation=activation)

        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        self.output_layer = nn.Linear(d_model, dim_output)

        self.act = _get_activation_fn(activation)

        self.dropout1 = nn.Dropout(dropout)

        self.feat_dim = feat_dim
                
    def forward(self, input):
        """
        Args:
            input: (batch, 4, seq_len) 
            output: (batch, 4, seq_len)
        """

        inp = input.permute(2, 0, 1) #(seq_len, batch, 4)
        inp = self.project_inp(inp) * math.sqrt(self.d_model)  # (seq_len, batch, d_model)
        inp = self.pos_enc(inp)  # add positional encoding
    
        output = self.transformer_encoder(inp)  # (seq_length, batch, d_model)- Self attention
        output = self.act(output)  # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.output_layer(output)
        output = output.permute(1, 2, 0) # (batch, window_size)
        
        return output