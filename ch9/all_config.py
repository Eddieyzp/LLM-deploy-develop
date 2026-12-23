device = "cuda"

class ModelConfig:
    num_tokens = vocab_size = 3700
    dim = 512
    scale_base = 512
    head_num = 8
    assert dim%head_num == 0,print("dim%head_num != 0")

    qk_rmsnorm = False
    xpos_scale_base = 512
    causal = True               #这个要和下面的use_xpos同时满足，才能使用RotaryEmbedding  这个是做因果关系的cause，我的认为就是呈现一个三角归纳和递归计算
    use_xpos = True
    drop_ratio = 0.1

    device = "cuda"
    depth = 12
