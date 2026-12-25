"""Make a deliberately small synthetic Qwen3.8 GGUF with IQ2_XXS/IQ4_NL experts.

No pretrained weights, tokenizer, prompts or reference logits are required.
"""
from array import array
import json
from math import prod
import os
import random
from struct import pack
import sys


def string(s):
    data = s.encode()
    return pack('<Q', len(data)) + data


def write(folder, seed=7307, wide=False):
    """Build four layers with hot and cold routes. Expert matrices alone
    exceed the device budget used by check_qwen38_streaming.py.
    """
    experts, topk, layers, hot_pairs = (48 if wide else 128), 10, 4, 11
    if sys.byteorder != "little":
        raise RuntimeError("little-endian fixture generator")
    rand = random.Random(seed)
    folder.mkdir(exist_ok=True, parents=True)
    H, W, V, R = 256, 1024, 128, 16
    # 256 * 1024 IQ2_XXS values take 67,584 bytes. In the wide case
    # all three matrices cross q38_gg_read's 64 KiB direct-read cutoff.
    F = 1024 if wide else 256
    config = dict(architectures=["Qwen4ExpForCausalLM"], model_type="qwen4_exp_text",
                  attention_bias=False, hidden_act="silu", output_gate_type="sigmoid",
                  tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=0,
                  hidden_size=H, num_hidden_layers=layers, vocab_size=V,
                  max_position_embeddings=4096, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=64, rms_norm_eps=1e-6, partial_rotary_factor=0.5,
                  rope_parameters=dict(partial_rotary_factor=0.5, rope_theta=10000., rope_type="default"),
                  layer_types=["linear_attention" if i % 2 == 0 else "qwen_sparse_attention" for i in range(layers)],
                  linear_conv_kernel_dim=4, linear_key_head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
                  linear_value_head_dim=32, hc_count=4, hc_lowrank=R, ngram_size=3, heads_per_ngram=2,
                  ngram_vocab_size_base=31, make_ngram_vocab_size_divisible_by=4, split_ngram_parts=2,
                  ple_layer_ids=[1], ple_embed_dim=32, ple_conv_kernel_size=4, indexer_n_heads=2, indexer_kv_heads=1,
                  indexer_head_dim=32, indexer_budget=16, indexer_compress_ratio=2,
                  num_experts=experts, num_experts_per_tok=topk, moe_intermediate_size=F,
                  shared_expert_intermediate_size=F, norm_topk_prob=True)
    (folder / "config.json").write_text(json.dumps(config))
    tensors = []
    def add(name, *dims, dtype=None):
        if dtype is None:
            dtype = 0 if len(dims) == 1 else 30
        tensors.append((name, dims, dtype))

    add("token_embd.weight", H, V)
    add("output.weight", H, V)
    add("output_hc_norm.weight", W)
    add("output_hc_down.weight", W, R)
    add("output_hc_up.weight", R, W)
    add("per_layer_token_embd.weight", 8, 152)
    for i, kind in enumerate(config["layer_types"]):
        def layer(name, *dims, dtype=None):
            add("blk.%d.%s" % (i, name), *dims, dtype=dtype)
        for group in ("hc_attn", "hc_ffn"):
            layer(group+"_inject.weight", W, 4)
            layer(group+"_norm.weight", W)
            layer(group+"_down.weight", W, R)
            layer(group+"_up.weight", R, W)
        if kind == "linear_attention":
            layer("ssm_a", 4)
            layer("ssm_conv1d.weight", 4, 256)
            layer("ssm_dt.bias", 4)
            layer("ssm_alpha.weight", H, 4)
            layer("ssm_beta.weight", H, 4)
            layer("attn_qkv.weight", H, 256)
            layer("attn_gate.weight", H, 128)
            layer("ssm_norm.weight", 32)
            layer("ssm_out.weight", 128, H)
        else:
            layer("indexer.q_proj.weight", H, 64)
            layer("indexer.k_proj.weight", H, 32)
            layer("indexer.k_norm.weight", 32)
            layer("indexer.q_norm.weight", 32)
            layer("attn_k_norm.weight", 64)
            layer("attn_q_norm.weight", 64)
            layer("attn_q.weight", H, 512)
            layer("attn_k.weight", H, 128)
            layer("attn_v.weight", H, 128)
            layer("attn_output.weight", H, H)
        layer("ffn_gate_inp.weight", H, experts)
        layer("ffn_gate_shexp.weight", H, F)
        layer("ffn_up_shexp.weight", H, F)
        layer("ffn_down_shexp.weight", F, H)
        layer("ffn_gate_inp_shexp.weight", H, 1)
        layer("ffn_gate_exps.weight", H, F, experts, dtype=16)
        layer("ffn_up_exps.weight", H, F, experts, dtype=16)
        layer("ffn_down_exps.weight", F, H, experts, dtype=20)
        if i == 0:
            layer("ple_conv1d.weight", 4, W)
            layer("ple_key.weight", 32, W)
            layer("ple_value.weight", 32, H)
            for block in ("conv", "key", "query"):
                layer("ple_norm_"+block+".weight", W)
    meta = [string('general.architecture') + pack('<I', 8) + string('qwen4exp')]
    for key, values in [('layer_multipliers', [37, 41, 43]), ('head_vocab_sizes', [31, 37, 41, 43]),
                        ('head_offsets', [0, 31, 68, 109])]:
        meta.append(string('qwen4exp.ple.'+key) + pack('<IIQ', 9, 11, len(values)) +
                    pack('<%dq' % len(values), *values))
    # IQ2_XXS has 66 bytes per 256 weights. IQ4_NL has 18 per 32.
    # All codes are drawn from a fixed PRNG and block scales are finite.
    path = folder / 'model.gguf'
    with path.open('xb') as f:
        if wide and sys.platform == "darwin":
            # Keep the generated payload out of the system file cache as
            # far as the file system permits. This applies only to our fd.
            import fcntl
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        f.write(b'GGUF' + pack('<IQQ', 3, len(tensors), len(meta)) + b''.join(meta))
        offset = 0
        for name, dims, fmt in tensors:
            block, size = {0: (1, 4), 30: (1, 2), 16: (256, 66), 20: (32, 18)}[fmt]
            assert dims[0] % block == 0
            f.write(string(name) + pack('<I', len(dims)) + pack('<%dQ'%len(dims), *dims) + pack('<IQ',fmt,offset))
            offset = (offset + prod(dims) // block * size + 31) // 32 * 32
        f.write(bytes(-f.tell() % 32))
        base = f.tell()
        for name, dims, fmt in tensors:
            n = prod(dims)
            if fmt in (16,20):
                count = n // (256 if fmt == 16 else 32)
                length = 66 if fmt == 16 else 18
                data = bytearray(rand.randbytes(length * count))
                scale = pack('<e',0.00058 if fmt == 16 else 0.00038)
                data[::length] = scale[:1] * count
                data[1::length] = scale[1:] * count
                f.write(data)
            else:
                center = 1 if "norm" in name else -0.5 if name.endswith("ssm_a") else 0.
                values = array("f",(center + rand.uniform(-.041, .041) for _ in range(n)))
                if name.endswith(".ffn_gate_inp.weight") and int(name.split('.')[1]) < layers - 1:
                    # Oppositely signed router columns concentrate most traffic on
                    # a subset. Keep a last, widely distributed layer for misses.
                    assert topk <= hot_pairs <= experts//2
                    for k in range(hot_pairs * H):
                        values[k+hot_pairs*H] = -values[k]
                    for k in range(2*hot_pairs*H,n):
                        values[k] *= .001
                f.write(values.tobytes() if fmt == 0 else array('H',values.tobytes())[1::2].tobytes())
            f.write(bytes(-f.tell()%32))
        assert f.tell() == base + offset
        if wide:
            f.flush()
            os.fsync(f.fileno())
    manifest = dict(format="colibri-gguf-v1", gguf=path.name, mode="link", arch="qwen4exp", parts=1, size=path.stat().st_size)
    (folder/'gguf.json').write_text(json.dumps(manifest))
    return path
