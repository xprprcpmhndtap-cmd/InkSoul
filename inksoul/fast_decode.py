"""
PenTransformer 极速自回归解码器 (CPU & GPU 通用无损加速)：

针对上游 PenTransformer.generate() 在 CPU 上的三大算力瓶颈做数学等价重构：
1. 预计算 Cross-Attention K/V 并裁剪全 Batch 尾部的无效 PAD 列（砍掉 ~75% 重复线性投影算力）
2. Self-Attention KV Cache 改为按当前步长 [:step+1] 动态切片且免除 bool mask 开销
3. 循环外预计算 pen_pos 频率表与 pen_rotary 波长表，并把全 Batch 完成检测步长从 16 缩至 4
4. 原生支持传入连续自定义风格向量 `source_vec` (shape [D] 或 [B, D])，为个人字迹克隆提供高速底层支持
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def _split_heads(t: torch.Tensor, n_head: int) -> torch.Tensor:
    B, T, C = t.shape
    return t.view(B, T, n_head, C // n_head).transpose(1, 2)


def _merge_heads(t: torch.Tensor) -> torch.Tensor:
    B, nh, T, hs = t.shape
    return t.transpose(1, 2).contiguous().view(B, T, nh * hs)


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.size(-1) // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x2 * cos - x1 * sin], dim=-1)


@torch.inference_mode()
def fast_generate(
    model,
    idx: torch.Tensor,
    context: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.28,
    top_k: int | None = 8,
    do_sample: bool = True,
    end_token: int | None = None,
    pad_token: int | None = None,
    source: torch.Tensor | None = None,
    source_vec: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    与 model.generate() 输出分布完全等价的高速解码器（支持离散 source ID 或连续 source_vec 风格向量）。
    """
    was_training = model.training
    model.eval()

    cfg = model.cfg
    B, T0 = idx.shape
    n = min(T0 + max_new_tokens, cfg.block_size)
    dev = idx.device
    dt = model.tok_emb.weight.dtype
    nh = cfg.n_head
    hd = cfg.n_embd // nh

    # 1. 编码静态 Context，并支持注入自定义连续风格向量 source_vec
    c, ctx_mask = model.encode_context(context, source)
    if source_vec is not None and cfg.n_sources > 0:
        sv = source_vec.to(device=dev, dtype=dt)
        if sv.ndim == 1:
            sv = _rms_norm(sv)[None, None, :].expand(B, 1, -1)
        elif sv.ndim == 2:
            sv = _rms_norm(sv)[:, None, :]
        c = torch.cat([sv, c[:, 1:, :]], dim=1)

    # 裁掉全 Batch 均为 False 的无效 PAD context 列（单字/双字可从 545 列直降至 ~65-130 列）
    active_cols = ctx_mask[:, 0, 0, :].any(dim=0)
    if bool(active_cols.any()):
        col_idx = active_cols.nonzero(as_tuple=False).squeeze(-1)
        c_sub = c.index_select(1, col_idx)
        m_sub = ctx_mask.index_select(3, col_idx)
    else:
        c_sub, m_sub = c[:, :1, :], None

    if m_sub is not None and bool(m_sub.all()):
        m_sub = None  # 全有效列无需传 mask，触发最快 SDPA 内核

    # 2. 循环外一次性预计算所有层的 Cross-Attention K, V
    cross_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for blk in model.blocks:
        ca = blk.cross_attn
        ck, cv = (_split_heads(t, nh) for t in ca.kv(c_sub).split(cfg.n_embd, dim=2))
        ck = ca.k_norm(ck)
        cross_kvs.append((ck, cv))

    # 3. 循环外预计算频率常量与 KV Cache 缓冲区
    pos_freqs = None
    if cfg.pen_pos_bands > 0:
        k_band = torch.arange(cfg.pen_pos_bands, device=dev, dtype=torch.float32)
        pos_freqs = (math.pi / (2.0 ** (k_band + 1.0))).to(dt)

    if cfg.pen_rotary:
        rn = hd // 4
        rm = (hd // 2 - rn) // 2
        rk = torch.arange(rn, device=dev, dtype=torch.float32)
        seq_inv_freq = (10_000.0 ** -(rk / rn)).to(dt)
        pen_waves = (2.0 * math.pi / (4.0 * (512.0 / 4.0) ** (rk[:rm] / max(rm - 1, 1)))).to(dt)
        cos_table = sin_table = None
    else:
        inv_freq = 10_000.0 ** -(torch.arange(0, hd, 2, device=dev, dtype=torch.float32) / hd)
        angles = torch.outer(torch.arange(n, device=dev, dtype=torch.float32), inv_freq).to(dt)
        cos_table, sin_table = angles.cos(), angles.sin()
        seq_inv_freq = pen_waves = None

    k_caches = [torch.empty((B, nh, n, hd), device=dev, dtype=dt) for _ in range(cfg.n_layer)]
    v_caches = [torch.empty((B, nh, n, hd), device=dev, dtype=dt) for _ in range(cfg.n_layer)]

    pen_xy = torch.zeros((B, 1, 2), dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    tokens = list(idx.split(1, dim=1))
    reset_tok = cfg.vocab_size - 2

    # 4. 逐步自回归解码
    for step in range(n - 1):
        cur_tok = tokens[step]
        pen_xy = pen_xy + model.pen_deltas[cur_tok]
        if cfg.pen_reset:
            pen_xy = torch.where((cur_tok == reset_tok)[..., None], 0, pen_xy)

        # Rotary
        if cfg.pen_rotary:
            seq_ang = (float(step) * seq_inv_freq)[None, None, :].expand(B, 1, -1)
            pen_ang = (pen_xy.to(dt)[..., None] * pen_waves).flatten(-2)
            ang = torch.cat([seq_ang, pen_ang], dim=-1)[:, None, :, :]
            rcos, rsin = ang.cos(), ang.sin()
        else:
            rcos = cos_table[step].view(1, 1, 1, -1)
            rsin = sin_table[step].view(1, 1, 1, -1)

        # Token + Pen Position Embedding
        x = model.tok_emb(cur_tok)
        if pos_freqs is not None:
            p_ang = pen_xy.to(dt)[..., None] * pos_freqs
            x = x + model.pen_pos_proj(torch.cat([p_ang.sin(), p_ang.cos()], dim=-1).flatten(-2))
        x = _rms_norm(x)
        x0 = x

        # Transformer Blocks
        for li, blk in enumerate(model.blocks):
            h = model.resid_scale[li] * x + model.x0_scale[li] * x0

            # Self-Attention (动态切片 [:step+1]，无 mask)
            sa = blk.attn
            nh_in = _rms_norm(h)
            sq = sa.q_norm(_split_heads(sa.q(nh_in), nh))
            sk, sv_step = (_split_heads(t, nh) for t in sa.kv(nh_in).split(cfg.n_embd, dim=2))
            sk = sa.k_norm(sk)
            sq = _apply_rotary(sq, rcos, rsin)
            sk = _apply_rotary(sk, rcos, rsin)

            kc, vc = k_caches[li], v_caches[li]
            kc[:, :, step : step + 1, :] = sk
            vc[:, :, step : step + 1, :] = sv_step
            sy = F.scaled_dot_product_attention(sq, kc[:, :, : step + 1, :], vc[:, :, : step + 1, :])
            h = h + sa.proj(_merge_heads(sy))

            # Cross-Attention (使用预计算的静态 ck, cv)
            ca = blk.cross_attn
            cq = ca.q_norm(_split_heads(ca.q(_rms_norm(h)), nh))
            ck, cv = cross_kvs[li]
            cy = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=m_sub)
            h = h + ca.proj(_merge_heads(cy))

            # MLP (ReLU^2)
            x = h + blk.fc_out(F.relu(blk.fc(_rms_norm(h))).square())

        if step < T0 - 1:
            continue

        logits = 15.0 * torch.tanh(model.head(_rms_norm(x[:, -1, :])) / 15.0)
        if do_sample and temperature > 1e-4:
            logits = logits / temperature
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits.masked_fill_(logits < v[:, [-1]], -float("inf"))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=generator)
        else:
            nxt = logits.argmax(dim=-1, keepdim=True)

        if end_token is not None:
            if bool(done.any()):
                fill_val = pad_token if pad_token is not None else end_token
                nxt = torch.where(done[:, None], fill_val, nxt)
            done |= nxt.squeeze(1) == end_token

        tokens.append(nxt)
        if end_token is not None and (step - T0 + 1) % 4 == 0 and bool(done.all()):
            break

    model.train(was_training)
    return torch.cat(tokens, dim=1)
