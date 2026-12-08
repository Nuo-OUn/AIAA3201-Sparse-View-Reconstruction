"""Small independently testable scientific contracts; no model imports."""
import random
import numpy as np

def modes(length):
    if length < 60: raise ValueError('Need >=60 distinct real frames, never interpolate GT')
    u = np.linspace(0, length-1, 49).round().astype(int)
    # Monotone nonuniform resampling of actual photographs, with shared views.
    mandatory = {0, length-1, int(u[9]), int(u[23]), int(u[38])}
    proposed = list(np.rint(np.linspace(0, 1, 49)**1.45*(length-1)).astype(int))
    chosen = set(mandatory)
    for k in proposed:
        if len(chosen) < 49: chosen.add(int(k))
    # Quantization may yield duplicates; fill gaps without inventing images.
    for k in np.argsort(np.abs(np.linspace(0, 1, length)-.3)):
        if len(chosen) < 49: chosen.add(int(k))
    n = np.asarray(sorted(chosen))
    assert len(n)==49 and len(set(u))==49 and n[0]==u[0] and n[-1]==u[-1]
    assert not np.array_equal(u,n) and len(set(u[1:-1]) & set(n[1:-1])) >= 3
    return {'normal':u.tolist(), 'reverse':u[::-1].tolist(), 'nonuniform':n.tolist()}

def schedule(pair_ids, seed=20261023):
    assert len(pair_ids)>=16 and len(pair_ids)%4==0 and len(set(pair_ids))==len(pair_ids)
    rng=random.Random(seed);rows=[]
    for repeat in range(20):
        order=list(pair_ids);rng.shuffle(order)
        for pair in order:
            rows.append(dict(update=len(rows)+1,pair=pair,repeat=repeat,
                augmentation='reverse' if repeat%2==0 else 'nonuniform',
                timestep=rng.randrange(1000),noise_seeds=[rng.randrange(2**31),rng.randrange(2**31)],
                text_dropout=rng.random()<.1,receiver=len(rows)%2))
    return rows

def common_indices(first, second):
    if len(first)!=49 or len(second)!=49 or len(set(first))!=49 or len(set(second))!=49:
        raise ValueError('49 distinct physical camera IDs required per sequence')
    common=sorted(set(first[1:-1]) & set(second[1:-1]))
    if len(common)<3: raise ValueError('Fewer than three common non-reference cameras')
    return [first.index(x) for x in common],[second.index(x) for x in common],common

def noisy_target(clean, noise, alpha, prediction_type):
    import torch
    a=torch.as_tensor(alpha,device=clean.device,dtype=torch.float32)
    x=a.sqrt()*clean.float()+(1-a).sqrt()*noise.float()
    if prediction_type=='v_prediction': target=a.sqrt()*noise.float()-(1-a).sqrt()*clean.float()
    elif prediction_type=='epsilon': target=noise.float()
    elif prediction_type=='sample': target=clean.float()
    else: raise ValueError(prediction_type)
    return x.to(clean.dtype),target

def clean_estimate(z, prediction, alpha, prediction_type):
    import torch
    a=torch.as_tensor(alpha,device=z.device,dtype=torch.float32)
    if prediction_type=='v_prediction': return a.sqrt()*z.float()-(1-a).sqrt()*prediction.float()
    if prediction_type=='epsilon': return (z.float()-(1-a).sqrt()*prediction.float())/a.sqrt()
    if prediction_type=='sample': return prediction.float()
    raise ValueError(prediction_type)

def consistency(rgb_a,rgb_b,ids_a,ids_b):
    ia,ib,ids=common_indices(ids_a,ids_b)
    return (rgb_a[ia]-rgb_b[ib]).abs().mean(),ids
