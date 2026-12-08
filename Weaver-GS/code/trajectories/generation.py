import gc,time
import numpy as np
import torch
import torch.nn.functional as F
import common as C
from policy import camera_id,mode_views,fuse
from sampling import slot_id

def native_clips(manager,native,plan,round_index):
    """Capture geometry from the actual upstream path code, without diffusion."""
    out=native.OutpaintSparse(manager.extrapolator,manager.scene,manager.args)
    out.generate_360_degree_poses=lambda _:np.asarray(plan['paths'][round_index])
    records=[];refs=[];getter=out.get_ref_views
    def reference(*a,**kw):
        result=getter(*a,**kw);refs.append(result[0].clone());return result
    out.get_ref_views=reference
    out.get_render_results=lambda views:torch.zeros(len(views),3,2,2)
    out.repair=lambda _:None
    def capture(views,_):
        assert len(views)==49 and len(refs)==2
        records.append((views,refs[0][0],refs[1][0]));refs.clear()
    out.add_trainset=capture;out.run(round_index)
    assert len(records)==7
    return records

def _frame_rows(normal, maps, all_rgb, modes, round_index, clip):
    """Keep each Normal frame occurrence, even when two slots use the same camera."""
    rows, mapping = [], []
    for i, camera in enumerate(normal):
        camera_key = maps['normal'][i]
        indices = {}
        for mode in modes:
            if camera_key not in maps[mode]:
                continue
            if mode == 'normal':
                index = i
            elif mode == 'reverse':
                index = len(normal) - 1 - i
            else:
                index = maps[mode].index(camera_key)
            assert maps[mode][index] == camera_key
            indices[mode] = index

        slot = slot_id(round_index, clip, i)
        variants = {mode: all_rgb[mode][index].clone() for mode, index in indices.items()}
        rows.append(dict(camera_id=camera_key, cam_info=camera, variants=variants, slot_id=slot))
        mapping.append(dict(
            camera_id=camera_key, normal_index=i, slot_id=slot,
            mode_indices={mode: indices.get(mode) for mode in C.MODES},
        ))
    assert len(rows) == 49
    return rows, mapping


def generate(runtime,diagnostic=False):
    from scripts.gsfixer_reproduction_20261012.runtime.state import atomic_torch,rng_state,restore_rng
    manager=runtime.manager;case=C.read(C.RUN/'planning/cases.json')
    case=next(c for c in case if c['task']==runtime.root.name)
    arm=case['arm'];plan=C.read(C.RUN/'planning/scenes.json')[case['scene']]
    g=runtime.state['generation'];round_index=g['round']
    preserved=rng_state();records=native_clips(manager,runtime.native,plan,round_index);restore_rng(preserved)
    if diagnostic:records=records[:1]
    g['total_clips']=len(records)
    for ci in range(g['next_clip'],len(records)):
        if runtime.should_stop(650):runtime.stop('before_mode_generation')
        normal,ref0,ref1=records[ci];views=mode_views(normal)
        maps={m:[camera_id(v) for v in vv] for m,vv in views.items()}
        assert maps['reverse']==maps['normal'][::-1]
        assert maps['nonuniform'][0]==maps['normal'][0] and maps['nonuniform'][-1]==maps['normal'][-1]
        common=set(maps['normal'])&set(maps['nonuniform']);assert len(common)>=3
        folder=runtime.root/'mode_clips'/f'r{round_index}_c{ci}';folder.mkdir(parents=True,exist_ok=True)
        modes=['normal'] if arm=='A' else C.MODES
        native_out=runtime.native.OutpaintSparse(manager.extrapolator,manager.scene,manager.args)
        # Caption depends only on the actual training reference, not on mode or arm.
        caption_path=folder/'caption.json'
        if caption_path.exists():caption=C.read(caption_path)['caption']
        else:
            caption=manager.extrapolator.get_caption(manager.args,ref0.cuda())
            C.write(caption_path,dict(caption=caption,reference='first native training anchor',test_rgb_used=False))
        all_rgb={};seconds=[]
        for mode in modes:
            ready=folder/(mode+'.json')
            identity=dict(parent=g['parent_model_checkpoint']['sha256'],camera_ids=maps[mode],caption=caption,
                          adapter=runtime.provenance['models']['adapter']['sha256'],mode=mode,seed=43,protocol=C.sha(C.RUN/'protocol.json'))
            if ready.exists():
                rec=C.read(ready);assert rec['identity']==identity
                saved=torch.load(C.checked(rec['cache']),map_location='cpu',weights_only=False)
                all_rgb[mode]=saved['rgb'];seconds.append(rec['seconds']);continue
            if runtime.should_stop(650):runtime.stop('before_next_mode_complete_video')
            start=time.monotonic();runtime.status('GENERATING',mode=mode,clip=ci,round=round_index)
            artifact=native_out.get_render_results(views[mode]);assert tuple(artifact.shape)==(49,3,480,720)
            first,last=(ref1,ref0) if mode=='reverse' else (ref0,ref1)
            artifact[0]=F.interpolate(first[None],size=(480,720),mode='bilinear',align_corners=False)[0].cuda()
            artifact[-1]=F.interpolate(last[None],size=(480,720),mode='bilinear',align_corners=False)[0].cuda()
            captioner=manager.extrapolator.get_caption
            manager.extrapolator.get_caption=lambda *_:caption
            before=rng_state()
            try:
                with torch.no_grad():rgb=native_out.repair(artifact).detach().float().cpu()
            finally:
                manager.extrapolator.get_caption=captioner;restore_rng(before)
            assert tuple(rgb.shape)==(49,480,720,3) and torch.isfinite(rgb).all() and float(rgb.min())>=0 and float(rgb.max())<=1
            cache=atomic_torch(folder/(mode+'.pt'),dict(rgb=rgb,camera_ids=maps[mode],identity=identity))
            rec=dict(status='PASS',cache=cache,identity=identity,seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),frames=49)
            C.write(ready,rec);all_rgb[mode]=rgb;seconds.append(rec['seconds'])
            # Preserve a deterministic original-resolution sample, without scores.
            from PIL import Image
            for index in (8,24,40):
                Image.fromarray((rgb[index].numpy()*255).round().astype(np.uint8)).save(folder/f'{mode}_{index:02d}.png')
            del artifact;gc.collect();torch.cuda.empty_cache()
        endpoints = {maps['normal'][0], maps['normal'][-1]}
        rows, mapping = _frame_rows(normal, maps, all_rgb, modes, round_index, ci)
        differences=[]
        if arm!='A':
            for cid in sorted(set.intersection(*(set(maps[m][1:-1]) for m in C.MODES))):
                ims=[all_rgb[m][maps[m].index(cid)] for m in C.MODES]
                differences.append(dict(camera_id=cid,normal_reverse=float((ims[0]-ims[1]).abs().mean()),normal_nonuniform=float((ims[0]-ims[2]).abs().mean()),reverse_nonuniform=float((ims[1]-ims[2]).abs().mean())))
        manager.scene.regset.populate(rows)
        cache=atomic_torch(runtime.root/'generated_clips'/f'round_{round_index:02d}'/f'clip_{ci:03d}.pt',dict(data=rows,
            source_sha256=runtime.provenance['source_sha256'],protocol_sha256=runtime.provenance['protocol_sha256'],round=round_index,clip_index=ci))
        runtime.state['clips'].append(cache);runtime.state['completed_clip_seconds'].append(sum(seconds));g['next_clip']=ci+1
        C.write(folder/'complete.json',dict(status='PASS',mode_maps=maps,pseudo_mapping=mapping,fusion_stats=[],cross_mode=differences,
          context_only_nonuniform_ids=sorted(set(maps['nonuniform'])-set(maps['normal'])),excluded_endpoint_ids=[],retained_endpoint_ids=sorted(endpoints),
          bundle=cache,mode_videos=len(modes),pseudo_cameras=len(rows),repair_gt='Unavailable on virtual cameras; never treat dense GS as GT'))
        runtime.save('complete_mode_bundle')
        del all_rgb,rows;gc.collect();torch.cuda.empty_cache()
    assert len(manager.scene.regset.data)==49*len(records)
    if arm=='C':finalize_fusion(runtime,round_index,len(records))

def finalize_fusion(runtime,round_index,count):
    """One fused RGB per physical camera, assigned to the unchanged A slots.

    Average repeated observations within a mode first, then apply frozen mode
    fusion. Output new immutable bundles; old checkpoint pointers stay valid.
    """
    from scripts.gsfixer_reproduction_20261012.runtime.state import atomic_torch
    key=str(round_index)
    if key in runtime.state.get('fusion_complete_rounds',[]):return
    rows=runtime.manager.scene.regset.data;pooled={}
    for row in rows:
        modes=pooled.setdefault(row['camera_id'],{})
        for mode,image in row['variants'].items():
            if mode not in modes:modes[mode]=[image.clone(),1]
            else:modes[mode][0].add_(image);modes[mode][1]+=1
    fused={};stats=[]
    for cid,modes in pooled.items():
        images=torch.stack([s/n for s,n in modes.values()])
        rgb,confidence,stat=fuse(images);fused[cid]=(rgb,confidence)
        stats.append(dict(camera_id=cid,occurrences_per_mode={m:n for m,(_,n) in modes.items()},**stat))
    del pooled
    for row in rows:row['fused'],row['confidence']=fused[row['camera_id']]
    pointers=[]
    for ci in range(count):
        pointers.append(atomic_torch(runtime.root/'fused_clips'/f'round_{round_index:02d}'/f'clip_{ci:03d}.pt',
            dict(data=rows[49*ci:49*(ci+1)],source_sha256=runtime.provenance['source_sha256'],
                 protocol_sha256=runtime.provenance['protocol_sha256'],round=round_index,clip_index=ci)))
    runtime.state['clips']=pointers
    runtime.state.setdefault('fusion_complete_rounds',[]).append(key)
    C.write(runtime.root/'fusion'/f'round_{round_index}.json',dict(status='PASS',slot_count=len(rows),unique_cameras=len(fused),
            one_fused_image_per_camera=True,frame_occurrence_exposure_preserved=True,stats=stats,bundles=pointers))
    runtime.save('complete_fused_round')
