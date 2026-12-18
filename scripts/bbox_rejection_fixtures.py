"""Exercise evidence readers on sealed rows and deliberately damaged run files."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from bbox_frozen import ARMS, paired_endpoint, read_closed
from check_bbox_runs import verify_segment


def write(path, obj, *, row=False):
    data=json.dumps(obj,sort_keys=True).encode()+(b'\n' if row else b'')
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def reject(action):
    try:
        action()
    except (ValueError,FileNotFoundError):
        return
    raise ValueError('verification accepted deliberately altered evidence')


def exercise():
    with TemporaryDirectory() as directory:
        root=Path(directory)
        weights=root/'model.safetensors'
        weights.write_bytes(b'fixture weights')
        digest=hashlib.sha256(weights.read_bytes()).hexdigest()
        key='7'*24
        inputs=write(root/'inputs.jsonl',dict(id=key,instruction_sha256='3'*64,png_sha256='4'*64),row=True)
        truth=write(root/'truth.jsonl',dict(id=key,cluster='fixture',bbox_px=[99,9,101,11]),row=True)
        arms={arm:(dict(source='bbox',checkpoint=str(weights),sha256=digest)
                   if arm in ('initial','tuned','selected_detector') else dict(source=arm)) for arm in ARMS}
        lock=dict(binary=str(weights),binary_sha256=digest,selector_dir=str(root),selector_files={weights.name:digest},
                  selector_fingerprint=digest,arms=arms,inputs_sha256=inputs,truth_sha256=truth,
                  powered=True,candidate_limit=48,shortlist_limit=8)
        write(root/'test-lock.json',lock)
        sealed={}
        for arm in ARMS:
            point=[500,500]
            pixel=[100,10] if arm=='selected_detector' else [101,12]
            row=dict(id=key,checkpoint=digest,detector=arms[arm].get('sha256'),act=False,elapsed_ms=1.,
                     rss_bytes=4096,candidates=[dict(point=point)],error=None,click_px=pixel,
                     prediction=dict(point=point,selected=0,proposals=1,forward_passes=2))
            sealed[arm]=write(root/(arm+'.jsonl'),row,row=True)
        write(root/'prediction-hashes.json',sealed)
        result=paired_endpoint(root)
        if (result['gained'],result['lost'],result['recommend'])!=(1,0,True):
            raise ValueError('incorrect fixture endpoint')
        output=root/'selected_detector.jsonl'
        original=output.read_bytes()
        output.write_bytes(original.replace(b'100, 10',b'900, 10'))
        reject(lambda:read_closed(root))
        output.write_bytes(original)
        weights.write_bytes(b'altered')
        reject(lambda:read_closed(root))
        weights.write_bytes(b'fixture weights')
        # The resume verifier re-hashes both the state and the Adam moments.
        moments=root/'optimizer.safetensors'
        optimizer=write(moments,{'fixture_moment':0.5})
        config={'seed':17}
        state_hash=write(root/'state.json',dict(config=config,weights=digest,optimizer=optimizer,exposures=1,updates=1))
        log_hash=write(root/'training.jsonl',dict(index=0,exposure=1,elapsed_ms=2.,loss_gradient_norm=[.2,.1]),row=True)
        receipt=dict(state_sha256=state_hash,log_sha256=log_hash)
        verify=lambda:verify_segment(root,receipt,config,0,0,1)
        if verify()!=(1,1,[0]):
            raise ValueError('invalid resume fixture baseline')
        moments.write_bytes(b'damaged moments')
        reject(verify)
        write(moments,{'fixture_moment':0.5})
        receipt['state_sha256']=write(root/'state.json',dict(config=config,weights=digest,optimizer=optimizer,
                                                             exposures=1,updates=2))
        reject(verify)
