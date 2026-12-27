"""Build a separate text-only Oxidize checkpoint from a sharded Auren release.

Requires safetensors and torch. Never modifies the source. The text backend
ignores the vision tower, adapter and projection. Keep the full checkpoint for
any multimodal engine. Do not publish the result as the original release.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


VISION = ('model.vision_tower.', 'model.vision_adapter.',
          'model.vision_projection.', 'model.vision_embeddings.')
INDEX = 'model.safetensors.index.json'


def pack(source, output):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads((source / 'config.json').read_text())
    if config.get('text_config', {}).get('model_type') != 'muse_glimmer_text':
        raise ValueError('Expected a Muse Glimmer language model')
    original = json.loads((source / INDEX).read_text())['weight_map']
    keep = {k for k in original if not k.startswith(VISION)}
    if not keep or len(keep) == len(original):
        raise ValueError('Expected both language and vision tensors')
    shards = sorted({original[k] for k in keep})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)
        for file in source.iterdir():
            if file.is_file() and file.name not in (INDEX, 'SHA256SUMS') and file.suffix != '.safetensors':
                shutil.copyfile(file, dest / file.name)
        shutil.copytree(source / 'draft', dest / 'draft')
        index = {}
        total = 0
        for i, shard in enumerate(shards, 1):
            if Path(shard).name != shard or not shard.endswith('.safetensors'):
                raise ValueError(f'Invalid shard name: {shard}')
            filename = f'model-{i:05d}-of-{len(shards):05d}.safetensors'
            with safe_open(source / shard, framework='pt', device='cpu') as f:
                if set(f.keys()) != {k for k, v in original.items() if v == shard}:
                    raise ValueError(f'Index disagrees with {shard}')
                names = [k for k in f.keys() if k in keep]
                tensors = {k: f.get_tensor(k) for k in names}
                total += sum(t.nbytes for t in tensors.values())
                if len(names) == len(f.keys()):
                    shutil.copyfile(source / shard, dest / filename)
                else:
                    save_file(tensors, dest / filename, metadata=f.metadata())
                del tensors
                index.update(dict.fromkeys(names, filename))
        if index.keys() != keep:
            raise ValueError('Incomplete text checkpoint')
        manifest = {'metadata': {'total_size': total}, 'weight_map': index}
        (dest / INDEX).write_text(json.dumps(manifest, indent=2) + '\n')
        dest.rename(output)
    print(f'{len(index)} text tensors ({total:,} bytes); draft copied unchanged')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    pack(args.source, args.output)
