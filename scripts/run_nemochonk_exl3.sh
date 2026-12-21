#!/usr/bin/env bash
# Run on a prepared NVIDIA host. Does not provision or publish anything.
set -euo pipefail
usage() {
    echo "Usage: $0 {fetch|stage|quantize|resume} WORKSPACE [EXLLAMAV3_CHECKOUT]" >&2
    exit 2
}
[[ $# -ge 2 && $# -le 3 ]] || usage
action=$1
mkdir -p -- "$2"
root=$(cd -- "$2" && pwd)
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
native="$root/native"
metadata="$root/reference-metadata"
input="$root/exl3-input"
work="$root/quantizer-work"
output="$root/derisked-exl3-3.12bpw"
native_rev=1871c11f1f0132a62c12be506f7b08cff56868df
meta_rev=055d6a47dde637ea07d7debb9c35d49fe718ce53
exl_rev=030a1bd4e710207af7d1020d59dfc69eece2b337
shards=(consolidated-0000{1,2,3,4}-of-00004.safetensors)
native_files=("${shards[@]}" consolidated.safetensors.index.json params.json tekken.json LICENSE.md)

case "$action" in
    fetch)
        export HF_XET_CACHE="$root/xet-cache"
        export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
        hf download Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked \
            "${native_files[@]}" SHA256SUMS --revision "$native_rev" --local-dir "$native"
        hf download turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 --revision "$meta_rev" \
            config.json tokenizer.json tokenizer_config.json generation_config.json \
            chat_template.jinja preprocessor_config.json tekken.json --local-dir "$metadata"
        ;;
    stage)
        (
            cd -- "$native"
            # Verify every staged input; the publisher manifest also contains
            # evidence assets not required for this conversion.
            for file in "${native_files[@]}"; do
                awk -v file="$file" '$2 == file {print; ++found} END {if (found != 1) exit 1}' SHA256SUMS ||
                    exit 1
            done | sha256sum -c -
        )
        python3 "$scripts/nemochonk_stage.py" "$native" "$metadata" --plan
        python3 "$scripts/nemochonk_stage.py" "$native" "$metadata" "$input"
        ;;
    quantize|resume)
        [[ $# == 3 ]] || usage
        exl=$(cd -- "$3" && pwd)
        [[ $(git -C "$exl" rev-parse HEAD) == "$exl_rev" ]] || {
            echo "Expected ExLlamaV3 source revision $exl_rev" >&2
            exit 1
        }
        [[ -f "$input/model.safetensors.index.json" ]] || {
            echo "Validated conversion input is missing; run stage first" >&2
            exit 1
        }
        python3 -c 'import torch; assert torch.cuda.is_available(); x = torch.ones((512, 512), device="cuda", dtype=torch.float16); assert (x @ x)[0, 0].item() == 512; print(torch.cuda.get_device_name())'
        cd -- "$exl"
        if [[ "$action" == resume ]]; then
            [[ -f "$work/args.json" ]] || { echo "No conversion state to resume" >&2; exit 1; }
            exec python3 -u convert.py -w "$work" -r
        fi
        if [[ -e "$output" || -e "$work" ]]; then
            echo "Refusing to replace an existing output or quantizer work directory" >&2
            exit 1
        fi
        # Start with the bundled mixed corpus and mul1 codebook; preserve the
        # vision and MTP components and give the output head extra precision.
        exec python3 -u convert.py -i "$input" -w "$work" -o "$output" \
            -b 3.12 -hb 5 -vb 6 -mb 4 -cb mul1 -cr 250 -cc 2048 -cpi 120
        ;;
    *) usage ;;
esac
