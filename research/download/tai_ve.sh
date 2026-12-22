#!/bin/bash
# downloads for round 5 (anonymous, generic client name): backbones from the timm copies on Hugging Face, four test sets; then unpacks them into dl/<set>/x/
# dinov3 lines: Meta's weights under the DINOv3 License, https://ai.meta.com/resources/models-and-libraries/dinov3-license/
D=${LIGH_BIG:?set LIGH_BIG first}; H=https://huggingface.co/timm
get() { [ -s "$2" ] || curl -sSL --retry 3 --create-dirs -A "Mozilla/5.0" -o "$2.part" "$1" && [ -f "$2.part" ] && mv "$2.part" "$2"; ls -la "$2"; }
get $H/vit_base_patch14_reg4_dinov2.lvd142m/resolve/main/model.safetensors $D/weights/dinov2_vitb14_reg4.safetensors &
get $H/vit_small_patch16_dinov3.lvd1689m/resolve/main/model.safetensors $D/weights/dinov3_vits16.safetensors &
get $H/vit_small_plus_patch16_dinov3.lvd1689m/resolve/main/model.safetensors $D/weights/dinov3_vitsplus16.safetensors &
get $H/vit_base_patch16_dinov3.lvd1689m/resolve/main/model.safetensors $D/weights/dinov3_vitb16.safetensors &
get $H/vit_pe_spatial_small_patch16_512.fb/resolve/main/model.safetensors $D/weights/pe_spatial_s16.safetensors &
get $H/vit_base_patch14_reg1_tipsv2.webli/resolve/main/model.safetensors $D/weights/tipsv2_b14.safetensors &
get "https://drive.google.com/uc?export=download&id=1qKorUonIQcn3Z_IB6-en1K5q1K4T6pVK" $D/dl/grabcut/GrabCut.zip &
get "https://drive.google.com/uc?export=download&id=1yo6PMKaMAu5jCCWf-Qf2boeG18b-m4vZ" $D/dl/berkeley/Berkeley.zip &
get "https://drive.usercontent.google.com/download?id=1kyjN6EJSjwGnzSJxVjm3Pl2-XAjV7tac&export=download&confirm=t" $D/dl/davis345/DAVIS.zip &
get https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz $D/dl/sbd/benchmark.tgz &
wait
for z in grabcut/GrabCut.zip berkeley/Berkeley.zip davis345/DAVIS.zip; do mkdir -p "$D/dl/${z%%/*}/x" && unzip -q -n "$D/dl/$z" -d "$D/dl/${z%%/*}/x"; done
mkdir -p "$D/dl/sbd/x" && tar -xzf "$D/dl/sbd/benchmark.tgz" -C "$D/dl/sbd/x"; echo xong
